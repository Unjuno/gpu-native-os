// GPU-Native OS v6.7 (`GNO-CMPGE16`): SM80+/SM90+ Monotonic-Generation Unsigned-Compare
// Half-Warp B16 Probe (`setp.ge.u32`), Flat 64B-Aligned Root Backing Slab (`root_pages_flat[rk]`),
// & Unique-Key Compacted Checkpoint Replay
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired A/B vs v6.6 GNO-PIPE16 / v6.5 GNO-SOA16):
//   ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,
//                 dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,
//                 smsp__thread_inst_executed_per_inst_executed.ratio
//   plus NVML clock/power/throttle validation (reject if throttle_reasons != 0).

#include <stdint.h>

#define GNO_V67_KEY_BITS 19u
#define GNO_V67_KEY_MASK ((1u << GNO_V67_KEY_BITS) - 1u)
#define GNO_V67_CAP      32768u
#define GNO_V67_FIB_MUL  2654435761u

struct __align__(64) GnoCmpge16DeviceView {
    uint32_t * __restrict__ key_gen;     // 64B-aligned, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;         // 64B-aligned, cap * 8B (256 KiB max)
    uint32_t * __restrict__ epoch_stamp; // 64B-aligned, cap * 4B (128 KiB max)
    uint32_t gen_hi;                     // gen << 19 (monotonic between zeroing events)
    uint32_t bucket_mask;                // (cap >> 4) - 1
    uint32_t bucket_shift;               // in [21, 28] for B16
};

__device__ __forceinline__ uint32_t gno_v67_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V67_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v67_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 16-lane half-warp B16 probe with monotonic-generation unsigned-compare live check:
// Because `gen` strictly increases between `key_gen` zeroing events, `slot_kg >= tbl.gen_hi`
// compiles to a single PTX `setp.ge.u32` (replacing `and.b32` + `setp.eq.u32`), and clean-miss
// reads index the contiguous 64B-aligned flat backing slab `root_pages_flat[rk]` directly.
__global__ void gno_v67_cmpge16_probe_kernel(
    GnoCmpge16DeviceView tbl,
    const uint32_t * __restrict__ req_keys,
    const uint64_t * __restrict__ root_pages_flat,
    uint64_t       * __restrict__ out_vals,
    uint32_t num_ops
) {
    const uint32_t hw_id    = (blockIdx.x * blockDim.x + threadIdx.x) >> 4u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t hw_lane  = lane & 15u;
    const uint32_t hw_shift = lane & 16u;
    const uint32_t hw_mask  = 0xFFFFu << hw_shift;

    const uint32_t batch_base = hw_id << 4u;
    if (batch_base >= num_ops) return;

    // Stage 1: 16-lane parallel batch-16 Fibonacci-High pre-hash (1 op per lane, zero recompute)
    const uint32_t my_op   = batch_base + hw_lane;
    const uint32_t my_rk   = (my_op < num_ops) ? req_keys[my_op] : 0u;
    const uint32_t my_bidx = gno_v67_fib_high(my_rk, tbl.bucket_shift);

    // Stage 2: Execute each op in the 16-op batch using pre-hashed bucket index via warp shuffle
    const uint32_t batch_len = (num_ops - batch_base < 16u) ? (num_ops - batch_base) : 16u;
    for (uint32_t k = 0u; k < batch_len; k++) {
        const uint32_t src_lane  = hw_shift + k;
        const uint32_t rk        = __shfl_sync(hw_mask, my_rk, src_lane);
        uint32_t bkt_idx         = __shfl_sync(hw_mask, my_bidx, src_lane);
        const uint32_t target_kg = tbl.gen_hi | (rk & GNO_V67_KEY_MASK);

        while (true) {
            const uint32_t base    = bkt_idx << 4u;
            const uint32_t slot_kg = __ldg(&tbl.key_gen[base + hw_lane]);
            const uint32_t hit_m   = (__ballot_sync(hw_mask, slot_kg == target_kg) >> hw_shift) & 0xFFFFu;
            if (hit_m != 0u) {
                if (hw_lane == 0u) {
                    out_vals[batch_base + k] = __ldg(&tbl.val[base + static_cast<uint32_t>(__ffs(hit_m) - 1)]);
                }
                break;
            }
            // Single PTX `setp.ge.u32` live check (replaces `and.b32` + `setp.eq.u32`)
            const uint32_t live_m = (__ballot_sync(hw_mask, slot_kg >= tbl.gen_hi) >> hw_shift) & 0xFFFFu;
            if (live_m != 0xFFFFu) {
                if (hw_lane == 0u) {
                    out_vals[batch_base + k] = __ldg(&root_pages_flat[rk]);
                }
                break;
            }
            bkt_idx = (bkt_idx + 1u) & tbl.bucket_mask;
        }
    }
}

// Unique-key compacted checkpoint replay kernel (`num_segs == 1 && dense_cnt == 0`):
// Every key in ckpt_keys[0..num_recs-1] is guaranteed unique by compaction.
// Uses single PTX `setp.ge.u32` (`slot_kg >= tbl.gen_hi`) to find first free lane and atomicCAS.
__global__ void gno_v67_unique_rec_replay_kernel(
    GnoCmpge16DeviceView tbl,
    const uint32_t * __restrict__ ckpt_keys,
    const uint64_t * __restrict__ ckpt_vals,
    uint32_t num_recs
) {
    const uint32_t hw_id    = (blockIdx.x * blockDim.x + threadIdx.x) >> 4u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t hw_lane  = lane & 15u;
    const uint32_t hw_shift = lane & 16u;
    const uint32_t hw_mask  = 0xFFFFu << hw_shift;

    const uint32_t batch_base = hw_id << 4u;
    if (batch_base >= num_recs) return;

    const uint32_t my_idx  = batch_base + hw_lane;
    const uint32_t my_rk   = (my_idx < num_recs) ? ckpt_keys[my_idx] : 0u;
    const uint64_t my_val  = (my_idx < num_recs) ? ckpt_vals[my_idx] : 0ULL;
    const uint32_t my_bidx = gno_v67_fib_high(my_rk, tbl.bucket_shift);

    const uint32_t batch_len = (num_recs - batch_base < 16u) ? (num_recs - batch_base) : 16u;
    for (uint32_t k = 0u; k < batch_len; k++) {
        const uint32_t src_lane  = hw_shift + k;
        const uint32_t rk        = __shfl_sync(hw_mask, my_rk, src_lane);
        const uint64_t val       = __shfl_sync(hw_mask, my_val, src_lane);
        uint32_t bkt_idx         = __shfl_sync(hw_mask, my_bidx, src_lane);
        const uint32_t target_kg = tbl.gen_hi | (rk & GNO_V67_KEY_MASK);

        while (true) {
            const uint32_t base    = bkt_idx << 4u;
            const uint32_t slot_kg = tbl.key_gen[base + hw_lane];
            const uint32_t live_m  = (__ballot_sync(hw_mask, slot_kg >= tbl.gen_hi) >> hw_shift) & 0xFFFFu;
            uint32_t free_m        = (~live_m) & 0xFFFFu;
            if (free_m != 0u) {
                uint32_t inserted = 0u;
                while (free_m != 0u && !inserted) {
                    const uint32_t flane = static_cast<uint32_t>(__ffs(free_m) - 1);
                    if (hw_lane == flane) {
                        uint32_t old_kg = atomicCAS(&tbl.key_gen[base + flane], slot_kg, target_kg);
                        if (old_kg == slot_kg) {
                            tbl.val[base + flane] = val;
                            inserted = 1u;
                        }
                    }
                    inserted = __shfl_sync(hw_mask, inserted, hw_shift + flane);
                    free_m &= ~(1u << flane);
                }
                if (inserted) break;
            }
            bkt_idx = (bkt_idx + 1u) & tbl.bucket_mask;
        }
    }
}
