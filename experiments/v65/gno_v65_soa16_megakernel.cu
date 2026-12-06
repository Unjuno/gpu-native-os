// GPU-Native OS v6.5 (`GNO-SOA16`): SM80+/SM90+ Split-SoA 16-Way Half-Warp Coalesced Probe & IPC Kernel
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired A/B vs v6.4 AoS Bucket8):
//   ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,
//                 dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,
//                 smsp__thread_inst_executed_per_inst_executed.ratio
//   plus NVML clock/power/throttle validation (reject if throttle_reasons != 0).

#include <stdint.h>

#define GNO_V65_KEY_BITS 19u
#define GNO_V65_KEY_MASK ((1u << GNO_V65_KEY_BITS) - 1u)
#define GNO_V65_CAP      32768u
#define GNO_V65_FIB_MUL  2654435761u

struct __align__(64) GnoSoa16DeviceView {
    uint32_t * __restrict__ key_gen;     // 64B-aligned, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;         // 64B-aligned, cap * 8B (256 KiB max)
    uint32_t * __restrict__ epoch_stamp; // 64B-aligned, cap * 4B (128 KiB max)
    uint32_t gen_hi;                     // gen << 19
    uint32_t bucket_mask;                // (cap >> 4) - 1
    uint32_t bucket_shift;               // in [21, 28] for B16
};

__device__ __forceinline__ uint32_t gno_v65_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V65_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v65_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// 16-lane half-warp coalesced B16 probe: 1 x 64B transaction (2 x 32B sectors), zero val/epoch traffic on miss
__global__ void gno_v65_soa16_probe_kernel(
    GnoSoa16DeviceView tbl,
    const uint32_t * __restrict__ req_keys,
    const uint64_t * __restrict__ root_pages_flat,
    uint64_t       * __restrict__ out_vals,
    uint32_t num_ops
) {
    const uint32_t tid      = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t op_id    = tid >> 4u;
    if (op_id >= num_ops) return;

    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t hw_lane  = lane & 15u;
    const uint32_t hw_shift = lane & 16u;
    const uint32_t hw_mask  = 0xFFFFu << hw_shift;

    const uint32_t rk        = req_keys[op_id];
    const uint32_t target_kg = tbl.gen_hi | (rk & GNO_V65_KEY_MASK);
    uint32_t bkt_idx         = gno_v65_fib_high(rk, tbl.bucket_shift);

    while (true) {
        const uint32_t base    = bkt_idx << 4u;
        const uint32_t slot_kg = __ldg(&tbl.key_gen[base + hw_lane]);
        const uint32_t hit_m   = (__ballot_sync(hw_mask, slot_kg == target_kg) >> hw_shift) & 0xFFFFu;
        if (hit_m != 0u) {
            if (hw_lane == 0u) {
                out_vals[op_id] = __ldg(&tbl.val[base + static_cast<uint32_t>(__ffs(hit_m) - 1)]);
            }
            return;
        }
        const uint32_t live_m = (__ballot_sync(hw_mask, (slot_kg & ~GNO_V65_KEY_MASK) == tbl.gen_hi) >> hw_shift) & 0xFFFFu;
        if (live_m != 0xFFFFu) {
            if (hw_lane == 0u) {
                out_vals[op_id] = __ldg(&root_pages_flat[rk]);
            }
            return;
        }
        bkt_idx = (bkt_idx + 1u) & tbl.bucket_mask;
    }
}
