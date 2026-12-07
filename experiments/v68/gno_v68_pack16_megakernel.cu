// GPU-Native OS v6.8 (`GNO-PACK16`): SM80+/SM90+ Compact 16B Vectorized TX Undo (`VecUndo68`),
// `parent_dense_free` Phase-1 Specialization, and Cooperative Multi-Segment Reverse-Order
// Skip-on-Hit Recovery Replay (`setp.ge.u32` + `cg::this_grid().sync()`)
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired ABBA vs v6.7 GNO-CMPGE16):
//   ncu --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,
//                 l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum,
//                 l1tex__t_requests_pipe_lsu_mem_global_op_st.sum,
//                 l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct,
//                 dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,
//                 smsp__thread_inst_executed_per_inst_executed.ratio
//   plus NVML clock/power/throttle validation (lock clocks; reject if throttle_reasons != 0).

#include <stdint.h>
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

#define GNO_V68_KEY_BITS        19u
#define GNO_V68_KEY_MASK        ((1u << GNO_V68_KEY_BITS) - 1u)
#define GNO_V68_CAP             32768u
#define GNO_V68_FIB_MUL         2654435761u
#define GNO_V68_UNDO_EXIST_BIT  (1u << 31)
#define GNO_V68_UNDO_SLOT_MASK  0x7FFFFFFFu

struct __align__(16) VecUndo68Device {
    uint32_t raw_key;   // [0..3]
    uint32_t slot_ex;   // [4..7]  bit 31 = existed, bits [30:0] = slab slot (< 32768)
    uint64_t old_val;   // [8..15]
};

struct __align__(64) GnoPack16DeviceView {
    uint32_t * __restrict__ key_gen;     // 64B-aligned, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;         // 64B-aligned, cap * 8B (256 KiB max)
    uint32_t * __restrict__ epoch_stamp; // 64B-aligned, cap * 4B (128 KiB max)
    uint64_t * __restrict__ sector_bm;   // 1024 * 8B (8 KiB)
    uint16_t * __restrict__ dense_slot;  // 1024 * 2B (2 KiB)
    uint64_t * __restrict__ dense_vals;  // dense_pool[idx].vals flattened
    uint32_t gen_hi;                     // gen << 19 (monotonic between zeroing events)
    uint32_t bucket_mask;                // (cap >> 4) - 1
    uint32_t bucket_shift;               // in [21, 28] for B16
    uint32_t promote_thresh;
};

__device__ __forceinline__ uint32_t gno_v68_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V68_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ void gno_v68_store_undo16(
    VecUndo68Device * __restrict__ dst, uint32_t rk, uint32_t slot_ex, uint64_t old_val
) {
    // Emits a single 128-bit coalesced `st.global.v4.u32` (16B aligned)
    uint4 packed;
    packed.x = rk;
    packed.y = slot_ex;
    packed.z = static_cast<uint32_t>(old_val & 0xFFFFFFFFULL);
    packed.w = static_cast<uint32_t>(old_val >> 32u);
    *reinterpret_cast<uint4 *>(dst) = packed;
}

// Phase-1 Half-Warp B16 Read Kernel with compile-time `PARENT_DENSE_FREE` specialization:
// When `PARENT_DENSE_FREE == true`, strips all parent dense-slot global loads and branches.
template <bool PARENT_DENSE_FREE>
__global__ void gno_v68_exec_phase1_df_read_kernel(
    GnoPack16DeviceView child_tbl,
    GnoPack16DeviceView parent_tbl,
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

    const uint32_t my_op   = batch_base + hw_lane;
    const uint32_t my_rk   = (my_op < num_ops) ? req_keys[my_op] : 0u;
    const uint32_t my_bidx = gno_v68_fib_high(my_rk, child_tbl.bucket_shift);

    const uint32_t batch_len = (num_ops - batch_base < 16u) ? (num_ops - batch_base) : 16u;
    for (uint32_t k = 0u; k < batch_len; k++) {
        const uint32_t src_lane = hw_shift + k;
        const uint32_t rk       = __shfl_sync(hw_mask, my_rk, src_lane);
        uint32_t bkt_idx        = __shfl_sync(hw_mask, my_bidx, src_lane);
        const uint32_t pg       = rk >> 9u;
        const uint32_t off      = rk & 511u;
        const uint64_t sbit     = 1ULL << (off >> 3u);
        uint32_t found          = 0u;

        // 1. Child sparse probe (sector64 filtered, single PTX `setp.ge.u32`)
        if (__ldg(&child_tbl.sector_bm[pg]) & sbit) {
            const uint32_t target_kg = child_tbl.gen_hi | (rk & GNO_V68_KEY_MASK);
            while (true) {
                const uint32_t base    = bkt_idx << 4u;
                const uint32_t slot_kg = __ldg(&child_tbl.key_gen[base + hw_lane]);
                const uint32_t hit_m   = (__ballot_sync(hw_mask, slot_kg == target_kg) >> hw_shift) & 0xFFFFu;
                if (hit_m != 0u) {
                    if (hw_lane == 0u) {
                        out_vals[batch_base + k] = __ldg(&child_tbl.val[base + static_cast<uint32_t>(__ffs(hit_m) - 1)]);
                    }
                    found = 1u;
                    break;
                }
                const uint32_t live_m = (__ballot_sync(hw_mask, slot_kg >= child_tbl.gen_hi) >> hw_shift) & 0xFFFFu;
                if (live_m != 0xFFFFu) break;
                bkt_idx = (bkt_idx + 1u) & child_tbl.bucket_mask;
            }
        }
        if (found) continue;

        // 2. Parent lookup (compile-time parent_dense_free eliminates dense_slot load)
        if constexpr (!PARENT_DENSE_FREE) {
            const uint16_t pds = __ldg(&parent_tbl.dense_slot[pg]);
            if (pds != 0u) {
                if (hw_lane == 0u) {
                    out_vals[batch_base + k] = __ldg(&parent_tbl.dense_vals[(static_cast<size_t>(pds - 1u) << 9u) | off]);
                }
                continue;
            }
        }
        if (__ldg(&parent_tbl.sector_bm[pg]) & sbit) {
            uint32_t pbkt = gno_v68_fib_high(rk, parent_tbl.bucket_shift);
            const uint32_t ptarget = parent_tbl.gen_hi | (rk & GNO_V68_KEY_MASK);
            while (true) {
                const uint32_t base    = pbkt << 4u;
                const uint32_t slot_kg = __ldg(&parent_tbl.key_gen[base + hw_lane]);
                const uint32_t hit_m   = (__ballot_sync(hw_mask, slot_kg == ptarget) >> hw_shift) & 0xFFFFu;
                if (hit_m != 0u) {
                    if (hw_lane == 0u) {
                        out_vals[batch_base + k] = __ldg(&parent_tbl.val[base + static_cast<uint32_t>(__ffs(hit_m) - 1)]);
                    }
                    found = 1u;
                    break;
                }
                const uint32_t live_m = (__ballot_sync(hw_mask, slot_kg >= parent_tbl.gen_hi) >> hw_shift) & 0xFFFFu;
                if (live_m != 0xFFFFu) break;
                pbkt = (pbkt + 1u) & parent_tbl.bucket_mask;
            }
        }
        if (!found && hw_lane == 0u) {
            out_vals[batch_base + k] = __ldg(&root_pages_flat[rk]);
        }
    }
}

// Multi-Segment Reverse-Order Batch-16 Recovery Replay Kernel (`cudaLaunchCooperativeKernel`):
// Replays segments `s = num_segs - 1` down to `0` with `cg::this_grid().sync()` between segments:
//   - Segment `num_segs - 1` (newest): unique-key `setp.ge.u32` + `atomicCAS` insert.
//   - Segments `num_segs - 2 .. 0`: `__ballot_sync` hit check -> skip-on-hit (zero `atomicCAS`,
//     zero `val[]` global store), else `setp.ge.u32` + `atomicCAS` insert.
__global__ void gno_v68_rec_multiseg_rev_kernel(
    GnoPack16DeviceView tbl,
    const uint32_t * __restrict__ ckpt_keys,
    const uint64_t * __restrict__ ckpt_vals,
    const uint32_t * __restrict__ seg_off,
    const uint32_t * __restrict__ seg_len,
    uint32_t num_segs
) {
    cg::grid_group grid     = cg::this_grid();
    const uint32_t hw_id    = (blockIdx.x * blockDim.x + threadIdx.x) >> 4u;
    const uint32_t total_hw = (gridDim.x * blockDim.x) >> 4u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t hw_lane  = lane & 15u;
    const uint32_t hw_shift = lane & 16u;
    const uint32_t hw_mask  = 0xFFFFu << hw_shift;

    for (int s = static_cast<int>(num_segs) - 1; s >= 0; s--) {
        const uint32_t base_off  = seg_off[s];
        const uint32_t len       = seg_len[s];
        const bool is_newest     = (s == static_cast<int>(num_segs) - 1);

        for (uint32_t batch_base = hw_id << 4u; batch_base < len; batch_base += (total_hw << 4u)) {
            const uint32_t my_idx  = batch_base + hw_lane;
            const uint32_t my_rk   = (my_idx < len) ? ckpt_keys[base_off + my_idx] : 0u;
            const uint64_t my_val  = (my_idx < len) ? ckpt_vals[base_off + my_idx] : 0ULL;
            const uint32_t my_bidx = gno_v68_fib_high(my_rk, tbl.bucket_shift);

            const uint32_t batch_len = (len - batch_base < 16u) ? (len - batch_base) : 16u;
            for (uint32_t k = 0u; k < batch_len; k++) {
                const uint32_t src_lane  = hw_shift + k;
                const uint32_t rk        = __shfl_sync(hw_mask, my_rk, src_lane);
                const uint64_t val       = __shfl_sync(hw_mask, my_val, src_lane);
                uint32_t bkt_idx         = __shfl_sync(hw_mask, my_bidx, src_lane);
                const uint32_t target_kg = tbl.gen_hi | (rk & GNO_V68_KEY_MASK);

                while (true) {
                    const uint32_t base    = bkt_idx << 4u;
                    const uint32_t slot_kg = tbl.key_gen[base + hw_lane];
                    if (!is_newest) {
                        const uint32_t hit_m = (__ballot_sync(hw_mask, slot_kg == target_kg) >> hw_shift) & 0xFFFFu;
                        if (hit_m != 0u) break; // skip-on-hit: zero atomicCAS, zero val[] store
                    }
                    const uint32_t live_m = (__ballot_sync(hw_mask, slot_kg >= tbl.gen_hi) >> hw_shift) & 0xFFFFu;
                    uint32_t free_m       = (~live_m) & 0xFFFFu;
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
        // Global grid barrier ensures all keys from segment `s` are visible before `s - 1` checks hits.
        grid.sync();
    }
}
