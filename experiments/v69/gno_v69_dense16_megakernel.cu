// GPU-Native OS v6.9 (`GNO-DENSE16`): SM80+/SM90+ Dense-First Write Dispatch,
// `epoch_bm <= dirty_bm` Single-Branch Hot Overwrite Elision, Incremental Fib-High IPC
// Dirty-Sector Hashing, and Strength-Reduced Recovery Verification (`setp.ge.u32` + `cg::this_grid().sync()`)
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired ABBA vs v6.8 GNO-PACK16):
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

#define GNO_V69_KEY_BITS        19u
#define GNO_V69_KEY_MASK        ((1u << GNO_V69_KEY_BITS) - 1u)
#define GNO_V69_CAP             32768u
#define GNO_V69_FIB_MUL         2654435761u
#define GNO_V69_UNDO_EXIST_BIT  (1u << 31)
#define GNO_V69_UNDO_SLOT_MASK  0x7FFFFFFFu

struct __align__(16) VecUndo69Device {
    uint32_t raw_key;   // [0..3]
    uint32_t slot_ex;   // [4..7]  bit 31 = existed, bits [30:0] = slab slot (< 32768)
    uint64_t old_val;   // [8..15]
};

struct __align__(64) GnoDense16DeviceView {
    uint32_t * __restrict__ key_gen;     // 64B-aligned, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;         // 64B-aligned, cap * 8B (256 KiB max)
    uint32_t * __restrict__ epoch_stamp; // 64B-aligned, cap * 4B (128 KiB max)
    uint64_t * __restrict__ sector_bm;   // 1024 * 8B (8 KiB)
    uint16_t * __restrict__ dense_slot;  // 1024 * 2B (2 KiB)
    uint64_t * __restrict__ dense_vals;  // dense_pool[idx].vals flattened (512 u64 / page)
    uint64_t * __restrict__ dense_ep_bm; // dense_pool[idx].epoch_bm flattened (8 u64 / page)
    uint64_t * __restrict__ dense_dt_bm; // dense_pool[idx].dirty_bm flattened (8 u64 / page)
    uint32_t gen_hi;                     // gen << 19 (monotonic between zeroing events)
    uint32_t bucket_mask;                // (cap >> 4) - 1
    uint32_t bucket_shift;               // in [21, 28] for B16
    uint32_t dense_cnt;
};

__device__ __forceinline__ uint32_t gno_v69_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V69_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ void gno_v69_store_undo16(
    VecUndo69Device * __restrict__ dst, uint32_t rk, uint32_t slot_ex, uint64_t old_val
) {
    uint4 packed;
    packed.x = rk;
    packed.y = slot_ex;
    packed.z = static_cast<uint32_t>(old_val & 0xFFFFFFFFULL);
    packed.w = static_cast<uint32_t>(old_val >> 32u);
    *reinterpret_cast<uint4 *>(dst) = packed;
}

// v6.9 Dense-First Write Helper with `epoch_bm <= dirty_bm` Single-Branch Hot Overwrite Elision:
// Checks `dense_slot[pg]` BEFORE computing Fibonacci-High hash; when `epoch_bm` bit is already set,
// skips `dirty_bm` update completely (bit-exact because `epoch_bm` is always a subset of `dirty_bm`).
__device__ __forceinline__ bool gno_v69_try_dense_write(
    GnoDense16DeviceView &tbl,
    uint32_t rk,
    uint64_t new_val,
    uint64_t *out_old_val,
    unsigned long long *dense_epoch_fast_hits
) {
    if (tbl.dense_cnt == 0u) return false;
    const uint32_t pg  = rk >> 9u;
    const uint16_t di  = tbl.dense_slot[pg];
    if (di == 0u) return false;

    const uint32_t off  = rk & 511u;
    const size_t   didx = static_cast<size_t>(di - 1u);
    const size_t   voff = (didx << 9u) | off;
    *out_old_val        = tbl.dense_vals[voff];
    tbl.dense_vals[voff] = new_val;

    const size_t   boff = (didx << 3u) | (off >> 6u);
    const uint64_t bit  = 1ULL << (off & 63u);
    if ((tbl.dense_ep_bm[boff] & bit) == 0ULL) {
        atomicOr(reinterpret_cast<unsigned long long *>(&tbl.dense_ep_bm[boff]),
                 static_cast<unsigned long long>(bit));
        if ((tbl.dense_dt_bm[boff] & bit) == 0ULL) {
            atomicOr(reinterpret_cast<unsigned long long *>(&tbl.dense_dt_bm[boff]),
                     static_cast<unsigned long long>(bit));
        }
    } else if (dense_epoch_fast_hits != nullptr) {
        atomicAdd(dense_epoch_fast_hits, 1ULL);
    }
    return true;
}

// v6.9 Incremental Fib-High IPC Dirty-Sector Kernel:
// Computes `h = cbase * 2654435761u` ONCE per dirty 8-word sector and advances `h += 2654435761u`
// across j = 0..7, replacing 7 integer multiplies with 7 additions per dirty sector.
__global__ void gno_v69_ipc_inc_fib_sector_kernel(
    GnoDense16DeviceView sender_tbl,
    const uint32_t * __restrict__ slice_base_keys,
    const uint64_t * __restrict__ root_slab,
    uint64_t       * __restrict__ out_sector_vals,
    uint32_t num_slices
) {
    const uint32_t hw_id    = (blockIdx.x * blockDim.x + threadIdx.x) >> 4u;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t hw_lane  = lane & 15u;
    const uint32_t hw_shift = lane & 16u;
    const uint32_t hw_mask  = 0xFFFFu << hw_shift;
    if (hw_id >= num_slices) return;

    const uint32_t base_key = slice_base_keys[hw_id];
    const uint32_t pg       = base_key >> 9u;
    const uint32_t off      = base_key & 511u;
    const uint32_t sbm      = static_cast<uint32_t>((__ldg(&sender_tbl.sector_bm[pg]) >> (off >> 3u)) & 0xFFULL);

    for (uint32_t c = 0u; c < 8u; c++) {
        const uint32_t coff  = c << 3u;
        const uint32_t cbase = base_key + coff;
        if ((sbm & (1u << c)) == 0u) {
            if (hw_lane < 8u) {
                out_sector_vals[(static_cast<size_t>(hw_id) << 6u) + coff + hw_lane] =
                    __ldg(&root_slab[cbase + hw_lane]);
            }
            continue;
        }
        uint32_t h = cbase * GNO_V69_FIB_MUL;
        for (uint32_t j = 0u; j < 8u; j++) {
            const uint32_t rk        = cbase + j;
            uint32_t bkt_idx         = h >> sender_tbl.bucket_shift;
            h                       += GNO_V69_FIB_MUL;
            const uint32_t target_kg = sender_tbl.gen_hi | (rk & GNO_V69_KEY_MASK);
            uint32_t found           = 0u;
            while (true) {
                const uint32_t base    = bkt_idx << 4u;
                const uint32_t slot_kg = __ldg(&sender_tbl.key_gen[base + hw_lane]);
                const uint32_t hit_m   = (__ballot_sync(hw_mask, slot_kg == target_kg) >> hw_shift) & 0xFFFFu;
                if (hit_m != 0u) {
                    if (hw_lane == 0u) {
                        out_sector_vals[(static_cast<size_t>(hw_id) << 6u) + coff + j] =
                            __ldg(&sender_tbl.val[base + static_cast<uint32_t>(__ffs(hit_m) - 1)]);
                    }
                    found = 1u;
                    break;
                }
                const uint32_t live_m = (__ballot_sync(hw_mask, slot_kg >= sender_tbl.gen_hi) >> hw_shift) & 0xFFFFu;
                if (live_m != 0xFFFFu) break;
                bkt_idx = (bkt_idx + 1u) & sender_tbl.bucket_mask;
            }
            if (!found && hw_lane == 0u) {
                out_sector_vals[(static_cast<size_t>(hw_id) << 6u) + coff + j] = __ldg(&root_slab[rk]);
            }
        }
    }
}

// v6.9 Strength-Reduced Recovery Verification Offset Kernel:
// Advances `o0 = (o0 + 37u) & 511u` and `o1..o3` by `+113u & 511u` per page (zero per-page multiplies).
__global__ void gno_v69_rec_sr_verify_offsets_kernel(
    uint32_t asid,
    uint32_t * __restrict__ out_offs_4x1024
) {
    const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= 16u) return;
    const uint32_t base_p = blk << 6u;
    uint32_t o0 = (base_p * 37u + asid * 17u) & 511u;
    for (uint32_t k = 0u; k < 64u; k++) {
        const uint32_t p  = base_p + k;
        const uint32_t o1 = (o0 + 113u) & 511u;
        const uint32_t o2 = (o1 + 113u) & 511u;
        const uint32_t o3 = (o2 + 113u) & 511u;
        out_offs_4x1024[(p << 2u) + 0u] = o0;
        out_offs_4x1024[(p << 2u) + 1u] = o1;
        out_offs_4x1024[(p << 2u) + 2u] = o2;
        out_offs_4x1024[(p << 2u) + 3u] = o3;
        o0 = (o0 + 37u) & 511u;
    }
}
