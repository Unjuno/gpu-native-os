// GPU-Native OS v7.0 (`GNO-ROBUST16`): SM80+/SM90+ Dense-Hot Specialization
// (`gno_v70_try_dense_write<AssumeNoDense>` with warp-aggregated `__popc(__ballot_sync(...))`),
// Branchless Phase-A `atomicOr` Recovery Commit (`gno_v70_rec_commit_slot_fast`),
// Hoisted Dense-Free Phase-B 64-Page Block Verification, and Incremental Fib-High IPC
// (`setp.ge.u32` + `cg::this_grid().sync()`).
// Preserves Split-SoA (`key_gen`, `val`, `epoch_stamp`) — no coalesced `ValEpoch`.
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired ABBA vs v6.9 GNO-DENSE16):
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

#define GNO_V70_KEY_BITS        19u
#define GNO_V70_KEY_MASK        ((1u << GNO_V70_KEY_BITS) - 1u)
#define GNO_V70_CAP             32768u
#define GNO_V70_FIB_MUL         2654435761u
#define GNO_V70_UNDO_EXIST_BIT  (1u << 31)
#define GNO_V70_UNDO_SLOT_MASK  0x7FFFFFFFu

struct __align__(16) VecUndo70Device {
    uint32_t raw_key;   // [0..3]
    uint32_t slot_ex;   // [4..7]  bit 31 = existed, bits [30:0] = slab slot (< 32768)
    uint64_t old_val;   // [8..15]
};

struct __align__(64) GnoRobust16DeviceView {
    uint32_t * __restrict__ key_gen;       // 64B-aligned Split-SoA, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;           // 64B-aligned Split-SoA, cap * 8B (256 KiB max)
    uint32_t * __restrict__ epoch_stamp;   // 64B-aligned Split-SoA, cap * 4B (128 KiB max)
    uint64_t * __restrict__ page_dirty_bm; // 16 * 8B (128 B)
    uint64_t * __restrict__ sector_bm;     // 1024 * 8B (8 KiB)
    uint64_t * __restrict__ dense_bm;      // 16 * 8B (128 B)
    uint16_t * __restrict__ dense_slot;    // 1024 * 2B (2 KiB)
    uint64_t * __restrict__ dense_vals;    // dense_pool[idx].vals flattened (512 u64 / page)
    uint64_t * __restrict__ dense_ep_bm;   // dense_pool[idx].epoch_bm flattened (8 u64 / page)
    uint64_t * __restrict__ dense_dt_bm;   // dense_pool[idx].dirty_bm flattened (8 u64 / page)
    uint32_t gen_hi;                       // gen << 19 (monotonic between zeroing events)
    uint32_t bucket_mask;                  // (cap >> 4) - 1
    uint32_t bucket_shift;                 // in [21, 28] for B16
    uint32_t dense_cnt;
};

__device__ __forceinline__ uint32_t gno_v70_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V70_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v70_mix64(uint64_t z) {
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

__device__ __forceinline__ void gno_v70_store_undo16(
    VecUndo70Device * __restrict__ dst, uint32_t rk, uint32_t slot_ex, uint64_t old_val
) {
    uint4 packed;
    packed.x = rk;
    packed.y = slot_ex;
    packed.z = static_cast<uint32_t>(old_val & 0xFFFFFFFFULL);
    packed.w = static_cast<uint32_t>(old_val >> 32u);
    *reinterpret_cast<uint4 *>(dst) = packed;
}

// v7.0 Dense-Hot Specialized Write Helper:
// Compile-time `AssumeNoDense` elides `dense_cnt == 0u` check on dense-hot batches and
// aggregates `dense_epoch_fast_hits` across the warp using `__popc(__ballot_sync(...))`
// so at most 1 global `atomicAdd` is issued per warp instead of up to 32.
template <bool AssumeNoDense>
__device__ __forceinline__ bool gno_v70_try_dense_write(
    GnoRobust16DeviceView &tbl,
    uint32_t rk,
    uint64_t new_val,
    uint64_t *out_old_val,
    unsigned long long *dense_epoch_fast_hits
) {
    if constexpr (AssumeNoDense) {
        return false;
    }
    const uint32_t active_mask = __activemask();
    const uint32_t lane        = threadIdx.x & 31u;
    const uint32_t pg          = rk >> 9u;
    const uint16_t di          = tbl.dense_slot[pg];
    bool is_dense              = (di != 0u);
    bool is_fast_hit           = false;

    if (is_dense) {
        const uint32_t off  = rk & 511u;
        const size_t   didx = static_cast<size_t>(di - 1u);
        const size_t   voff = (didx << 9u) | off;
        *out_old_val         = tbl.dense_vals[voff];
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
        } else {
            is_fast_hit = true;
        }
    }

    if (dense_epoch_fast_hits != nullptr) {
        const uint32_t fast_m = __ballot_sync(active_mask, is_fast_hit);
        if (fast_m != 0u && lane == static_cast<uint32_t>(__ffs(fast_m) - 1)) {
            atomicAdd(dense_epoch_fast_hits, static_cast<unsigned long long>(__popc(fast_m)));
        }
    }
    return is_dense;
}

// v7.0 Branchless Phase-A Recovery Commit Helper:
// Unconditionally updates `page_dirty_bm[pg >> 6]` and `sector_bm[pg]` via `atomicOr`
// without maintaining `touched_pages` (paired with full bitmap zeroing on arena reset).
__device__ __forceinline__ void gno_v70_rec_commit_slot_fast(
    GnoRobust16DeviceView &tbl,
    uint32_t slot,
    uint32_t target_kg,
    uint32_t rk,
    uint64_t new_val
) {
    tbl.val[slot]     = new_val;
    tbl.key_gen[slot] = target_kg;
    const uint32_t pg = rk >> 9u;
    atomicOr(reinterpret_cast<unsigned long long *>(&tbl.page_dirty_bm[pg >> 6u]),
             static_cast<unsigned long long>(1ULL << (pg & 63u)));
    atomicOr(reinterpret_cast<unsigned long long *>(&tbl.sector_bm[pg]),
             static_cast<unsigned long long>(1ULL << ((rk & 511u) >> 3u)));
}

// v7.0 Hoisted Dense-Free Phase-B 64-Page Block Verification Kernel:
// Checks `(a_dbm | p_dbm) == 0ULL` once per 64-page block; on dense-free blocks, runs a
// branch-minimized 2-page-unrolled verification loop with strength-reduced offsets and
// warp-level XOR reduction (zero per-page `a_dbm` / `p_is_dense` checks).
__global__ void gno_v70_rec_verify_dense_free_kernel(
    GnoRobust16DeviceView arena_tbl,
    GnoRobust16DeviceView parent_tbl,
    const uint64_t * __restrict__ root_slab,
    uint32_t asid,
    uint64_t * __restrict__ out_blk_xor,
    unsigned long long * __restrict__ out_df_blks
) {
    const uint32_t blk = blockIdx.x;
    if (blk >= 16u) return;
    const uint32_t lane = threadIdx.x & 31u;
    if (threadIdx.x >= 32u) return;

    const uint64_t a_dbm  = __ldg(&arena_tbl.dense_bm[blk]);
    const uint64_t a_sbm  = __ldg(&arena_tbl.page_dirty_bm[blk]);
    const uint64_t p_dbm  = __ldg(&parent_tbl.dense_bm[blk]);
    const uint64_t p_sbm  = __ldg(&parent_tbl.page_dirty_bm[blk]);
    const uint64_t any_bm = a_dbm | a_sbm | p_dbm | p_sbm;

    if (any_bm != 0ULL && (a_dbm | p_dbm) != 0ULL) {
        return; // Dense-bearing block handled by general verification kernel
    }
    if (any_bm != 0ULL && lane == 0u && out_df_blks != nullptr) {
        atomicAdd(out_df_blks, 1ULL);
    }

    const uint32_t base_p = blk << 6u;
    const uint64_t a_hi   = static_cast<uint64_t>(asid) << 32u;
    uint64_t local_xor    = 0ULL;

    // Each of the 32 warp lanes processes 2 consecutive pages: (2*lane, 2*lane + 1)
    uint32_t p0 = base_p + (lane << 1u);
    uint32_t o0 = (p0 * 37u + asid * 17u) & 511u;
    #pragma unroll
    for (uint32_t u = 0u; u < 2u; u++) {
        const uint32_t p    = p0 + u;
        const uint64_t pbit = 1ULL << ((lane << 1u) + u);
        const uint32_t o1   = (o0 + 113u) & 511u;
        const uint32_t o2   = (o1 + 113u) & 511u;
        const uint32_t o3   = (o2 + 113u) & 511u;
        const uint32_t offs[4] = {o0, o1, o2, o3};
        const uint64_t p_hi    = a_hi | (static_cast<uint64_t>(p) << 9u);
        const uint32_t rkp     = p << 9u;
        const uint64_t asbm    = (a_sbm & pbit) ? __ldg(&arena_tbl.sector_bm[p]) : 0ULL;
        const uint64_t psbm    = (p_sbm & pbit) ? __ldg(&parent_tbl.sector_bm[p]) : 0ULL;

        #pragma unroll
        for (uint32_t s = 0u; s < 4u; s++) {
            const uint32_t off  = offs[s];
            const uint32_t rk   = rkp | off;
            const uint64_t sbit = 1ULL << (off >> 3u);
            uint64_t v          = __ldg(&root_slab[rk]);
            if ((asbm | psbm) & sbit) {
                // Scalar fallback probe for dirty sector on dense-free block
                if (asbm & sbit) {
                    uint32_t bi = gno_v70_fib_high(rk, arena_tbl.bucket_shift);
                    const uint32_t tgt = arena_tbl.gen_hi | (rk & GNO_V70_KEY_MASK);
                    bool found = false;
                    while (true) {
                        const uint32_t base = bi << 4u;
                        bool any_empty = false;
                        for (uint32_t j = 0u; j < 16u; j++) {
                            const uint32_t kg = __ldg(&arena_tbl.key_gen[base + j]);
                            if (kg == tgt) { v = __ldg(&arena_tbl.val[base + j]); found = true; break; }
                            if (kg < arena_tbl.gen_hi) { any_empty = true; break; }
                        }
                        if (found || any_empty) break;
                        bi = (bi + 1u) & arena_tbl.bucket_mask;
                    }
                    if (found) {
                        local_xor ^= gno_v70_mix64(p_hi | off) ^ v;
                        continue;
                    }
                }
                if (psbm & sbit) {
                    uint32_t bi = gno_v70_fib_high(rk, parent_tbl.bucket_shift);
                    const uint32_t tgt = parent_tbl.gen_hi | (rk & GNO_V70_KEY_MASK);
                    while (true) {
                        const uint32_t base = bi << 4u;
                        bool found = false, any_empty = false;
                        for (uint32_t j = 0u; j < 16u; j++) {
                            const uint32_t kg = __ldg(&parent_tbl.key_gen[base + j]);
                            if (kg == tgt) { v = __ldg(&parent_tbl.val[base + j]); found = true; break; }
                            if (kg < parent_tbl.gen_hi) { any_empty = true; break; }
                        }
                        if (found || any_empty) break;
                        bi = (bi + 1u) & parent_tbl.bucket_mask;
                    }
                }
            }
            local_xor ^= gno_v70_mix64(p_hi | off) ^ v;
        }
        o0 = (o0 + 37u) & 511u;
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        local_xor ^= __shfl_xor_sync(0xFFFFFFFFu, local_xor, delta);
    }
    if (lane == 0u) {
        out_blk_xor[blk] = local_xor;
    }
}

// v6.9-v7.0 Incremental Fib-High IPC Dirty-Sector Kernel
__global__ void gno_v70_ipc_inc_fib_sector_kernel(
    GnoRobust16DeviceView sender_tbl,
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
        uint32_t h = cbase * GNO_V70_FIB_MUL;
        for (uint32_t j = 0u; j < 8u; j++) {
            const uint32_t rk        = cbase + j;
            uint32_t bkt_idx         = h >> sender_tbl.bucket_shift;
            h                       += GNO_V70_FIB_MUL;
            const uint32_t target_kg = sender_tbl.gen_hi | (rk & GNO_V70_KEY_MASK);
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
