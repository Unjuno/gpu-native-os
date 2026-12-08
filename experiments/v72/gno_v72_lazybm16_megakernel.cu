// GPU-Native OS v7.2 (`GNO-LAZYBM16`): SM80+/SM90+ Branchless Lazy Dense Bitmap
// (`atomicOr(&dp->epoch_bm[off >> 6], 1ULL << (off & 63u))` with lazy 8-word `__popcll`
// checkpoint/promotion sync) + 4 KiB L1-Resident Sparse Epoch Slot Bitmap
// (`uint64_t epoch_slot_bm[GNO_V72_CAP / 64u]`, replacing 128 KiB `epoch_stamp[]`
// for a 32x footprint reduction and sparse checkpoint clearing).
// Preserves v7.1 Direct Dense Pointer Table (`DensePage72Device *dense_ptr[1024]`),
// Decoupled Phase-A `prefetch.global.L2`, and `m4`-First Phase-B Verification.
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired ABBA vs v7.1 GNO-DPTR16):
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

#define GNO_V72_KEY_BITS        19u
#define GNO_V72_KEY_MASK        ((1u << GNO_V72_KEY_BITS) - 1u)
#define GNO_V72_CAP             32768u
#define GNO_V72_EPOCH_BM_WORDS  (GNO_V72_CAP / 64u)
#define GNO_V72_NUM_PAGES       1024u
#define GNO_V72_FIB_MUL         2654435761u
#define GNO_V72_REC_PF_DIST_A   8u
#define GNO_V72_UNDO_EXIST_BIT  (1u << 31)
#define GNO_V72_UNDO_SLOT_MASK  0x7FFFFFFFu

struct __align__(16) VecUndo72Device {
    uint32_t raw_key;   // [0..3]
    uint32_t slot_ex;   // [4..7]  bit 31 = existed, bits [30:0] = slab slot (< 32768)
    uint64_t old_val;   // [8..15]
};

struct __align__(64) DensePage72Device {
    uint64_t vals[512];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
    uint32_t _pad[14];
};

struct __align__(64) GnoLazyBm16DeviceView {
    uint32_t * __restrict__ key_gen;         // 64B-aligned Split-SoA, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;             // 64B-aligned Split-SoA, cap * 8B (256 KiB max)
    uint64_t * __restrict__ epoch_slot_bm;   // v7.2 4 KiB L1-resident epoch bitmap (512 * 8B)
    uint64_t * __restrict__ page_dirty_bm;   // 16 * 8B (128 B)
    uint64_t * __restrict__ sector_bm;       // 1024 * 8B (8 KiB)
    uint64_t * __restrict__ dense_bm;        // 16 * 8B (128 B)
    uint16_t * __restrict__ dense_slot;      // 1024 * 2B (2 KiB, lockstep for dp=0 ablation)
    DensePage72Device *dense_ptr[GNO_V72_NUM_PAGES]; // Direct 64B-aligned page pointers
    uint32_t gen_hi;                         // gen << 19 (monotonic between zeroing events)
    uint32_t bucket_mask;                    // (cap >> 4) - 1
    uint32_t bucket_shift;                   // in [21, 28] for B16
    uint32_t dense_cnt;
};

__device__ __forceinline__ uint32_t gno_v72_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V72_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v72_mix64(uint64_t z) {
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

__device__ __forceinline__ void gno_v72_prefetch_l2(const void *ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ void gno_v72_store_undo16(
    VecUndo72Device * __restrict__ dst, uint32_t rk, uint32_t slot_ex, uint64_t old_val
) {
    uint4 packed;
    packed.x = rk;
    packed.y = slot_ex;
    packed.z = static_cast<uint32_t>(old_val & 0xFFFFFFFFULL);
    packed.w = static_cast<uint32_t>(old_val >> 32u);
    *reinterpret_cast<uint4 *>(dst) = packed;
}

// v7.2 Branchless Lazy Dense Pointer Write Helper:
// Eliminates per-write `dirty_bm` check and cold-miss branch completely.
// Each dense write performs a single unconditional `atomicOr` on `dp->epoch_bm[off >> 6]`;
// `dirty_bm`, `dirty_cnt`, and `epoch_cnt` are synchronized lazily at checkpoint/promotion
// boundaries via 8-word `__popcll`.
template <bool AssumeNoDense>
__device__ __forceinline__ bool gno_v72_try_dense_lazy_write(
    GnoLazyBm16DeviceView &tbl,
    uint32_t rk,
    uint64_t new_val,
    uint64_t *out_old_val
) {
    if constexpr (AssumeNoDense) {
        return false;
    }
    const uint32_t pg     = rk >> 9u;
    DensePage72Device *dp = tbl.dense_ptr[pg];
    if (dp == nullptr) {
        return false;
    }
    const uint32_t off = rk & 511u;
    *out_old_val       = dp->vals[off];
    dp->vals[off]      = new_val;
    atomicOr(reinterpret_cast<unsigned long long *>(&dp->epoch_bm[off >> 6u]),
             static_cast<unsigned long long>(1ULL << (off & 63u)));
    return true;
}

// v7.2 Lazy 8-Word POPCNT Dense Metadata Sync Kernel:
// Merges `dp->dirty_bm[b] |= dp->epoch_bm[b]` across b=0..7 and recomputes exact
// `dirty_cnt` and `epoch_cnt` via hardware `__popcll` once per checkpoint/promotion.
__global__ void gno_v72_sync_dense_meta_kernel(
    DensePage72Device * __restrict__ dense_pool,
    uint32_t dense_cnt,
    uint32_t * __restrict__ out_total_dirty_delta,
    uint32_t * __restrict__ out_max_pg_dirty,
    uint32_t * __restrict__ out_max_epoch_pg_dirty
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dense_cnt) return;
    DensePage72Device *dp = &dense_pool[idx];
    uint32_t dcnt = 0u;
    uint32_t ecnt = 0u;
    #pragma unroll
    for (uint32_t b = 0u; b < 8u; b++) {
        const uint64_t eb = dp->epoch_bm[b];
        const uint64_t db = dp->dirty_bm[b] | eb;
        dp->dirty_bm[b]   = db;
        dcnt += static_cast<uint32_t>(__popcll(static_cast<long long>(db)));
        ecnt += static_cast<uint32_t>(__popcll(static_cast<long long>(eb)));
    }
    const uint32_t delta = dcnt - dp->dirty_cnt;
    dp->dirty_cnt = dcnt;
    dp->epoch_cnt = ecnt;
    if (out_total_dirty_delta != nullptr && delta != 0u) {
        atomicAdd(out_total_dirty_delta, delta);
    }
    if (out_max_pg_dirty != nullptr) {
        atomicMax(out_max_pg_dirty, dcnt);
    }
    if (out_max_epoch_pg_dirty != nullptr) {
        atomicMax(out_max_epoch_pg_dirty, ecnt);
    }
}

// v7.2 4 KiB L1-Resident Sparse Epoch Slot Bitmap Mark & Sparse Clear Helpers:
// Replaces 128 KiB `epoch_stamp[32768]` with 4 KiB `epoch_slot_bm[512]` (32x smaller).
__device__ __forceinline__ bool gno_v72_mark_epoch_slot(
    GnoLazyBm16DeviceView &tbl,
    uint32_t slot
) {
    const uint32_t widx = slot >> 6u;
    const unsigned long long bit = 1ULL << (slot & 63u);
    const unsigned long long prev = atomicOr(
        reinterpret_cast<unsigned long long *>(&tbl.epoch_slot_bm[widx]), bit
    );
    return (prev & bit) == 0ULL;
}

__global__ void gno_v72_clear_epoch_slot_bm_kernel(
    uint64_t * __restrict__ epoch_slot_bm,
    const uint32_t * __restrict__ epoch_slots,
    uint32_t epoch_cnt
) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (epoch_cnt < 512u) {
        for (uint32_t i = tid; i < epoch_cnt; i += stride) {
            epoch_slot_bm[epoch_slots[i] >> 6u] = 0ULL;
        }
    } else {
        for (uint32_t w = tid; w < GNO_V72_EPOCH_BM_WORDS; w += stride) {
            epoch_slot_bm[w] = 0ULL;
        }
    }
}

// v7.2 Branchless Phase-A Recovery Commit Helper
__device__ __forceinline__ void gno_v72_rec_commit_slot_fast(
    GnoLazyBm16DeviceView &tbl,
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

// v7.2 Decoupled Phase-A Batch-16 Recovery Replay Kernel:
__global__ void gno_v72_rec_phase_a_decoupled_kernel(
    GnoLazyBm16DeviceView arena_tbl,
    const uint32_t * __restrict__ rec_keys,
    const uint64_t * __restrict__ rec_vals,
    uint32_t seg_len,
    uint32_t is_newest,
    unsigned long long * __restrict__ out_pf_val_lines
) {
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t i = tid; i < seg_len; i += stride) {
        const uint32_t pf_i = i + GNO_V72_REC_PF_DIST_A * stride;
        if (pf_i < seg_len) {
            const uint32_t pbase = gno_v72_fib_high(rec_keys[pf_i], arena_tbl.bucket_shift) << 4u;
            gno_v72_prefetch_l2(&arena_tbl.key_gen[pbase]);
            if (is_newest) {
                gno_v72_prefetch_l2(&arena_tbl.val[pbase]);
            }
        }
        const uint32_t rk     = rec_keys[i];
        const uint64_t v      = rec_vals[i];
        const uint32_t target = arena_tbl.gen_hi | (rk & GNO_V72_KEY_MASK);
        uint32_t bi           = gno_v72_fib_high(rk, arena_tbl.bucket_shift);

        while (true) {
            const uint32_t base = bi << 4u;
            bool done = false;
            for (uint32_t lane = 0u; lane < 16u; lane++) {
                const uint32_t kg = arena_tbl.key_gen[base + lane];
                if (!is_newest && kg == target) {
                    done = true;
                    break;
                }
                if (kg < arena_tbl.gen_hi) {
                    gno_v72_rec_commit_slot_fast(arena_tbl, base + lane, target, rk, v);
                    done = true;
                    break;
                }
            }
            if (done) break;
            bi = (bi + 1u) & arena_tbl.bucket_mask;
        }
    }
    if (is_newest && tid == 0u && out_pf_val_lines != nullptr) {
        atomicAdd(out_pf_val_lines, static_cast<unsigned long long>(seg_len));
    }
}

// v7.2 Phase-B m4-First Verification Kernel (Hoisted Dense-Free 64-Page Blocks)
__global__ void gno_v72_rec_verify_m4_first_kernel(
    GnoLazyBm16DeviceView arena_tbl,
    GnoLazyBm16DeviceView parent_tbl,
    const uint64_t * __restrict__ root_slab,
    uint32_t asid,
    uint32_t do_pf_b,
    uint64_t * __restrict__ out_blk_xor,
    unsigned long long * __restrict__ out_m4_skips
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
        return;
    }

    const uint32_t base_p = blk << 6u;
    const uint64_t a_hi   = static_cast<uint64_t>(asid) << 32u;
    uint64_t local_xor    = 0ULL;
    uint32_t local_skips  = 0u;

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

        const uint64_t m4 = (1ULL << (o0 >> 3u)) | (1ULL << (o1 >> 3u))
                          | (1ULL << (o2 >> 3u)) | (1ULL << (o3 >> 3u));
        if (((asbm | psbm) & m4) == 0ULL) {
            if (any_bm & pbit) local_skips++;
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; s++) {
                const uint32_t off = offs[s];
                local_xor ^= gno_v72_mix64(p_hi | off) ^ __ldg(&root_slab[rkp | off]);
            }
        } else {
            if (do_pf_b) {
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; s++) {
                    const uint32_t rk   = rkp | offs[s];
                    const uint64_t sbit = 1ULL << (offs[s] >> 3u);
                    if (asbm & sbit) {
                        gno_v72_prefetch_l2(&arena_tbl.key_gen[gno_v72_fib_high(rk, arena_tbl.bucket_shift) << 4u]);
                    }
                    if (psbm & sbit) {
                        gno_v72_prefetch_l2(&parent_tbl.key_gen[gno_v72_fib_high(rk, parent_tbl.bucket_shift) << 4u]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; s++) {
                const uint32_t off  = offs[s];
                const uint32_t rk   = rkp | off;
                const uint64_t sbit = 1ULL << (off >> 3u);
                uint64_t v          = __ldg(&root_slab[rk]);
                bool found          = false;
                if (asbm & sbit) {
                    uint32_t bi = gno_v72_fib_high(rk, arena_tbl.bucket_shift);
                    const uint32_t tgt = arena_tbl.gen_hi | (rk & GNO_V72_KEY_MASK);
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
                }
                if (!found && (psbm & sbit)) {
                    uint32_t bi = gno_v72_fib_high(rk, parent_tbl.bucket_shift);
                    const uint32_t tgt = parent_tbl.gen_hi | (rk & GNO_V72_KEY_MASK);
                    while (true) {
                        const uint32_t base = bi << 4u;
                        bool pfound = false, any_empty = false;
                        for (uint32_t j = 0u; j < 16u; j++) {
                            const uint32_t kg = __ldg(&parent_tbl.key_gen[base + j]);
                            if (kg == tgt) { v = __ldg(&parent_tbl.val[base + j]); pfound = true; break; }
                            if (kg < parent_tbl.gen_hi) { any_empty = true; break; }
                        }
                        if (pfound || any_empty) break;
                        bi = (bi + 1u) & parent_tbl.bucket_mask;
                    }
                }
                local_xor ^= gno_v72_mix64(p_hi | off) ^ v;
            }
        }
        o0 = (o0 + 37u) & 511u;
    }

    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        local_xor   ^= __shfl_xor_sync(0xFFFFFFFFu, local_xor, delta);
        local_skips += __shfl_xor_sync(0xFFFFFFFFu, local_skips, delta);
    }
    if (lane == 0u) {
        out_blk_xor[blk] = local_xor;
        if (out_m4_skips != nullptr && local_skips != 0u) {
            atomicAdd(out_m4_skips, static_cast<unsigned long long>(local_skips));
        }
    }
}
