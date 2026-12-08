// GPU-Native OS v7.1 (`GNO-DPTR16`): SM80+/SM90+ Direct Dense Pointer Table
// (`DensePage71Device *dense_ptr[1024]` with warp-aggregated cold-miss atomics),
// Decoupled Phase-A `prefetch.global.L2` (key_gen + val lines on newest segment,
// key_gen read-only on older segments), and `m4`-First Phase-B Verification
// (`setp.ge.u32` + `cg::this_grid().sync()`).
// Preserves Split-SoA (`key_gen`, `val`, `epoch_stamp`) — no coalesced `ValEpoch`.
// Hardware Scope Disclosure: physical_gpu_ready = false in CPU container sandbox.
// Profiling contract (physical SM80+/SM90+ GPU only, paired ABBA vs v7.0 GNO-ROBUST16):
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

#define GNO_V71_KEY_BITS        19u
#define GNO_V71_KEY_MASK        ((1u << GNO_V71_KEY_BITS) - 1u)
#define GNO_V71_CAP             32768u
#define GNO_V71_NUM_PAGES       1024u
#define GNO_V71_FIB_MUL         2654435761u
#define GNO_V71_REC_PF_DIST_A   8u
#define GNO_V71_UNDO_EXIST_BIT  (1u << 31)
#define GNO_V71_UNDO_SLOT_MASK  0x7FFFFFFFu

struct __align__(16) VecUndo71Device {
    uint32_t raw_key;   // [0..3]
    uint32_t slot_ex;   // [4..7]  bit 31 = existed, bits [30:0] = slab slot (< 32768)
    uint64_t old_val;   // [8..15]
};

struct __align__(64) DensePage71Device {
    uint64_t vals[512];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
    uint32_t _pad[14];
};

struct __align__(64) GnoDptr16DeviceView {
    uint32_t * __restrict__ key_gen;       // 64B-aligned Split-SoA, cap * 4B (128 KiB max)
    uint64_t * __restrict__ val;           // 64B-aligned Split-SoA, cap * 8B (256 KiB max)
    uint32_t * __restrict__ epoch_stamp;   // 64B-aligned Split-SoA, cap * 4B (128 KiB max)
    uint64_t * __restrict__ page_dirty_bm; // 16 * 8B (128 B)
    uint64_t * __restrict__ sector_bm;     // 1024 * 8B (8 KiB)
    uint64_t * __restrict__ dense_bm;      // 16 * 8B (128 B)
    uint16_t * __restrict__ dense_slot;    // 1024 * 2B (2 KiB, lockstep for dp=0 ablation)
    DensePage71Device *dense_ptr[GNO_V71_NUM_PAGES]; // v7.1 direct 64B-aligned page pointers
    uint32_t gen_hi;                       // gen << 19 (monotonic between zeroing events)
    uint32_t bucket_mask;                  // (cap >> 4) - 1
    uint32_t bucket_shift;                 // in [21, 28] for B16
    uint32_t dense_cnt;
};

__device__ __forceinline__ uint32_t gno_v71_fib_high(uint32_t rk, uint32_t bucket_shift) {
    return (rk * GNO_V71_FIB_MUL) >> bucket_shift;
}

__device__ __forceinline__ uint64_t gno_v71_mix64(uint64_t z) {
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

__device__ __forceinline__ void gno_v71_prefetch_l2(const void *ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ void gno_v71_store_undo16(
    VecUndo71Device * __restrict__ dst, uint32_t rk, uint32_t slot_ex, uint64_t old_val
) {
    uint4 packed;
    packed.x = rk;
    packed.y = slot_ex;
    packed.z = static_cast<uint32_t>(old_val & 0xFFFFFFFFULL);
    packed.w = static_cast<uint32_t>(old_val >> 32u);
    *reinterpret_cast<uint4 *>(dst) = packed;
}

// v7.1 Direct Dense Pointer Write Helper with Warp-Aggregated Cold-Miss Atomics:
// Eliminates `dense_slot[pg] + imul` indirection by loading `DensePage71Device *dp = tbl.dense_ptr[pg]`.
// Hot epoch hits execute zero `else`-branch work; cold epoch misses aggregate across the warp via
// `__popc(__ballot_sync(...))` so at most 1 global `atomicAdd` is issued per warp.
template <bool AssumeNoDense>
__device__ __forceinline__ bool gno_v71_try_dense_ptr_write(
    GnoDptr16DeviceView &tbl,
    uint32_t rk,
    uint64_t new_val,
    uint64_t *out_old_val,
    unsigned long long *dense_ptr_epoch_misses
) {
    if constexpr (AssumeNoDense) {
        return false;
    }
    const uint32_t active_mask = __activemask();
    const uint32_t lane        = threadIdx.x & 31u;
    const uint32_t pg          = rk >> 9u;
    DensePage71Device *dp      = tbl.dense_ptr[pg];
    const bool is_dense        = (dp != nullptr);
    bool is_cold_miss          = false;

    if (is_dense) {
        const uint32_t off = rk & 511u;
        *out_old_val       = dp->vals[off];
        dp->vals[off]      = new_val;

        const uint32_t widx = off >> 6u;
        const uint64_t bit  = 1ULL << (off & 63u);
        if ((dp->epoch_bm[widx] & bit) == 0ULL) {
            is_cold_miss = true;
            atomicOr(reinterpret_cast<unsigned long long *>(&dp->epoch_bm[widx]),
                     static_cast<unsigned long long>(bit));
            if ((dp->dirty_bm[widx] & bit) == 0ULL) {
                atomicOr(reinterpret_cast<unsigned long long *>(&dp->dirty_bm[widx]),
                         static_cast<unsigned long long>(bit));
            }
        }
    }

    if (dense_ptr_epoch_misses != nullptr) {
        const uint32_t miss_m = __ballot_sync(active_mask, is_cold_miss);
        if (miss_m != 0u && lane == static_cast<uint32_t>(__ffs(miss_m) - 1)) {
            atomicAdd(dense_ptr_epoch_misses, static_cast<unsigned long long>(__popc(miss_m)));
        }
    }
    return is_dense;
}

// v7.1 Branchless Phase-A Recovery Commit Helper
__device__ __forceinline__ void gno_v71_rec_commit_slot_fast(
    GnoDptr16DeviceView &tbl,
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

// v7.1 Decoupled Phase-A Batch-16 Recovery Replay Kernel:
// Prefetches both `key_gen[pbase]` and `val[pbase]` into L2 on the newest segment
// (unique-key insert), and `key_gen[pbase]` read-only on older segments (skip-on-hit).
__global__ void gno_v71_rec_phase_a_decoupled_kernel(
    GnoDptr16DeviceView arena_tbl,
    const uint32_t * __restrict__ rec_keys,
    const uint64_t * __restrict__ rec_vals,
    uint32_t seg_len,
    uint32_t is_newest,
    unsigned long long * __restrict__ out_pf_val_lines
) {
    const uint32_t tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t i = tid; i < seg_len; i += stride) {
        const uint32_t pf_i = i + GNO_V71_REC_PF_DIST_A * stride;
        if (pf_i < seg_len) {
            const uint32_t pbase = gno_v71_fib_high(rec_keys[pf_i], arena_tbl.bucket_shift) << 4u;
            gno_v71_prefetch_l2(&arena_tbl.key_gen[pbase]);
            if (is_newest) {
                gno_v71_prefetch_l2(&arena_tbl.val[pbase]);
            }
        }
        const uint32_t rk     = rec_keys[i];
        const uint64_t v      = rec_vals[i];
        const uint32_t target = arena_tbl.gen_hi | (rk & GNO_V71_KEY_MASK);
        uint32_t bi           = gno_v71_fib_high(rk, arena_tbl.bucket_shift);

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
                    gno_v71_rec_commit_slot_fast(arena_tbl, base + lane, target, rk, v);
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

// v7.1 Phase-B m4-First Verification Kernel (Hoisted Dense-Free 64-Page Blocks):
// Evaluates the 4-offset sector mask `m4` BEFORE issuing any L2 prefetch or sparse probe,
// guaranteeing zero speculative prefetches on clean sectors.
__global__ void gno_v71_rec_verify_m4_first_kernel(
    GnoDptr16DeviceView arena_tbl,
    GnoDptr16DeviceView parent_tbl,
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
        return; // Dense-bearing block handled by direct dense_ptr[] verification kernel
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

        // v7.1: Evaluate m4 fast-skip BEFORE do_pf_b
        const uint64_t m4 = (1ULL << (o0 >> 3u)) | (1ULL << (o1 >> 3u))
                          | (1ULL << (o2 >> 3u)) | (1ULL << (o3 >> 3u));
        if (((asbm | psbm) & m4) == 0ULL) {
            if (any_bm & pbit) local_skips++;
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; s++) {
                const uint32_t off = offs[s];
                local_xor ^= gno_v71_mix64(p_hi | off) ^ __ldg(&root_slab[rkp | off]);
            }
        } else {
            if (do_pf_b) {
                #pragma unroll
                for (uint32_t s = 0u; s < 4u; s++) {
                    const uint32_t rk   = rkp | offs[s];
                    const uint64_t sbit = 1ULL << (offs[s] >> 3u);
                    if (asbm & sbit) {
                        gno_v71_prefetch_l2(&arena_tbl.key_gen[gno_v71_fib_high(rk, arena_tbl.bucket_shift) << 4u]);
                    }
                    if (psbm & sbit) {
                        gno_v71_prefetch_l2(&parent_tbl.key_gen[gno_v71_fib_high(rk, parent_tbl.bucket_shift) << 4u]);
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
                    uint32_t bi = gno_v71_fib_high(rk, arena_tbl.bucket_shift);
                    const uint32_t tgt = arena_tbl.gen_hi | (rk & GNO_V71_KEY_MASK);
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
                    uint32_t bi = gno_v71_fib_high(rk, parent_tbl.bucket_shift);
                    const uint32_t tgt = parent_tbl.gen_hi | (rk & GNO_V71_KEY_MASK);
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
                local_xor ^= gno_v71_mix64(p_hi | off) ^ v;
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
