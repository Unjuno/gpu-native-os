/*
 * GPU-Native OS v7.1 (`GNO-COMPACT16`) — SM80+ / SM90+ CUDA Megakernel Specification
 *
 * Maps v7.1 first-principles CPU-verified optimizations onto native warp/SMEM primitives:
 *   - H1 (`simd_rwhaz_mode = 1`, ADOPTED):
 *       64-op TX batch R/W partition & exact hazard detection maps directly to two
 *       warp-level instructions per 32-lane warp (2 warps per 64-op TX batch):
 *         1. `uint32_t wmask = __ballot_sync(0xFFFFFFFFu, (int32_t)key_op < 0);`
 *         2. `uint32_t dup_mask = __match_any_sync(0xFFFFFFFFu, rk);`
 *         3. `int hazard = __any_sync(0xFFFFFFFFu, (dup_mask & wmask) && (dup_mask & ~wmask));`
 *       Eliminates both warp branch divergence and Bloom-filter register/ALU pressure.
 *   - H2 (`epoch_only_bm_mode = 1`, ADOPTED):
 *       Dense-page hot writes issue a single `atomicOr(&dp->epoch_bm[widx], bit)` instead
 *       of two (`dirty_bm` + `epoch_bm`), cutting L2/global atomic traffic by 50%.
 *       At epoch/checkpoint boundary, a warp-level fold computes:
 *         `dp->dirty_bm[b] |= dp->epoch_bm[b];`
 *       followed by `__popcll` exact dirty/epoch accounting.
 *
 * NOTE: Physical GPU timings are NOT claimed (`physical_gpu_ready = false` in CPU sandbox).
 */
#include <stdint.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define GNO_DEV __device__ __forceinline__
#else
#define GNO_DEV static inline
#endif

struct DensePage71Dev {
    uint64_t vals[512];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
};

/* H1: Zero-divergence warp-level R/W partition + exact conflict detection */
GNO_DEV int gno_v71_warp_rw_hazard_detect(uint32_t key_op, uint32_t *out_wmask) {
    const uint32_t rk = key_op & ((1u << 19) - 1u);
    const int is_write = ((int32_t)key_op < 0);
#ifdef __CUDACC__
    uint32_t wmask = __ballot_sync(0xFFFFFFFFu, is_write);
    uint32_t rmask = ~wmask;
    if (out_wmask) *out_wmask = wmask;
    if (wmask == 0u || rmask == 0u) return 0;
    uint32_t match = __match_any_sync(0xFFFFFFFFu, rk);
    int lane_hazard = ((match & wmask) != 0u) && ((match & rmask) != 0u);
    return __any_sync(0xFFFFFFFFu, lane_hazard);
#else
    (void)rk;
    if (out_wmask) *out_wmask = is_write ? 1u : 0u;
    return 0;
#endif
}

/* H2: Single-atomicOr epoch-only dense write + epoch-boundary dirty_bm fold */
GNO_DEV uint64_t gno_v71_dense_write_epoch_only(DensePage71Dev *dp, uint32_t off, uint64_t val) {
    uint64_t old_val = dp->vals[off];
    dp->vals[off] = val;
    const uint32_t widx = off >> 6;
    const uint64_t bit  = 1ULL << (off & 63u);
#ifdef __CUDACC__
    atomicOr(reinterpret_cast<unsigned long long *>(&dp->epoch_bm[widx]),
             static_cast<unsigned long long>(bit));
#else
    dp->epoch_bm[widx] |= bit;
#endif
    return old_val;
}

GNO_DEV void gno_v71_epoch_boundary_fold(DensePage71Dev *dp) {
    uint32_t dc = 0u, ec = 0u;
    for (uint32_t b = 0; b < 8u; b++) {
        uint64_t eb = dp->epoch_bm[b];
        uint64_t db = dp->dirty_bm[b] | eb;
        dp->dirty_bm[b] = db;
#ifdef __CUDACC__
        dc += static_cast<uint32_t>(__popcll(db));
        ec += static_cast<uint32_t>(__popcll(eb));
#else
        dc += (uint32_t)__builtin_popcountll(db);
        ec += (uint32_t)__builtin_popcountll(eb);
#endif
    }
    dp->dirty_cnt = dc;
    dp->epoch_cnt = ec;
}
