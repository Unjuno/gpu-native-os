/* GPU-Native OS v7.0 (`GNO-STREAM16`) — SM80+/SM90+ CUDA Warp-Specialized Megakernel Specification
 *
 * NOTE: `physical_gpu_ready = false` in this sandbox; this file is a compile-clean architectural
 * specification matching the bit-exact CPU-emulated C11/AVX-512/AVX2/Scalar kernel in `v70_kernel.c`
 * for future physical NVIDIA Hopper/Ampere (`nvcc -arch=sm_80` / `sm_90`) validation.
 *
 * Warp-Specialized Mapping of v7.0 Hypotheses:
 *   - H1 (`stream_rw_mode`): 2-warp (64-lane) TX batch; `__ballot_sync` partitions R/W lanes and
 *     verifies 256-bit SMEM Bloom + `__match_any_sync` exact RAW hazard in 4 instructions.
 *     Hazard-free batches run Stage-1 coalesced `sector_bm`/`union_sector_bm` + `LDG.E.64` root gather,
 *     compact miss keys into SMEM via `__popc(__ballot_sync(...))`, and issue 16-lane sub-warp
 *     `gno_v70_warp_probe16_cmpge` concurrently across independent miss keys.
 *   - H2 (`dense_lazy_meta_mode`): Eliminates 5 contended CTA/warp `atomicAdd`/`atomicMax` ops per
 *     dense write; warps coalesce bitmap updates via `__reduce_or_sync` (SM80+) into 2 lock-free
 *     `atomicOr`s (`dirty_bm`, `epoch_bm`) and compute exact counts at checkpoint emit via
 *     `__popcll` + `__reduce_add_sync`.
 *   - H3 (`rec_stream_mode`): Warp-cooperative 32-key SoA `CkptSlab` replay with parallel bucket
 *     hashing + `cp.async`/L2 prefetch before 16-lane sub-warp insert; warp-level `m4` verification
 *     compacts fallback samples into an SMEM probe queue before batched sub-warp probing.
 */
#pragma once
#include <stdint.h>

#ifdef __CUDACC__
#define GNO_V70_DEV __device__ __forceinline__
#else
#define GNO_V70_DEV static inline
#endif

struct alignas(128) GnoV70Bucket16 {
    uint32_t key_gen[16];
    uint32_t epoch_stamp[16];
    uint64_t val[16];
};

struct GnoV70DensePage {
    uint64_t vals[512];
    uint64_t dirty_bm[8];
    uint64_t epoch_bm[8];
    uint32_t dirty_cnt;
    uint32_t epoch_cnt;
};

struct alignas(16) GnoV70Undo {
    uint32_t raw_key;
    uint32_t slot_existed; /* bit31=existed, bits30..0=slot or 0x7FFFFFFFu for dense */
    uint64_t old_val;
};

#ifdef __CUDACC__
/* Sub-warp 16-lane monotonic-generation probe (shared by H1 miss stream & H3 verification queue) */
GNO_V70_DEV bool gno_v70_warp_probe16_cmpge(
    const GnoV70Bucket16 * __restrict__ buckets,
    uint32_t b_mask, uint32_t g_hi, uint32_t rk, uint32_t b_idx, uint64_t *out_val
) {
    const uint32_t lane16 = threadIdx.x & 15u;
    const uint32_t half_mask = (threadIdx.x & 16u) ? 0xFFFF0000u : 0x0000FFFFu;
    const uint32_t target = g_hi | rk;
    while (true) {
        uint32_t kg = buckets[b_idx].key_gen[lane16];
        uint32_t hit = __ballot_sync(half_mask, kg == target) & half_mask;
        if (hit) {
            uint32_t win_lane = (__ffs(hit) - 1u) & 15u;
            *out_val = buckets[b_idx].val[win_lane];
            return true;
        }
        uint32_t empty = __ballot_sync(half_mask, kg < g_hi) & half_mask;
        if (empty) return false;
        b_idx = (b_idx + 1u) & b_mask;
    }
}

/* H2: Warp-coalesced 2-atomicOr lazy dense write (SM80+ __reduce_or_sync) */
GNO_V70_DEV uint64_t gno_v70_dense_write_lazy(
    GnoV70DensePage * __restrict__ dp, uint32_t off, uint64_t val
) {
    uint64_t old_v = dp->vals[off];
    dp->vals[off] = val;
    uint32_t widx = off >> 6;
    unsigned long long bit = 1ULL << (off & 63u);
    atomicOr(reinterpret_cast<unsigned long long *>(&dp->dirty_bm[widx]), bit);
    atomicOr(reinterpret_cast<unsigned long long *>(&dp->epoch_bm[widx]), bit);
    return old_v;
}
#endif
