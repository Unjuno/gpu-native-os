/*
 * GPU-Native OS v9.6 (GNO-KEYED-MAC-BFT-TIER)
 * CUDA SM80+ Persistent Kernel Upgrade:
 *   1. Prime-Field F_{2^61-1} Keyed Carter-Wegman Row MAC (T2-Auth) eliminating
 *      the Z/2^64Z 4-corner MSB involution (0x8000000000000000).
 *   2. Shared-Memory Hierarchical Column Reduction (__shared__ uint64_t s_col[])
 *      eliminating N-way global atomicXor contention on e_col[p].
 *
 * NOTE: Reference CUDA SM80+ implementation (physical_gpu_ready = false in CPU sandbox).
 */
#include <stdint.h>
#ifdef __CUDACC__
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#endif

static const uint64_t GNO_M61 = (1ULL << 61) - 1ULL;

#ifdef __CUDACC__
__device__ __forceinline__ uint64_t dev_mod_m61(unsigned __int128 x) {
    uint64_t lo = (uint64_t)(x & GNO_M61);
    uint64_t hi = (uint64_t)(x >> 61);
    uint64_t s = lo + hi;
    s = (s & GNO_M61) + (s >> 61);
    return (s >= GNO_M61) ? (s - GNO_M61) : s;
}

__device__ __forceinline__ uint64_t warp_xor64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v ^= __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ uint64_t warp_add_m61(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        uint64_t s = v + o;
        v = (s >= GNO_M61) ? (s - GNO_M61) : s;
    }
    return v;
}

/*
 * Shared-memory hierarchical column reduction:
 * Each CTA accumulates partial column XORs in s_col[K_live] (shared memory)
 * across all rows assigned to this CTA, then flushes ONCE per column to global e_col[p].
 * Reduces global atomicXor traffic by a factor of (N / gridDim.x)!
 */
extern "C" __global__ void gno_v96_t2a_shmem_scrub_kernel(
    const uint64_t * __restrict__ state,
    const uint64_t * __restrict__ row_p,
    const uint64_t * __restrict__ row_tag,
    const uint64_t * __restrict__ KL,
    const uint64_t * __restrict__ KH,
    const uint64_t * __restrict__ Kpad,
    uint64_t * __restrict__ e_row,
    uint64_t * __restrict__ e_col,
    int32_t * __restrict__ bad_r_cnt,
    int32_t * __restrict__ bad_tag_cnt,
    int32_t N,
    int32_t K_live
) {
    extern __shared__ uint64_t s_col[];
    for (int32_t p = threadIdx.x; p < K_live; p += blockDim.x) {
        s_col[p] = 0ULL;
    }
    __syncthreads();

    const int32_t lane = threadIdx.x & 31;
    const int32_t warp_in_blk = threadIdx.x >> 5;
    const int32_t warps_per_blk = blockDim.x >> 5;
    const int32_t global_warp = blockIdx.x * warps_per_blk + warp_in_blk;
    const int32_t total_warps = gridDim.x * warps_per_blk;

    for (int32_t i = global_warp; i < N; i += total_warps) {
        const uint64_t * __restrict__ row = state + (size_t)i * (size_t)K_live;
        uint64_t rp = 0ULL;
        unsigned __int128 acc = (lane == 0) ? (unsigned __int128)Kpad[i] : 0;
        for (int32_t p = lane; p < K_live; p += 32) {
            uint64_t v = row[p];
            rp ^= v;
            atomicXor((unsigned long long *)&s_col[p], (unsigned long long)v);
            uint64_t lo = v & 0xFFFFFFFFULL;
            uint64_t hi = v >> 32;
            acc += (unsigned __int128)lo * (unsigned __int128)KL[p] +
                   (unsigned __int128)hi * (unsigned __int128)KH[p];
            if ((p & 63) == 63) acc = dev_mod_m61(acc);
        }
        rp = warp_xor64(rp);
        uint64_t tag = warp_add_m61(dev_mod_m61(acc));
        if (lane == 0) {
            uint64_t syn = rp ^ row_p[i];
            e_row[i] = syn;
            if (syn != 0ULL) atomicAdd(bad_r_cnt, 1);
            if (tag != row_tag[i]) atomicAdd(bad_tag_cnt, 1);
        }
    }
    __syncthreads();

    /* Single flush per column from shared memory to global e_col[p] */
    for (int32_t p = threadIdx.x; p < K_live; p += blockDim.x) {
        uint64_t v = s_col[p];
        if (v != 0ULL) {
            atomicXor((unsigned long long *)&e_col[p], (unsigned long long)v);
        }
    }
}
#endif /* __CUDACC__ */
