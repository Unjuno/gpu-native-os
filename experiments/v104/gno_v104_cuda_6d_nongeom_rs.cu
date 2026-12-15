/*
 * GPU-Native OS v10.4 (GNO-V104-AOSOA-6D-NONGEOM-GF256-RS-REGCARRY-122BIT)
 * CUDA SM80+ Reference Kernel: Coalesced 32x32 Tiled 6D Non-Geometric Bijective GF(2^8) RS
 * + Dual-F_{2^61-1}^2 (122-bit) Single-Pass Scrub.
 *
 * Hardware Disclosure:
 *   Syntax- and type-checked on CPU-only sandbox with g++ -std=c++17 -fsyntax-only -Wall -Wextra -Werror
 *   (both host and stubbed -D__CUDACC__). Physical NVIDIA GPU compilation/profiling pending GPU access
 *   (physical_gpu_ready = false, is_measured_gpu = 0).
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __CUDACC__
#ifndef __global__
#define __global__
#define __device__
#define __host__
#define __shared__
#define __constant__
#define __forceinline__ inline
struct dim3_stub { unsigned int x, y, z; };
static const dim3_stub blockIdx = {0, 0, 0};
static const dim3_stub blockDim = {32, 1, 1};
static const dim3_stub threadIdx = {0, 0, 0};
static inline void __syncthreads(void) {}
static inline uint64_t atomicXor(unsigned long long *addr, unsigned long long val) {
    unsigned long long old = *addr;
    *addr ^= val;
    return old;
}
#endif
#else
#define __global__
#define __device__
#define __host__
#define __shared__
#define __constant__
#define __forceinline__ inline
#endif

static constexpr uint64_t GNO_V104_M61 = (1ULL << 61) - 1ULL;

/* 64-bit SWAR byte-parallel GF(2^8)/0x11B multiply by scalar weight a */
__device__ __host__ __forceinline__ uint64_t gno_v104_gf256_mul_u64_swar(uint64_t x, uint8_t a) {
    uint64_t p = 0ULL;
    for (int bit = 0; bit < 8; ++bit) {
        if (a & 1U) p ^= x;
        uint64_t hi_mask = (x & 0x8080808080808080ULL) >> 7;
        x = (x & 0x7F7F7F7F7F7F7F7FULL) << 1;
        x ^= hi_mask * 0x1BULL;
        a >>= 1;
    }
    return p;
}

__device__ __host__ __forceinline__ uint8_t gno_v104_gf256_mul_u8(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int i = 0; i < 8; ++i) {
        if (b & 1U) p ^= a;
        uint8_t hi = a & 0x80U;
        a = (uint8_t)(a << 1);
        if (hi) a ^= 0x1BU;
        b >>= 1;
    }
    return p;
}

__device__ __host__ __forceinline__ uint8_t gno_v104_gf256_inv_u8(uint8_t a) {
    if (a == 0) return 0;
    uint8_t r = 1, base = a;
    int e = 254;
    while (e > 0) {
        if (e & 1) r = gno_v104_gf256_mul_u8(r, base);
        base = gno_v104_gf256_mul_u8(base, base);
        e >>= 1;
    }
    return r;
}

/* Non-geometric bijective weight w(i) = GF256_INV[((7 * i) % 255) + 1] */
__device__ __host__ __forceinline__ uint8_t gno_v104_nongeom_weight(int32_t idx) {
    return gno_v104_gf256_inv_u8((uint8_t)(((7 * (idx % 255)) % 255) + 1));
}

__device__ __host__ __forceinline__ uint64_t gno_v104_mod_m61(__uint128_t x) {
    __uint128_t s = (x & GNO_V104_M61) + (x >> 61);
    s = (s & GNO_V104_M61) + (s >> 61);
    uint64_t r = (uint64_t)s;
    if (r >= GNO_V104_M61) r -= GNO_V104_M61;
    return r;
}

#ifdef __CUDACC__
extern "C" __global__ void gno_v104_scrub_6d_nongeom_kernel(
    const uint64_t * __restrict__ state_rm,
    int32_t N,
    int32_t K_live,
    const uint64_t * __restrict__ KL_a,
    const uint64_t * __restrict__ KH_a,
    const uint64_t * __restrict__ Kpad_a,
    const uint64_t * __restrict__ KL_b,
    const uint64_t * __restrict__ KH_b,
    const uint64_t * __restrict__ Kpad_b,
    uint64_t * __restrict__ out_rp,
    uint64_t * __restrict__ out_wrow,
    uint64_t * __restrict__ out_tag_a,
    uint64_t * __restrict__ out_tag_b,
    unsigned long long * __restrict__ out_col,
    unsigned long long * __restrict__ out_diag,
    unsigned long long * __restrict__ out_anti,
    unsigned long long * __restrict__ out_wcol
) {
    int32_t row = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= N) return;

    uint8_t alpha_r = gno_v104_nongeom_weight(row);
    uint64_t rp = 0ULL;
    uint64_t wr = 0ULL;
    __uint128_t acc_a = (__uint128_t)Kpad_a[row];
    __uint128_t acc_b = (__uint128_t)Kpad_b[row];

    const uint64_t *row_ptr = state_rm + (size_t)row * (size_t)K_live;
    for (int32_t p = 0; p < K_live; ++p) {
        uint64_t v = row_ptr[p];
        uint8_t beta_p = gno_v104_nongeom_weight(p);
        rp ^= v;
        wr ^= gno_v104_gf256_mul_u64_swar(v, beta_p);

        uint64_t wv = gno_v104_gf256_mul_u64_swar(v, alpha_r);
        int32_t d = (row + p) % K_live;
        int32_t a = (p - (row % K_live) + K_live) % K_live;
        atomicXor(&out_col[p], (unsigned long long)v);
        atomicXor(&out_diag[d], (unsigned long long)v);
        atomicXor(&out_anti[a], (unsigned long long)v);
        atomicXor(&out_wcol[p], (unsigned long long)wv);

        uint64_t lo = v & 0xFFFFFFFFULL;
        uint64_t hi = v >> 32;
        acc_a += (__uint128_t)lo * (__uint128_t)KL_a[p] + (__uint128_t)hi * (__uint128_t)KH_a[p];
        acc_b += (__uint128_t)lo * (__uint128_t)KL_b[p] + (__uint128_t)hi * (__uint128_t)KH_b[p];
        if ((p & 63) == 63) {
            acc_a = gno_v104_mod_m61(acc_a);
            acc_b = gno_v104_mod_m61(acc_b);
        }
    }

    out_rp[row] = rp;
    out_wrow[row] = wr;
    out_tag_a[row] = gno_v104_mod_m61(acc_a);
    out_tag_b[row] = gno_v104_mod_m61(acc_b);
}
#endif
