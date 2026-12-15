/*
 * GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GF256-RS-CARRY-SKEW-122BIT)
 * CUDA SM80+ Reference Kernel — 5th-Axis GF(2^8) Reed-Solomon Row-Q Parity
 * + Register-Carry Skewed Tile Diagonal/Anti-Diagonal Accumulator
 * + 122-Bit Dual-F_{2^61-1}^2 Authenticated Scrub & Dirty Update.
 *
 * IMPORTANT:
 *   physical_gpu_ready = false (no NVIDIA GPU in sandbox; syntax-checked only
 *   via g++ -x c++ -fsyntax-only -Wall -Wextra -Werror with stubbed __CUDACC__).
 *   Do NOT report any latency from this file as physical GPU measurements.
 */

#include <stddef.h>
#include <stdint.h>

#ifndef __CUDACC__
#define __global__
#define __device__
#define __host__
#define __shared__
struct Dim3Stub { unsigned int x, y, z; };
extern Dim3Stub blockIdx;
extern Dim3Stub blockDim;
extern Dim3Stub threadIdx;
static inline void __syncthreads(void) {}
static inline uint64_t atomicXor(unsigned long long *addr, unsigned long long val) {
    unsigned long long old = *addr;
    *addr = old ^ val;
    return (uint64_t)old;
}
#endif

static constexpr uint64_t GNO_V103_M61 = (1ULL << 61) - 1ULL;

/* Branchless SWAR xtime across 8 independent GF(2^8) byte lanes (poly 0x11B). */
__device__ __host__ static inline uint64_t gno_v103_swar_xtime(uint64_t v) {
    uint64_t hi = (v & 0x8080808080808080ULL) >> 7;
    uint64_t sh = (v & 0x7F7F7F7F7F7F7F7FULL) << 1;
    return sh ^ (hi * 0x1BULL);
}

/* Branchless SWAR 8-byte-parallel GF(2^8) multiply by scalar byte a (poly 0x11B). */
__device__ __host__ static inline uint64_t gno_v103_gf256_mul64_swar(uint64_t w, uint8_t a) {
    uint64_t acc = 0ULL;
    uint64_t cur = w;
    for (int bit = 0; bit < 8; ++bit) {
        uint64_t mask = 0ULL - (uint64_t)((a >> bit) & 1U);
        acc ^= (cur & mask);
        cur = gno_v103_swar_xtime(cur);
    }
    return acc;
}

__device__ __host__ static inline uint64_t gno_v103_mod_m61(uint64_t hi, uint64_t lo) {
    uint64_t s = (lo & GNO_V103_M61) + ((lo >> 61) | (hi << 3));
    s = (s & GNO_V103_M61) + (s >> 61);
    return (s >= GNO_V103_M61) ? (s - GNO_V103_M61) : s;
}

__device__ __host__ static inline int32_t gno_v103_anti_idx(int32_t r, int32_t c, int32_t K_live) {
    int32_t d = (r - c) % K_live;
    return (d < 0) ? (d + K_live) : d;
}

__global__ void gno_v103_scrub_5d_gf256_kernel(
    const uint64_t * __restrict__ aosoa,
    const uint64_t * __restrict__ KL_a,
    const uint64_t * __restrict__ KH_a,
    const uint64_t * __restrict__ Kpad_a,
    const uint64_t * __restrict__ KL_b,
    const uint64_t * __restrict__ KH_b,
    const uint64_t * __restrict__ Kpad_b,
    const uint8_t * __restrict__ alpha_col,
    uint64_t * __restrict__ out_rp,
    uint64_t * __restrict__ out_rs_q,
    uint64_t * __restrict__ out_tag_a,
    uint64_t * __restrict__ out_tag_b,
    unsigned long long * __restrict__ out_col_p,
    unsigned long long * __restrict__ out_diag_p,
    unsigned long long * __restrict__ out_anti_p,
    int32_t N,
    int32_t K_live,
    int32_t n_cblk
) {
    int32_t r = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= N) return;

    int32_t rb = r >> 3;
    int32_t rr = r & 7;

    uint64_t rp = 0ULL;
    uint64_t rq = 0ULL;
    uint64_t ta = Kpad_a[r];
    uint64_t tb = Kpad_b[r];

    for (int32_t cb = 0; cb < n_cblk; ++cb) {
        const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
        int32_t p_base = cb << 3;
        for (int32_t cc = 0; cc < 8; ++cc) {
            int32_t p = p_base + cc;
            if (p >= K_live) break;
            uint64_t v = tile[cc * 8 + rr];
            rp ^= v;
            rq ^= gno_v103_gf256_mul64_swar(v, alpha_col[p]);

            uint64_t lo = v & 0xFFFFFFFFULL;
            uint64_t hi = v >> 32;
            uint64_t pa = lo * KL_a[p] + hi * KH_a[p];
            uint64_t pb = lo * KL_b[p] + hi * KH_b[p];
            ta = gno_v103_mod_m61(0ULL, ta + (pa & GNO_V103_M61) + (pa >> 61));
            tb = gno_v103_mod_m61(0ULL, tb + (pb & GNO_V103_M61) + (pb >> 61));

            atomicXor(&out_col_p[p], (unsigned long long)v);
            atomicXor(&out_diag_p[(r + p) % K_live], (unsigned long long)v);
            atomicXor(&out_anti_p[gno_v103_anti_idx(r, p, K_live)], (unsigned long long)v);
        }
    }

    out_rp[r] = rp;
    out_rs_q[r] = rq;
    out_tag_a[r] = ta;
    out_tag_b[r] = tb;
}

__device__ __host__ static inline void gno_v103_step4c_vandermonde_peel(
    uint64_t P,
    uint64_t Q,
    uint8_t a1,
    uint8_t inv_a1_xor_a2,
    uint64_t *out_e1,
    uint64_t *out_e2
) {
    uint64_t e2 = gno_v103_gf256_mul64_swar(gno_v103_gf256_mul64_swar(P, a1) ^ Q, inv_a1_xor_a2);
    *out_e2 = e2;
    *out_e1 = P ^ e2;
}
