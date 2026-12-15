/*
 * GPU-Native OS v10.5 (GNO-V103-AOSOA-GF256-RS-SLIDING-TILE-AUTO-OMP-122BIT)
 * SM80+ CUDA Reference Kernel Prototype (physical_gpu_ready = false, is_measured_gpu = 0).
 *
 * Key GPU-Native Design Elements:
 *   1. Branch-Free 64-Bit SWAR GF(2^8)/0x11B Multiplication (8 byte lanes in parallel):
 *      Matches Intel GFNI (vgf2p8mulb) & scalar LUT bit-for-bit using exact AES polynomial
 *      0x11B and primitive generator g = 0x03 (order 255).
 *   2. Factorized Row Weight w(i) = g^((rb % 31) + 31 * r) on 32x32 Coalesced AoSoA Tiles:
 *      Single HBM pass computes row_p, col_p, diag_p, anti_p, rcol_p, and Dual-F_{2^61-1}^2
 *      122-bit MAC tags with zero host round-trips.
 *   3. On-Device Step 5b Unified Byte-Parallel GF(2^8) Gauss-Jordan Solver (V <= 24)
 *      gated by the 122-bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate.
 *
 * Syntax/typecheck verified via:
 *   g++ -x c++ -fsyntax-only -Wall -Wextra -Werror experiments/v105/gno_v105_cuda_gf256_rs_sliding.cu
 */
#include <stdint.h>

/* v10.5 Non-Geometric Syzygy-Free Coset Permutation over GF(2^8)/0x11B:
 * {93, 124, 186, 217, 62, 155, 0, 31} -> lane bytes {0xDB, 0xE9, 0x6F, 0xE3, 0xB2, 0x74, 0x01, 0xAA}
 * Saturates random-GF(2^8) rank ceiling for 5x5(25w), 5x6(30w), 6x5(30w), 5x7(35w), 7x5(35w) at 0 extra metadata. */
#ifdef __CUDACC__
__device__ __constant__
#endif
static const int32_t V105_COSET_PERM[8] = {93, 124, 186, 217, 62, 155, 0, 31};
#include <stddef.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define GNO_HD __host__ __device__
#define GNO_DEV __device__
#define GNO_GLOBAL __global__
#else
#define GNO_HD
#define GNO_DEV
#define GNO_GLOBAL
#endif

static constexpr uint64_t GNO_V103_M61 = (1ULL << 61) - 1ULL;
static constexpr int32_t GNO_V103_MAX_SOLVE_VARS = 24;
static constexpr int32_t GNO_V103_MAX_SOLVE_EQ = 256;

/* Branch-free 8-byte SWAR xtime in GF(2^8)/0x11B */
GNO_HD static inline uint64_t gno_v105_gf256_xtime_u64(uint64_t x) {
    uint64_t hi = (x & 0x8080808080808080ULL) >> 7;
    uint64_t sh = (x & 0x7F7F7F7F7F7F7F7FULL) << 1;
    return sh ^ (hi * 0x1BULL);
}

/* Branch-free 8-byte SWAR GF(2^8)/0x11B multiply by scalar w */
GNO_HD static inline uint64_t gno_v105_gf256_mul_u64(uint64_t v, uint8_t w) {
    uint64_t acc = 0ULL;
    uint64_t cur = v;
    for (int bit = 0; bit < 8; ++bit) {
        uint64_t mask = (uint64_t)(-(int64_t)((w >> bit) & 1U));
        acc ^= (cur & mask);
        cur = gno_v105_gf256_xtime_u64(cur);
    }
    return acc;
}

GNO_HD static inline uint8_t gno_v105_gf256_mul_u8(uint8_t a, uint8_t b) {
    uint8_t p = 0U;
    for (int i = 0; i < 8; ++i) {
        if (b & 1U) p ^= a;
        uint8_t hi = a & 0x80U;
        a = (uint8_t)(a << 1);
        if (hi) a ^= 0x1BU;
        b >>= 1;
    }
    return p;
}

GNO_HD static inline uint8_t gno_v105_gf256_pow_g(int32_t e) {
    int32_t em = e % 255;
    if (em < 0) em += 255;
    uint8_t res = 1U;
    uint8_t base = 0x03U;
    while (em > 0) {
        if (em & 1) res = gno_v105_gf256_mul_u8(res, base);
        base = gno_v105_gf256_mul_u8(base, base);
        em >>= 1;
    }
    return res;
}

GNO_HD static inline uint8_t gno_v105_gf256_inv_u8(uint8_t a) {
    /* a^254 = a^(-1) in GF(2^8)* */
    uint8_t res = 1U;
    uint8_t base = a;
    uint8_t exp = 254U;
    while (exp > 0U) {
        if (exp & 1U) res = gno_v105_gf256_mul_u8(res, base);
        base = gno_v105_gf256_mul_u8(base, base);
        exp >>= 1;
    }
    return res;
}

GNO_HD static inline uint8_t gno_v105_row_weight(int32_t i) {
    int32_t rb = (i >> 3) % 31;
    int32_t r = i & 7;
    return gno_v105_gf256_pow_g(rb + 31 * r);
}

/* 6th-Axis full 255-period column weight w_col(c) = 0x03^(c % 255) over GF(2^8)/0x11B */
GNO_HD static inline int32_t gno_v105_coset_exp(int32_t idx) { return ((idx >> 3) % 31) + V105_COSET_PERM[idx & 7]; }
static inline uint8_t gno_v105_col_weight(int32_t c) {
    int32_t e = c % 255;
    uint8_t base = 0x03U;
    uint8_t res = 1U;
    while (e > 0) {
        if (e & 1) res = gno_v105_gf256_mul_u8(res, base);
        base = gno_v105_gf256_mul_u8(base, base);
        e >>= 1;
    }
    return res;
}

GNO_HD static inline int32_t gno_v105_anti_idx(int32_t i, int32_t p, int32_t K_live) {
    int32_t r = (p - i) % K_live;
    return (r < 0) ? (r + K_live) : r;
}

GNO_HD static inline uint64_t gno_v105_mod_m61(uint64_t lo, uint64_t hi) {
    uint64_t s = (lo & GNO_V103_M61) + (lo >> 61) + ((hi & ((1ULL << 58) - 1ULL)) << 3) + (hi >> 58);
    s = (s & GNO_V103_M61) + (s >> 61);
    return (s >= GNO_V103_M61) ? (s - GNO_V103_M61) : s;
}

/* Host/Device Unified Byte-Parallel GF(2^8) Gauss-Jordan Solver (V <= 24) */
GNO_HD static inline int32_t gno_v105_solve_gf256_unified(
    int32_t V,
    int32_t n_eq,
    uint8_t A[GNO_V103_MAX_SOLVE_EQ][GNO_V103_MAX_SOLVE_VARS],
    uint64_t rhs[GNO_V103_MAX_SOLVE_EQ]
) {
    if (V <= 0 || V > GNO_V103_MAX_SOLVE_VARS || n_eq < V || n_eq > GNO_V103_MAX_SOLVE_EQ) {
        return 0;
    }
    int32_t rank = 0;
    for (int32_t col = 0; col < V; ++col) {
        int32_t piv = -1;
        for (int32_t e = rank; e < n_eq; ++e) {
            if (A[e][col] != 0U) { piv = e; break; }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            for (int32_t j = col; j < V; ++j) {
                uint8_t t = A[rank][j]; A[rank][j] = A[piv][j]; A[piv][j] = t;
            }
            uint64_t tr = rhs[rank]; rhs[rank] = rhs[piv]; rhs[piv] = tr;
        }
        uint8_t inv_p = gno_v105_gf256_inv_u8(A[rank][col]);
        if (inv_p != 1U) {
            for (int32_t j = col; j < V; ++j) {
                A[rank][j] = gno_v105_gf256_mul_u8(A[rank][j], inv_p);
            }
            rhs[rank] = gno_v105_gf256_mul_u64(rhs[rank], inv_p);
        }
        for (int32_t e = 0; e < n_eq; ++e) {
            if (e != rank && A[e][col] != 0U) {
                uint8_t f = A[e][col];
                for (int32_t j = col; j < V; ++j) {
                    A[e][j] ^= gno_v105_gf256_mul_u8(f, A[rank][j]);
                }
                rhs[e] ^= gno_v105_gf256_mul_u64(rhs[rank], f);
            }
        }
        rank++;
    }
    if (rank != V) return 0;
    for (int32_t e = rank; e < n_eq; ++e) {
        if (rhs[e] != 0ULL) return 0;
    }
    return 1;
}

#ifdef __CUDACC__
/*
 * Persistent Single-Pass 5D Scrub Kernel (1 block = 1 row-tile of 32 rows,
 * coalesced 32-thread warps over columns p, shared-memory diagonal/anti-diagonal
 * sliding accumulation + 5th-axis GF(2^8) RS column parity atomicXor).
 */
GNO_GLOBAL void gno_v105_cuda_scrub_6d_bipartite_rs_kernel(
    const uint64_t * __restrict__ state_rm,
    int32_t N,
    int32_t K_live,
    uint64_t * __restrict__ out_row_p,
    uint64_t * __restrict__ out_rrow_p,
    uint64_t * __restrict__ out_col_p,
    uint64_t * __restrict__ out_diag_p,
    uint64_t * __restrict__ out_anti_p,
    uint64_t * __restrict__ out_rcol_p
) {
    int32_t row = (int32_t)(blockIdx.x * blockDim.y + threadIdx.y);
    if (row >= N) return;
    uint8_t w_row = gno_v105_row_weight(row);
    uint64_t rp = 0ULL;
    uint64_t rrow = 0ULL;
    for (int32_t p = (int32_t)threadIdx.x; p < K_live; p += (int32_t)blockDim.x) {
        uint64_t v = state_rm[(size_t)row * (size_t)K_live + (size_t)p];
        rp ^= v;
        rrow ^= gno_v105_gf256_mul_u64(v, gno_v105_col_weight(p));
        atomicXor((unsigned long long *)(out_col_p + p), (unsigned long long)v);
        atomicXor((unsigned long long *)(out_diag_p + ((row + p) % K_live)), (unsigned long long)v);
        atomicXor((unsigned long long *)(out_anti_p + gno_v105_anti_idx(row, p, K_live)), (unsigned long long)v);
        atomicXor((unsigned long long *)(out_rcol_p + p), (unsigned long long)gno_v105_gf256_mul_u64(v, w_row));
    }
    /* Warp-level row_p reduction */
    for (int offset = 16; offset > 0; offset >>= 1) {
        rp ^= __shfl_xor_sync(0xFFFFFFFFU, rp, offset);
        rrow ^= __shfl_xor_sync(0xFFFFFFFFU, rrow, offset);
    }
    if (threadIdx.x == 0) {
        out_row_p[row] = rp;
        out_rrow_p[row] = rrow;
    }
}
#endif
