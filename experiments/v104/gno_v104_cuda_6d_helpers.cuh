/*
 * GPU-Native OS v10.4 (GNO-V104-AOSOA-6D-AESINV-RS-GFNI-122BIT)
 * CUDA SM80+ Reference Device Helpers (6D AES-Inverse Bijective GF(2^8) RS + 122-bit Dual-M61).
 *
 * NOTE: Verified via host C++ syntax check and stubbed -D__CUDACC__ device typecheck.
 * Not executed on physical NVIDIA GPU hardware in this CPU-only sandbox (physical_gpu_ready = false).
 */
#pragma once

#include <stdint.h>

#ifdef __CUDACC__
#define GNO_HD __host__ __device__ __forceinline__
#define GNO_DEV __device__ __forceinline__
#else
#define GNO_HD static inline
#define GNO_DEV static inline
#endif

static constexpr uint64_t GNO_V104_M61 = (1ULL << 61) - 1ULL;
static constexpr int32_t GNO_V104_MAX_VARS = 40;
static constexpr int32_t GNO_V104_MAX_EQ = 320;

GNO_HD uint8_t gno_v104_gf256_mul_u8(uint8_t a, uint8_t b) {
    uint8_t r = 0U;
    for (int i = 0; i < 8; ++i) {
        r ^= (uint8_t)(-(int8_t)(b & 1U)) & a;
        uint8_t hi = (uint8_t)(a & 0x80U);
        a = (uint8_t)(a << 1);
        if (hi) a ^= 0x1BU;
        b >>= 1;
    }
    return r;
}

GNO_HD uint64_t gno_v104_gf256_mul_u64_by_u8(uint64_t x, uint8_t w) {
    uint64_t acc = 0ULL;
    uint64_t cur = x;
    for (int b = 0; b < 8; ++b) {
        if (w & (1U << b)) acc ^= cur;
        uint64_t hi = (cur & 0x8080808080808080ULL) >> 7;
        cur = ((cur & 0x7F7F7F7F7F7F7F7FULL) << 1) ^ (hi * 0x1BULL);
    }
    return acc;
}

GNO_HD void gno_v104_init_aesinv_luts(uint8_t wrow_lut[255], uint8_t wcol_lut[255], uint8_t inv_tbl[256]) {
    uint8_t pow_tbl[256];
    uint8_t x = 1U;
    for (int i = 0; i < 255; ++i) {
        pow_tbl[i] = x;
        x = gno_v104_gf256_mul_u8(x, 0x03U);
    }
    pow_tbl[255] = 1U;
    inv_tbl[0] = 0U;
    for (int i = 0; i < 255; ++i) {
        inv_tbl[pow_tbl[i]] = pow_tbl[(255 - i) % 255];
    }
    for (int i = 0; i < 255; ++i) {
        wrow_lut[i] = inv_tbl[i + 1];
        wcol_lut[i] = inv_tbl[((i * 7 + 3) % 255) + 1];
    }
}

GNO_HD int32_t gno_v104_anti_idx(int32_t r, int32_t c, int32_t K_live) {
    int32_t d = (c - r) % K_live;
    return (d < 0) ? (d + K_live) : d;
}

GNO_HD uint64_t gno_v104_add_m61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= GNO_V104_M61) ? (s - GNO_V104_M61) : s;
}

GNO_DEV int32_t gno_v104_solve_6d_gf256_gauss_jordan(
    uint8_t mat[GNO_V104_MAX_EQ][GNO_V104_MAX_VARS],
    uint64_t rhs[GNO_V104_MAX_EQ],
    int32_t n_eq,
    int32_t V,
    const uint8_t inv_tbl[256]
) {
    int32_t rank = 0;
    for (int32_t col = 0; col < V; ++col) {
        int32_t piv = -1;
        for (int32_t e = rank; e < n_eq; ++e) {
            if (mat[e][col] != 0U) {
                piv = e;
                break;
            }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            for (int32_t j = 0; j < V; ++j) {
                uint8_t tmp = mat[rank][j];
                mat[rank][j] = mat[piv][j];
                mat[piv][j] = tmp;
            }
            uint64_t tr = rhs[rank];
            rhs[rank] = rhs[piv];
            rhs[piv] = tr;
        }
        uint8_t pv = mat[rank][col];
        if (pv != 1U) {
            uint8_t iv = inv_tbl[pv];
            for (int32_t j = col; j < V; ++j) {
                mat[rank][j] = gno_v104_gf256_mul_u8(mat[rank][j], iv);
            }
            rhs[rank] = gno_v104_gf256_mul_u64_by_u8(rhs[rank], iv);
        }
        for (int32_t e = 0; e < n_eq; ++e) {
            if (e != rank && mat[e][col] != 0U) {
                uint8_t f = mat[e][col];
                for (int32_t j = col; j < V; ++j) {
                    mat[e][j] ^= gno_v104_gf256_mul_u8(f, mat[rank][j]);
                }
                rhs[e] ^= gno_v104_gf256_mul_u64_by_u8(rhs[rank], f);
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
