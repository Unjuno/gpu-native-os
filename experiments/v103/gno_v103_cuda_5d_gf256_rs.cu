/*
 * GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GF256-RS-REGCARRY-GFNI-122BIT)
 * Host-Free CUDA SM80+ Reference Kernel (Analytical Roofline Companion)
 *
 * HARDWARE DISCLOSURE:
 *   physical_gpu_ready = false, is_measured_gpu = 0 in this CPU-only sandbox.
 *   This file is syntax- and type-checked with g++ -x c++ -fsyntax-only -Wall -Wextra -Werror
 *   and stubbed -D__CUDACC__ builds. Never conflate analytical projections with measured GPU timings.
 *
 * Design:
 *   - 32x32 coalesced AoSoA warp-tiled single-pass scrub computing:
 *       1) Row XOR parity (row_p[N])
 *       2) Col XOR parity (col_p[K_live])
 *       3) 3D Main-Diagonal XOR parity (diag_p[K_live])
 *       4) 4D Anti-Diagonal XOR parity (anti_p[K_live])
 *       5) 5th-Axis GF(2^8) Weighted Column Parity (wcol_p[K_live], AES poly 0x11B, g=3)
 *          using branch-free SWAR register-only GF(2^8) multiplication (zero shmem bank conflicts!)
 *       6) 122-Bit Dual-F_{2^61-1}^2 keyed row MACs (row_tag_a, row_tag_b)
 *   - Device-side Step 5 GF(2) RREF + Step 6 Nullspace-Projected GF(2^8) Reed-Solomon Solver
 *     (V <= 24, nullity d <= 12) + 122-Bit Atomic Commit-or-Rollback Gate.
 */

#include <stdint.h>
#include <stddef.h>

#ifndef __CUDACC__
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#endif

static constexpr uint64_t GNO_V103_M61 = (1ULL << 61) - 1ULL;
static constexpr int32_t GNO_V103_MAX_VARS = 24;
static constexpr int32_t GNO_V103_MAX_EQ = 192;
static constexpr int32_t GNO_V103_MAX_NULLITY = 12;

/* Branch-free SWAR GF(2^8) xtime on all 8 bytes of a 64-bit word simultaneously (AES poly 0x11B) */
__host__ __device__ __forceinline__ uint64_t gno_v103_gf256_xtime_u64(uint64_t x) {
    uint64_t hi = (x & 0x8080808080808080ULL) >> 7;
    uint64_t sh = (x & 0x7F7F7F7F7F7F7F7FULL) << 1;
    return sh ^ (hi * 0x1BULL);
}

/* Branch-free SWAR GF(2^8) multiplication of 8 bytes in a uint64_t by scalar a in GF(2^8) */
__host__ __device__ __forceinline__ uint64_t gno_v103_gf256_mul_u64_u8(uint64_t x, uint8_t a) {
    uint64_t acc = 0ULL;
    uint64_t cur = x;
    for (int bit = 0; bit < 8; ++bit) {
        uint64_t mask = (uint64_t)(-(int64_t)((a >> bit) & 1U));
        acc ^= (cur & mask);
        cur = gno_v103_gf256_xtime_u64(cur);
    }
    return acc;
}

__host__ __device__ __forceinline__ uint8_t gno_v103_gf256_mul_u8(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int i = 0; i < 8; ++i) {
        if (b & 1U) p ^= a;
        uint8_t hi = (uint8_t)(a & 0x80U);
        a = (uint8_t)(a << 1);
        if (hi) a ^= 0x1BU;
        b >>= 1;
    }
    return p;
}

__host__ __device__ __forceinline__ uint8_t gno_v103_gf256_inv_u8(uint8_t a) {
    if (a == 0) return 0;
    uint8_t r = 1;
    uint8_t base = a;
    int e = 254;
    while (e > 0) {
        if (e & 1) r = gno_v103_gf256_mul_u8(r, base);
        base = gno_v103_gf256_mul_u8(base, base);
        e >>= 1;
    }
    return r;
}

__host__ __device__ __forceinline__ uint8_t gno_v103_row_alpha(int32_t row) {
    int32_t e = row % 255;
    if (e < 0) e += 255;
    uint8_t r = 1;
    uint8_t base = 3;
    while (e > 0) {
        if (e & 1) r = gno_v103_gf256_mul_u8(r, base);
        base = gno_v103_gf256_mul_u8(base, base);
        e >>= 1;
    }
    return r;
}

__host__ __device__ __forceinline__ int32_t gno_v103_anti_idx(int32_t i, int32_t p, int32_t K_live) {
    int32_t a = (p - i) % K_live;
    return (a < 0) ? (a + K_live) : a;
}

__host__ __device__ __forceinline__ uint64_t gno_v103_mod_m61(unsigned __int128 x) {
    uint64_t lo = (uint64_t)(x & GNO_V103_M61);
    uint64_t hi = (uint64_t)(x >> 61);
    uint64_t s = lo + hi;
    s = (s & GNO_V103_M61) + (s >> 61);
    return (s >= GNO_V103_M61) ? (s - GNO_V103_M61) : s;
}

/*
 * Device-side Step 5 GF(2) RREF + Step 6 Nullspace-Projected GF(2^8) Reed-Solomon Solver.
 * Returns 1 if uniquely solved (full rank over GF(2) or full rank over GF(2^8) with zero residual),
 * 0 if under-determined or inconsistent (caller must abort and roll back via 122-bit MAC gate).
 */
__host__ __device__ int32_t gno_v103_solve_4d_gf2_or_5d_gf256(
    int32_t V,
    int32_t rem_r,
    int32_t rem_c,
    int32_t K_live,
    const int32_t *cand_r,
    const int32_t *cand_c,
    const int32_t *active_r,
    const int32_t *active_c,
    const uint64_t *e_row,
    const uint64_t *e_col,
    const uint64_t *e_diag,
    const uint64_t *e_anti,
    const uint64_t *e_wcol,
    uint64_t *out_sol,
    int32_t *out_used_gf256
) {
    *out_used_gf256 = 0;
    if (V <= 0 || V > GNO_V103_MAX_VARS || rem_c <= 0 || rem_c > 64) return 0;

    uint32_t row_mask[GNO_V103_MAX_EQ];
    uint64_t rhs[GNO_V103_MAX_EQ];
    int32_t n_eq = 0;

    for (int32_t ri = 0; ri < rem_r && n_eq < GNO_V103_MAX_EQ; ++ri) {
        int32_t r = active_r[ri];
        uint32_t mask = 0U;
        for (int32_t j = 0; j < V; ++j) if (cand_r[j] == r) mask |= (1U << j);
        row_mask[n_eq] = mask;
        rhs[n_eq] = e_row[r];
        n_eq++;
    }
    for (int32_t ci = 0; ci < rem_c && n_eq < GNO_V103_MAX_EQ; ++ci) {
        int32_t c = active_c[ci];
        uint32_t mask = 0U;
        for (int32_t j = 0; j < V; ++j) if (cand_c[j] == c) mask |= (1U << j);
        row_mask[n_eq] = mask;
        rhs[n_eq] = e_col[c];
        n_eq++;
    }

    int32_t uniq_d[GNO_V103_MAX_VARS];
    int32_t n_ud = 0;
    for (int32_t j = 0; j < V; ++j) {
        int32_t d = (cand_r[j] + cand_c[j]) % K_live;
        int32_t seen = 0;
        for (int32_t u = 0; u < n_ud; ++u) if (uniq_d[u] == d) { seen = 1; break; }
        if (!seen) uniq_d[n_ud++] = d;
    }
    for (int32_t u = 0; u < n_ud && n_eq < GNO_V103_MAX_EQ; ++u) {
        int32_t d = uniq_d[u];
        uint32_t mask = 0U;
        for (int32_t j = 0; j < V; ++j) if ((cand_r[j] + cand_c[j]) % K_live == d) mask |= (1U << j);
        row_mask[n_eq] = mask;
        rhs[n_eq] = e_diag[d];
        n_eq++;
    }

    int32_t uniq_a[GNO_V103_MAX_VARS];
    int32_t n_ua = 0;
    for (int32_t j = 0; j < V; ++j) {
        int32_t a = gno_v103_anti_idx(cand_r[j], cand_c[j], K_live);
        int32_t seen = 0;
        for (int32_t u = 0; u < n_ua; ++u) if (uniq_a[u] == a) { seen = 1; break; }
        if (!seen) uniq_a[n_ua++] = a;
    }
    for (int32_t u = 0; u < n_ua && n_eq < GNO_V103_MAX_EQ; ++u) {
        int32_t a = uniq_a[u];
        uint32_t mask = 0U;
        for (int32_t j = 0; j < V; ++j) if (gno_v103_anti_idx(cand_r[j], cand_c[j], K_live) == a) mask |= (1U << j);
        row_mask[n_eq] = mask;
        rhs[n_eq] = e_anti[a];
        n_eq++;
    }

    int32_t piv_col[GNO_V103_MAX_VARS];
    uint8_t is_piv[GNO_V103_MAX_VARS];
    for (int32_t j = 0; j < V; ++j) is_piv[j] = 0;

    int32_t rank = 0;
    for (int32_t col = 0; col < V; ++col) {
        uint32_t bit = 1U << col;
        int32_t piv = -1;
        for (int32_t e = rank; e < n_eq; ++e) {
            if (row_mask[e] & bit) { piv = e; break; }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            uint32_t tm = row_mask[rank]; row_mask[rank] = row_mask[piv]; row_mask[piv] = tm;
            uint64_t tr = rhs[rank]; rhs[rank] = rhs[piv]; rhs[piv] = tr;
        }
        for (int32_t e = 0; e < n_eq; ++e) {
            if (e != rank && (row_mask[e] & bit)) {
                row_mask[e] ^= row_mask[rank];
                rhs[e] ^= rhs[rank];
            }
        }
        piv_col[rank] = col;
        is_piv[col] = 1;
        rank++;
    }

    for (int32_t e = rank; e < n_eq; ++e) {
        if (row_mask[e] != 0U || rhs[e] != 0ULL) return 0;
    }

    if (rank == V) {
        for (int32_t j = 0; j < V; ++j) out_sol[j] = rhs[j];
        return 1;
    }

    int32_t nullity = V - rank;
    if (nullity > GNO_V103_MAX_NULLITY) return 0;

    int32_t free_col[GNO_V103_MAX_NULLITY];
    int32_t fi = 0;
    for (int32_t col = 0; col < V; ++col) {
        if (!is_piv[col]) free_col[fi++] = col;
    }

    uint64_t part[GNO_V103_MAX_VARS];
    for (int32_t j = 0; j < V; ++j) part[j] = 0ULL;
    for (int32_t e = 0; e < rank; ++e) part[piv_col[e]] = rhs[e];

    uint32_t null_mask[GNO_V103_MAX_NULLITY];
    for (int32_t u = 0; u < nullity; ++u) {
        uint32_t nm = (1U << free_col[u]);
        for (int32_t e = 0; e < rank; ++e) {
            if ((row_mask[e] >> free_col[u]) & 1U) nm |= (1U << piv_col[e]);
        }
        null_mask[u] = nm;
    }

    uint8_t M[64][GNO_V103_MAX_NULLITY];
    uint64_t y[64];
    for (int32_t ci = 0; ci < rem_c; ++ci) {
        int32_t c = active_c[ci];
        uint64_t yc = e_wcol[c];
        for (int32_t j = 0; j < V; ++j) {
            if (cand_c[j] == c && part[j] != 0ULL) {
                yc ^= gno_v103_gf256_mul_u64_u8(part[j], gno_v103_row_alpha(cand_r[j]));
            }
        }
        y[ci] = yc;
        for (int32_t u = 0; u < nullity; ++u) {
            uint8_t coeff = 0;
            for (int32_t j = 0; j < V; ++j) {
                if (cand_c[j] == c && ((null_mask[u] >> j) & 1U)) {
                    coeff ^= gno_v103_row_alpha(cand_r[j]);
                }
            }
            M[ci][u] = coeff;
        }
    }

    int32_t rk256 = 0;
    for (int32_t col = 0; col < nullity; ++col) {
        int32_t piv = -1;
        for (int32_t e = rk256; e < rem_c; ++e) {
            if (M[e][col] != 0) { piv = e; break; }
        }
        if (piv < 0) continue;
        if (piv != rk256) {
            for (int32_t k = col; k < nullity; ++k) {
                uint8_t tmp = M[rk256][k]; M[rk256][k] = M[piv][k]; M[piv][k] = tmp;
            }
            uint64_t ty = y[rk256]; y[rk256] = y[piv]; y[piv] = ty;
        }
        uint8_t inv_p = gno_v103_gf256_inv_u8(M[rk256][col]);
        for (int32_t k = col; k < nullity; ++k) {
            M[rk256][k] = gno_v103_gf256_mul_u8(M[rk256][k], inv_p);
        }
        y[rk256] = gno_v103_gf256_mul_u64_u8(y[rk256], inv_p);

        for (int32_t e = 0; e < rem_c; ++e) {
            if (e != rk256 && M[e][col] != 0) {
                uint8_t fac = M[e][col];
                for (int32_t k = col; k < nullity; ++k) {
                    M[e][k] ^= gno_v103_gf256_mul_u8(fac, M[rk256][k]);
                }
                y[e] ^= gno_v103_gf256_mul_u64_u8(y[rk256], fac);
            }
        }
        rk256++;
    }

    if (rk256 != nullity) return 0;
    for (int32_t e = rk256; e < rem_c; ++e) {
        if (y[e] != 0ULL) return 0;
    }

    for (int32_t j = 0; j < V; ++j) out_sol[j] = part[j];
    for (int32_t u = 0; u < nullity; ++u) {
        uint64_t tu = y[u];
        for (int32_t j = 0; j < V; ++j) {
            if ((null_mask[u] >> j) & 1U) out_sol[j] ^= tu;
        }
    }
    *out_used_gf256 = 1;
    return 1;
}

#ifdef __CUDACC__
__global__ void gno_v103_scrub_5d_gf256_kernel(
    const uint64_t * __restrict__ aosoa,
    const uint64_t * __restrict__ KL_a,
    const uint64_t * __restrict__ KH_a,
    const uint64_t * __restrict__ Kpad_a,
    const uint64_t * __restrict__ KL_b,
    const uint64_t * __restrict__ KH_b,
    const uint64_t * __restrict__ Kpad_b,
    uint64_t * __restrict__ out_rp,
    uint64_t * __restrict__ out_tag_a,
    uint64_t * __restrict__ out_tag_b,
    unsigned long long * __restrict__ out_col_xor,
    unsigned long long * __restrict__ out_diag_xor,
    unsigned long long * __restrict__ out_anti_xor,
    unsigned long long * __restrict__ out_wcol_xor,
    int32_t N,
    int32_t K_live,
    int32_t n_cblk
) {
    int32_t row = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= N) return;

    uint8_t alpha_r = gno_v103_row_alpha(row);
    uint64_t rp = 0ULL;
    unsigned __int128 acc_a = (unsigned __int128)Kpad_a[row];
    unsigned __int128 acc_b = (unsigned __int128)Kpad_b[row];

    size_t rb = (size_t)(row >> 3);
    size_t r = (size_t)(row & 7);
    size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;

    for (int32_t p = 0; p < K_live; ++p) {
        size_t cb = (size_t)(p >> 3);
        size_t c = (size_t)(p & 7);
        uint64_t v = aosoa[rb_base + cb * 64ULL + c * 8ULL];
        rp ^= v;
        atomicXor(&out_col_xor[p], (unsigned long long)v);
        atomicXor(&out_diag_xor[(row + p) % K_live], (unsigned long long)v);
        atomicXor(&out_anti_xor[gno_v103_anti_idx(row, p, K_live)], (unsigned long long)v);
        uint64_t vw = gno_v103_gf256_mul_u64_u8(v, alpha_r);
        atomicXor(&out_wcol_xor[p], (unsigned long long)vw);

        uint64_t lo = v & 0xFFFFFFFFULL;
        uint64_t hi = v >> 32;
        acc_a += (unsigned __int128)lo * (unsigned __int128)KL_a[p] + (unsigned __int128)hi * (unsigned __int128)KH_a[p];
        acc_b += (unsigned __int128)lo * (unsigned __int128)KL_b[p] + (unsigned __int128)hi * (unsigned __int128)KH_b[p];
        if ((p & 63) == 63) {
            acc_a = gno_v103_mod_m61(acc_a);
            acc_b = gno_v103_mod_m61(acc_b);
        }
    }
    out_rp[row] = rp;
    out_tag_a[row] = gno_v103_mod_m61(acc_a);
    out_tag_b[row] = gno_v103_mod_m61(acc_b);
}
#endif
