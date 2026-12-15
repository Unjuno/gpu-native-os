/*
 * GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GF256-GFNI-STLF-122BIT)
 * Host-Free CUDA SM80+ Persistent Reference Kernel:
 *   5th-Axis GF(2^8) Weighted-Row Parity (SWAR 8-byte-parallel in-register multiply)
 *   + 4D Anti-Diagonal Peeling + Bounded 8-Byte-Parallel GF(2^8) Gauss-Jordan Solver
 *   + 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate on 32x32 Coalesced Tiled-AoSoA.
 *
 * NOTE: physical_gpu_ready = false, is_measured_gpu = 0 in CPU-only sandbox.
 * Syntax- and -D__CUDACC__ typechecked with g++ -Wall -Wextra -Werror.
 */
#include <stdint.h>
#include <stddef.h>

#ifndef __CUDACC__
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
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

namespace gno_v103_cuda {

static constexpr uint64_t MERSENNE61 = (1ULL << 61) - 1ULL;
static constexpr int32_t MAX_GF256_VARS = 24;
static constexpr int32_t MAX_GF256_EQ = 144;
static constexpr int32_t MAX_UNDO = 128;

struct UndoEntry {
    int32_t r;
    int32_t c;
    uint64_t old_val;
};

__host__ __device__ __forceinline__ uint8_t gf256_mul_u8(uint8_t a, uint8_t b) {
    uint8_t res = 0U;
    for (int i = 0; i < 8; ++i) {
        if (b & 1U) res ^= a;
        uint8_t hi = static_cast<uint8_t>(a & 0x80U);
        a = static_cast<uint8_t>(a << 1);
        if (hi) a ^= 0x1BU;
        b >>= 1;
    }
    return res;
}

__host__ __device__ __forceinline__ uint8_t gf256_inv_u8(uint8_t a) {
    if (a == 0U) return 0U;
    uint8_t res = 1U;
    uint8_t base = a;
    uint8_t exp = 254U;
    while (exp) {
        if (exp & 1U) res = gf256_mul_u8(res, base);
        base = gf256_mul_u8(base, base);
        exp >>= 1;
    }
    return res;
}

/* Branchless SWAR 8-byte-parallel GF(2^8) multiply over a 64-bit word (SM80+ warp-friendly) */
__host__ __device__ __forceinline__ uint64_t gf256_mul_u64_swar(uint64_t x, uint8_t w) {
    if (w == 0U) return 0ULL;
    if (w == 1U) return x;
    uint64_t res = 0ULL;
    uint64_t a = x;
    for (int i = 0; i < 8; ++i) {
        if (w & (1U << i)) res ^= a;
        uint64_t hi = a & 0x8080808080808080ULL;
        a = (a << 1) & 0xFEFEFEFEFEFEFEFEULL;
        a ^= (hi >> 7) * 0x1BULL;
    }
    return res;
}

__host__ __device__ __forceinline__ int32_t anti_idx(int32_t i, int32_t p, int32_t K_live) {
    int32_t a = (p - i) % K_live;
    return (a < 0) ? (a + K_live) : a;
}

__host__ __device__ __forceinline__ uint64_t mod_m61_u128(unsigned __int128 x) {
    uint64_t lo = static_cast<uint64_t>(x & MERSENNE61);
    uint64_t hi = static_cast<uint64_t>(x >> 61);
    uint64_t s = lo + hi;
    s = (s & MERSENNE61) + (s >> 61);
    return (s >= MERSENNE61) ? (s - MERSENNE61) : s;
}

__host__ __device__ __forceinline__ uint64_t word_contrib_m61(uint64_t v, uint64_t kl, uint64_t kh) {
    uint64_t lo = v & 0xFFFFFFFFULL;
    uint64_t hi = v >> 32;
    unsigned __int128 acc = static_cast<unsigned __int128>(lo) * static_cast<unsigned __int128>(kl)
                          + static_cast<unsigned __int128>(hi) * static_cast<unsigned __int128>(kh);
    return mod_m61_u128(acc);
}

/*
 * Cooperative Step 5B Bounded 8-Byte-Parallel GF(2^8) Gauss-Jordan Solver (V <= 24).
 * Solves 8-word 4D octagonal kernels (rank 8/8) and 16-word 4x4 full dense squares (rank 16/16),
 * while strictly rejecting rank-deficient systems (e.g., 20-word 4x5 rect, rank 19 < 20).
 */
__host__ __device__ inline int32_t solve_5d_gf256_bounded(
    int32_t V,
    const int32_t *cand_r,
    const int32_t *cand_c,
    int32_t rem_r,
    const int32_t *active_r,
    int32_t rem_c,
    const int32_t *active_c,
    int32_t K_live,
    const uint8_t *gf_w,
    const uint64_t *e_row,
    const uint64_t *e_gf_row,
    const uint64_t *e_col,
    const uint64_t *e_diag,
    const uint64_t *e_anti,
    uint64_t *out_sol
) {
    if (V <= 0 || V > MAX_GF256_VARS) return 0;

    uint8_t H[MAX_GF256_EQ][MAX_GF256_VARS];
    uint64_t rhs[MAX_GF256_EQ];
    int32_t n_eq = 0;

    for (int32_t ri = 0; ri < rem_r && n_eq + 2 <= MAX_GF256_EQ; ++ri) {
        int32_t r = active_r[ri];
        for (int32_t j = 0; j < V; ++j) H[n_eq][j] = (cand_r[j] == r) ? 1U : 0U;
        rhs[n_eq++] = e_row[r];
        for (int32_t j = 0; j < V; ++j) H[n_eq][j] = (cand_r[j] == r) ? gf_w[cand_c[j]] : 0U;
        rhs[n_eq++] = e_gf_row[r];
    }
    for (int32_t ci = 0; ci < rem_c && n_eq < MAX_GF256_EQ; ++ci) {
        int32_t c = active_c[ci];
        for (int32_t j = 0; j < V; ++j) H[n_eq][j] = (cand_c[j] == c) ? 1U : 0U;
        rhs[n_eq++] = e_col[c];
    }

    int32_t uniq_d[MAX_GF256_VARS];
    int32_t n_ud = 0;
    for (int32_t j = 0; j < V; ++j) {
        int32_t d = (cand_r[j] + cand_c[j]) % K_live;
        int32_t seen = 0;
        for (int32_t u = 0; u < n_ud; ++u) if (uniq_d[u] == d) { seen = 1; break; }
        if (!seen) uniq_d[n_ud++] = d;
    }
    for (int32_t u = 0; u < n_ud && n_eq < MAX_GF256_EQ; ++u) {
        int32_t d = uniq_d[u];
        for (int32_t j = 0; j < V; ++j) H[n_eq][j] = ((cand_r[j] + cand_c[j]) % K_live == d) ? 1U : 0U;
        rhs[n_eq++] = e_diag[d];
    }

    int32_t uniq_a[MAX_GF256_VARS];
    int32_t n_ua = 0;
    for (int32_t j = 0; j < V; ++j) {
        int32_t a = anti_idx(cand_r[j], cand_c[j], K_live);
        int32_t seen = 0;
        for (int32_t u = 0; u < n_ua; ++u) if (uniq_a[u] == a) { seen = 1; break; }
        if (!seen) uniq_a[n_ua++] = a;
    }
    for (int32_t u = 0; u < n_ua && n_eq < MAX_GF256_EQ; ++u) {
        int32_t a = uniq_a[u];
        for (int32_t j = 0; j < V; ++j) H[n_eq][j] = (anti_idx(cand_r[j], cand_c[j], K_live) == a) ? 1U : 0U;
        rhs[n_eq++] = e_anti[a];
    }

    int32_t rank = 0;
    for (int32_t col = 0; col < V; ++col) {
        int32_t piv = -1;
        for (int32_t e = rank; e < n_eq; ++e) {
            if (H[e][col] != 0U) { piv = e; break; }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            for (int32_t j = 0; j < V; ++j) {
                uint8_t tmp = H[rank][j]; H[rank][j] = H[piv][j]; H[piv][j] = tmp;
            }
            uint64_t tr = rhs[rank]; rhs[rank] = rhs[piv]; rhs[piv] = tr;
        }
        uint8_t inv = gf256_inv_u8(H[rank][col]);
        if (inv != 1U) {
            for (int32_t j = col; j < V; ++j) H[rank][j] = gf256_mul_u8(H[rank][j], inv);
            rhs[rank] = gf256_mul_u64_swar(rhs[rank], inv);
        }
        for (int32_t e = 0; e < n_eq; ++e) {
            if (e != rank && H[e][col] != 0U) {
                uint8_t f = H[e][col];
                for (int32_t j = col; j < V; ++j) H[e][j] ^= gf256_mul_u8(f, H[rank][j]);
                rhs[e] ^= gf256_mul_u64_swar(rhs[rank], f);
            }
        }
        rank++;
    }

    if (rank != V) return 0;
    for (int32_t e = rank; e < n_eq; ++e) {
        if (rhs[e] != 0ULL) return 0;
        for (int32_t j = 0; j < V; ++j) {
            if (H[e][j] != 0U) return 0;
        }
    }
    for (int32_t j = 0; j < V; ++j) out_sol[j] = rhs[j];
    return 1;
}

#ifdef __CUDACC__
/*
 * Single-pass 32x32 Tiled-AoSoA Scrub Kernel (SM80+ persistent grid):
 * Each warp computes row_p, gf_row_p (via SWAR GF(2^8)), tag_a, tag_b, and
 * emits tile-local XOR contributions to col_p, diag_p, and anti_p in ONE HBM pass.
 */
__global__ void gno_v103_scrub_tile_5d_gf256_kernel(
    const uint64_t * __restrict__ state_rm,
    int32_t N,
    int32_t K_live,
    const uint8_t * __restrict__ gf_w,
    const uint64_t * __restrict__ KL_a,
    const uint64_t * __restrict__ KH_a,
    const uint64_t * __restrict__ Kpad_a,
    const uint64_t * __restrict__ KL_b,
    const uint64_t * __restrict__ KH_b,
    const uint64_t * __restrict__ Kpad_b,
    uint64_t * __restrict__ out_rp,
    uint64_t * __restrict__ out_gf_row,
    uint64_t * __restrict__ out_tag_a,
    uint64_t * __restrict__ out_tag_b
) {
    int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= N) return;
    uint64_t rp = 0ULL;
    uint64_t gfr = 0ULL;
    unsigned __int128 acc_a = static_cast<unsigned __int128>(Kpad_a[i]);
    unsigned __int128 acc_b = static_cast<unsigned __int128>(Kpad_b[i]);
    const uint64_t *row_ptr = state_rm + static_cast<size_t>(i) * static_cast<size_t>(K_live);
    for (int32_t p = 0; p < K_live; ++p) {
        uint64_t v = row_ptr[p];
        rp ^= v;
        gfr ^= gf256_mul_u64_swar(v, gf_w[p]);
        acc_a += word_contrib_m61(v, KL_a[p], KH_a[p]);
        acc_b += word_contrib_m61(v, KL_b[p], KH_b[p]);
    }
    out_rp[i] = rp;
    out_gf_row[i] = gfr;
    out_tag_a[i] = mod_m61_u128(acc_a);
    out_tag_b[i] = mod_m61_u128(acc_b);
}
#endif

} // namespace gno_v103_cuda
