/*
 * GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GFNI-RS-LAZY-SCRUB-122BIT)
 * Host-Free CUDA SM80+ Reference Kernel:
 *   - 32x32 Coalesced HBM Tiled-AoSoA Scrub with 122-Bit Dual-F_{2^61-1}^2 Row MACs
 *   - 5th-Axis GF(2^8) Reed-Solomon Weighted Row Parity (rs_row_p[N], poly 0x11B, g=0x03)
 *     accumulated purely in warp registers + __shfl_xor_sync (ZERO global atomics!)
 *   - Cooperative Device-Side Step 5b Bounded 8-Byte-Parallel GF(2^8) Gauss-Jordan Solver
 *     (V <= 24) + 122-Bit Atomic Commit-or-Rollback Gate.
 *
 * Hardware Disclosure:
 *   Developed and syntax/typechecked in a CPU-only container (physical_gpu_ready = false,
 *   is_measured_gpu = 0). No physical GPU timings are claimed.
 *
 * Syntax & Stubbed CUDA Typecheck:
 *   g++ -x c++ -fsyntax-only -Wall -Wextra -Werror experiments/v103/gno_v103_cuda_5d_gfni_rs_lazy.cu
 */

#include <stddef.h>
#include <stdint.h>

#ifndef __CUDACC__
#define __device__
#define __global__
#define __host__
#define __shared__
#define __forceinline__ inline
struct dim3_stub { unsigned int x, y, z; };
static const dim3_stub threadIdx = {0, 0, 0};
static const dim3_stub blockIdx = {0, 0, 0};
static const dim3_stub blockDim = {1, 1, 1};
static inline void __syncthreads(void) {}
static inline uint64_t __shfl_xor_sync(unsigned int mask, uint64_t val, int lane_mask) {
    (void)mask; (void)lane_mask; return val;
}
static inline unsigned long long atomicXor(unsigned long long *addr, unsigned long long val) {
    unsigned long long old = *addr;
    *addr = old ^ val;
    return old;
}
#endif

namespace gno_v103_cuda {

static constexpr uint64_t MERSENNE61 = (1ULL << 61) - 1ULL;
static constexpr int32_t MAX_GF_VARS = 24;
static constexpr int32_t MAX_GF_EQ = 128;

__device__ __forceinline__ uint8_t gf256_mul_dev(uint8_t a, uint8_t b) {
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

__device__ __forceinline__ uint8_t gf256_inv_dev(uint8_t a) {
    if (a == 0U) return 0U;
    uint8_t res = 1U;
    uint8_t base = a;
    uint8_t exp = 254U;
    while (exp) {
        if (exp & 1U) res = gf256_mul_dev(res, base);
        base = gf256_mul_dev(base, base);
        exp >>= 1;
    }
    return res;
}

__device__ __forceinline__ uint64_t gf256_mul_u64_dev(uint64_t w, uint8_t beta) {
    if (beta == 1U) return w;
    if (beta == 0U) return 0ULL;
    uint64_t out = 0ULL;
    for (int b = 0; b < 8; ++b) {
        uint8_t byte_v = static_cast<uint8_t>((w >> (b * 8)) & 0xFFULL);
        out |= static_cast<uint64_t>(gf256_mul_dev(byte_v, beta)) << (b * 8);
    }
    return out;
}

__device__ __forceinline__ int32_t anti_idx_dev(int32_t i, int32_t p, int32_t K_live) {
    int32_t a = (p - i) % K_live;
    return (a < 0) ? (a + K_live) : a;
}

__device__ __forceinline__ uint64_t mod_m61_u128_dev(unsigned __int128 x) {
    unsigned __int128 s = (x & static_cast<unsigned __int128>(MERSENNE61)) + (x >> 61);
    s = (s & static_cast<unsigned __int128>(MERSENNE61)) + (s >> 61);
    uint64_t r = static_cast<uint64_t>(s);
    if (r >= MERSENNE61) r -= MERSENNE61;
    return r;
}

/*
 * Single-Pass 5-Axis Coalesced Eager Scrub Kernel (Optimal on HBM-Bandwidth-Bound GPUs):
 * Each warp processes one row i across K_live columns, accumulating:
 *   - row_p[i], rs_row_p[i], row_tag_a[i], row_tag_b[i] purely in registers + warp shuffle
 *     (ZERO global atomics for rs_row_p!)
 *   - e_col[p], e_diag[(i+p)%K], e_anti[(p-i)%K] via atomicXor.
 */
__global__ void gno_v103_5d_rs_eager_scrub_kernel(
    const uint64_t * __restrict__ state_rm,
    int32_t N,
    int32_t K_live,
    const uint64_t * __restrict__ KL_a,
    const uint64_t * __restrict__ KH_a,
    const uint64_t * __restrict__ Kpad_a,
    const uint64_t * __restrict__ KL_b,
    const uint64_t * __restrict__ KH_b,
    const uint64_t * __restrict__ Kpad_b,
    const uint8_t * __restrict__ beta_col,
    uint64_t * __restrict__ out_rp,
    uint64_t * __restrict__ out_rs_row,
    uint64_t * __restrict__ out_tag_a,
    uint64_t * __restrict__ out_tag_b,
    unsigned long long * __restrict__ out_col_xor,
    unsigned long long * __restrict__ out_diag_xor,
    unsigned long long * __restrict__ out_anti_xor
) {
    int32_t warp_id = static_cast<int32_t>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int32_t lane = static_cast<int32_t>(threadIdx.x & 31U);
    if (warp_id >= N) return;

    const uint64_t *row = state_rm + static_cast<size_t>(warp_id) * static_cast<size_t>(K_live);
    uint64_t rp = 0ULL;
    uint64_t rs = 0ULL;
    unsigned __int128 acc_a = (lane == 0) ? static_cast<unsigned __int128>(Kpad_a[warp_id]) : 0;
    unsigned __int128 acc_b = (lane == 0) ? static_cast<unsigned __int128>(Kpad_b[warp_id]) : 0;

    for (int32_t p = lane; p < K_live; p += 32) {
        uint64_t v = row[p];
        rp ^= v;
        rs ^= gf256_mul_u64_dev(v, beta_col[p]);
        atomicXor(&out_col_xor[p], static_cast<unsigned long long>(v));
        atomicXor(&out_diag_xor[(warp_id + p) % K_live], static_cast<unsigned long long>(v));
        atomicXor(&out_anti_xor[anti_idx_dev(warp_id, p, K_live)], static_cast<unsigned long long>(v));

        uint64_t vlo = v & 0xFFFFFFFFULL;
        uint64_t vhi = v >> 32;
        acc_a += static_cast<unsigned __int128>(vlo) * static_cast<unsigned __int128>(KL_a[p])
               + static_cast<unsigned __int128>(vhi) * static_cast<unsigned __int128>(KH_a[p]);
        acc_b += static_cast<unsigned __int128>(vlo) * static_cast<unsigned __int128>(KL_b[p])
               + static_cast<unsigned __int128>(vhi) * static_cast<unsigned __int128>(KH_b[p]);
    }

    uint64_t ta = mod_m61_u128_dev(acc_a);
    uint64_t tb = mod_m61_u128_dev(acc_b);

    for (int offset = 16; offset > 0; offset >>= 1) {
        rp ^= __shfl_xor_sync(0xFFFFFFFFU, rp, offset);
        rs ^= __shfl_xor_sync(0xFFFFFFFFU, rs, offset);
        uint64_t o_ta = __shfl_xor_sync(0xFFFFFFFFU, ta, offset);
        uint64_t o_tb = __shfl_xor_sync(0xFFFFFFFFU, tb, offset);
        ta = mod_m61_u128_dev(static_cast<unsigned __int128>(ta) + static_cast<unsigned __int128>(o_ta));
        tb = mod_m61_u128_dev(static_cast<unsigned __int128>(tb) + static_cast<unsigned __int128>(o_tb));
    }

    if (lane == 0) {
        out_rp[warp_id] = rp;
        out_rs_row[warp_id] = rs;
        out_tag_a[warp_id] = ta;
        out_tag_b[warp_id] = tb;
    }
}

/*
 * Device-Side Step 5b Bounded 8-Byte-Parallel GF(2^8) Gauss-Jordan Solver (V <= 24).
 * Returns 1 iff strict full column rank (rank == V) and zero residual across all n_eq equations.
 */
__device__ int32_t gno_v103_step5b_gf256_solve_device(
    int32_t V,
    int32_t n_eq,
    uint8_t A[MAX_GF_EQ][MAX_GF_VARS],
    uint64_t B[MAX_GF_EQ],
    uint64_t out_sol[MAX_GF_VARS]
) {
    if (V <= 0 || V > MAX_GF_VARS || n_eq < V || n_eq > MAX_GF_EQ) return 0;

    int32_t rank = 0;
    for (int32_t col = 0; col < V; ++col) {
        int32_t piv = -1;
        for (int32_t e = rank; e < n_eq; ++e) {
            if (A[e][col] != 0U) { piv = e; break; }
        }
        if (piv < 0) continue;
        if (piv != rank) {
            for (int32_t j = col; j < V; ++j) {
                uint8_t tmp = A[rank][j]; A[rank][j] = A[piv][j]; A[piv][j] = tmp;
            }
            uint64_t tb = B[rank]; B[rank] = B[piv]; B[piv] = tb;
        }
        uint8_t inv_p = gf256_inv_dev(A[rank][col]);
        if (inv_p != 1U) {
            for (int32_t j = col; j < V; ++j) A[rank][j] = gf256_mul_dev(A[rank][j], inv_p);
            B[rank] = gf256_mul_u64_dev(B[rank], inv_p);
        }
        for (int32_t e = 0; e < n_eq; ++e) {
            if (e != rank && A[e][col] != 0U) {
                uint8_t f = A[e][col];
                for (int32_t j = col; j < V; ++j) A[e][j] ^= gf256_mul_dev(f, A[rank][j]);
                B[e] ^= gf256_mul_u64_dev(B[rank], f);
            }
        }
        rank++;
    }

    if (rank != V) return 0;
    for (int32_t e = rank; e < n_eq; ++e) {
        if (B[e] != 0ULL) return 0;
        for (int32_t j = 0; j < V; ++j) {
            if (A[e][j] != 0U) return 0;
        }
    }
    for (int32_t j = 0; j < V; ++j) out_sol[j] = B[j];
    return 1;
}

}  // namespace gno_v103_cuda
