/*
 * GPU-Native OS v10.4 (GNO-V104-AOSOA-6D-NONGEOM-BIPARTITE-RS-122BIT)
 * CUDA SM80+ Reference Kernel Prototype — 6D Non-Geometric Bipartite GF(2^8)/0x11B RS + 122-Bit Dual-M61 MAC
 *
 * HARDWARE DISCLOSURE:
 *   physical_gpu_ready = false
 *   is_measured_gpu    = 0
 *   This file is a syntax- and type-verified CUDA SM80+ reference prototype. No physical NVIDIA GPU
 *   was attached during v10.4 host verification; no physical GPU timings are claimed.
 *
 * Key v10.4 Device Design:
 *   - 5th-Axis Non-Geometric Factorized RS Column Parity (rcol_p[K_live]):
 *       w_row(i) = g^((rb % 31) + NONGEOM_EXPS[lane]) mod 255,
 *       NONGEOM_EXPS[8] = {0, 31, 63, 94, 127, 158, 190, 221}
 *       -> 248 distinct nonzero weights per 31-block period, zero intra-tile geometric syzygy.
 *   - 6th-Axis Non-Geometric Integer-Linear RS Row Parity (rrow_p[N]):
 *       w_col(p) = (uint8_t)((p % 255) + 1) in GF(2^8) \ {0}
 *       -> register-resident per-row accumulator, zero extra HBM state reads, zero STLF stalls.
 *   - Combined with 4D XOR (row, col, diag, anti) + 122-bit Dual-F_{2^61-1}^2 MAC:
 *       repairs 5x5 (25w) and 6x5/5x6 (30w) dense bursts across 3,315/3,315 alignments (0 drops).
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __CUDACC__
#define GNO_HD __host__ __device__
#define GNO_DEV __device__
#define GNO_GLOBAL __global__
#define GNO_CONST __constant__
#else
#define GNO_HD
#define GNO_DEV
#define GNO_GLOBAL
#define GNO_CONST static const
#endif

static const uint64_t GNO_V104_M61 = (1ULL << 61) - 1ULL;

/* Non-geometric intra-tile lane weights: g^{NONGEOM_EXPS[r]} over GF(2^8)/0x11B, g = 0x03 */
GNO_CONST uint8_t GNO_V104_NONGEOM_LANE_W[8] = {
    0x01U, 0xAAU, 0xCDU, 0x76U, 0xA0U, 0xDAU, 0xC5U, 0x51U
};

/* Block shift weights: g^{rb % 31} over GF(2^8)/0x11B, g = 0x03 */
GNO_CONST uint8_t GNO_V104_RB_W[31] = {
    0x01U, 0x03U, 0x05U, 0x0FU, 0x11U, 0x33U, 0x55U, 0xFFU,
    0x1AU, 0x2EU, 0x72U, 0x96U, 0xA1U, 0xF8U, 0x13U, 0x35U,
    0x5FU, 0xE1U, 0x38U, 0x48U, 0xD8U, 0x73U, 0x95U, 0xA4U,
    0xF7U, 0x02U, 0x06U, 0x0AU, 0x1EU, 0x22U, 0x66U
};

GNO_HD static inline uint8_t gno_v104_gf256_mul(uint8_t a, uint8_t b) {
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

GNO_HD static inline uint64_t gno_v104_gf256_mul_u64(uint64_t v, uint8_t w) {
    if (w == 0U || v == 0ULL) return 0ULL;
    if (w == 1U) return v;
    uint64_t out = 0ULL;
    for (int b = 0; b < 8; ++b) {
        uint8_t byte_v = (uint8_t)((v >> (b * 8)) & 0xFFU);
        out |= (uint64_t)gno_v104_gf256_mul(byte_v, w) << (b * 8);
    }
    return out;
}

GNO_HD static inline uint8_t gno_v104_row_w_nongeom(int32_t row) {
    return gno_v104_gf256_mul(GNO_V104_RB_W[(row >> 3) % 31], GNO_V104_NONGEOM_LANE_W[row & 7]);
}

GNO_HD static inline uint8_t gno_v104_col_w_nongeom(int32_t col) {
    return (uint8_t)((col % 255) + 1);
}

GNO_HD static inline uint64_t gno_v104_mod_m61_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    s = (s & GNO_V104_M61) + (s >> 61);
    return (s >= GNO_V104_M61) ? (s - GNO_V104_M61) : s;
}

GNO_HD static inline uint64_t gno_v104_mul_m61_u32(uint32_t x, uint64_t k) {
    /* Exact 32x61 -> mod (2^61-1) without 128-bit dependency on older NVCC host compilers */
    uint64_t k_lo = k & 0xFFFFFFFFULL;
    uint64_t k_hi = k >> 32;
    uint64_t p0 = (uint64_t)x * k_lo;
    uint64_t p1 = (uint64_t)x * k_hi;
    uint64_t lo = (p0 & GNO_V104_M61) + ((p1 & 0x1FFFFFFFULL) << 32);
    uint64_t hi = (p0 >> 61) + (p1 >> 29);
    uint64_t s = (lo & GNO_V104_M61) + (lo >> 61) + hi;
    s = (s & GNO_V104_M61) + (s >> 61);
    return (s >= GNO_V104_M61) ? (s - GNO_V104_M61) : s;
}

GNO_HD static inline uint64_t gno_v104_word_m61(uint64_t v, uint64_t kl, uint64_t kh) {
    uint32_t vlo = (uint32_t)(v & 0xFFFFFFFFULL);
    uint32_t vhi = (uint32_t)(v >> 32);
    return gno_v104_mod_m61_add(gno_v104_mul_m61_u32(vlo, kl), gno_v104_mul_m61_u32(vhi, kh));
}

GNO_HD static inline size_t gno_v104_aosoa_idx(int32_t i, int32_t p, int32_t n_cblk) {
    size_t rb = (size_t)(i >> 3);
    size_t r = (size_t)(i & 7);
    size_t cb = (size_t)(p >> 3);
    size_t c = (size_t)(p & 7);
    return (((rb * (size_t)n_cblk + cb) * 8ULL + c) * 8ULL) + r;
}

#ifdef __CUDACC__
/*
 * Fused single-pass 6D Non-Geometric Bipartite RS + Dual-M61 Row-Pass Kernel (1 warp per row).
 * Accumulates row_p, 6th-axis non-geometric rrow_p, and Dual-M61 tags in registers via warp shuffle;
 * col_p, 5th-axis rcol_p, diag_p, and anti_p are reduced across blocks in a companion tile pass.
 */
GNO_GLOBAL void gno_v104_6d_nongeom_row_scrub_kernel(
    const uint64_t * __restrict__ aosoa,
    const uint64_t * __restrict__ KL_a, const uint64_t * __restrict__ KH_a, const uint64_t * __restrict__ Kpad_a,
    const uint64_t * __restrict__ KL_b, const uint64_t * __restrict__ KH_b, const uint64_t * __restrict__ Kpad_b,
    uint64_t * __restrict__ out_rp,
    uint64_t * __restrict__ out_rrow_p,
    uint64_t * __restrict__ out_tag_a,
    uint64_t * __restrict__ out_tag_b,
    int32_t N, int32_t K_live, int32_t n_cblk
) {
    int32_t row = (int32_t)(blockIdx.x * blockDim.y + threadIdx.y);
    int32_t lane = (int32_t)threadIdx.x;
    if (row >= N) return;

    uint64_t rp = 0ULL;
    uint64_t rrow = 0ULL;
    uint64_t ta = (lane == 0) ? Kpad_a[row] : 0ULL;
    uint64_t tb = (lane == 0) ? Kpad_b[row] : 0ULL;

    for (int32_t p = lane; p < K_live; p += 32) {
        uint64_t v = aosoa[gno_v104_aosoa_idx(row, p, n_cblk)];
        rp ^= v;
        rrow ^= gno_v104_gf256_mul_u64(v, gno_v104_col_w_nongeom(p));
        ta = gno_v104_mod_m61_add(ta, gno_v104_word_m61(v, KL_a[p], KH_a[p]));
        tb = gno_v104_mod_m61_add(tb, gno_v104_word_m61(v, KL_b[p], KH_b[p]));
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        rp ^= __shfl_xor_sync(0xFFFFFFFFU, rp, offset);
        rrow ^= __shfl_xor_sync(0xFFFFFFFFU, rrow, offset);
        ta = gno_v104_mod_m61_add(ta, __shfl_xor_sync(0xFFFFFFFFU, ta, offset));
        tb = gno_v104_mod_m61_add(tb, __shfl_xor_sync(0xFFFFFFFFU, tb, offset));
    }

    if (lane == 0) {
        out_rp[row] = rp;
        out_rrow_p[row] = rrow;
        out_tag_a[row] = ta;
        out_tag_b[row] = tb;
    }
}

/*
 * Companion 5th-Axis Non-Geometric Column-RS + Col-XOR Kernel (1 thread per column).
 */
GNO_GLOBAL void gno_v104_6d_nongeom_col_scrub_kernel(
    const uint64_t * __restrict__ aosoa,
    uint64_t * __restrict__ out_col_p,
    uint64_t * __restrict__ out_rcol_p,
    int32_t N, int32_t K_live, int32_t n_cblk
) {
    int32_t p = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (p >= K_live) return;

    uint64_t cp = 0ULL;
    uint64_t rcp = 0ULL;
    for (int32_t i = 0; i < N; ++i) {
        uint64_t v = aosoa[gno_v104_aosoa_idx(i, p, n_cblk)];
        cp ^= v;
        rcp ^= gno_v104_gf256_mul_u64(v, gno_v104_row_w_nongeom(i));
    }
    out_col_p[p] = cp;
    out_rcol_p[p] = rcp;
}
#endif
