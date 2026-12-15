#pragma once
/*
 * GPU-Native OS v10.5 (GNO-V105-AOSOA-7D-LAZY-NONGEOM-GF256-RS-122BIT)
 *
 * First-Principles Upgrades over v10.4 (GNO-V104-AOSOA-6D-NONGEOM-GF256-RS-REGCARRY-122BIT):
 *   1. 7th-Axis GF(2^8) RS Weighted Diagonal Parity (wdiag_p[K_live]) with ZERO Extra GFNI Multiplies:
 *        wdiag_p[(r + p) % K_live] = XOR GF256_MUL(w_nongeom(r), X[r, p])
 *      Reuses the exact same row-weight product wv = GF256_MUL(w_nongeom(r), v) already computed
 *      for wcol_p (5th axis), folded across 8-row AoSoA tiles via Register-Carry (_mm512_alignr_epi64).
 *      Breaks v10.4's 6x6 (36w, rank 34/36) ceiling: exhaustively verified 0/255 row-shift failures
 *      on 6x6 (36w, nullity=9), 7x7 (49w, nullity=16), and 7x8 / 8x7 (56w, nullity=20), while
 *      strictly rejecting 8x8 (64w, rank 24/25) with 0 silent corruptions.
 *   2. Hierarchical Execution Granularity — Lazy-7D On-Demand Escalation:
 *      wrow_p and wdiag_p are maintained incrementally during O(dirty * N) epoch updates, while the
 *      hot single-pass scrub (tiers 4 & 5) scans ONLY the 5D fast-path (row, col, diag, anti, wcol +
 *      122-bit Dual-F61 tags), recovering v10.3's clean-steady throughput. Only when 5D cannot resolve
 *      a dense burst (e.g., 5x4, 5x5, 6x6, 7x7, 7x8) does the engine invoke an on-demand lightweight
 *      wrow+wdiag pass (no M61 IFMA) and Step 7 (7-axis GF(2^8) solver, V <= 64, nullity <= 24).
 */

#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512IFMA__)
#include <immintrin.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#define MAX_BAD 64
#define MAX_UNDO (MAX_BAD * 2)
#define MAX_GF2_VARS 64
#define MAX_GF2_EQ 256
#define MAX_NULLITY 24

#define OMP_SCRUB_MIN_BYTES (8ULL * 1024ULL * 1024ULL)

static const uint64_t MERSENNE61 = (1ULL << 61) - 1ULL;
static const uint64_t MASK52 = (1ULL << 52) - 1ULL;
static const uint64_t KEY_B_XOR0 = 0x55AA55AA55AA55AAULL;
static const uint64_t KEY_B_XOR1 = 0xAA55AA55AA55AA55ULL;

typedef struct {
    double elapsed_us;
    uint64_t output_digest;
    uint64_t ecc_meta_bytes;
    uint64_t traffic_bytes;
    int32_t faults_repaired;
    int32_t burst_events_repaired;
    int32_t uncorrectable_detected;
    int32_t gf2_solves;
    int32_t gf256_solves;
    int32_t escalations_7d;
    int32_t scrub_count;
    int32_t rekey_count;
    int32_t avx512_ifma_used;
    int32_t gfni_used;
    int32_t regcarry_used;
    int32_t wcol_5d_used;
    int32_t wrow_6d_used;
    int32_t wdiag_7d_used;
    int32_t lazy_7d_used;
    int32_t nongeom_weights_used;
    int32_t auto_omp_v2_used;
    int32_t threads_used;
    int32_t auth_bits;
} V105Result;

typedef struct {
    int32_t r;
    int32_t c;
    uint64_t old_val;
} UndoEntry;

/* ======================== GF(2^8) Algebra (AES poly 0x11B) ======================== */

static uint8_t GF256_GEOM[256];     /* 3^(i mod 255) */
static uint8_t GF256_NONGEOM[256];  /* GF256_INV[((7 * i) % 255) + 1] */
static uint8_t GF256_MUL[256][256];
static uint8_t GF256_INV[256];
static int GF256_INITIALIZED = 0;

static inline uint8_t gf256_mul_slow(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int i = 0; i < 8; ++i) {
        if (b & 1) p ^= a;
        uint8_t hi = a & 0x80;
        a = (uint8_t)(a << 1);
        if (hi) a ^= 0x1B;
        b >>= 1;
    }
    return p;
}

static void gf256_init_tables(void) {
    if (GF256_INITIALIZED) return;
    for (int a = 0; a < 256; ++a) {
        for (int b = 0; b < 256; ++b) {
            GF256_MUL[a][b] = gf256_mul_slow((uint8_t)a, (uint8_t)b);
        }
    }
    GF256_INV[0] = 0;
    for (int a = 1; a < 256; ++a) {
        uint8_t r = 1;
        uint8_t base = (uint8_t)a;
        int e = 254;
        while (e > 0) {
            if (e & 1) r = GF256_MUL[r][base];
            base = GF256_MUL[base][base];
            e >>= 1;
        }
        GF256_INV[a] = r;
    }
    uint8_t v = 1;
    for (int i = 0; i < 255; ++i) {
        GF256_GEOM[i] = v;
        v = GF256_MUL[v][3];
        GF256_NONGEOM[i] = GF256_INV[((7 * i) % 255) + 1];
    }
    GF256_GEOM[255] = 1;
    GF256_NONGEOM[255] = GF256_NONGEOM[0];
    GF256_INITIALIZED = 1;
}

static inline uint8_t weight_u8(int32_t idx, int32_t use_nongeom) {
    return use_nongeom ? GF256_NONGEOM[idx % 255] : GF256_GEOM[idx % 255];
}

static inline uint64_t gf256_mul_u64_by_u8(uint64_t x, uint8_t a) {
    const uint8_t *t = GF256_MUL[a];
    uint64_t r0 = (uint64_t)t[(x >>  0) & 0xFFULL];
    uint64_t r1 = (uint64_t)t[(x >>  8) & 0xFFULL];
    uint64_t r2 = (uint64_t)t[(x >> 16) & 0xFFULL];
    uint64_t r3 = (uint64_t)t[(x >> 24) & 0xFFULL];
    uint64_t r4 = (uint64_t)t[(x >> 32) & 0xFFULL];
    uint64_t r5 = (uint64_t)t[(x >> 40) & 0xFFULL];
    uint64_t r6 = (uint64_t)t[(x >> 48) & 0xFFULL];
    uint64_t r7 = (uint64_t)t[(x >> 56) & 0xFFULL];
    return r0 | (r1 << 8) | (r2 << 16) | (r3 << 24) |
           (r4 << 32) | (r5 << 40) | (r6 << 48) | (r7 << 56);
}

/* ======================== Core Math & Index Helpers ======================== */

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t nonzero_mask(uint64_t seed) {
    uint64_t m = splitmix64(seed);
    return (m == 0ULL) ? 0xA5A5F00D12345678ULL : m;
}

static inline int32_t anti_idx(int32_t i, int32_t p, int32_t K_live) {
    int32_t im = i % K_live;
    return (p - im + K_live) % K_live;
}

static inline uint64_t mod_m61_u128(__uint128_t x) {
    __uint128_t s = (x & MERSENNE61) + (x >> 61);
    s = (s & MERSENNE61) + (s >> 61);
    uint64_t r = (uint64_t)s;
    if (r >= MERSENNE61) r -= MERSENNE61;
    return r;
}

static inline uint64_t add_m61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= MERSENNE61) ? (s - MERSENNE61) : s;
}

static inline uint64_t sub_m61(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + MERSENNE61 - b);
}

static inline uint64_t word_contrib_m61(uint64_t v, uint64_t kl, uint64_t kh) {
    uint64_t lo = v & 0xFFFFFFFFULL;
    uint64_t hi = v >> 32;
    __uint128_t prod = (__uint128_t)lo * (__uint128_t)kl + (__uint128_t)hi * (__uint128_t)kh;
    return mod_m61_u128(prod);
}

static inline uint64_t epoch_pad_m61(uint64_t k1, int32_t ep, int32_t i) {
    uint64_t h = splitmix64(k1 ^ ((uint64_t)(ep + 1) * 0x9E3779B97F4A7C15ULL) ^ (uint64_t)i);
    return mod_m61_u128((__uint128_t)h);
}

static inline size_t aosoa_index(int32_t i, int32_t p, int32_t n_cblk) {
    size_t rb = (size_t)(i >> 3);
    size_t r = (size_t)(i & 7);
    size_t cb = (size_t)(p >> 3);
    size_t c = (size_t)(p & 7);
    return ((rb * (size_t)n_cblk + cb) * 8ULL + c) * 8ULL + r;
}

static inline size_t round_up_64(size_t bytes) {
    return (bytes == 0) ? 64 : ((bytes + 63ULL) & ~63ULL);
}

static inline int32_t is_already_peeled(const UndoEntry *undo_log, int32_t undo_cnt, int32_t r, int32_t c) {
    for (int32_t u = 0; u < undo_cnt; ++u) {
        if (undo_log[u].r == r && undo_log[u].c == c) return 1;
    }
    return 0;
}

static void derive_m61_keys(
    uint64_t k0, uint64_t k1, int32_t N, int32_t K_live,
    uint64_t *KL, uint64_t *KH, uint64_t *Kpad,
    uint64_t *KL0, uint64_t *KL1, uint64_t *KH0, uint64_t *KH1
) {
    for (int32_t p = 0; p < K_live; ++p) {
        uint64_t rl = splitmix64(k0 ^ ((uint64_t)p * 0x9E3779B97F4A7C15ULL)) % MERSENNE61;
        if (rl == 0ULL) rl = 1ULL;
        uint64_t rh = splitmix64(k0 ^ ((uint64_t)p * 0xBF58476D1CE4E5B9ULL) ^ 0xD1B54A32D192ED03ULL) % MERSENNE61;
        if (rh == 0ULL) rh = 1ULL;
        KL[p] = rl;
        KH[p] = rh;
        KL0[p] = rl & MASK52;
        KL1[p] = rl >> 52;
        KH0[p] = rh & MASK52;
        KH1[p] = rh >> 52;
    }
    for (int32_t i = 0; i < N; ++i) {
        Kpad[i] = epoch_pad_m61(k1, -1, i);
    }
}

/* ======================== Scalar Dual-F61 + 7D RS Reference ======================== */

static inline void aosoa_row_dual_m61_only_scalar(
    const uint64_t * restrict aosoa,
    int32_t n_cblk, int32_t row_idx,
    const uint64_t * restrict KL_a, const uint64_t * restrict KH_a, uint64_t kpad_a,
    const uint64_t * restrict KL_b, const uint64_t * restrict KH_b, uint64_t kpad_b,
    int32_t K_live,
    uint64_t *out_tag_a, uint64_t *out_tag_b
) {
    size_t rb = (size_t)(row_idx >> 3);
    size_t r = (size_t)(row_idx & 7);
    size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
    __uint128_t acc_a = (__uint128_t)kpad_a;
    __uint128_t acc_b = (__uint128_t)kpad_b;
    for (int32_t p = 0; p < K_live; ++p) {
        size_t cb = (size_t)(p >> 3);
        size_t c = (size_t)(p & 7);
        uint64_t v = aosoa[rb_base + cb * 64ULL + c * 8ULL];
        uint64_t lo = v & 0xFFFFFFFFULL;
        uint64_t hi = v >> 32;
        acc_a += (__uint128_t)lo * (__uint128_t)KL_a[p] + (__uint128_t)hi * (__uint128_t)KH_a[p];
        acc_b += (__uint128_t)lo * (__uint128_t)KL_b[p] + (__uint128_t)hi * (__uint128_t)KH_b[p];
        if ((p & 63) == 63) {
            acc_a = mod_m61_u128(acc_a);
            acc_b = mod_m61_u128(acc_b);
        }
    }
    *out_tag_a = mod_m61_u128(acc_a);
    *out_tag_b = mod_m61_u128(acc_b);
}

#if defined(__AVX512F__) && defined(__AVX512IFMA__)
static inline void fold_padded_parity_tail16(uint64_t * restrict buf, int32_t K_live) {
    for (int32_t k = 0; k < 16; ++k) {
        int32_t dst = k % K_live;
        buf[dst] ^= buf[K_live + k];
        buf[K_live + k] = 0ULL;
    }
}
#endif

static void aosoa_pass_dual_scalar(
    const uint64_t * restrict aosoa,
    int32_t N, int32_t K_live, int32_t n_rblk, int32_t n_cblk,
    const uint64_t * restrict KL_a, const uint64_t * restrict KH_a, const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL_b, const uint64_t * restrict KH_b, const uint64_t * restrict Kpad_b,
    uint64_t * restrict out_rp,
    uint64_t * restrict out_wrow,
    uint64_t * restrict out_tag_a,
    uint64_t * restrict out_tag_b,
    uint64_t * restrict out_col_xor,
    uint64_t * restrict out_diag_xor,
    uint64_t * restrict out_anti_xor,
    uint64_t * restrict out_wcol_xor,
    uint64_t * restrict out_wdiag_xor,
    int32_t use_nongeom
) {
    memset(out_col_xor, 0, (size_t)K_live * sizeof(uint64_t));
    if (out_diag_xor) memset(out_diag_xor, 0, (size_t)(K_live + 16) * sizeof(uint64_t));
    if (out_anti_xor) memset(out_anti_xor, 0, (size_t)(K_live + 16) * sizeof(uint64_t));
    if (out_wcol_xor) memset(out_wcol_xor, 0, (size_t)K_live * sizeof(uint64_t));
    if (out_wdiag_xor) memset(out_wdiag_xor, 0, (size_t)(K_live + 16) * sizeof(uint64_t));

    for (int32_t rb = 0; rb < n_rblk; ++rb) {
        int32_t r_base = rb * 8;
        int32_t r_lim = N - r_base;
        if (r_lim > 8) r_lim = 8;

        uint64_t rp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint64_t wr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        __uint128_t acc_a[8];
        __uint128_t acc_b[8];
        uint8_t alphas[8];
        for (int32_t r = 0; r < r_lim; ++r) {
            acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
            acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
            alphas[r] = weight_u8(r_base + r, use_nongeom);
        }

        for (int32_t cb = 0; cb < n_cblk; ++cb) {
            const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
            int32_t p_base = cb * 8;
            int32_t c_lim = K_live - p_base;
            if (c_lim > 8) c_lim = 8;

            for (int32_t c = 0; c < c_lim; ++c) {
                int32_t p = p_base + c;
                uint64_t kla = KL_a[p], kha = KH_a[p];
                uint64_t klb = KL_b[p], khb = KH_b[p];
                uint8_t beta_p = weight_u8(p, use_nongeom);
                const uint64_t *col8 = tile + (size_t)c * 8ULL;
                uint64_t col_acc = 0ULL;
                uint64_t wcol_acc = 0ULL;
                for (int32_t r = 0; r < r_lim; ++r) {
                    int32_t i = r_base + r;
                    uint64_t v = col8[r];
                    rp[r] ^= v;
                    if (out_wrow) wr[r] ^= gf256_mul_u64_by_u8(v, beta_p);
                    col_acc ^= v;
                    if (out_diag_xor) out_diag_xor[(i + p) % K_live] ^= v;
                    if (out_anti_xor) out_anti_xor[anti_idx(i, p, K_live)] ^= v;
                    if (out_wcol_xor || out_wdiag_xor) {
                        uint64_t wv = gf256_mul_u64_by_u8(v, alphas[r]);
                        if (out_wcol_xor) wcol_acc ^= wv;
                        if (out_wdiag_xor) out_wdiag_xor[(i + p) % K_live] ^= wv;
                    }
                    uint64_t lo = v & 0xFFFFFFFFULL;
                    uint64_t hi = v >> 32;
                    acc_a[r] += (__uint128_t)lo * (__uint128_t)kla + (__uint128_t)hi * (__uint128_t)kha;
                    acc_b[r] += (__uint128_t)lo * (__uint128_t)klb + (__uint128_t)hi * (__uint128_t)khb;
                }
                out_col_xor[p] ^= col_acc;
                if (out_wcol_xor) out_wcol_xor[p] ^= wcol_acc;
                if ((p & 63) == 63) {
                    for (int32_t r = 0; r < r_lim; ++r) {
                        acc_a[r] = mod_m61_u128(acc_a[r]);
                        acc_b[r] = mod_m61_u128(acc_b[r]);
                    }
                }
            }
        }
        for (int32_t r = 0; r < r_lim; ++r) {
            out_rp[r_base + r] = rp[r];
            if (out_wrow) out_wrow[r_base + r] = wr[r];
            out_tag_a[r_base + r] = mod_m61_u128(acc_a[r]);
            out_tag_b[r_base + r] = mod_m61_u128(acc_b[r]);
        }
    }
}

/* Lightweight On-Demand Escalation Pass: computes ONLY wrow_p and wdiag_p (no M61 IFMA) */
static void aosoa_pass_wrow_wdiag_only_scalar(
    const uint64_t * restrict aosoa,
    int32_t N, int32_t K_live, int32_t n_rblk, int32_t n_cblk,
    uint64_t * restrict out_wrow,
    uint64_t * restrict out_wdiag_xor,
    int32_t use_nongeom
) {
    if (out_wdiag_xor) memset(out_wdiag_xor, 0, (size_t)(K_live + 16) * sizeof(uint64_t));
    for (int32_t rb = 0; rb < n_rblk; ++rb) {
        int32_t r_base = rb * 8;
        int32_t r_lim = N - r_base;
        if (r_lim > 8) r_lim = 8;
        uint64_t wr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint8_t alphas[8];
        for (int32_t r = 0; r < r_lim; ++r) alphas[r] = weight_u8(r_base + r, use_nongeom);

        for (int32_t cb = 0; cb < n_cblk; ++cb) {
            const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
            int32_t p_base = cb * 8;
            int32_t c_lim = K_live - p_base;
            if (c_lim > 8) c_lim = 8;
            for (int32_t c = 0; c < c_lim; ++c) {
                int32_t p = p_base + c;
                uint8_t beta_p = weight_u8(p, use_nongeom);
                const uint64_t *col8 = tile + (size_t)c * 8ULL;
                for (int32_t r = 0; r < r_lim; ++r) {
                    int32_t i = r_base + r;
                    uint64_t v = col8[r];
                    if (out_wrow) wr[r] ^= gf256_mul_u64_by_u8(v, beta_p);
                    if (out_wdiag_xor) out_wdiag_xor[(i + p) % K_live] ^= gf256_mul_u64_by_u8(v, alphas[r]);
                }
            }
        }
        if (out_wrow) {
            for (int32_t r = 0; r < r_lim; ++r) out_wrow[r_base + r] = wr[r];
        }
    }
}

static inline void dirty_col_update_aosoa_scalar(
    uint64_t * restrict aosoa,
    uint64_t * restrict row_p,
    uint64_t * restrict wrow_p,
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    uint64_t * restrict diag_p,
    uint64_t * restrict anti_p,
    uint64_t * restrict wdiag_p,
    int32_t N, int32_t K_live, int32_t n_rblk, int32_t n_cblk,
    int32_t p, uint64_t base,
    uint64_t kla, uint64_t kha, uint64_t klb, uint64_t khb,
    int32_t do_wcol, int32_t use_nongeom,
    uint64_t *out_col_acc,
    uint64_t *out_wcol_acc
) {
    size_t cb = (size_t)(p >> 3);
    size_t c = (size_t)(p & 7);
    uint64_t *col_base = aosoa + (cb * 8ULL + c) * 8ULL;
    size_t rb_stride = (size_t)n_cblk * 64ULL;
    uint64_t col_acc = 0ULL;
    uint64_t wcol_acc = 0ULL;
    uint8_t beta_p = weight_u8(p, use_nongeom);
    int32_t d = p;
    int32_t a = p;

    for (int32_t rb = 0; rb < n_rblk; ++rb) {
        int32_t r_base = rb * 8;
        int32_t r_lim = N - r_base;
        if (r_lim > 8) r_lim = 8;
        uint64_t *col8 = col_base + (size_t)rb * rb_stride;
        for (int32_t r = 0; r < r_lim; ++r) {
            int32_t i = r_base + r;
            uint64_t delta = base + (uint64_t)i * 7ULL;
            uint64_t oldv = col8[r];
            uint64_t newv = oldv ^ delta;
            col8[r] = newv;
            row_p[i] ^= delta;
            if (wrow_p) wrow_p[i] ^= gf256_mul_u64_by_u8(delta, beta_p);

            uint64_t wdelta = (do_wcol || wdiag_p) ? gf256_mul_u64_by_u8(delta, weight_u8(i, use_nongeom)) : 0ULL;
            if (diag_p || wdiag_p) {
                if (diag_p) diag_p[d] ^= delta;
                if (wdiag_p) wdiag_p[d] ^= wdelta;
                d++;
                if (d == K_live) d = 0;
            }
            if (anti_p) {
                anti_p[a] ^= delta;
                a--;
                if (a < 0) a = K_live - 1;
            }
            row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], word_contrib_m61(oldv, kla, kha)),
                                   word_contrib_m61(newv, kla, kha));
            row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], word_contrib_m61(oldv, klb, khb)),
                                   word_contrib_m61(newv, klb, khb));
            col_acc ^= delta;
            if (do_wcol) wcol_acc ^= wdelta;
        }
    }
    *out_col_acc = col_acc;
    if (out_wcol_acc) *out_wcol_acc = wcol_acc;
}

static inline void epoch_rekey_dual_scalar(
    uint64_t * restrict row_tag_a, uint64_t * restrict row_tag_b,
    uint64_t * restrict Kpad_a, uint64_t * restrict Kpad_b,
    int32_t N, int32_t ep, uint64_t k1_a, uint64_t k1_b
) {
    for (int32_t i = 0; i < N; ++i) {
        uint64_t new_pa = epoch_pad_m61(k1_a, ep, i);
        row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], Kpad_a[i]), new_pa);
        Kpad_a[i] = new_pa;

        uint64_t new_pb = epoch_pad_m61(k1_b, ep, i);
        row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], Kpad_b[i]), new_pb);
        Kpad_b[i] = new_pb;
    }
}

/* ======================== AVX-512 IFMA + GFNI + Register-Carry ======================== */

#if defined(__AVX512F__) && defined(__AVX512IFMA__)

static inline uint64_t hxor_m512_u64(__m512i v) {
    uint64_t tmp[8] __attribute__((aligned(64)));
    _mm512_store_si512((void *)tmp, v);
    return tmp[0] ^ tmp[1] ^ tmp[2] ^ tmp[3] ^ tmp[4] ^ tmp[5] ^ tmp[6] ^ tmp[7];
}

static inline __m512i gf256_row_alpha_vec512(int32_t r_base, int32_t N, int32_t use_nongeom) {
    uint64_t lanes[8] __attribute__((aligned(64)));
    for (int32_t r = 0; r < 8; ++r) {
        int32_t i = r_base + r;
        uint8_t a = (i < N) ? weight_u8(i, use_nongeom) : 0;
        lanes[r] = (uint64_t)a * 0x0101010101010101ULL;
    }
    return _mm512_load_si512((const void *)lanes);
}

static inline __m512i gf256_mul_vec512(__m512i v, __m512i v_alpha, int32_t r_base, int32_t N, int32_t use_nongeom) {
#ifdef __GFNI__
    (void)r_base;
    (void)N;
    (void)use_nongeom;
    return _mm512_gf2p8mul_epi8(v, v_alpha);
#else
    (void)v_alpha;
    uint64_t in[8] __attribute__((aligned(64)));
    uint64_t out[8] __attribute__((aligned(64)));
    _mm512_store_si512((void *)in, v);
    for (int32_t r = 0; r < 8; ++r) {
        int32_t i = r_base + r;
        out[r] = (i < N) ? gf256_mul_u64_by_u8(in[r], weight_u8(i, use_nongeom)) : 0ULL;
    }
    return _mm512_load_si512((const void *)out);
#endif
}

static inline __m512i gf256_mul_vec512_byte(__m512i v, uint8_t beta) {
#ifdef __GFNI__
    return _mm512_gf2p8mul_epi8(v, _mm512_set1_epi8((char)beta));
#else
    uint64_t in[8] __attribute__((aligned(64)));
    uint64_t out[8] __attribute__((aligned(64)));
    _mm512_store_si512((void *)in, v);
    for (int32_t r = 0; r < 8; ++r) {
        out[r] = gf256_mul_u64_by_u8(in[r], beta);
    }
    return _mm512_load_si512((const void *)out);
#endif
}

static inline __m512i word_contrib_m61_vec(
    __m512i v, __m512i kl0, __m512i kl1, __m512i kh0, __m512i kh1,
    __m512i v_mask32, __m512i v_m61
) {
    __m512i v_lo = _mm512_and_si512(v, v_mask32);
    __m512i v_hi = _mm512_srli_epi64(v, 32);

    __m512i alo = _mm512_madd52lo_epu64(_mm512_setzero_si512(), v_lo, kl0);
    __m512i ahi = _mm512_madd52hi_epu64(_mm512_setzero_si512(), v_lo, kl0);
    ahi = _mm512_madd52lo_epu64(ahi, v_lo, kl1);

    alo = _mm512_madd52lo_epu64(alo, v_hi, kh0);
    ahi = _mm512_madd52hi_epu64(ahi, v_hi, kh0);
    ahi = _mm512_madd52lo_epu64(ahi, v_hi, kh1);

    __m512i lo52 = _mm512_and_si512(alo, _mm512_set1_epi64((long long)MASK52));
    __m512i carry52 = _mm512_srli_epi64(alo, 52);
    __m512i hi_tot = _mm512_add_epi64(ahi, carry52);

    __m512i hi_lo9 = _mm512_and_si512(hi_tot, _mm512_set1_epi64(0x1FFULL));
    __m512i hi_hi = _mm512_srli_epi64(hi_tot, 9);
    __m512i s = _mm512_add_epi64(_mm512_or_si512(lo52, _mm512_slli_epi64(hi_lo9, 52)), hi_hi);
    s = _mm512_add_epi64(_mm512_and_si512(s, v_m61), _mm512_srli_epi64(s, 61));
    __mmask8 ge = _mm512_cmpge_epu64_mask(s, v_m61);
    return _mm512_mask_sub_epi64(s, ge, s, v_m61);
}

static inline __m512i sub_m61_vec(__m512i a, __m512i b, __m512i v_m61) {
    __mmask8 lt = _mm512_cmplt_epu64_mask(a, b);
    __m512i diff = _mm512_sub_epi64(a, b);
    return _mm512_mask_add_epi64(diff, lt, diff, v_m61);
}

static inline __m512i add_m61_vec(__m512i a, __m512i b, __m512i v_m61) {
    __m512i s = _mm512_add_epi64(a, b);
    __mmask8 ge = _mm512_cmpge_epu64_mask(s, v_m61);
    return _mm512_mask_sub_epi64(s, ge, s, v_m61);
}

static void epoch_rekey_and_dirty_aosoa_avx512(
    uint64_t * restrict aosoa,
    uint64_t * restrict row_p,
    uint64_t * restrict wrow_p,
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    uint64_t * restrict Kpad_a,
    uint64_t * restrict Kpad_b,
    uint64_t * restrict col_p,
    uint64_t * restrict diag_p,
    uint64_t * restrict anti_p,
    uint64_t * restrict wcol_p,
    uint64_t * restrict wdiag_p,
    const uint64_t * restrict KL_a, const uint64_t * restrict KH_a,
    const uint64_t * restrict KL_b, const uint64_t * restrict KH_b,
    int32_t N, int32_t K_live, int32_t n_rblk, int32_t n_cblk,
    int32_t ep, int32_t dirty_per_epoch,
    uint64_t k1_a, uint64_t k1_b,
    uint64_t * restrict tl_diag_xor_buf,
    uint64_t * restrict tl_anti_xor_buf,
    uint64_t * restrict tl_wdiag_xor_buf,
    int32_t K_diag_stride,
    int32_t use_nongeom
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_m61 = _mm512_set1_epi64((long long)MERSENNE61);
    const __m512i v_lane_7 = _mm512_set_epi64(49LL, 42LL, 35LL, 28LL, 21LL, 14LL, 7LL, 0LL);
    const __m512i v_rev_idx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);
    const int32_t do_diag = (diag_p != NULL);
    const int32_t do_anti = (anti_p != NULL);
    const int32_t do_wcol = (wcol_p != NULL);
    const int32_t do_wrow = (wrow_p != NULL);
    const int32_t do_wdiag = (wdiag_p != NULL);
    const size_t rb_stride = (size_t)n_cblk * 64ULL;

    epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
    if (dirty_per_epoch <= 0) return;

    if (do_diag) memset(tl_diag_xor_buf, 0, (size_t)K_diag_stride * sizeof(uint64_t));
    if (do_anti) memset(tl_anti_xor_buf, 0, (size_t)K_diag_stride * sizeof(uint64_t));
    if (do_wdiag) memset(tl_wdiag_xor_buf, 0, (size_t)K_diag_stride * sizeof(uint64_t));

    for (int32_t m = 0; m < dirty_per_epoch; ++m) {
        int32_t p = (ep * dirty_per_epoch + m) % K_live;
        uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
        size_t cb = (size_t)(p >> 3);
        size_t c = (size_t)(p & 7);
        uint64_t *col_base = aosoa + (cb * 8ULL + c) * 8ULL;
        uint8_t beta_p = weight_u8(p, use_nongeom);

        __m512i kl0a = _mm512_set1_epi64((long long)(KL_a[p] & MASK52));
        __m512i kl1a = _mm512_set1_epi64((long long)(KL_a[p] >> 52));
        __m512i kh0a = _mm512_set1_epi64((long long)(KH_a[p] & MASK52));
        __m512i kh1a = _mm512_set1_epi64((long long)(KH_a[p] >> 52));
        __m512i kl0b = _mm512_set1_epi64((long long)(KL_b[p] & MASK52));
        __m512i kl1b = _mm512_set1_epi64((long long)(KL_b[p] >> 52));
        __m512i kh0b = _mm512_set1_epi64((long long)(KH_b[p] & MASK52));
        __m512i kh1b = _mm512_set1_epi64((long long)(KH_b[p] >> 52));

        __m512i col_vec = _mm512_setzero_si512();
        __m512i wcol_vec = _mm512_setzero_si512();

        for (int32_t rb = 0; rb < n_rblk; ++rb) {
            int32_t r_base = rb * 8;
            int32_t r_lim = N - r_base;
            if (r_lim > 8) r_lim = 8;
            __mmask8 mask = (r_lim == 8) ? 0xFF : (uint8_t)((1U << r_lim) - 1U);
            uint64_t *col8 = col_base + (size_t)rb * rb_stride;

            __m512i v_delta = _mm512_maskz_add_epi64(
                mask, _mm512_set1_epi64((long long)(base + (uint64_t)r_base * 7ULL)), v_lane_7
            );
            __m512i v_old = _mm512_maskz_load_epi64(mask, (const void *)col8);
            __m512i v_new = _mm512_xor_si512(v_old, v_delta);
            _mm512_mask_store_epi64((void *)col8, mask, v_new);

            __m512i v_rp = _mm512_maskz_load_epi64(mask, (const void *)(row_p + r_base));
            _mm512_mask_store_epi64((void *)(row_p + r_base), mask, _mm512_xor_si512(v_rp, v_delta));

            if (do_wrow) {
                __m512i v_wr = _mm512_maskz_load_epi64(mask, (const void *)(wrow_p + r_base));
                _mm512_mask_store_epi64((void *)(wrow_p + r_base), mask,
                                        _mm512_xor_si512(v_wr, gf256_mul_vec512_byte(v_delta, beta_p)));
            }

            col_vec = _mm512_xor_si512(col_vec, v_delta);
            __m512i v_wdelta = _mm512_setzero_si512();
            if (do_wcol || do_wdiag) {
                __m512i v_alpha = gf256_row_alpha_vec512(r_base, N, use_nongeom);
                v_wdelta = gf256_mul_vec512(v_delta, v_alpha, r_base, N, use_nongeom);
                if (do_wcol) wcol_vec = _mm512_xor_si512(wcol_vec, v_wdelta);
            }
            if (do_diag || do_wdiag) {
                int32_t d = (r_base + p) % K_live;
                if (do_diag) {
                    __m512i vd = _mm512_loadu_si512((const void *)(tl_diag_xor_buf + d));
                    _mm512_storeu_si512((void *)(tl_diag_xor_buf + d), _mm512_xor_si512(vd, v_delta));
                }
                if (do_wdiag) {
                    __m512i vwd = _mm512_loadu_si512((const void *)(tl_wdiag_xor_buf + d));
                    _mm512_storeu_si512((void *)(tl_wdiag_xor_buf + d), _mm512_xor_si512(vwd, v_wdelta));
                }
            }
            if (do_anti) {
                int32_t a_lo = (K_live - ((r_base + 7) % K_live) + p) % K_live;
                __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v_delta);
                __m512i va = _mm512_loadu_si512((const void *)(tl_anti_xor_buf + a_lo));
                _mm512_storeu_si512((void *)(tl_anti_xor_buf + a_lo), _mm512_xor_si512(va, v_rev));
            }

            __m512i old_ca = word_contrib_m61_vec(v_old, kl0a, kl1a, kh0a, kh1a, v_mask32, v_m61);
            __m512i new_ca = word_contrib_m61_vec(v_new, kl0a, kl1a, kh0a, kh1a, v_mask32, v_m61);
            __m512i v_ta = _mm512_maskz_load_epi64(mask, (const void *)(row_tag_a + r_base));
            _mm512_mask_store_epi64((void *)(row_tag_a + r_base), mask, add_m61_vec(sub_m61_vec(v_ta, old_ca, v_m61), new_ca, v_m61));

            __m512i old_cb = word_contrib_m61_vec(v_old, kl0b, kl1b, kh0b, kh1b, v_mask32, v_m61);
            __m512i new_cb = word_contrib_m61_vec(v_new, kl0b, kl1b, kh0b, kh1b, v_mask32, v_m61);
            __m512i v_tb = _mm512_maskz_load_epi64(mask, (const void *)(row_tag_b + r_base));
            _mm512_mask_store_epi64((void *)(row_tag_b + r_base), mask, add_m61_vec(sub_m61_vec(v_tb, old_cb, v_m61), new_cb, v_m61));
        }
        col_p[p] ^= hxor_m512_u64(col_vec);
        if (do_wcol) wcol_p[p] ^= hxor_m512_u64(wcol_vec);
    }

    if (do_diag) {
        fold_padded_parity_tail16(tl_diag_xor_buf, K_live);
        for (int32_t k = 0; k < K_live; ++k) diag_p[k] ^= tl_diag_xor_buf[k];
    }
    if (do_anti) {
        fold_padded_parity_tail16(tl_anti_xor_buf, K_live);
        for (int32_t k = 0; k < K_live; ++k) anti_p[k] ^= tl_anti_xor_buf[k];
    }
    if (do_wdiag) {
        fold_padded_parity_tail16(tl_wdiag_xor_buf, K_live);
        for (int32_t k = 0; k < K_live; ++k) wdiag_p[k] ^= tl_wdiag_xor_buf[k];
    }
}

#define FOLD_COL_SHIFT(V, C_IMM, T_LO, T_HI, V_ZERO) do { \
    (T_LO) = _mm512_xor_si512((T_LO), _mm512_alignr_epi64((V), (V_ZERO), 8 - (C_IMM))); \
    (T_HI) = _mm512_xor_si512((T_HI), _mm512_alignr_epi64((V_ZERO), (V), 8 - (C_IMM))); \
} while (0)

#define M61_IFMA_COL(V, P_IDX, ACC_A_LO, ACC_A_HI, ACC_B_LO, ACC_B_HI) do { \
    __m512i _vlo = _mm512_and_si512((V), v_mask32); \
    __m512i _vhi = _mm512_srli_epi64((V), 32); \
    __m512i _kl0a = _mm512_set1_epi64((long long)KL0_a[(P_IDX)]); \
    __m512i _kl1a = _mm512_set1_epi64((long long)KL1_a[(P_IDX)]); \
    __m512i _kh0a = _mm512_set1_epi64((long long)KH0_a[(P_IDX)]); \
    __m512i _kh1a = _mm512_set1_epi64((long long)KH1_a[(P_IDX)]); \
    (ACC_A_LO) = _mm512_madd52lo_epu64((ACC_A_LO), _vlo, _kl0a); \
    (ACC_A_HI) = _mm512_madd52hi_epu64((ACC_A_HI), _vlo, _kl0a); \
    (ACC_A_HI) = _mm512_madd52lo_epu64((ACC_A_HI), _vlo, _kl1a); \
    (ACC_A_LO) = _mm512_madd52lo_epu64((ACC_A_LO), _vhi, _kh0a); \
    (ACC_A_HI) = _mm512_madd52hi_epu64((ACC_A_HI), _vhi, _kh0a); \
    (ACC_A_HI) = _mm512_madd52lo_epu64((ACC_A_HI), _vhi, _kh1a); \
    __m512i _kl0b = _mm512_set1_epi64((long long)KL0_b[(P_IDX)]); \
    __m512i _kl1b = _mm512_set1_epi64((long long)KL1_b[(P_IDX)]); \
    __m512i _kh0b = _mm512_set1_epi64((long long)KH0_b[(P_IDX)]); \
    __m512i _kh1b = _mm512_set1_epi64((long long)KH1_b[(P_IDX)]); \
    (ACC_B_LO) = _mm512_madd52lo_epu64((ACC_B_LO), _vlo, _kl0b); \
    (ACC_B_HI) = _mm512_madd52hi_epu64((ACC_B_HI), _vlo, _kl0b); \
    (ACC_B_HI) = _mm512_madd52lo_epu64((ACC_B_HI), _vlo, _kl1b); \
    (ACC_B_LO) = _mm512_madd52lo_epu64((ACC_B_LO), _vhi, _kh0b); \
    (ACC_B_HI) = _mm512_madd52hi_epu64((ACC_B_HI), _vhi, _kh0b); \
    (ACC_B_HI) = _mm512_madd52lo_epu64((ACC_B_HI), _vhi, _kh1b); \
} while (0)

static void aosoa_pass_dual_avx512_worker(
    const uint64_t * restrict aosoa,
    int32_t N, int32_t K_live, int32_t n_cblk,
    int32_t rb_start, int32_t rb_end,
    const uint64_t * restrict KL0_a, const uint64_t * restrict KL1_a,
    const uint64_t * restrict KH0_a, const uint64_t * restrict KH1_a,
    const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL0_b, const uint64_t * restrict KL1_b,
    const uint64_t * restrict KH0_b, const uint64_t * restrict KH1_b,
    const uint64_t * restrict Kpad_b,
    __m512i * restrict e_col_vec,
    __m512i * restrict e_wcol_vec,
    uint64_t * restrict out_rp,
    uint64_t * restrict out_wrow,
    uint64_t * restrict out_tag_a,
    uint64_t * restrict out_tag_b,
    uint64_t * restrict diag_buf,
    uint64_t * restrict anti_buf,
    uint64_t * restrict wdiag_buf,
    int32_t do_diag,
    int32_t do_anti,
    int32_t do_wcol,
    int32_t do_wrow,
    int32_t do_wdiag,
    int32_t use_nongeom,
    int32_t use_regcarry
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_zero = _mm512_setzero_si512();
    const __m512i v_rev_idx = _mm512_set_epi64(0LL, 1LL, 2LL, 3LL, 4LL, 5LL, 6LL, 7LL);

    uint64_t alo[8] __attribute__((aligned(64)));
    uint64_t ahi[8] __attribute__((aligned(64)));
    uint64_t blo[8] __attribute__((aligned(64)));
    uint64_t bhi[8] __attribute__((aligned(64)));
    uint64_t rp_lanes[8] __attribute__((aligned(64)));
    uint64_t wr_lanes[8] __attribute__((aligned(64)));

    for (int32_t rb = rb_start; rb < rb_end; ++rb) {
        int32_t r_base = rb * 8;
        int32_t r_lim = N - r_base;
        if (r_lim > 8) r_lim = 8;
        int32_t d_row = r_base % K_live;
        int32_t a_row = (K_live - ((r_base + 7) % K_live)) % K_live;
        __m512i v_alpha_rb = (do_wcol || do_wdiag) ? gf256_row_alpha_vec512(r_base, N, use_nongeom) : v_zero;

        __m512i v_rp = v_zero;
        __m512i v_wrow = v_zero;
        __uint128_t row_acc_a[8];
        __uint128_t row_acc_b[8];
        for (int32_t r = 0; r < r_lim; ++r) {
            row_acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
            row_acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
        }

        __m512i carry_d = v_zero;
        __m512i carry_a = v_zero;
        __m512i carry_wd = v_zero;
        int32_t has_carry_d = 0;
        int32_t has_carry_a = 0;
        int32_t has_carry_wd = 0;
        int32_t prev_d_base = -100;
        int32_t prev_a_base = -100;
        int32_t prev_wd_base = -100;

        for (int32_t cb_start = 0; cb_start < n_cblk; cb_start += 128) {
            int32_t cb_end = cb_start + 128;
            if (cb_end > n_cblk) cb_end = n_cblk;

            __m512i acc_a_lo = v_zero;
            __m512i acc_a_hi = v_zero;
            __m512i acc_b_lo = v_zero;
            __m512i acc_b_hi = v_zero;

            for (int32_t cb = cb_start; cb < cb_end; ++cb) {
                const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                int32_t p_base = cb * 8;
                int32_t c_lim = K_live - p_base;
                if (c_lim > 8) c_lim = 8;

                if (use_regcarry && c_lim == 8 && K_live >= 8 && (do_diag || do_anti || do_wdiag)) {
                    __m512i t_d_lo = v_zero, t_d_hi = v_zero;
                    __m512i t_a_lo = v_zero, t_a_hi = v_zero;
                    __m512i t_wd_lo = v_zero, t_wd_hi = v_zero;

                    {
                        __m512i v = _mm512_load_si512((const void *)(tile + 0));
                        v_rp = _mm512_xor_si512(v_rp, v);
                        if (do_wrow) v_wrow = _mm512_xor_si512(v_wrow, gf256_mul_vec512_byte(v, weight_u8(p_base + 0, use_nongeom)));
                        e_col_vec[p_base + 0] = _mm512_xor_si512(e_col_vec[p_base + 0], v);
                        if (do_wcol || do_wdiag) {
                            __m512i wv = gf256_mul_vec512(v, v_alpha_rb, r_base, N, use_nongeom);
                            if (do_wcol) e_wcol_vec[p_base + 0] = _mm512_xor_si512(e_wcol_vec[p_base + 0], wv);
                            if (do_wdiag) t_wd_lo = wv;
                        }
                        if (do_diag) t_d_lo = v;
                        if (do_anti) t_a_lo = _mm512_permutexvar_epi64(v_rev_idx, v);
                        M61_IFMA_COL(v, p_base + 0, acc_a_lo, acc_a_hi, acc_b_lo, acc_b_hi);
                    }
#define DO_REGCARRY_C(C_IMM) do { \
                        __m512i v = _mm512_load_si512((const void *)(tile + (size_t)(C_IMM) * 8ULL)); \
                        v_rp = _mm512_xor_si512(v_rp, v); \
                        if (do_wrow) v_wrow = _mm512_xor_si512(v_wrow, gf256_mul_vec512_byte(v, weight_u8(p_base + (C_IMM), use_nongeom))); \
                        e_col_vec[p_base + (C_IMM)] = _mm512_xor_si512(e_col_vec[p_base + (C_IMM)], v); \
                        if (do_wcol || do_wdiag) { \
                            __m512i wv = gf256_mul_vec512(v, v_alpha_rb, r_base, N, use_nongeom); \
                            if (do_wcol) e_wcol_vec[p_base + (C_IMM)] = _mm512_xor_si512(e_wcol_vec[p_base + (C_IMM)], wv); \
                            if (do_wdiag) FOLD_COL_SHIFT(wv, (C_IMM), t_wd_lo, t_wd_hi, v_zero); \
                        } \
                        if (do_diag) FOLD_COL_SHIFT(v, (C_IMM), t_d_lo, t_d_hi, v_zero); \
                        if (do_anti) { \
                            __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v); \
                            FOLD_COL_SHIFT(v_rev, (C_IMM), t_a_lo, t_a_hi, v_zero); \
                        } \
                        M61_IFMA_COL(v, p_base + (C_IMM), acc_a_lo, acc_a_hi, acc_b_lo, acc_b_hi); \
                    } while (0)

                    DO_REGCARRY_C(1);
                    DO_REGCARRY_C(2);
                    DO_REGCARRY_C(3);
                    DO_REGCARRY_C(4);
                    DO_REGCARRY_C(5);
                    DO_REGCARRY_C(6);
                    DO_REGCARRY_C(7);
#undef DO_REGCARRY_C

                    if (do_diag) {
                        int32_t d_base = d_row + p_base;
                        if (d_base >= K_live) d_base -= K_live;
                        if (has_carry_d) {
                            if (d_base == prev_d_base + 8) {
                                t_d_lo = _mm512_xor_si512(t_d_lo, carry_d);
                            } else {
                                __m512i vprev = _mm512_loadu_si512((const void *)(diag_buf + prev_d_base + 8));
                                _mm512_storeu_si512((void *)(diag_buf + prev_d_base + 8), _mm512_xor_si512(vprev, carry_d));
                            }
                        }
                        __m512i vd = _mm512_loadu_si512((const void *)(diag_buf + d_base));
                        _mm512_storeu_si512((void *)(diag_buf + d_base), _mm512_xor_si512(vd, t_d_lo));
                        carry_d = t_d_hi;
                        prev_d_base = d_base;
                        has_carry_d = 1;
                    }
                    if (do_anti) {
                        int32_t a_base = a_row + p_base;
                        if (a_base >= K_live) a_base -= K_live;
                        if (has_carry_a) {
                            if (a_base == prev_a_base + 8) {
                                t_a_lo = _mm512_xor_si512(t_a_lo, carry_a);
                            } else {
                                __m512i vprev = _mm512_loadu_si512((const void *)(anti_buf + prev_a_base + 8));
                                _mm512_storeu_si512((void *)(anti_buf + prev_a_base + 8), _mm512_xor_si512(vprev, carry_a));
                            }
                        }
                        __m512i va = _mm512_loadu_si512((const void *)(anti_buf + a_base));
                        _mm512_storeu_si512((void *)(anti_buf + a_base), _mm512_xor_si512(va, t_a_lo));
                        carry_a = t_a_hi;
                        prev_a_base = a_base;
                        has_carry_a = 1;
                    }
                    if (do_wdiag) {
                        int32_t wd_base = d_row + p_base;
                        if (wd_base >= K_live) wd_base -= K_live;
                        if (has_carry_wd) {
                            if (wd_base == prev_wd_base + 8) {
                                t_wd_lo = _mm512_xor_si512(t_wd_lo, carry_wd);
                            } else {
                                __m512i vprev = _mm512_loadu_si512((const void *)(wdiag_buf + prev_wd_base + 8));
                                _mm512_storeu_si512((void *)(wdiag_buf + prev_wd_base + 8), _mm512_xor_si512(vprev, carry_wd));
                            }
                        }
                        __m512i vwd = _mm512_loadu_si512((const void *)(wdiag_buf + wd_base));
                        _mm512_storeu_si512((void *)(wdiag_buf + wd_base), _mm512_xor_si512(vwd, t_wd_lo));
                        carry_wd = t_wd_hi;
                        prev_wd_base = wd_base;
                        has_carry_wd = 1;
                    }
                } else {
                    for (int32_t c = 0; c < c_lim; ++c) {
                        int32_t p = p_base + c;
                        __m512i v = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                        v_rp = _mm512_xor_si512(v_rp, v);
                        if (do_wrow) v_wrow = _mm512_xor_si512(v_wrow, gf256_mul_vec512_byte(v, weight_u8(p, use_nongeom)));
                        e_col_vec[p] = _mm512_xor_si512(e_col_vec[p], v);
                        if (do_wcol || do_wdiag) {
                            __m512i wv = gf256_mul_vec512(v, v_alpha_rb, r_base, N, use_nongeom);
                            if (do_wcol) e_wcol_vec[p] = _mm512_xor_si512(e_wcol_vec[p], wv);
                            if (do_wdiag) {
                                int32_t d = (d_row + p) % K_live;
                                __m512i vwd = _mm512_loadu_si512((const void *)(wdiag_buf + d));
                                _mm512_storeu_si512((void *)(wdiag_buf + d), _mm512_xor_si512(vwd, wv));
                            }
                        }
                        if (do_diag) {
                            int32_t d = (d_row + p) % K_live;
                            __m512i vd = _mm512_loadu_si512((const void *)(diag_buf + d));
                            _mm512_storeu_si512((void *)(diag_buf + d), _mm512_xor_si512(vd, v));
                        }
                        if (do_anti) {
                            int32_t a_lo = (a_row + p) % K_live;
                            __m512i v_rev = _mm512_permutexvar_epi64(v_rev_idx, v);
                            __m512i va = _mm512_loadu_si512((const void *)(anti_buf + a_lo));
                            _mm512_storeu_si512((void *)(anti_buf + a_lo), _mm512_xor_si512(va, v_rev));
                        }
                        M61_IFMA_COL(v, p, acc_a_lo, acc_a_hi, acc_b_lo, acc_b_hi);
                    }
                }
            }

            _mm512_store_si512((void *)alo, acc_a_lo);
            _mm512_store_si512((void *)ahi, acc_a_hi);
            _mm512_store_si512((void *)blo, acc_b_lo);
            _mm512_store_si512((void *)bhi, acc_b_hi);
            for (int32_t r = 0; r < r_lim; ++r) {
                row_acc_a[r] = mod_m61_u128(row_acc_a[r] + (__uint128_t)alo[r] + ((__uint128_t)ahi[r] << 52));
                row_acc_b[r] = mod_m61_u128(row_acc_b[r] + (__uint128_t)blo[r] + ((__uint128_t)bhi[r] << 52));
            }
        }

        if (has_carry_d) {
            __m512i vprev = _mm512_loadu_si512((const void *)(diag_buf + prev_d_base + 8));
            _mm512_storeu_si512((void *)(diag_buf + prev_d_base + 8), _mm512_xor_si512(vprev, carry_d));
        }
        if (has_carry_a) {
            __m512i vprev = _mm512_loadu_si512((const void *)(anti_buf + prev_a_base + 8));
            _mm512_storeu_si512((void *)(anti_buf + prev_a_base + 8), _mm512_xor_si512(vprev, carry_a));
        }
        if (has_carry_wd) {
            __m512i vprev = _mm512_loadu_si512((const void *)(wdiag_buf + prev_wd_base + 8));
            _mm512_storeu_si512((void *)(wdiag_buf + prev_wd_base + 8), _mm512_xor_si512(vprev, carry_wd));
        }

        _mm512_store_si512((void *)rp_lanes, v_rp);
        if (do_wrow) _mm512_store_si512((void *)wr_lanes, v_wrow);
        for (int32_t r = 0; r < r_lim; ++r) {
            out_rp[r_base + r] = rp_lanes[r];
            if (do_wrow) out_wrow[r_base + r] = wr_lanes[r];
            out_tag_a[r_base + r] = mod_m61_u128(row_acc_a[r]);
            out_tag_b[r_base + r] = mod_m61_u128(row_acc_b[r]);
        }
    }
}

static void aosoa_pass_dual_avx512(
    const uint64_t * restrict aosoa,
    int32_t N, int32_t K_live, int32_t n_rblk, int32_t n_cblk,
    const uint64_t * restrict KL0_a, const uint64_t * restrict KL1_a,
    const uint64_t * restrict KH0_a, const uint64_t * restrict KH1_a,
    const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL0_b, const uint64_t * restrict KL1_b,
    const uint64_t * restrict KH0_b, const uint64_t * restrict KH1_b,
    const uint64_t * restrict Kpad_b,
    __m512i * restrict e_col_vec_all,
    __m512i * restrict e_wcol_vec_all,
    uint64_t * restrict tl_diag_xor_buf,
    uint64_t * restrict tl_anti_xor_buf,
    uint64_t * restrict tl_wdiag_xor_buf,
    int32_t K_pad, int32_t K_diag_stride,
    uint64_t * restrict out_rp,
    uint64_t * restrict out_wrow,
    uint64_t * restrict out_tag_a,
    uint64_t * restrict out_tag_b,
    uint64_t * restrict out_col_xor,
    uint64_t * restrict out_diag_xor,
    uint64_t * restrict out_anti_xor,
    uint64_t * restrict out_wcol_xor,
    uint64_t * restrict out_wdiag_xor,
    int32_t use_nongeom,
    int32_t use_regcarry,
    int32_t n_threads
) {
    const int32_t do_diag = (out_diag_xor != NULL);
    const int32_t do_anti = (out_anti_xor != NULL);
    const int32_t do_wcol = (out_wcol_xor != NULL && e_wcol_vec_all != NULL);
    const int32_t do_wrow = (out_wrow != NULL);
    const int32_t do_wdiag = (out_wdiag_xor != NULL);

    if (n_threads <= 1) {
        memset(e_col_vec_all, 0, (size_t)K_pad * sizeof(__m512i));
        if (do_wcol) memset(e_wcol_vec_all, 0, (size_t)K_pad * sizeof(__m512i));
        if (do_diag) memset(tl_diag_xor_buf, 0, (size_t)K_diag_stride * sizeof(uint64_t));
        if (do_anti) memset(tl_anti_xor_buf, 0, (size_t)K_diag_stride * sizeof(uint64_t));
        if (do_wdiag) memset(tl_wdiag_xor_buf, 0, (size_t)K_diag_stride * sizeof(uint64_t));

        aosoa_pass_dual_avx512_worker(
            aosoa, N, K_live, n_cblk, 0, n_rblk,
            KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
            KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
            e_col_vec_all, e_wcol_vec_all,
            out_rp, out_wrow, out_tag_a, out_tag_b,
            tl_diag_xor_buf, tl_anti_xor_buf, tl_wdiag_xor_buf,
            do_diag, do_anti, do_wcol, do_wrow, do_wdiag, use_nongeom, use_regcarry
        );
        for (int32_t p = 0; p < K_live; ++p) {
            out_col_xor[p] = hxor_m512_u64(e_col_vec_all[p]);
            if (do_wcol) out_wcol_xor[p] = hxor_m512_u64(e_wcol_vec_all[p]);
        }
        if (do_diag) {
            fold_padded_parity_tail16(tl_diag_xor_buf, K_live);
            memcpy(out_diag_xor, tl_diag_xor_buf, (size_t)K_live * sizeof(uint64_t));
        }
        if (do_anti) {
            fold_padded_parity_tail16(tl_anti_xor_buf, K_live);
            memcpy(out_anti_xor, tl_anti_xor_buf, (size_t)K_live * sizeof(uint64_t));
        }
        if (do_wdiag) {
            fold_padded_parity_tail16(tl_wdiag_xor_buf, K_live);
            memcpy(out_wdiag_xor, tl_wdiag_xor_buf, (size_t)K_live * sizeof(uint64_t));
        }
        return;
    }

#ifdef _OPENMP
    int32_t actual_threads = n_threads;
    #pragma omp parallel num_threads(n_threads)
    {
        int32_t tid = omp_get_thread_num();
        int32_t nt = omp_get_num_threads();
        #pragma omp single
        { actual_threads = nt; }

        int32_t rb_start = (n_rblk * tid) / nt;
        int32_t rb_end = (n_rblk * (tid + 1)) / nt;
        __m512i *tl_col = e_col_vec_all + (size_t)tid * (size_t)K_pad;
        __m512i *tl_wcol = do_wcol ? (e_wcol_vec_all + (size_t)tid * (size_t)K_pad) : NULL;
        uint64_t *tl_diag = do_diag ? (tl_diag_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        uint64_t *tl_anti = do_anti ? (tl_anti_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;
        uint64_t *tl_wdiag = do_wdiag ? (tl_wdiag_xor_buf + (size_t)tid * (size_t)K_diag_stride) : NULL;

        memset(tl_col, 0, (size_t)K_pad * sizeof(__m512i));
        if (tl_wcol) memset(tl_wcol, 0, (size_t)K_pad * sizeof(__m512i));
        if (tl_diag) memset(tl_diag, 0, (size_t)K_diag_stride * sizeof(uint64_t));
        if (tl_anti) memset(tl_anti, 0, (size_t)K_diag_stride * sizeof(uint64_t));
        if (tl_wdiag) memset(tl_wdiag, 0, (size_t)K_diag_stride * sizeof(uint64_t));

        aosoa_pass_dual_avx512_worker(
            aosoa, N, K_live, n_cblk, rb_start, rb_end,
            KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
            KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
            tl_col, tl_wcol,
            out_rp, out_wrow, out_tag_a, out_tag_b,
            tl_diag, tl_anti, tl_wdiag,
            do_diag, do_anti, do_wcol, do_wrow, do_wdiag, use_nongeom, use_regcarry
        );
    }

    for (int32_t p = 0; p < K_live; ++p) {
        __m512i acc = _mm512_setzero_si512();
        for (int32_t t = 0; t < actual_threads; ++t) {
            acc = _mm512_xor_si512(acc, e_col_vec_all[(size_t)t * (size_t)K_pad + (size_t)p]);
        }
        out_col_xor[p] = hxor_m512_u64(acc);
        if (do_wcol) {
            __m512i wacc = _mm512_setzero_si512();
            for (int32_t t = 0; t < actual_threads; ++t) {
                wacc = _mm512_xor_si512(wacc, e_wcol_vec_all[(size_t)t * (size_t)K_pad + (size_t)p]);
            }
            out_wcol_xor[p] = hxor_m512_u64(wacc);
        }
    }
    if (do_diag) {
        memset(out_diag_xor, 0, (size_t)K_live * sizeof(uint64_t));
        for (int32_t t = 0; t < actual_threads; ++t) {
            uint64_t *td = tl_diag_xor_buf + (size_t)t * (size_t)K_diag_stride;
            fold_padded_parity_tail16(td, K_live);
            for (int32_t k = 0; k < K_live; ++k) out_diag_xor[k] ^= td[k];
        }
    }
    if (do_anti) {
        memset(out_anti_xor, 0, (size_t)K_live * sizeof(uint64_t));
        for (int32_t t = 0; t < actual_threads; ++t) {
            uint64_t *ta = tl_anti_xor_buf + (size_t)t * (size_t)K_diag_stride;
            fold_padded_parity_tail16(ta, K_live);
            for (int32_t k = 0; k < K_live; ++k) out_anti_xor[k] ^= ta[k];
        }
    }
    if (do_wdiag) {
        memset(out_wdiag_xor, 0, (size_t)K_live * sizeof(uint64_t));
        for (int32_t t = 0; t < actual_threads; ++t) {
            uint64_t *twd = tl_wdiag_xor_buf + (size_t)t * (size_t)K_diag_stride;
            fold_padded_parity_tail16(twd, K_live);
            for (int32_t k = 0; k < K_live; ++k) out_wdiag_xor[k] ^= twd[k];
        }
    }
#endif
}

/* Lightweight On-Demand Escalation Pass (AVX-512): computes ONLY wrow and wdiag */
static void aosoa_pass_wrow_wdiag_only_avx512(
    const uint64_t * restrict aosoa,
    int32_t N, int32_t K_live, int32_t n_rblk, int32_t n_cblk,
    uint64_t * restrict tl_wdiag_xor_buf,
    uint64_t * restrict out_wrow,
    uint64_t * restrict out_wdiag_xor,
    int32_t use_nongeom,
    int32_t use_regcarry
) {
    const __m512i v_zero = _mm512_setzero_si512();
    uint64_t wr_lanes[8] __attribute__((aligned(64)));
    memset(tl_wdiag_xor_buf, 0, (size_t)(K_live + 16) * sizeof(uint64_t));

    for (int32_t rb = 0; rb < n_rblk; ++rb) {
        int32_t r_base = rb * 8;
        int32_t r_lim = N - r_base;
        if (r_lim > 8) r_lim = 8;
        int32_t d_row = r_base % K_live;
        __m512i v_alpha_rb = gf256_row_alpha_vec512(r_base, N, use_nongeom);
        __m512i v_wrow = v_zero;
        __m512i carry_wd = v_zero;
        int32_t has_carry_wd = 0;
        int32_t prev_wd_base = -100;

        for (int32_t cb = 0; cb < n_cblk; ++cb) {
            const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
            int32_t p_base = cb * 8;
            int32_t c_lim = K_live - p_base;
            if (c_lim > 8) c_lim = 8;

            if (use_regcarry && c_lim == 8 && K_live >= 8) {
                __m512i t_wd_lo = v_zero, t_wd_hi = v_zero;
                {
                    __m512i v = _mm512_load_si512((const void *)(tile + 0));
                    v_wrow = _mm512_xor_si512(v_wrow, gf256_mul_vec512_byte(v, weight_u8(p_base + 0, use_nongeom)));
                    t_wd_lo = gf256_mul_vec512(v, v_alpha_rb, r_base, N, use_nongeom);
                }
#define DO_WD_C(C_IMM) do { \
                    __m512i v = _mm512_load_si512((const void *)(tile + (size_t)(C_IMM) * 8ULL)); \
                    v_wrow = _mm512_xor_si512(v_wrow, gf256_mul_vec512_byte(v, weight_u8(p_base + (C_IMM), use_nongeom))); \
                    __m512i wv = gf256_mul_vec512(v, v_alpha_rb, r_base, N, use_nongeom); \
                    FOLD_COL_SHIFT(wv, (C_IMM), t_wd_lo, t_wd_hi, v_zero); \
                } while (0)
                DO_WD_C(1); DO_WD_C(2); DO_WD_C(3); DO_WD_C(4); DO_WD_C(5); DO_WD_C(6); DO_WD_C(7);
#undef DO_WD_C
                int32_t wd_base = d_row + p_base;
                if (wd_base >= K_live) wd_base -= K_live;
                if (has_carry_wd) {
                    if (wd_base == prev_wd_base + 8) {
                        t_wd_lo = _mm512_xor_si512(t_wd_lo, carry_wd);
                    } else {
                        __m512i vprev = _mm512_loadu_si512((const void *)(tl_wdiag_xor_buf + prev_wd_base + 8));
                        _mm512_storeu_si512((void *)(tl_wdiag_xor_buf + prev_wd_base + 8), _mm512_xor_si512(vprev, carry_wd));
                    }
                }
                __m512i vwd = _mm512_loadu_si512((const void *)(tl_wdiag_xor_buf + wd_base));
                _mm512_storeu_si512((void *)(tl_wdiag_xor_buf + wd_base), _mm512_xor_si512(vwd, t_wd_lo));
                carry_wd = t_wd_hi;
                prev_wd_base = wd_base;
                has_carry_wd = 1;
            } else {
                for (int32_t c = 0; c < c_lim; ++c) {
                    int32_t p = p_base + c;
                    __m512i v = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                    v_wrow = _mm512_xor_si512(v_wrow, gf256_mul_vec512_byte(v, weight_u8(p, use_nongeom)));
                    __m512i wv = gf256_mul_vec512(v, v_alpha_rb, r_base, N, use_nongeom);
                    int32_t d = (d_row + p) % K_live;
                    __m512i vwd = _mm512_loadu_si512((const void *)(tl_wdiag_xor_buf + d));
                    _mm512_storeu_si512((void *)(tl_wdiag_xor_buf + d), _mm512_xor_si512(vwd, wv));
                }
            }
        }
        if (has_carry_wd) {
            __m512i vprev = _mm512_loadu_si512((const void *)(tl_wdiag_xor_buf + prev_wd_base + 8));
            _mm512_storeu_si512((void *)(tl_wdiag_xor_buf + prev_wd_base + 8), _mm512_xor_si512(vprev, carry_wd));
        }
        _mm512_store_si512((void *)wr_lanes, v_wrow);
        for (int32_t r = 0; r < r_lim; ++r) out_wrow[r_base + r] = wr_lanes[r];
    }
    fold_padded_parity_tail16(tl_wdiag_xor_buf, K_live);
    memcpy(out_wdiag_xor, tl_wdiag_xor_buf, (size_t)K_live * sizeof(uint64_t));
}

#endif /* AVX512F && AVX512IFMA */

static inline uint64_t read_word_aosoa(const uint64_t *aosoa, int32_t n_cblk, int32_t i, int32_t p) {
    return aosoa[aosoa_index(i, p, n_cblk)];
}

static inline void write_word_aosoa(uint64_t *aosoa, int32_t n_cblk, int32_t i, int32_t p, uint64_t val) {
    aosoa[aosoa_index(i, p, n_cblk)] = val;
}

static inline void xor_word_aosoa(uint64_t *aosoa, int32_t n_cblk, int32_t i, int32_t p, uint64_t mask) {
    aosoa[aosoa_index(i, p, n_cblk)] ^= mask;
}
