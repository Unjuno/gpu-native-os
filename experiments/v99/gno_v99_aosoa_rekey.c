/*
 * GPU-Native OS v9.9 (GNO-TILED-AOSOA-EPOCH-REKEY-122BIT)
 * 8x8 Tiled-AoSoA Zero-Gather / Zero-Transpose AVX-512 IFMA 122-Bit Dual MAC
 * & O(N) Zero-State-Read Homomorphic Per-Epoch Nonce Rotation (Epoch Re-Keying)
 * with Reactive Adaptive_S8_S1 Scrubbing.
 *
 * Two First-Principles Breakthroughs over v9.8:
 *   1. 8x8 Tiled-AoSoA Memory Layout:
 *      - Pads N_pad = ((N + 7) / 8) * 8 and K_pad = ((K_live + 7) / 8) * 8.
 *      - Tile (rb, cb) holds 8 columns c in 0..7, each holding 8 contiguous
 *        rows r in 0..7 in a single 64-byte aligned __m512i cache line:
 *          aosoa[(((size_t)rb * n_cblk + cb) * 8 + c) * 8 + r].
 *      - Eliminates strided 8-row gather/scatter in dirty-column updates
 *        (8x fewer cache lines touched per dirty column; single aligned
 *        _mm512_load_si512 / _mm512_store_si512 per 8 rows).
 *      - Zero-transpose single-pass AoSoA scrub keeps all 8 rows in 512-bit
 *        SIMD registers simultaneously and accumulates column XOR into
 *        e_col_vec[p] with zero inner-loop horizontal reductions.
 *      - Unused padded lanes (i >= N or p >= K_live) are strictly zeroed and
 *        masked so arbitrary N % 8 != 0 and K_live % 8 != 0 are 100% bit-exact
 *        with row-major.
 *   2. O(N) Zero-State-Read Homomorphic Per-Epoch Nonce Rotation:
 *      - Derives per-epoch pads Kpad_a(ep, i) and Kpad_b(ep, i) via SplitMix64.
 *      - Rotates row_tag_a[i] and row_tag_b[i] in 8-row AVX-512 SIMD at the
 *        start of each epoch with ZERO reads of state, defeating stale-epoch
 *        row+tag rollback/replay attacks (fault_mode = 7) that bypass static-pad
 *        122-bit MACs.
 *
 * Compiles with:
 *   gcc -O3 -march=native -Wall -Wextra -Werror -shared -fPIC \
 *       experiments/v99/gno_v99_aosoa_rekey.c -o experiments/v99/libgno_v99.so
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __AVX512IFMA__
#include <immintrin.h>
#endif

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
    int32_t uncorrectable_detected;
    int32_t scrub_count;
    int32_t rekey_count;
    int32_t avx512_ifma_used;
    int32_t aosoa_used;
    int32_t rekey_used;
    int32_t auth_bits;
} AoSoARekeyResult;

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

static inline uint64_t mod_m61_u128(__uint128_t x) {
    uint64_t lo = (uint64_t)(x & MERSENNE61);
    uint64_t hi = (uint64_t)(x >> 61);
    uint64_t s = lo + hi;
    s = (s & MERSENNE61) + (s >> 61);
    return (s >= MERSENNE61) ? (s - MERSENNE61) : s;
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
    __uint128_t acc = (__uint128_t)lo * (__uint128_t)kl + (__uint128_t)hi * (__uint128_t)kh;
    return mod_m61_u128(acc);
}

static inline uint64_t epoch_pad_m61(uint64_t k1, int32_t ep, int32_t i) {
    uint64_t pad = splitmix64(k1 ^ ((uint64_t)(ep + 1) << 32) ^ (uint64_t)(i + 1)) & MERSENNE61;
    return (pad >= MERSENNE61) ? 0ULL : pad;
}

static inline size_t aosoa_index(int32_t i, int32_t p, int32_t n_cblk) {
    size_t rb = (size_t)(i >> 3);
    size_t r = (size_t)(i & 7);
    size_t cb = (size_t)(p >> 3);
    size_t c = (size_t)(p & 7);
    return (((rb * (size_t)n_cblk + cb) * 8ULL + c) * 8ULL) + r;
}

static inline size_t round_up_64(size_t bytes) {
    return ((bytes + 63ULL) / 64ULL) * 64ULL;
}

static void derive_m61_keys(
    uint64_t k0,
    uint64_t k1,
    int32_t N,
    int32_t K_live,
    uint64_t *KL,
    uint64_t *KH,
    uint64_t *Kpad,
    uint64_t *KL0,
    uint64_t *KL1,
    uint64_t *KH0,
    uint64_t *KH1
) {
    for (int32_t p = 0; p < K_live; ++p) {
        uint64_t kl = splitmix64(k0 ^ ((uint64_t)p * 2ULL + 1ULL)) & MERSENNE61;
        uint64_t kh = splitmix64(k0 ^ ((uint64_t)p * 2ULL + 2ULL)) & MERSENNE61;
        KL[p] = (kl == 0ULL || kl == MERSENNE61) ? 1ULL : kl;
        KH[p] = (kh == 0ULL || kh == MERSENNE61) ? 3ULL : kh;
        if (KL0) {
            KL0[p] = KL[p] & MASK52;
            KL1[p] = KL[p] >> 52;
            KH0[p] = KH[p] & MASK52;
            KH1[p] = KH[p] >> 52;
        }
    }
    for (int32_t i = 0; i < N; ++i) {
        uint64_t pad = splitmix64(k1 ^ (uint64_t)(i + 1)) & MERSENNE61;
        Kpad[i] = (pad >= MERSENNE61) ? 0ULL : pad;
    }
}

/* ======================== Scalar Helpers ======================== */

static inline uint64_t row_m61_only_scalar(
    const uint64_t * restrict row,
    const uint64_t * restrict KL,
    const uint64_t * restrict KH,
    uint64_t kpad,
    int32_t K_live
) {
    __uint128_t acc = (__uint128_t)kpad;
    for (int32_t p = 0; p < K_live; ++p) {
        uint64_t v = row[p];
        acc += (__uint128_t)(v & 0xFFFFFFFFULL) * (__uint128_t)KL[p] +
               (__uint128_t)(v >> 32) * (__uint128_t)KH[p];
        if ((p & 63) == 63) acc = mod_m61_u128(acc);
    }
    return mod_m61_u128(acc);
}

static inline void row_xor_and_dual_m61_scalar(
    const uint64_t * restrict row,
    uint64_t * restrict col_xor,
    const uint64_t * restrict KL_a,
    const uint64_t * restrict KH_a,
    uint64_t kpad_a,
    const uint64_t * restrict KL_b,
    const uint64_t * restrict KH_b,
    uint64_t kpad_b,
    int32_t K_live,
    uint64_t *out_rp,
    uint64_t *out_tag_a,
    uint64_t *out_tag_b
) {
    uint64_t rp = 0ULL;
    __uint128_t acc_a = (__uint128_t)kpad_a;
    __uint128_t acc_b = (__uint128_t)kpad_b;
    for (int32_t p = 0; p < K_live; ++p) {
        uint64_t v = row[p];
        rp ^= v;
        col_xor[p] ^= v;
        uint64_t lo = v & 0xFFFFFFFFULL;
        uint64_t hi = v >> 32;
        acc_a += (__uint128_t)lo * (__uint128_t)KL_a[p] + (__uint128_t)hi * (__uint128_t)KH_a[p];
        acc_b += (__uint128_t)lo * (__uint128_t)KL_b[p] + (__uint128_t)hi * (__uint128_t)KH_b[p];
        if ((p & 63) == 63) {
            acc_a = mod_m61_u128(acc_a);
            acc_b = mod_m61_u128(acc_b);
        }
    }
    *out_rp = rp;
    *out_tag_a = mod_m61_u128(acc_a);
    *out_tag_b = mod_m61_u128(acc_b);
}

static inline void row_dual_m61_only_scalar(
    const uint64_t * restrict row,
    const uint64_t * restrict KL_a,
    const uint64_t * restrict KH_a,
    uint64_t kpad_a,
    const uint64_t * restrict KL_b,
    const uint64_t * restrict KH_b,
    uint64_t kpad_b,
    int32_t K_live,
    uint64_t *out_tag_a,
    uint64_t *out_tag_b
) {
    __uint128_t acc_a = (__uint128_t)kpad_a;
    __uint128_t acc_b = (__uint128_t)kpad_b;
    for (int32_t p = 0; p < K_live; ++p) {
        uint64_t v = row[p];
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

/* AoSoA scalar single-row Lane-A MAC (used for fault_mode = 6 white-box forge) */
static inline uint64_t aosoa_row_m61_only_scalar(
    const uint64_t * restrict aosoa,
    int32_t n_cblk,
    int32_t row_idx,
    const uint64_t * restrict KL,
    const uint64_t * restrict KH,
    uint64_t kpad,
    int32_t K_live
) {
    size_t rb = (size_t)(row_idx >> 3);
    size_t r = (size_t)(row_idx & 7);
    size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
    __uint128_t acc = (__uint128_t)kpad;
    for (int32_t p = 0; p < K_live; ++p) {
        size_t cb = (size_t)(p >> 3);
        size_t c = (size_t)(p & 7);
        uint64_t v = aosoa[rb_base + cb * 64ULL + c * 8ULL];
        acc += (__uint128_t)(v & 0xFFFFFFFFULL) * (__uint128_t)KL[p] +
               (__uint128_t)(v >> 32) * (__uint128_t)KH[p];
        if ((p & 63) == 63) acc = mod_m61_u128(acc);
    }
    return mod_m61_u128(acc);
}

/* AoSoA scalar single-row dual MAC (used for single-word repair verification) */
static inline void aosoa_row_dual_m61_only_scalar(
    const uint64_t * restrict aosoa,
    int32_t n_cblk,
    int32_t row_idx,
    const uint64_t * restrict KL_a,
    const uint64_t * restrict KH_a,
    uint64_t kpad_a,
    const uint64_t * restrict KL_b,
    const uint64_t * restrict KH_b,
    uint64_t kpad_b,
    int32_t K_live,
    uint64_t *out_tag_a,
    uint64_t *out_tag_b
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

/* AoSoA scalar full-pass (init or scrub) */
static void aosoa_pass_dual_scalar(
    const uint64_t * restrict aosoa,
    int32_t N,
    int32_t K_live,
    int32_t n_rblk,
    int32_t n_cblk,
    const uint64_t * restrict KL_a,
    const uint64_t * restrict KH_a,
    const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL_b,
    const uint64_t * restrict KH_b,
    const uint64_t * restrict Kpad_b,
    uint64_t * restrict out_rp,
    uint64_t * restrict out_tag_a,
    uint64_t * restrict out_tag_b,
    uint64_t * restrict out_col_xor
) {
    memset(out_col_xor, 0, (size_t)K_live * sizeof(uint64_t));
    for (int32_t rb = 0; rb < n_rblk; ++rb) {
        int32_t r_base = rb * 8;
        int32_t r_lim = N - r_base;
        if (r_lim > 8) r_lim = 8;

        uint64_t rp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        __uint128_t acc_a[8];
        __uint128_t acc_b[8];
        for (int32_t r = 0; r < r_lim; ++r) {
            acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
            acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
        }

        for (int32_t cb = 0; cb < n_cblk; ++cb) {
            const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
            int32_t p_base = cb * 8;
            int32_t c_lim = K_live - p_base;
            if (c_lim > 8) c_lim = 8;
            for (int32_t c = 0; c < c_lim; ++c) {
                int32_t p = p_base + c;
                const uint64_t *col8 = tile + (size_t)c * 8ULL;
                uint64_t kla = KL_a[p], kha = KH_a[p];
                uint64_t klb = KL_b[p], khb = KH_b[p];
                uint64_t cx = out_col_xor[p];
                for (int32_t r = 0; r < r_lim; ++r) {
                    uint64_t v = col8[r];
                    rp[r] ^= v;
                    cx ^= v;
                    uint64_t lo = v & 0xFFFFFFFFULL;
                    uint64_t hi = v >> 32;
                    acc_a[r] += (__uint128_t)lo * (__uint128_t)kla + (__uint128_t)hi * (__uint128_t)kha;
                    acc_b[r] += (__uint128_t)lo * (__uint128_t)klb + (__uint128_t)hi * (__uint128_t)khb;
                }
                out_col_xor[p] = cx;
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
            out_tag_a[r_base + r] = mod_m61_u128(acc_a[r]);
            out_tag_b[r_base + r] = mod_m61_u128(acc_b[r]);
        }
    }
}

/* AoSoA scalar dirty-column update */
static inline uint64_t dirty_col_update_aosoa_scalar(
    uint64_t * restrict aosoa,
    uint64_t * restrict row_p,
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    int32_t N,
    int32_t n_rblk,
    int32_t n_cblk,
    int32_t p,
    uint64_t base,
    uint64_t kla,
    uint64_t kha,
    uint64_t klb,
    uint64_t khb
) {
    size_t cb = (size_t)(p >> 3);
    size_t c = (size_t)(p & 7);
    uint64_t *col_base = aosoa + (cb * 8ULL + c) * 8ULL;
    size_t rb_stride = (size_t)n_cblk * 64ULL;
    uint64_t col_acc = 0ULL;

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
            row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], word_contrib_m61(oldv, kla, kha)),
                                   word_contrib_m61(newv, kla, kha));
            row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], word_contrib_m61(oldv, klb, khb)),
                                   word_contrib_m61(newv, klb, khb));
            col_acc ^= delta;
        }
    }
    return col_acc;
}

/* Scalar O(N) zero-state-read homomorphic per-epoch nonce rotation */
static inline void epoch_rekey_dual_scalar(
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    uint64_t * restrict Kpad_a,
    uint64_t * restrict Kpad_b,
    int32_t N,
    int32_t ep,
    uint64_t k1_a,
    uint64_t k1_b
) {
    for (int32_t i = 0; i < N; ++i) {
        uint64_t new_a = epoch_pad_m61(k1_a, ep, i);
        uint64_t new_b = epoch_pad_m61(k1_b, ep, i);
        row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], Kpad_a[i]), new_a);
        row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], Kpad_b[i]), new_b);
        Kpad_a[i] = new_a;
        Kpad_b[i] = new_b;
    }
}

/* ======================== AVX-512 IFMA Kernels ======================== */

#ifdef __AVX512IFMA__
static inline __uint128_t hsum_m512_u64(__m512i v) {
    uint64_t lanes[8] __attribute__((aligned(64)));
    _mm512_store_si512((void *)lanes, v);
    __uint128_t s = 0;
    for (int k = 0; k < 8; ++k) s += (__uint128_t)lanes[k];
    return s;
}

static inline uint64_t hxor_m512_u64(__m512i v) {
    uint64_t lanes[8] __attribute__((aligned(64)));
    _mm512_store_si512((void *)lanes, v);
    return (lanes[0] ^ lanes[1] ^ lanes[2] ^ lanes[3]) ^
           (lanes[4] ^ lanes[5] ^ lanes[6] ^ lanes[7]);
}

static inline __m512i word_contrib_m61_vec(
    __m512i v_lo,
    __m512i v_hi,
    __m512i kl0,
    __m512i kl1,
    __m512i kh0,
    __m512i kh1,
    __m512i v_mask9,
    __m512i v_m61
) {
    __m512i zero = _mm512_setzero_si512();
    __m512i acc_lo = _mm512_madd52lo_epu64(zero, v_lo, kl0);
    acc_lo = _mm512_madd52lo_epu64(acc_lo, v_hi, kh0);

    __m512i acc_hi = _mm512_madd52hi_epu64(zero, v_lo, kl0);
    acc_hi = _mm512_madd52lo_epu64(acc_hi, v_lo, kl1);
    acc_hi = _mm512_madd52hi_epu64(acc_hi, v_hi, kh0);
    acc_hi = _mm512_madd52lo_epu64(acc_hi, v_hi, kh1);

    __m512i hi_lo9 = _mm512_slli_epi64(_mm512_and_si512(acc_hi, v_mask9), 52);
    __m512i hi_top = _mm512_srli_epi64(acc_hi, 9);
    __m512i s = _mm512_add_epi64(_mm512_add_epi64(acc_lo, hi_lo9), hi_top);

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

/* Row-major v9.8 baseline: single-pass fused row XOR, col XOR, dual 61-bit MAC */
static inline void row_xor_and_dual_m61_avx512(
    const uint64_t * restrict row,
    uint64_t * restrict col_xor,
    const uint64_t * restrict KL0_a,
    const uint64_t * restrict KL1_a,
    const uint64_t * restrict KH0_a,
    const uint64_t * restrict KH1_a,
    const uint64_t * restrict KL_a,
    const uint64_t * restrict KH_a,
    uint64_t kpad_a,
    const uint64_t * restrict KL0_b,
    const uint64_t * restrict KL1_b,
    const uint64_t * restrict KH0_b,
    const uint64_t * restrict KH1_b,
    const uint64_t * restrict KL_b,
    const uint64_t * restrict KH_b,
    uint64_t kpad_b,
    int32_t K_live,
    uint64_t *out_rp,
    uint64_t *out_tag_a,
    uint64_t *out_tag_b
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    __m512i v_rp = _mm512_setzero_si512();
    uint64_t rp_scalar = 0ULL;
    __uint128_t row_acc_a = (__uint128_t)kpad_a;
    __uint128_t row_acc_b = (__uint128_t)kpad_b;

    int32_t p = 0;
    while (p + 8 <= K_live) {
        int32_t blk_end = p + 1024;
        if (blk_end > K_live) blk_end = K_live;
        int32_t vec_end = blk_end - ((blk_end - p) & 7);

        __m512i acc_a_lo = _mm512_setzero_si512();
        __m512i acc_a_hi = _mm512_setzero_si512();
        __m512i acc_b_lo = _mm512_setzero_si512();
        __m512i acc_b_hi = _mm512_setzero_si512();

        for (; p < vec_end; p += 8) {
            __m512i v = _mm512_loadu_si512((const void *)(row + p));
            v_rp = _mm512_xor_si512(v_rp, v);
            __m512i ec = _mm512_load_si512((const void *)(col_xor + p));
            _mm512_store_si512((void *)(col_xor + p), _mm512_xor_si512(ec, v));

            __m512i v_lo = _mm512_and_si512(v, v_mask32);
            __m512i v_hi = _mm512_srli_epi64(v, 32);

            __m512i kl0a = _mm512_load_si512((const void *)(KL0_a + p));
            __m512i kl1a = _mm512_load_si512((const void *)(KL1_a + p));
            __m512i kh0a = _mm512_load_si512((const void *)(KH0_a + p));
            __m512i kh1a = _mm512_load_si512((const void *)(KH1_a + p));

            acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_lo, kl0a);
            acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_lo, kl0a);
            acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_lo, kl1a);

            acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_hi, kh0a);
            acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_hi, kh0a);
            acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_hi, kh1a);

            __m512i kl0b = _mm512_load_si512((const void *)(KL0_b + p));
            __m512i kl1b = _mm512_load_si512((const void *)(KL1_b + p));
            __m512i kh0b = _mm512_load_si512((const void *)(KH0_b + p));
            __m512i kh1b = _mm512_load_si512((const void *)(KH1_b + p));

            acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_lo, kl0b);
            acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_lo, kl0b);
            acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_lo, kl1b);

            acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_hi, kh0b);
            acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_hi, kh0b);
            acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_hi, kh1b);
        }

        row_acc_a = mod_m61_u128(row_acc_a + hsum_m512_u64(acc_a_lo) + (hsum_m512_u64(acc_a_hi) << 52));
        row_acc_b = mod_m61_u128(row_acc_b + hsum_m512_u64(acc_b_lo) + (hsum_m512_u64(acc_b_hi) << 52));
    }

    for (; p < K_live; ++p) {
        uint64_t v = row[p];
        rp_scalar ^= v;
        col_xor[p] ^= v;
        uint64_t lo = v & 0xFFFFFFFFULL;
        uint64_t hi = v >> 32;
        row_acc_a += (__uint128_t)lo * (__uint128_t)KL_a[p] + (__uint128_t)hi * (__uint128_t)KH_a[p];
        row_acc_b += (__uint128_t)lo * (__uint128_t)KL_b[p] + (__uint128_t)hi * (__uint128_t)KH_b[p];
    }

    *out_rp = hxor_m512_u64(v_rp) ^ rp_scalar;
    *out_tag_a = mod_m61_u128(row_acc_a);
    *out_tag_b = mod_m61_u128(row_acc_b);
}

/* Row-major v9.8 baseline: 8-row vectorized dirty-column update (strided gather/scatter) */
static inline uint64_t dirty_col_update_rowmajor_dual_avx512(
    uint64_t * restrict state,
    uint64_t * restrict row_p,
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    int32_t N,
    int32_t K_live,
    int32_t p,
    uint64_t base,
    uint64_t kl_a,
    uint64_t kh_a,
    uint64_t kl_b,
    uint64_t kh_b
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_mask9 = _mm512_set1_epi64(0x1FFULL);
    const __m512i v_m61 = _mm512_set1_epi64(MERSENNE61);

    const __m512i v_kl0a = _mm512_set1_epi64(kl_a & MASK52);
    const __m512i v_kl1a = _mm512_set1_epi64(kl_a >> 52);
    const __m512i v_kh0a = _mm512_set1_epi64(kh_a & MASK52);
    const __m512i v_kh1a = _mm512_set1_epi64(kh_a >> 52);

    const __m512i v_kl0b = _mm512_set1_epi64(kl_b & MASK52);
    const __m512i v_kl1b = _mm512_set1_epi64(kl_b >> 52);
    const __m512i v_kh0b = _mm512_set1_epi64(kh_b & MASK52);
    const __m512i v_kh1b = _mm512_set1_epi64(kh_b >> 52);

    const __m512i v_step56 = _mm512_set1_epi64(56ULL);
    __m512i v_delta = _mm512_add_epi64(
        _mm512_set1_epi64(base),
        _mm512_set_epi64(49ULL, 42ULL, 35ULL, 28ULL, 21ULL, 14ULL, 7ULL, 0ULL)
    );
    __m512i v_col_acc = _mm512_setzero_si512();

    uint64_t tmp_old[8] __attribute__((aligned(64)));
    uint64_t tmp_new[8] __attribute__((aligned(64)));
    size_t stride = (size_t)K_live;
    int32_t i = 0;

    for (; i + 8 <= N; i += 8) {
        uint64_t *sp = state + (size_t)i * stride + p;
        tmp_old[0] = sp[0];
        tmp_old[1] = sp[stride];
        tmp_old[2] = sp[2 * stride];
        tmp_old[3] = sp[3 * stride];
        tmp_old[4] = sp[4 * stride];
        tmp_old[5] = sp[5 * stride];
        tmp_old[6] = sp[6 * stride];
        tmp_old[7] = sp[7 * stride];

        __m512i v_old = _mm512_load_si512((const void *)tmp_old);
        __m512i v_new = _mm512_xor_si512(v_old, v_delta);
        _mm512_store_si512((void *)tmp_new, v_new);

        sp[0] = tmp_new[0];
        sp[stride] = tmp_new[1];
        sp[2 * stride] = tmp_new[2];
        sp[3 * stride] = tmp_new[3];
        sp[4 * stride] = tmp_new[4];
        sp[5 * stride] = tmp_new[5];
        sp[6 * stride] = tmp_new[6];
        sp[7 * stride] = tmp_new[7];

        __m512i v_rp = _mm512_load_si512((const void *)(row_p + i));
        _mm512_store_si512((void *)(row_p + i), _mm512_xor_si512(v_rp, v_delta));

        __m512i old_lo = _mm512_and_si512(v_old, v_mask32);
        __m512i old_hi = _mm512_srli_epi64(v_old, 32);
        __m512i new_lo = _mm512_and_si512(v_new, v_mask32);
        __m512i new_hi = _mm512_srli_epi64(v_new, 32);

        __m512i c_old_a = word_contrib_m61_vec(old_lo, old_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
        __m512i c_new_a = word_contrib_m61_vec(new_lo, new_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
        __m512i tag_a = _mm512_load_si512((const void *)(row_tag_a + i));
        tag_a = add_m61_vec(sub_m61_vec(tag_a, c_old_a, v_m61), c_new_a, v_m61);
        _mm512_store_si512((void *)(row_tag_a + i), tag_a);

        __m512i c_old_b = word_contrib_m61_vec(old_lo, old_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
        __m512i c_new_b = word_contrib_m61_vec(new_lo, new_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
        __m512i tag_b = _mm512_load_si512((const void *)(row_tag_b + i));
        tag_b = add_m61_vec(sub_m61_vec(tag_b, c_old_b, v_m61), c_new_b, v_m61);
        _mm512_store_si512((void *)(row_tag_b + i), tag_b);

        v_col_acc = _mm512_xor_si512(v_col_acc, v_delta);
        v_delta = _mm512_add_epi64(v_delta, v_step56);
    }

    uint64_t col_acc = hxor_m512_u64(v_col_acc);
    for (; i < N; ++i) {
        uint64_t delta = base + (uint64_t)i * 7ULL;
        size_t idx = (size_t)i * stride + p;
        uint64_t oldv = state[idx];
        uint64_t newv = oldv ^ delta;
        state[idx] = newv;
        row_p[i] ^= delta;
        row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], word_contrib_m61(oldv, kl_a, kh_a)),
                               word_contrib_m61(newv, kl_a, kh_a));
        row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], word_contrib_m61(oldv, kl_b, kh_b)),
                               word_contrib_m61(newv, kl_b, kh_b));
        col_acc ^= delta;
    }
    return col_acc;
}

/*
 * v9.9 Zero-Gather / Zero-Scatter 8-Row AoSoA Dirty-Column Update:
 *   Each 8-row block of column p = cb*8 + c sits in ONE 64-byte aligned
 *   cache line, loaded/stored via a single _mm512_load_si512 / _mm512_store_si512.
 *   Tail block (N % 8 != 0) masks v_delta to 0 on padded lanes so padded
 *   elements remain strictly 0.
 */
static inline uint64_t dirty_col_update_aosoa_avx512(
    uint64_t * restrict aosoa,
    uint64_t * restrict row_p,
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    int32_t N,
    int32_t n_cblk,
    int32_t p,
    uint64_t base,
    uint64_t kl_a,
    uint64_t kh_a,
    uint64_t kl_b,
    uint64_t kh_b
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    const __m512i v_mask9 = _mm512_set1_epi64(0x1FFULL);
    const __m512i v_m61 = _mm512_set1_epi64(MERSENNE61);

    const __m512i v_kl0a = _mm512_set1_epi64(kl_a & MASK52);
    const __m512i v_kl1a = _mm512_set1_epi64(kl_a >> 52);
    const __m512i v_kh0a = _mm512_set1_epi64(kh_a & MASK52);
    const __m512i v_kh1a = _mm512_set1_epi64(kh_a >> 52);

    const __m512i v_kl0b = _mm512_set1_epi64(kl_b & MASK52);
    const __m512i v_kl1b = _mm512_set1_epi64(kl_b >> 52);
    const __m512i v_kh0b = _mm512_set1_epi64(kh_b & MASK52);
    const __m512i v_kh1b = _mm512_set1_epi64(kh_b >> 52);

    const __m512i v_step56 = _mm512_set1_epi64(56ULL);
    __m512i v_delta = _mm512_add_epi64(
        _mm512_set1_epi64(base),
        _mm512_set_epi64(49ULL, 42ULL, 35ULL, 28ULL, 21ULL, 14ULL, 7ULL, 0ULL)
    );
    __m512i v_col_acc = _mm512_setzero_si512();

    size_t cb = (size_t)(p >> 3);
    size_t c = (size_t)(p & 7);
    uint64_t *col_base = aosoa + (cb * 8ULL + c) * 8ULL;
    size_t rb_stride = (size_t)n_cblk * 64ULL;

    int32_t full_rblk = N >> 3;
    int32_t rb = 0;
    for (; rb < full_rblk; ++rb) {
        uint64_t *col8 = col_base + (size_t)rb * rb_stride;
        int32_t i = rb << 3;

        __m512i v_old = _mm512_load_si512((const void *)col8);
        __m512i v_new = _mm512_xor_si512(v_old, v_delta);
        _mm512_store_si512((void *)col8, v_new);

        __m512i v_rp = _mm512_load_si512((const void *)(row_p + i));
        _mm512_store_si512((void *)(row_p + i), _mm512_xor_si512(v_rp, v_delta));

        __m512i old_lo = _mm512_and_si512(v_old, v_mask32);
        __m512i old_hi = _mm512_srli_epi64(v_old, 32);
        __m512i new_lo = _mm512_and_si512(v_new, v_mask32);
        __m512i new_hi = _mm512_srli_epi64(v_new, 32);

        __m512i c_old_a = word_contrib_m61_vec(old_lo, old_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
        __m512i c_new_a = word_contrib_m61_vec(new_lo, new_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
        __m512i tag_a = _mm512_load_si512((const void *)(row_tag_a + i));
        tag_a = add_m61_vec(sub_m61_vec(tag_a, c_old_a, v_m61), c_new_a, v_m61);
        _mm512_store_si512((void *)(row_tag_a + i), tag_a);

        __m512i c_old_b = word_contrib_m61_vec(old_lo, old_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
        __m512i c_new_b = word_contrib_m61_vec(new_lo, new_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
        __m512i tag_b = _mm512_load_si512((const void *)(row_tag_b + i));
        tag_b = add_m61_vec(sub_m61_vec(tag_b, c_old_b, v_m61), c_new_b, v_m61);
        _mm512_store_si512((void *)(row_tag_b + i), tag_b);

        v_col_acc = _mm512_xor_si512(v_col_acc, v_delta);
        v_delta = _mm512_add_epi64(v_delta, v_step56);
    }

    int32_t tail = N & 7;
    if (tail != 0) {
        __mmask8 mask = (__mmask8)((1U << tail) - 1U);
        __m512i v_delta_m = _mm512_maskz_mov_epi64(mask, v_delta);
        uint64_t *col8 = col_base + (size_t)rb * rb_stride;
        int32_t i = rb << 3;

        __m512i v_old = _mm512_load_si512((const void *)col8);
        __m512i v_new = _mm512_xor_si512(v_old, v_delta_m);
        _mm512_store_si512((void *)col8, v_new);

        __m512i v_rp = _mm512_load_si512((const void *)(row_p + i));
        _mm512_store_si512((void *)(row_p + i), _mm512_xor_si512(v_rp, v_delta_m));

        __m512i old_lo = _mm512_and_si512(v_old, v_mask32);
        __m512i old_hi = _mm512_srli_epi64(v_old, 32);
        __m512i new_lo = _mm512_and_si512(v_new, v_mask32);
        __m512i new_hi = _mm512_srli_epi64(v_new, 32);

        __m512i c_old_a = word_contrib_m61_vec(old_lo, old_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
        __m512i c_new_a = word_contrib_m61_vec(new_lo, new_hi, v_kl0a, v_kl1a, v_kh0a, v_kh1a, v_mask9, v_m61);
        __m512i tag_a = _mm512_load_si512((const void *)(row_tag_a + i));
        tag_a = _mm512_mask_mov_epi64(tag_a, mask, add_m61_vec(sub_m61_vec(tag_a, c_old_a, v_m61), c_new_a, v_m61));
        _mm512_store_si512((void *)(row_tag_a + i), tag_a);

        __m512i c_old_b = word_contrib_m61_vec(old_lo, old_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
        __m512i c_new_b = word_contrib_m61_vec(new_lo, new_hi, v_kl0b, v_kl1b, v_kh0b, v_kh1b, v_mask9, v_m61);
        __m512i tag_b = _mm512_load_si512((const void *)(row_tag_b + i));
        tag_b = _mm512_mask_mov_epi64(tag_b, mask, add_m61_vec(sub_m61_vec(tag_b, c_old_b, v_m61), c_new_b, v_m61));
        _mm512_store_si512((void *)(row_tag_b + i), tag_b);

        v_col_acc = _mm512_xor_si512(v_col_acc, v_delta_m);
    }

    return hxor_m512_u64(v_col_acc);
}

/*
 * v9.9 Zero-Transpose Single-Pass AoSoA Init/Scrub:
 *   Processes 8 rows simultaneously in 512-bit vector registers without any
 *   matrix transpose or inner-loop horizontal reduction.
 *   Folds acc_lo (< 2^63) and acc_hi (< 2^53) every 1024 columns (128 cblks).
 */
static void aosoa_pass_dual_avx512(
    const uint64_t * restrict aosoa,
    int32_t N,
    int32_t K_live,
    int32_t n_rblk,
    int32_t n_cblk,
    const uint64_t * restrict KL0_a,
    const uint64_t * restrict KL1_a,
    const uint64_t * restrict KH0_a,
    const uint64_t * restrict KH1_a,
    const uint64_t * restrict Kpad_a,
    const uint64_t * restrict KL0_b,
    const uint64_t * restrict KL1_b,
    const uint64_t * restrict KH0_b,
    const uint64_t * restrict KH1_b,
    const uint64_t * restrict Kpad_b,
    __m512i * restrict e_col_vec,
    uint64_t * restrict out_rp,
    uint64_t * restrict out_tag_a,
    uint64_t * restrict out_tag_b,
    uint64_t * restrict out_col_xor
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    memset(e_col_vec, 0, (size_t)K_live * sizeof(__m512i));

    uint64_t alo[8] __attribute__((aligned(64)));
    uint64_t ahi[8] __attribute__((aligned(64)));
    uint64_t blo[8] __attribute__((aligned(64)));
    uint64_t bhi[8] __attribute__((aligned(64)));
    uint64_t rp_lanes[8] __attribute__((aligned(64)));

    for (int32_t rb = 0; rb < n_rblk; ++rb) {
        int32_t r_base = rb * 8;
        int32_t r_lim = N - r_base;
        if (r_lim > 8) r_lim = 8;

        __m512i v_rp = _mm512_setzero_si512();
        __uint128_t row_acc_a[8];
        __uint128_t row_acc_b[8];
        for (int32_t r = 0; r < r_lim; ++r) {
            row_acc_a[r] = (__uint128_t)Kpad_a[r_base + r];
            row_acc_b[r] = (__uint128_t)Kpad_b[r_base + r];
        }

        for (int32_t cb_start = 0; cb_start < n_cblk; cb_start += 128) {
            int32_t cb_end = cb_start + 128;
            if (cb_end > n_cblk) cb_end = n_cblk;

            __m512i acc_a_lo = _mm512_setzero_si512();
            __m512i acc_a_hi = _mm512_setzero_si512();
            __m512i acc_b_lo = _mm512_setzero_si512();
            __m512i acc_b_hi = _mm512_setzero_si512();

            for (int32_t cb = cb_start; cb < cb_end; ++cb) {
                const uint64_t *tile = aosoa + ((size_t)rb * (size_t)n_cblk + (size_t)cb) * 64ULL;
                int32_t p_base = cb * 8;
                int32_t c_lim = K_live - p_base;
                if (c_lim > 8) c_lim = 8;

                for (int32_t c = 0; c < c_lim; ++c) {
                    int32_t p = p_base + c;
                    __m512i v = _mm512_load_si512((const void *)(tile + (size_t)c * 8ULL));
                    v_rp = _mm512_xor_si512(v_rp, v);
                    e_col_vec[p] = _mm512_xor_si512(e_col_vec[p], v);

                    __m512i v_lo = _mm512_and_si512(v, v_mask32);
                    __m512i v_hi = _mm512_srli_epi64(v, 32);

                    __m512i kl0a = _mm512_set1_epi64(KL0_a[p]);
                    __m512i kl1a = _mm512_set1_epi64(KL1_a[p]);
                    __m512i kh0a = _mm512_set1_epi64(KH0_a[p]);
                    __m512i kh1a = _mm512_set1_epi64(KH1_a[p]);

                    acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_lo, kl0a);
                    acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_lo, kl0a);
                    acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_lo, kl1a);

                    acc_a_lo = _mm512_madd52lo_epu64(acc_a_lo, v_hi, kh0a);
                    acc_a_hi = _mm512_madd52hi_epu64(acc_a_hi, v_hi, kh0a);
                    acc_a_hi = _mm512_madd52lo_epu64(acc_a_hi, v_hi, kh1a);

                    __m512i kl0b = _mm512_set1_epi64(KL0_b[p]);
                    __m512i kl1b = _mm512_set1_epi64(KL1_b[p]);
                    __m512i kh0b = _mm512_set1_epi64(KH0_b[p]);
                    __m512i kh1b = _mm512_set1_epi64(KH1_b[p]);

                    acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_lo, kl0b);
                    acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_lo, kl0b);
                    acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_lo, kl1b);

                    acc_b_lo = _mm512_madd52lo_epu64(acc_b_lo, v_hi, kh0b);
                    acc_b_hi = _mm512_madd52hi_epu64(acc_b_hi, v_hi, kh0b);
                    acc_b_hi = _mm512_madd52lo_epu64(acc_b_hi, v_hi, kh1b);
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

        _mm512_store_si512((void *)rp_lanes, v_rp);
        for (int32_t r = 0; r < r_lim; ++r) {
            out_rp[r_base + r] = rp_lanes[r];
            out_tag_a[r_base + r] = mod_m61_u128(row_acc_a[r]);
            out_tag_b[r_base + r] = mod_m61_u128(row_acc_b[r]);
        }
    }

    for (int32_t p = 0; p < K_live; ++p) {
        out_col_xor[p] = hxor_m512_u64(e_col_vec[p]);
    }
}

/* AVX-512 O(N) zero-state-read homomorphic per-epoch nonce rotation */
static void epoch_rekey_dual_avx512(
    uint64_t * restrict row_tag_a,
    uint64_t * restrict row_tag_b,
    uint64_t * restrict Kpad_a,
    uint64_t * restrict Kpad_b,
    int32_t N,
    int32_t n_rblk,
    int32_t ep,
    uint64_t k1_a,
    uint64_t k1_b
) {
    const __m512i v_m61 = _mm512_set1_epi64(MERSENNE61);
    uint64_t new_a_buf[8] __attribute__((aligned(64)));
    uint64_t new_b_buf[8] __attribute__((aligned(64)));

    for (int32_t rb = 0; rb < n_rblk; ++rb) {
        int32_t r_base = rb * 8;
        int32_t r_lim = N - r_base;
        if (r_lim > 8) r_lim = 8;

        for (int32_t r = 0; r < r_lim; ++r) {
            new_a_buf[r] = epoch_pad_m61(k1_a, ep, r_base + r);
            new_b_buf[r] = epoch_pad_m61(k1_b, ep, r_base + r);
        }
        for (int32_t r = r_lim; r < 8; ++r) {
            new_a_buf[r] = 0ULL;
            new_b_buf[r] = 0ULL;
        }

        __m512i v_new_a = _mm512_load_si512((const void *)new_a_buf);
        __m512i v_old_a = _mm512_load_si512((const void *)(Kpad_a + r_base));
        __m512i v_tag_a = _mm512_load_si512((const void *)(row_tag_a + r_base));
        v_tag_a = add_m61_vec(sub_m61_vec(v_tag_a, v_old_a, v_m61), v_new_a, v_m61);
        _mm512_store_si512((void *)(row_tag_a + r_base), v_tag_a);
        _mm512_store_si512((void *)(Kpad_a + r_base), v_new_a);

        __m512i v_new_b = _mm512_load_si512((const void *)new_b_buf);
        __m512i v_old_b = _mm512_load_si512((const void *)(Kpad_b + r_base));
        __m512i v_tag_b = _mm512_load_si512((const void *)(row_tag_b + r_base));
        v_tag_b = add_m61_vec(sub_m61_vec(v_tag_b, v_old_b, v_m61), v_new_b, v_m61);
        _mm512_store_si512((void *)(row_tag_b + r_base), v_tag_b);
        _mm512_store_si512((void *)(Kpad_b + r_base), v_new_b);
    }
}
#endif

/* ======================== Unified State Accessors ======================== */

static inline uint64_t read_word(
    const uint64_t *state,
    const uint64_t *aosoa,
    int32_t use_aosoa,
    int32_t K_live,
    int32_t n_cblk,
    int32_t i,
    int32_t p
) {
    if (use_aosoa) return aosoa[aosoa_index(i, p, n_cblk)];
    return state[(size_t)i * (size_t)K_live + (size_t)p];
}

static inline void write_word(
    uint64_t *state,
    uint64_t *aosoa,
    int32_t use_aosoa,
    int32_t K_live,
    int32_t n_cblk,
    int32_t i,
    int32_t p,
    uint64_t v
) {
    if (use_aosoa) {
        aosoa[aosoa_index(i, p, n_cblk)] = v;
    } else {
        state[(size_t)i * (size_t)K_live + (size_t)p] = v;
    }
}

static inline void xor_word(
    uint64_t *state,
    uint64_t *aosoa,
    int32_t use_aosoa,
    int32_t K_live,
    int32_t n_cblk,
    int32_t i,
    int32_t p,
    uint64_t mask
) {
    if (use_aosoa) {
        aosoa[aosoa_index(i, p, n_cblk)] ^= mask;
    } else {
        state[(size_t)i * (size_t)K_live + (size_t)p] ^= mask;
    }
}

/*
 * tier:
 *   0 = T2p_rowmajor_unkeyed                  (row-major, unkeyed Z/2^64Z baseline)
 *   1 = T2a122_rowmajor_full_simd             (v9.8 baseline: row-major 122-bit full SIMD, static pad)
 *   2 = T2a122_aosoa_scalar                   (AoSoA 122-bit scalar reference, static pad)
 *   3 = T2a122_aosoa_full_simd                (AoSoA 122-bit zero-gather/zero-transpose AVX-512 IFMA, static pad)
 *   4 = T2a122_aosoa_rekey_simd               (AoSoA 122-bit full SIMD + O(N) epoch nonce rotation)
 *   5 = T2a122_aosoa_rekey_adaptive_S8_S1     (AoSoA 122-bit + epoch re-key + reactive Adaptive_S8_S1)
 *
 * fault_mode:
 *   0 = none
 *   1 = single_word_64bit_burst               (at ep = epochs/2)
 *   2 = two_word_same_row                     (at ep = epochs/2)
 *   3 = four_corner_same_mask                 (at ep = epochs/2)
 *   4 = four_corner_msb_involution            (at ep = epochs/2)
 *   5 = boundary_fault_storm                  (8 consecutive single-word bursts at ep = 7..14)
 *   6 = forged_tag_a_bypass_test              (at ep = epochs/2)
 *   7 = stale_epoch_replay_attack             (snapshot row r1=N/3 at ep=2, replay at ep=epochs/2)
 */
int gno_v99_run_aosoa_rekey(
    int32_t N,
    int32_t K_live,
    int32_t epochs,
    int32_t dirty_per_epoch,
    int32_t scrub_interval,
    int32_t tier,
    int32_t fault_mode,
    uint64_t secret_k0,
    uint64_t secret_k1,
    const uint64_t *X_init,
    AoSoARekeyResult *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;
    if (tier < 0 || tier > 5 || fault_mode < 0 || fault_mode > 7) return -1;
    if (!X_init || !out) return -1;

    const int32_t is_dual = (tier >= 1);
    const int32_t use_aosoa = (tier >= 2);
    const int32_t want_ifma = (tier == 1 || tier == 3 || tier == 4 || tier == 5);
    const int32_t use_rekey = (tier == 4 || tier == 5);

    const int32_t N_pad = ((N + 7) / 8) * 8;
    const int32_t K_pad = ((K_live + 7) / 8) * 8;
    const int32_t n_rblk = N_pad / 8;
    const int32_t n_cblk = K_pad / 8;

    size_t n_words = (size_t)N * (size_t)K_live;
    size_t state_bytes_alloc = round_up_64(n_words * sizeof(uint64_t));
    size_t aosoa_bytes_alloc = (size_t)N_pad * (size_t)K_pad * sizeof(uint64_t);
    size_t n_bytes_alloc = (size_t)N_pad * sizeof(uint64_t);
    size_t k_bytes_alloc = (size_t)K_pad * sizeof(uint64_t);

    uint64_t * restrict state = (!use_aosoa) ? (uint64_t *)aligned_alloc(64, state_bytes_alloc) : NULL;
    uint64_t * restrict aosoa = use_aosoa ? (uint64_t *)aligned_alloc(64, aosoa_bytes_alloc) : NULL;
    uint64_t * restrict row_p = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict row_tag_a = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict row_tag_b = is_dual ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict col_p = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict e_row = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict e_col = (uint64_t *)aligned_alloc(64, k_bytes_alloc);

    uint64_t * restrict scrub_rp = use_aosoa ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict scrub_tag_a = use_aosoa ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict scrub_tag_b = use_aosoa ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;

    uint64_t * restrict W = (tier == 0) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL_a = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH_a = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict Kpad_a = is_dual ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict KL0_a = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL1_a = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH0_a = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH1_a = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

    uint64_t * restrict KL_b = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH_b = is_dual ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict Kpad_b = is_dual ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict KL0_b = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL1_b = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH0_b = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH1_b = (is_dual && want_ifma) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

    uint64_t * restrict stale_row = (fault_mode == 7) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

#ifdef __AVX512IFMA__
    __m512i * restrict e_col_vec = (use_aosoa && want_ifma)
        ? (__m512i *)aligned_alloc(64, (size_t)K_pad * sizeof(__m512i))
        : NULL;
#else
    void *e_col_vec = NULL;
#endif

    if ((!use_aosoa && !state) || (use_aosoa && !aosoa) ||
        !row_p || !row_tag_a || (is_dual && !row_tag_b) || !col_p || !e_row || !e_col ||
        (use_aosoa && (!scrub_rp || !scrub_tag_a || !scrub_tag_b)) ||
        (tier == 0 && !W) ||
        (is_dual && (!KL_a || !KH_a || !Kpad_a || !KL_b || !KH_b || !Kpad_b)) ||
        (is_dual && want_ifma && (!KL0_a || !KL1_a || !KH0_a || !KH1_a || !KL0_b || !KL1_b || !KH0_b || !KH1_b)) ||
        (fault_mode == 7 && !stale_row)
#ifdef __AVX512IFMA__
        || (use_aosoa && want_ifma && !e_col_vec)
#endif
    ) {
        free(state); free(aosoa); free(row_p); free(row_tag_a); free(row_tag_b);
        free(col_p); free(e_row); free(e_col);
        free(scrub_rp); free(scrub_tag_a); free(scrub_tag_b); free(W);
        free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
        free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
        free(stale_row); free(e_col_vec);
        return -2;
    }

    memset(row_p, 0, n_bytes_alloc);
    memset(row_tag_a, 0, n_bytes_alloc);
    if (is_dual) memset(row_tag_b, 0, n_bytes_alloc);
    memset(col_p, 0, k_bytes_alloc);
    memset(e_row, 0, n_bytes_alloc);
    memset(e_col, 0, k_bytes_alloc);

    if (use_aosoa) {
        memset(aosoa, 0, aosoa_bytes_alloc);
        for (int32_t i = 0; i < N; ++i) {
            size_t rb = (size_t)(i >> 3);
            size_t r = (size_t)(i & 7);
            const uint64_t *src = X_init + (size_t)i * (size_t)K_live;
            size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
            for (int32_t p = 0; p < K_live; ++p) {
                size_t cb = (size_t)(p >> 3);
                size_t c = (size_t)(p & 7);
                aosoa[rb_base + cb * 64ULL + c * 8ULL] = src[p];
            }
        }
    } else {
        memcpy(state, X_init, n_words * sizeof(uint64_t));
    }

    const uint64_t k0_a = secret_k0;
    const uint64_t k1_a = secret_k1;
    const uint64_t k0_b = secret_k0 ^ KEY_B_XOR0;
    const uint64_t k1_b = secret_k1 ^ KEY_B_XOR1;

    if (tier == 0) {
        memset(W, 0, k_bytes_alloc);
        for (int32_t p = 0; p < K_live; ++p) {
            W[p] = splitmix64((uint64_t)(p + 1) * 0x9E3779B97F4A7C15ULL) | 1ULL;
        }
    } else {
        memset(KL_a, 0, k_bytes_alloc); memset(KH_a, 0, k_bytes_alloc); memset(Kpad_a, 0, n_bytes_alloc);
        memset(KL_b, 0, k_bytes_alloc); memset(KH_b, 0, k_bytes_alloc); memset(Kpad_b, 0, n_bytes_alloc);
        if (want_ifma) {
            memset(KL0_a, 0, k_bytes_alloc); memset(KL1_a, 0, k_bytes_alloc);
            memset(KH0_a, 0, k_bytes_alloc); memset(KH1_a, 0, k_bytes_alloc);
            memset(KL0_b, 0, k_bytes_alloc); memset(KL1_b, 0, k_bytes_alloc);
            memset(KH0_b, 0, k_bytes_alloc); memset(KH1_b, 0, k_bytes_alloc);
        }
        derive_m61_keys(k0_a, k1_a, N, K_live, KL_a, KH_a, Kpad_a, KL0_a, KL1_a, KH0_a, KH1_a);
        derive_m61_keys(k0_b, k1_b, N, K_live, KL_b, KH_b, Kpad_b, KL0_b, KL1_b, KH0_b, KH1_b);
    }

    uint64_t ecc_meta_bytes = is_dual
        ? (uint64_t)(3 * N + K_live) * 8ULL
        : (uint64_t)(2 * N + K_live) * 8ULL;
    uint64_t traffic_bytes = 0ULL;
    int32_t faults_repaired = 0;
    int32_t uncorrectable_detected = 0;
    int32_t scrub_count = 0;
    int32_t rekey_count = 0;

    int32_t avx512_used = 0;
#ifdef __AVX512IFMA__
    if (want_ifma) avx512_used = 1;
#endif

    double t0 = now_us();

    /* Initial single-pass ECC / MAC metadata construction */
    if (tier == 0) {
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t * restrict row = state + (size_t)i * (size_t)K_live;
            uint64_t rp = 0ULL, ws = 0ULL;
            for (int32_t p = 0; p < K_live; ++p) {
                uint64_t v = row[p];
                rp ^= v;
                col_p[p] ^= v;
                ws += v * W[p];
            }
            row_p[i] = rp;
            row_tag_a[i] = ws;
        }
    } else if (tier == 1) {
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t * restrict row = state + (size_t)i * (size_t)K_live;
            uint64_t rp = 0ULL;
#ifdef __AVX512IFMA__
            row_xor_and_dual_m61_avx512(
                row, col_p,
                KL0_a, KL1_a, KH0_a, KH1_a, KL_a, KH_a, Kpad_a[i],
                KL0_b, KL1_b, KH0_b, KH1_b, KL_b, KH_b, Kpad_b[i],
                K_live, &rp, &row_tag_a[i], &row_tag_b[i]
            );
#else
            row_xor_and_dual_m61_scalar(
                row, col_p, KL_a, KH_a, Kpad_a[i], KL_b, KH_b, Kpad_b[i],
                K_live, &rp, &row_tag_a[i], &row_tag_b[i]
            );
#endif
            row_p[i] = rp;
        }
    } else if (tier == 2) {
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
            row_p, row_tag_a, row_tag_b, col_p
        );
    } else {
#ifdef __AVX512IFMA__
        aosoa_pass_dual_avx512(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
            KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
            e_col_vec, row_p, row_tag_a, row_tag_b, col_p
        );
#else
        aosoa_pass_dual_scalar(
            aosoa, N, K_live, n_rblk, n_cblk,
            KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
            row_p, row_tag_a, row_tag_b, col_p
        );
#endif
    }
    traffic_bytes += (uint64_t)n_words * 8ULL + ecc_meta_bytes;

    int32_t inject_ep = epochs / 2;
    int32_t cur_iv = (tier == 5) ? 8 : scrub_interval;
    int32_t epochs_since_scrub = 0;
    int32_t clean_streak = 0;

    uint64_t stale_rp = 0ULL;
    uint64_t stale_tag_a = 0ULL;
    uint64_t stale_tag_b = 0ULL;
    int32_t stale_captured = 0;

    for (int32_t ep = 0; ep < epochs; ++ep) {
        /* 0. O(N) Zero-State-Read Homomorphic Per-Epoch Nonce Rotation */
        if (use_rekey) {
#ifdef __AVX512IFMA__
            epoch_rekey_dual_avx512(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, n_rblk, ep, k1_a, k1_b);
#else
            epoch_rekey_dual_scalar(row_tag_a, row_tag_b, Kpad_a, Kpad_b, N, ep, k1_a, k1_b);
#endif
            rekey_count++;
            traffic_bytes += (uint64_t)N * 32ULL;
        }

        /* 1. O(N) Incremental Dirty-Column Updates */
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            int32_t p = (ep * dirty_per_epoch + m) % K_live;
            uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
            uint64_t col_acc = 0ULL;

            if (tier == 0) {
                uint64_t wp = W[p];
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    size_t idx = (size_t)i * (size_t)K_live + (size_t)p;
                    uint64_t oldv = state[idx];
                    uint64_t newv = oldv ^ delta;
                    state[idx] = newv;
                    row_p[i] ^= delta;
                    row_tag_a[i] += (newv - oldv) * wp;
                    col_acc ^= delta;
                }
            } else if (tier == 1) {
#ifdef __AVX512IFMA__
                col_acc = dirty_col_update_rowmajor_dual_avx512(
                    state, row_p, row_tag_a, row_tag_b, N, K_live, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p]
                );
#else
                uint64_t kla = KL_a[p], kha = KH_a[p], klb = KL_b[p], khb = KH_b[p];
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    size_t idx = (size_t)i * (size_t)K_live + (size_t)p;
                    uint64_t oldv = state[idx];
                    uint64_t newv = oldv ^ delta;
                    state[idx] = newv;
                    row_p[i] ^= delta;
                    row_tag_a[i] = add_m61(sub_m61(row_tag_a[i], word_contrib_m61(oldv, kla, kha)),
                                           word_contrib_m61(newv, kla, kha));
                    row_tag_b[i] = add_m61(sub_m61(row_tag_b[i], word_contrib_m61(oldv, klb, khb)),
                                           word_contrib_m61(newv, klb, khb));
                    col_acc ^= delta;
                }
#endif
            } else if (tier == 2) {
                col_acc = dirty_col_update_aosoa_scalar(
                    aosoa, row_p, row_tag_a, row_tag_b, N, n_rblk, n_cblk, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p]
                );
            } else {
#ifdef __AVX512IFMA__
                col_acc = dirty_col_update_aosoa_avx512(
                    aosoa, row_p, row_tag_a, row_tag_b, N, n_cblk, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p]
                );
#else
                col_acc = dirty_col_update_aosoa_scalar(
                    aosoa, row_p, row_tag_a, row_tag_b, N, n_rblk, n_cblk, p, base,
                    KL_a[p], KH_a[p], KL_b[p], KH_b[p]
                );
#endif
            }
            col_p[p] ^= col_acc;
            traffic_bytes += (uint64_t)N * 16ULL;
        }

        /* 2. Fault / Adversarial Injection */
        if (fault_mode == 7) {
            int32_t r1 = N / 3;
            if (ep == 2) {
                for (int32_t p = 0; p < K_live; ++p) {
                    stale_row[p] = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, p);
                }
                stale_rp = row_p[r1];
                stale_tag_a = row_tag_a[r1];
                if (is_dual) stale_tag_b = row_tag_b[r1];
                stale_captured = 1;
            } else if (ep == inject_ep && stale_captured) {
                for (int32_t p = 0; p < K_live; ++p) {
                    uint64_t curr_val = read_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, p);
                    uint64_t stale_val = stale_row[p];
                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, p, stale_val);
                    col_p[p] ^= (curr_val ^ stale_val);
                }
                row_p[r1] = stale_rp;
                row_tag_a[r1] = stale_tag_a;
                if (is_dual) row_tag_b[r1] = stale_tag_b;
            }
        } else if (((fault_mode >= 1 && fault_mode <= 4) || fault_mode == 6) && ep == inject_ep) {
            int32_t r1 = N / 3;
            int32_t r2 = (2 * N) / 3;
            int32_t c1 = K_live / 3;
            int32_t c2 = (2 * K_live) / 3;
            uint64_t burst_mask = 0xA5A5F00D12345678ULL;
            if (fault_mode == 1) {
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c1, burst_mask);
            } else if (fault_mode == 2) {
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c1, burst_mask);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c2, 0x13579BDF2468ACE0ULL);
            } else if (fault_mode == 3) {
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c1, burst_mask);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c2, burst_mask);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c1, burst_mask);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c2, burst_mask);
            } else if (fault_mode == 4) {
                uint64_t msb = 0x8000000000000000ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c1, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c2, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c1, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c2, msb);
            } else if (fault_mode == 6) {
                uint64_t msb = 0x8000000000000000ULL;
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c1, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r1, c2, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c1, msb);
                xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r2, c2, msb);
                if (is_dual) {
                    if (use_aosoa) {
                        row_tag_a[r1] = aosoa_row_m61_only_scalar(aosoa, n_cblk, r1, KL_a, KH_a, Kpad_a[r1], K_live);
                        row_tag_a[r2] = aosoa_row_m61_only_scalar(aosoa, n_cblk, r2, KL_a, KH_a, Kpad_a[r2], K_live);
                    } else {
                        row_tag_a[r1] = row_m61_only_scalar(state + (size_t)r1 * (size_t)K_live, KL_a, KH_a, Kpad_a[r1], K_live);
                        row_tag_a[r2] = row_m61_only_scalar(state + (size_t)r2 * (size_t)K_live, KL_a, KH_a, Kpad_a[r2], K_live);
                    }
                }
            }
        } else if (fault_mode == 5 && ep >= 7 && ep < 15) {
            int32_t k = ep - 7;
            int32_t r = (N / 5 + k * 7) % N;
            int32_t c = (K_live / 5 + k * 13) % K_live;
            uint64_t mask = splitmix64(0xA5A5F00D12345678ULL ^ (uint64_t)(k + 1));
            if (mask == 0ULL) mask = 0xA5A5F00D12345678ULL;
            xor_word(state, aosoa, use_aosoa, K_live, n_cblk, r, c, mask);
        }

        /* 3. Fused Single-Pass Scrub (static or reactive Adaptive_S8_S1) */
        epochs_since_scrub++;
        int32_t do_scrub = 0;
        if (tier == 5) {
            do_scrub = (epochs_since_scrub >= cur_iv || ep == epochs - 1);
        } else {
            do_scrub = ((ep + 1) % scrub_interval == 0 || ep == epochs - 1);
        }

        if (do_scrub) {
            scrub_count++;
            epochs_since_scrub = 0;
            int32_t bad_r_cnt = 0, bad_r = -1, bad_tag_cnt = 0;

            if (!use_aosoa) {
                memset(e_col, 0, k_bytes_alloc);
                for (int32_t i = 0; i < N; ++i) {
                    const uint64_t * restrict row = state + (size_t)i * (size_t)K_live;
                    uint64_t rp = 0ULL, tag_a = 0ULL, tag_b = 0ULL;
                    if (tier == 0) {
                        uint64_t ws = 0ULL;
                        for (int32_t p = 0; p < K_live; ++p) {
                            uint64_t v = row[p];
                            rp ^= v;
                            e_col[p] ^= v;
                            ws += v * W[p];
                        }
                        tag_a = ws;
                    } else {
#ifdef __AVX512IFMA__
                        row_xor_and_dual_m61_avx512(
                            row, e_col,
                            KL0_a, KL1_a, KH0_a, KH1_a, KL_a, KH_a, Kpad_a[i],
                            KL0_b, KL1_b, KH0_b, KH1_b, KL_b, KH_b, Kpad_b[i],
                            K_live, &rp, &tag_a, &tag_b
                        );
#else
                        row_xor_and_dual_m61_scalar(
                            row, e_col, KL_a, KH_a, Kpad_a[i], KL_b, KH_b, Kpad_b[i],
                            K_live, &rp, &tag_a, &tag_b
                        );
#endif
                    }
                    uint64_t syn = rp ^ row_p[i];
                    e_row[i] = syn;
                    if (syn != 0ULL) {
                        bad_r_cnt++;
                        bad_r = i;
                    }
                    int32_t tag_bad = (tag_a != row_tag_a[i]);
                    if (is_dual && tag_b != row_tag_b[i]) tag_bad = 1;
                    if (tag_bad) bad_tag_cnt++;
                }
            } else {
                if (tier == 2) {
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col
                    );
                } else {
#ifdef __AVX512IFMA__
                    aosoa_pass_dual_avx512(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL0_a, KL1_a, KH0_a, KH1_a, Kpad_a,
                        KL0_b, KL1_b, KH0_b, KH1_b, Kpad_b,
                        e_col_vec, scrub_rp, scrub_tag_a, scrub_tag_b, e_col
                    );
#else
                    aosoa_pass_dual_scalar(
                        aosoa, N, K_live, n_rblk, n_cblk,
                        KL_a, KH_a, Kpad_a, KL_b, KH_b, Kpad_b,
                        scrub_rp, scrub_tag_a, scrub_tag_b, e_col
                    );
#endif
                }
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t syn = scrub_rp[i] ^ row_p[i];
                    e_row[i] = syn;
                    if (syn != 0ULL) {
                        bad_r_cnt++;
                        bad_r = i;
                    }
                    if (scrub_tag_a[i] != row_tag_a[i] || scrub_tag_b[i] != row_tag_b[i]) {
                        bad_tag_cnt++;
                    }
                }
            }

            int32_t bad_c_cnt = 0, bad_c = -1;
            for (int32_t p = 0; p < K_live; ++p) {
                e_col[p] ^= col_p[p];
                if (e_col[p] != 0ULL) {
                    bad_c_cnt++;
                    bad_c = p;
                }
            }
            traffic_bytes += (uint64_t)n_words * 8ULL;

            int32_t anomaly_seen = (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_tag_cnt > 0);

            if (bad_r_cnt == 1 && bad_c_cnt == 1 && bad_tag_cnt <= 1 &&
                e_row[bad_r] == e_col[bad_c]) {
                uint64_t bad_val = read_word(state, aosoa, use_aosoa, K_live, n_cblk, bad_r, bad_c);
                write_word(state, aosoa, use_aosoa, K_live, n_cblk, bad_r, bad_c, bad_val ^ e_row[bad_r]);
                int32_t ok = 0;

                if (tier == 0) {
                    const uint64_t * restrict row = state + (size_t)bad_r * (size_t)K_live;
                    uint64_t recheck = 0ULL;
                    for (int32_t p = 0; p < K_live; ++p) recheck += row[p] * W[p];
                    ok = (recheck == row_tag_a[bad_r]);
                } else if (!use_aosoa) {
                    uint64_t ra = 0ULL, rb_t = 0ULL;
                    row_dual_m61_only_scalar(
                        state + (size_t)bad_r * (size_t)K_live,
                        KL_a, KH_a, Kpad_a[bad_r], KL_b, KH_b, Kpad_b[bad_r], K_live, &ra, &rb_t
                    );
                    ok = (ra == row_tag_a[bad_r] && rb_t == row_tag_b[bad_r]);
                } else {
                    uint64_t ra = 0ULL, rb_t = 0ULL;
                    aosoa_row_dual_m61_only_scalar(
                        aosoa, n_cblk, bad_r,
                        KL_a, KH_a, Kpad_a[bad_r], KL_b, KH_b, Kpad_b[bad_r], K_live, &ra, &rb_t
                    );
                    ok = (ra == row_tag_a[bad_r] && rb_t == row_tag_b[bad_r]);
                }

                if (ok) {
                    faults_repaired++;
                } else {
                    write_word(state, aosoa, use_aosoa, K_live, n_cblk, bad_r, bad_c, bad_val);
                    uncorrectable_detected++;
                }
            } else if (anomaly_seen) {
                uncorrectable_detected++;
            }

            /* Reactive Adaptive_S8_S1 state machine */
            if (tier == 5) {
                if (anomaly_seen) {
                    cur_iv = 1;
                    clean_streak = 0;
                } else {
                    clean_streak++;
                    if (clean_streak >= 2 && cur_iv < 8) {
                        cur_iv *= 2;
                        if (cur_iv > 8) cur_iv = 8;
                        clean_streak = 0;
                    }
                }
            }
        }
    }

    double t1 = now_us();

    /* SplitMix64 avalanche digest in canonical row-major order */
    uint64_t h = 0xcbf29ce484222325ULL;
    if (use_aosoa) {
        for (int32_t i = 0; i < N; ++i) {
            size_t rb = (size_t)(i >> 3);
            size_t r = (size_t)(i & 7);
            size_t rb_base = rb * (size_t)n_cblk * 64ULL + r;
            for (int32_t p = 0; p < K_live; ++p) {
                size_t cb = (size_t)(p >> 3);
                size_t c = (size_t)(p & 7);
                h = splitmix64(h ^ aosoa[rb_base + cb * 64ULL + c * 8ULL]);
            }
        }
    } else {
        for (size_t idx = 0; idx < n_words; ++idx) {
            h = splitmix64(h ^ state[idx]);
        }
    }

    free(state); free(aosoa); free(row_p); free(row_tag_a); free(row_tag_b);
    free(col_p); free(e_row); free(e_col);
    free(scrub_rp); free(scrub_tag_a); free(scrub_tag_b); free(W);
    free(KL_a); free(KH_a); free(Kpad_a); free(KL0_a); free(KL1_a); free(KH0_a); free(KH1_a);
    free(KL_b); free(KH_b); free(Kpad_b); free(KL0_b); free(KL1_b); free(KH0_b); free(KH1_b);
    free(stale_row); free(e_col_vec);

    out->elapsed_us = t1 - t0;
    out->output_digest = h;
    out->ecc_meta_bytes = ecc_meta_bytes;
    out->traffic_bytes = traffic_bytes;
    out->faults_repaired = faults_repaired;
    out->uncorrectable_detected = uncorrectable_detected;
    out->scrub_count = scrub_count;
    out->rekey_count = rekey_count;
    out->avx512_ifma_used = avx512_used;
    out->aosoa_used = use_aosoa;
    out->rekey_used = use_rekey;
    out->auth_bits = is_dual ? 122 : 0;
    return 0;
}
