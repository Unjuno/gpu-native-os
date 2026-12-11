/*
 * GPU-Native OS v9.7 (GNO-AVX512-F61-ADAPTIVE-AUTH)
 * 8-Wide AVX-512 IFMA Prime-Field F_{2^61-1} Carter-Wegman Row MAC
 * with Reactive Adaptive_S8_S1 Scrubbing.
 *
 * Architectural Breakthrough over v9.6:
 *   - In v9.6, T2a_mersenne61_mac closed the Z/2^64Z 4-corner MSB-involution
 *     blind spot (0x8000000000000000), but scalar __uint128_t MAC prevented
 *     AVX-512 vectorization (3.69x-4.38x CPU latency overhead at 4 MB).
 *   - Here, each 61-bit key is pre-split into 52-bit low and 9-bit high limbs:
 *       KL[p] = KL0[p] + 2^52 * KL1[p]   (KL0 < 2^52, KL1 < 2^9)
 *       KH[p] = KH0[p] + 2^52 * KH1[p]   (KH0 < 2^52, KH1 < 2^9)
 *   - A single fused 8-wide AVX-512 IFMA loop computes row XOR, column XOR,
 *     and (acc_lo, acc_hi) with 6 IFMA instructions per 8 words and ZERO
 *     modular reductions inside the inner loop (folding only every 1024 words).
 *   - Reactive Adaptive_S8_S1 scrubbing runs at scrub_interval = 8 in clean
 *     steady state, drops immediately to 1 upon any syndrome or MAC mismatch,
 *     and doubles back 1 -> 2 -> 4 -> 8 after 2 consecutive clean scrubs.
 *
 * Compiles with:
 *   gcc -O3 -march=native -Wall -Wextra -shared -fPIC \
 *       experiments/v97/gno_v97_simd_f61_adaptive.c -o experiments/v97/libgno_v97.so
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

typedef struct {
    double elapsed_us;
    uint64_t output_digest;
    uint64_t ecc_meta_bytes;
    uint64_t traffic_bytes;
    int32_t faults_repaired;
    int32_t uncorrectable_detected;
    int32_t scrub_count;
    int32_t avx512_ifma_used;
} SimdAuthResult;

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

static inline uint64_t row_xor_and_m61_scalar(
    const uint64_t * restrict row,
    uint64_t * restrict col_xor,
    const uint64_t * restrict KL,
    const uint64_t * restrict KH,
    uint64_t kpad,
    int32_t K_live,
    uint64_t *out_rp
) {
    uint64_t rp = 0ULL;
    __uint128_t acc = (__uint128_t)kpad;
    for (int32_t p = 0; p < K_live; ++p) {
        uint64_t v = row[p];
        rp ^= v;
        col_xor[p] ^= v;
        uint64_t lo = v & 0xFFFFFFFFULL;
        uint64_t hi = v >> 32;
        acc += (__uint128_t)lo * (__uint128_t)KL[p] + (__uint128_t)hi * (__uint128_t)KH[p];
        if ((p & 63) == 63) acc = mod_m61_u128(acc);
    }
    *out_rp = rp;
    return mod_m61_u128(acc);
}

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

static inline uint64_t row_xor_and_m61_avx512(
    const uint64_t * restrict row,
    uint64_t * restrict col_xor,
    const uint64_t * restrict KL0,
    const uint64_t * restrict KL1,
    const uint64_t * restrict KH0,
    const uint64_t * restrict KH1,
    const uint64_t * restrict KL,
    const uint64_t * restrict KH,
    uint64_t kpad,
    int32_t K_live,
    uint64_t *out_rp
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    __m512i v_rp = _mm512_setzero_si512();
    uint64_t rp_scalar = 0ULL;
    __uint128_t row_acc = (__uint128_t)kpad;

    int32_t p = 0;
    while (p + 8 <= K_live) {
        int32_t blk_end = p + 1024;
        if (blk_end > K_live) blk_end = K_live;
        int32_t vec_end = blk_end - ((blk_end - p) & 7);

        __m512i acc_lo = _mm512_setzero_si512();
        __m512i acc_hi = _mm512_setzero_si512();

        for (; p < vec_end; p += 8) {
            __m512i v = _mm512_loadu_si512((const void *)(row + p));
            v_rp = _mm512_xor_si512(v_rp, v);
            __m512i ec = _mm512_load_si512((const void *)(col_xor + p));
            _mm512_store_si512((void *)(col_xor + p), _mm512_xor_si512(ec, v));

            __m512i v_lo = _mm512_and_si512(v, v_mask32);
            __m512i v_hi = _mm512_srli_epi64(v, 32);

            __m512i kl0 = _mm512_load_si512((const void *)(KL0 + p));
            __m512i kl1 = _mm512_load_si512((const void *)(KL1 + p));
            __m512i kh0 = _mm512_load_si512((const void *)(KH0 + p));
            __m512i kh1 = _mm512_load_si512((const void *)(KH1 + p));

            acc_lo = _mm512_madd52lo_epu64(acc_lo, v_lo, kl0);
            acc_hi = _mm512_madd52hi_epu64(acc_hi, v_lo, kl0);
            acc_hi = _mm512_madd52lo_epu64(acc_hi, v_lo, kl1);

            acc_lo = _mm512_madd52lo_epu64(acc_lo, v_hi, kh0);
            acc_hi = _mm512_madd52hi_epu64(acc_hi, v_hi, kh0);
            acc_hi = _mm512_madd52lo_epu64(acc_hi, v_hi, kh1);
        }

        __uint128_t sum_lo = hsum_m512_u64(acc_lo);
        __uint128_t sum_hi = hsum_m512_u64(acc_hi);
        row_acc = mod_m61_u128(row_acc + sum_lo + (sum_hi << 52));
    }

    for (; p < K_live; ++p) {
        uint64_t v = row[p];
        rp_scalar ^= v;
        col_xor[p] ^= v;
        uint64_t lo = v & 0xFFFFFFFFULL;
        uint64_t hi = v >> 32;
        row_acc += (__uint128_t)lo * (__uint128_t)KL[p] + (__uint128_t)hi * (__uint128_t)KH[p];
    }

    *out_rp = hxor_m512_u64(v_rp) ^ rp_scalar;
    return mod_m61_u128(row_acc);
}

static inline uint64_t row_m61_only_avx512(
    const uint64_t * restrict row,
    const uint64_t * restrict KL0,
    const uint64_t * restrict KL1,
    const uint64_t * restrict KH0,
    const uint64_t * restrict KH1,
    const uint64_t * restrict KL,
    const uint64_t * restrict KH,
    uint64_t kpad,
    int32_t K_live
) {
    const __m512i v_mask32 = _mm512_set1_epi64(0xFFFFFFFFULL);
    __uint128_t row_acc = (__uint128_t)kpad;

    int32_t p = 0;
    while (p + 8 <= K_live) {
        int32_t blk_end = p + 1024;
        if (blk_end > K_live) blk_end = K_live;
        int32_t vec_end = blk_end - ((blk_end - p) & 7);

        __m512i acc_lo = _mm512_setzero_si512();
        __m512i acc_hi = _mm512_setzero_si512();

        for (; p < vec_end; p += 8) {
            __m512i v = _mm512_loadu_si512((const void *)(row + p));
            __m512i v_lo = _mm512_and_si512(v, v_mask32);
            __m512i v_hi = _mm512_srli_epi64(v, 32);

            __m512i kl0 = _mm512_load_si512((const void *)(KL0 + p));
            __m512i kl1 = _mm512_load_si512((const void *)(KL1 + p));
            __m512i kh0 = _mm512_load_si512((const void *)(KH0 + p));
            __m512i kh1 = _mm512_load_si512((const void *)(KH1 + p));

            acc_lo = _mm512_madd52lo_epu64(acc_lo, v_lo, kl0);
            acc_hi = _mm512_madd52hi_epu64(acc_hi, v_lo, kl0);
            acc_hi = _mm512_madd52lo_epu64(acc_hi, v_lo, kl1);

            acc_lo = _mm512_madd52lo_epu64(acc_lo, v_hi, kh0);
            acc_hi = _mm512_madd52hi_epu64(acc_hi, v_hi, kh0);
            acc_hi = _mm512_madd52lo_epu64(acc_hi, v_hi, kh1);
        }

        __uint128_t sum_lo = hsum_m512_u64(acc_lo);
        __uint128_t sum_hi = hsum_m512_u64(acc_hi);
        row_acc = mod_m61_u128(row_acc + sum_lo + (sum_hi << 52));
    }

    for (; p < K_live; ++p) {
        uint64_t v = row[p];
        uint64_t lo = v & 0xFFFFFFFFULL;
        uint64_t hi = v >> 32;
        row_acc += (__uint128_t)lo * (__uint128_t)KL[p] + (__uint128_t)hi * (__uint128_t)KH[p];
    }

    return mod_m61_u128(row_acc);
}
#endif

static inline size_t round_up_64(size_t bytes) {
    return ((bytes + 63ULL) / 64ULL) * 64ULL;
}

/*
 * tier:
 *   0 = T2p_mod2_64_unkeyed         (v9.3/v9.6 baseline)
 *   1 = T2a_scalar_m61              (v9.6 scalar __uint128_t F_{2^61-1} MAC)
 *   2 = T2a_avx512_ifma_m61         (8-wide AVX-512 IFMA F_{2^61-1} MAC, static scrub_interval)
 *   3 = T2a_avx512_adaptive_S8_S1   (8-wide AVX-512 IFMA F_{2^61-1} MAC + reactive S8->S1->S2->S4->S8)
 *
 * fault_mode:
 *   0 = none
 *   1 = single_word_64bit_burst     (at ep = epochs/2)
 *   2 = two_word_same_row           (at ep = epochs/2)
 *   3 = four_corner_same_mask       (at ep = epochs/2)
 *   4 = four_corner_msb_involution  (0x8000000000000000 at ep = epochs/2)
 *   5 = boundary_fault_storm        (8 single-word 64-bit bursts at ep = 7..14)
 */
int gno_v97_run_simd_auth(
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
    SimdAuthResult *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;
    if (tier < 0 || tier > 3 || fault_mode < 0 || fault_mode > 5) return -1;
    if (!X_init || !out) return -1;

    size_t n_words = (size_t)N * (size_t)K_live;
    size_t state_bytes_alloc = round_up_64(n_words * sizeof(uint64_t));
    size_t k_bytes_alloc = round_up_64((size_t)K_live * sizeof(uint64_t));
    size_t n_bytes_alloc = round_up_64((size_t)N * sizeof(uint64_t));

    uint64_t * restrict state = (uint64_t *)aligned_alloc(64, state_bytes_alloc);
    uint64_t * restrict row_p = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict row_tag = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict col_p = (uint64_t *)aligned_alloc(64, k_bytes_alloc);
    uint64_t * restrict e_row = (uint64_t *)aligned_alloc(64, n_bytes_alloc);
    uint64_t * restrict e_col = (uint64_t *)aligned_alloc(64, k_bytes_alloc);

    uint64_t * restrict W = (tier == 0) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL = (tier >= 1) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH = (tier >= 1) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict Kpad = (tier >= 1) ? (uint64_t *)aligned_alloc(64, n_bytes_alloc) : NULL;
    uint64_t * restrict KL0 = (tier >= 2) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KL1 = (tier >= 2) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH0 = (tier >= 2) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;
    uint64_t * restrict KH1 = (tier >= 2) ? (uint64_t *)aligned_alloc(64, k_bytes_alloc) : NULL;

    if (!state || !row_p || !row_tag || !col_p || !e_row || !e_col ||
        (tier == 0 && !W) ||
        (tier >= 1 && (!KL || !KH || !Kpad)) ||
        (tier >= 2 && (!KL0 || !KL1 || !KH0 || !KH1))) {
        free(state); free(row_p); free(row_tag); free(col_p);
        free(e_row); free(e_col); free(W); free(KL); free(KH); free(Kpad);
        free(KL0); free(KL1); free(KH0); free(KH1);
        return -2;
    }

    memset(row_p, 0, n_bytes_alloc);
    memset(row_tag, 0, n_bytes_alloc);
    memset(col_p, 0, k_bytes_alloc);
    memcpy(state, X_init, n_words * sizeof(uint64_t));

    if (tier == 0) {
        for (int32_t p = 0; p < K_live; ++p) {
            W[p] = splitmix64((uint64_t)(p + 1) * 0x9E3779B97F4A7C15ULL) | 1ULL;
        }
    } else {
        for (int32_t p = 0; p < K_live; ++p) {
            uint64_t kl = splitmix64(secret_k0 ^ ((uint64_t)p * 2ULL + 1ULL)) & MERSENNE61;
            uint64_t kh = splitmix64(secret_k0 ^ ((uint64_t)p * 2ULL + 2ULL)) & MERSENNE61;
            KL[p] = (kl == 0ULL || kl == MERSENNE61) ? 1ULL : kl;
            KH[p] = (kh == 0ULL || kh == MERSENNE61) ? 3ULL : kh;
            if (tier >= 2) {
                KL0[p] = KL[p] & MASK52;
                KL1[p] = KL[p] >> 52;
                KH0[p] = KH[p] & MASK52;
                KH1[p] = KH[p] >> 52;
            }
        }
        for (int32_t i = 0; i < N; ++i) {
            uint64_t pad = splitmix64(secret_k1 ^ (uint64_t)(i + 1)) & MERSENNE61;
            Kpad[i] = (pad >= MERSENNE61) ? 0ULL : pad;
        }
    }

    uint64_t ecc_meta_bytes = (uint64_t)(2 * N + K_live) * 8ULL;
    uint64_t traffic_bytes = 0ULL;
    int32_t faults_repaired = 0;
    int32_t uncorrectable_detected = 0;
    int32_t scrub_count = 0;

    int32_t use_avx512 = 0;
#ifdef __AVX512IFMA__
    if (tier >= 2) use_avx512 = 1;
#endif

    double t0 = now_us();

    /* Initialize ECC / MAC metadata */
    for (int32_t i = 0; i < N; ++i) {
        const uint64_t * restrict row = state + (size_t)i * K_live;
        uint64_t rp = 0ULL;
        if (tier == 0) {
            uint64_t ws = 0ULL;
            for (int32_t p = 0; p < K_live; ++p) {
                uint64_t v = row[p];
                rp ^= v;
                col_p[p] ^= v;
                ws += v * W[p];
            }
            row_p[i] = rp;
            row_tag[i] = ws;
        } else if (tier == 1) {
            row_tag[i] = row_xor_and_m61_scalar(row, col_p, KL, KH, Kpad[i], K_live, &rp);
            row_p[i] = rp;
        } else {
#ifdef __AVX512IFMA__
            row_tag[i] = row_xor_and_m61_avx512(
                row, col_p, KL0, KL1, KH0, KH1, KL, KH, Kpad[i], K_live, &rp
            );
#else
            row_tag[i] = row_xor_and_m61_scalar(row, col_p, KL, KH, Kpad[i], K_live, &rp);
#endif
            row_p[i] = rp;
        }
    }
    traffic_bytes += (uint64_t)n_words * 8ULL + ecc_meta_bytes;

    int32_t inject_ep = epochs / 2;
    int32_t cur_iv = (tier == 3) ? 8 : scrub_interval;
    int32_t epochs_since_scrub = 0;
    int32_t clean_streak = 0;

    for (int32_t ep = 0; ep < epochs; ++ep) {
        /* 1. O(1) incremental dirty-actor updates */
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            int32_t p = (ep * dirty_per_epoch + m) % K_live;
            uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
            uint64_t col_acc = 0ULL;
            if (tier == 0) {
                uint64_t wp = W[p];
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    size_t idx = (size_t)i * K_live + p;
                    uint64_t oldv = state[idx];
                    uint64_t newv = oldv ^ delta;
                    state[idx] = newv;
                    row_p[i] ^= delta;
                    row_tag[i] += (newv - oldv) * wp;
                    col_acc ^= delta;
                }
            } else {
                uint64_t kl = KL[p];
                uint64_t kh = KH[p];
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    size_t idx = (size_t)i * K_live + p;
                    uint64_t oldv = state[idx];
                    uint64_t newv = oldv ^ delta;
                    state[idx] = newv;
                    row_p[i] ^= delta;
                    uint64_t c_old = word_contrib_m61(oldv, kl, kh);
                    uint64_t c_new = word_contrib_m61(newv, kl, kh);
                    row_tag[i] = add_m61(sub_m61(row_tag[i], c_old), c_new);
                    col_acc ^= delta;
                }
            }
            col_p[p] ^= col_acc;
            traffic_bytes += (uint64_t)N * 16ULL;
        }

        /* 2. Fault / Adversarial Injection */
        if (fault_mode >= 1 && fault_mode <= 4 && ep == inject_ep) {
            int32_t r1 = N / 3;
            int32_t r2 = (2 * N) / 3;
            int32_t c1 = K_live / 3;
            int32_t c2 = (2 * K_live) / 3;
            uint64_t burst_mask = 0xA5A5F00D12345678ULL;
            if (fault_mode == 1) {
                state[(size_t)r1 * K_live + c1] ^= burst_mask;
            } else if (fault_mode == 2) {
                state[(size_t)r1 * K_live + c1] ^= burst_mask;
                state[(size_t)r1 * K_live + c2] ^= 0x13579BDF2468ACE0ULL;
            } else if (fault_mode == 3) {
                state[(size_t)r1 * K_live + c1] ^= burst_mask;
                state[(size_t)r1 * K_live + c2] ^= burst_mask;
                state[(size_t)r2 * K_live + c1] ^= burst_mask;
                state[(size_t)r2 * K_live + c2] ^= burst_mask;
            } else if (fault_mode == 4) {
                /* 4-corner MSB-only involution: 2^63 * W == 2^63 (mod 2^64) for ALL odd W */
                uint64_t msb = 0x8000000000000000ULL;
                state[(size_t)r1 * K_live + c1] ^= msb;
                state[(size_t)r1 * K_live + c2] ^= msb;
                state[(size_t)r2 * K_live + c1] ^= msb;
                state[(size_t)r2 * K_live + c2] ^= msb;
            }
        } else if (fault_mode == 5 && ep >= 7 && ep < 15) {
            /* Boundary fault storm: 8 consecutive single-word 64-bit bursts (ep = 7..14) */
            int32_t k = ep - 7;
            int32_t r = (N / 5 + k * 7) % N;
            int32_t c = (K_live / 5 + k * 13) % K_live;
            uint64_t mask = splitmix64(0xA5A5F00D12345678ULL ^ (uint64_t)(k + 1));
            if (mask == 0ULL) mask = 0xA5A5F00D12345678ULL;
            state[(size_t)r * K_live + c] ^= mask;
        }

        /* 3. Fused Single-Pass Scrub (static or reactive Adaptive_S8_S1) */
        epochs_since_scrub++;
        int32_t do_scrub = 0;
        if (tier == 3) {
            do_scrub = (epochs_since_scrub >= cur_iv || ep == epochs - 1);
        } else {
            do_scrub = ((ep + 1) % scrub_interval == 0 || ep == epochs - 1);
        }

        if (do_scrub) {
            scrub_count++;
            epochs_since_scrub = 0;
            memset(e_col, 0, k_bytes_alloc);
            int32_t bad_r_cnt = 0, bad_r = -1, bad_tag_cnt = 0;

            for (int32_t i = 0; i < N; ++i) {
                const uint64_t * restrict row = state + (size_t)i * K_live;
                uint64_t rp = 0ULL;
                uint64_t computed_tag = 0ULL;
                if (tier == 0) {
                    uint64_t ws = 0ULL;
                    for (int32_t p = 0; p < K_live; ++p) {
                        uint64_t v = row[p];
                        rp ^= v;
                        e_col[p] ^= v;
                        ws += v * W[p];
                    }
                    computed_tag = ws;
                } else if (tier == 1) {
                    computed_tag = row_xor_and_m61_scalar(
                        row, e_col, KL, KH, Kpad[i], K_live, &rp
                    );
                } else {
#ifdef __AVX512IFMA__
                    computed_tag = row_xor_and_m61_avx512(
                        row, e_col, KL0, KL1, KH0, KH1, KL, KH, Kpad[i], K_live, &rp
                    );
#else
                    computed_tag = row_xor_and_m61_scalar(
                        row, e_col, KL, KH, Kpad[i], K_live, &rp
                    );
#endif
                }
                uint64_t syn = rp ^ row_p[i];
                e_row[i] = syn;
                if (syn != 0ULL) {
                    bad_r_cnt++;
                    bad_r = i;
                }
                if (computed_tag != row_tag[i]) {
                    bad_tag_cnt++;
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
                size_t idx = (size_t)bad_r * K_live + bad_c;
                uint64_t bad_val = state[idx];
                state[idx] = bad_val ^ e_row[bad_r];
                const uint64_t * restrict row = state + (size_t)bad_r * K_live;
                uint64_t recheck = 0ULL;
                if (tier == 0) {
                    for (int32_t p = 0; p < K_live; ++p) recheck += row[p] * W[p];
                } else if (tier == 1) {
                    recheck = row_m61_only_scalar(row, KL, KH, Kpad[bad_r], K_live);
                } else {
#ifdef __AVX512IFMA__
                    recheck = row_m61_only_avx512(
                        row, KL0, KL1, KH0, KH1, KL, KH, Kpad[bad_r], K_live
                    );
#else
                    recheck = row_m61_only_scalar(row, KL, KH, Kpad[bad_r], K_live);
#endif
                }
                if (recheck == row_tag[bad_r]) {
                    faults_repaired++;
                } else {
                    state[idx] = bad_val;
                    uncorrectable_detected++;
                }
            } else if (anomaly_seen) {
                uncorrectable_detected++;
            }

            /* Reactive Adaptive_S8_S1 state machine */
            if (tier == 3) {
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

    /* SplitMix64 avalanche digest (never FNV-1a) */
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t idx = 0; idx < n_words; ++idx) {
        h = splitmix64(h ^ state[idx]);
    }

    free(state); free(row_p); free(row_tag); free(col_p);
    free(e_row); free(e_col); free(W); free(KL); free(KH); free(Kpad);
    free(KL0); free(KL1); free(KH0); free(KH1);

    out->elapsed_us = t1 - t0;
    out->output_digest = h;
    out->ecc_meta_bytes = ecc_meta_bytes;
    out->traffic_bytes = traffic_bytes;
    out->faults_repaired = faults_repaired;
    out->uncorrectable_detected = uncorrectable_detected;
    out->scrub_count = scrub_count;
    out->avx512_ifma_used = use_avx512;
    return 0;
}
