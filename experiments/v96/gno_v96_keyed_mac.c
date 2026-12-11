/*
 * GPU-Native OS v9.6 (GNO-KEYED-MAC-BFT-TIER)
 * Prime-Field F_{2^61-1} Carter-Wegman Keyed Incremental Row MAC (T2-Auth)
 * vs. Unkeyed Mod-2^64 Weighted Row Sum (T2+ from v9.3/v9.5).
 *
 * First-Principles Mathematical Discovery:
 *   - Over Z/2^64Z, ANY odd weight W satisfies (2^63) * W == 2^63 (mod 2^64).
 *     Therefore, a 4-corner MSB-only fault (mask = 0x8000000000000000ULL) cancels
 *     BOTH 2D-XOR parities AND mod-2^64 weighted row sums (2^63 + 2^63 == 0 mod 2^64),
 *     even if W is secret!
 *   - Moving the incremental row MAC to the Mersenne prime field F_P (P = 2^61 - 1)
 *     by splitting each 64-bit word into (lo32, hi32) < 2^32 < P with secret per-column
 *     field keys (KL[p], KH[p]) and per-row nonce pad Kpad[i] eliminates ALL zero-divisors
 *     and MSB involutions:
 *       row_tag[i] = (Kpad[i] + sum_p (lo32(S[i,p])*KL[p] + hi32(S[i,p])*KH[p])) mod P
 *   - Incremental dirty update remains strictly O(1) using division-free Mersenne folding.
 *   - Same metadata size as T2+: (2*N + K_live) * 8 bytes (0.391% at 4 MB).
 *   - Honest scope boundary: provides 61-bit per-row (122-bit 2-row) Carter-Wegman
 *     universal-hash integrity under a secret device key; for 128-bit single-row
 *     cryptographic MACs, pair with a 128-bit Poly1305/GHASH tag.
 *
 * Compiles with: gcc -O3 -march=native -Wall -Wextra -shared -fPIC gno_v96_keyed_mac.c -o libgno_v96.so
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const uint64_t MERSENNE61 = (1ULL << 61) - 1ULL;

typedef struct {
    double elapsed_us;
    uint64_t output_digest;
    uint64_t ecc_meta_bytes;
    uint64_t traffic_bytes;
    int32_t faults_repaired;
    int32_t uncorrectable_detected;
} KeyedMacResult;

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

/*
 * tier:
 *   0 = T2p_mod2_64_unkeyed  (v9.3/v9.5: 2D-XOR + mod-2^64 weighted sum; vulnerable to 4-corner MSB-only!)
 *   1 = T2a_mersenne61_mac   (v9.6: 2D-XOR + keyed prime-field F_{2^61-1} Carter-Wegman row MAC)
 *
 * fault_mode:
 *   0 = none
 *   1 = single_word_64bit_burst
 *   2 = two_word_same_row
 *   3 = four_corner_same_mask       (0xA5A5F00D12345678)
 *   4 = four_corner_msb_involution  (0x8000000000000000 -> defeats mod-2^64, caught by F_{2^61-1}!)
 */
int gno_v96_run_auth_tier(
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
    KeyedMacResult *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;

    size_t n_words = (size_t)N * (size_t)K_live;
    size_t alloc_bytes = ((n_words * 8 + 63) / 64) * 64;
    uint64_t * restrict state = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t * restrict row_p = (uint64_t *)calloc((size_t)N, sizeof(uint64_t));
    uint64_t * restrict row_tag = (uint64_t *)calloc((size_t)N, sizeof(uint64_t));
    uint64_t * restrict col_p = (uint64_t *)calloc((size_t)K_live, sizeof(uint64_t));
    uint64_t * restrict e_row = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
    uint64_t * restrict e_col = (uint64_t *)malloc((size_t)K_live * sizeof(uint64_t));
    uint64_t * restrict W = (tier == 0) ? (uint64_t *)malloc((size_t)K_live * sizeof(uint64_t)) : NULL;
    uint64_t * restrict KL = (tier == 1) ? (uint64_t *)malloc((size_t)K_live * sizeof(uint64_t)) : NULL;
    uint64_t * restrict KH = (tier == 1) ? (uint64_t *)malloc((size_t)K_live * sizeof(uint64_t)) : NULL;
    uint64_t * restrict Kpad = (tier == 1) ? (uint64_t *)malloc((size_t)N * sizeof(uint64_t)) : NULL;

    if (!state || !row_p || !row_tag || !col_p || !e_row || !e_col ||
        (tier == 0 && !W) || (tier == 1 && (!KL || !KH || !Kpad))) {
        free(state); free(row_p); free(row_tag); free(col_p);
        free(e_row); free(e_col); free(W); free(KL); free(KH); free(Kpad);
        return -2;
    }

    memcpy(state, X_init, n_words * sizeof(uint64_t));
    if (tier == 0) {
        for (int32_t p = 0; p < K_live; ++p) {
            W[p] = splitmix64((uint64_t)(p + 1) * 0x9E3779B97F4A7C15ULL) | 1ULL;
        }
    } else {
        for (int32_t p = 0; p < K_live; ++p) {
            uint64_t kl = splitmix64(secret_k0 ^ ((uint64_t)p * 2ULL + 1ULL)) & MERSENNE61;
            uint64_t kh = splitmix64(secret_k0 ^ ((uint64_t)p * 2ULL + 2ULL)) & MERSENNE61;
            KL[p] = (kl == 0 || kl == MERSENNE61) ? 1ULL : kl;
            KH[p] = (kh == 0 || kh == MERSENNE61) ? 3ULL : kh;
        }
        for (int32_t i = 0; i < N; ++i) {
            uint64_t pad = splitmix64(secret_k1 ^ (uint64_t)(i + 1)) & MERSENNE61;
            Kpad[i] = (pad >= MERSENNE61) ? 0ULL : pad;
        }
    }

    uint64_t ecc_meta_bytes = (uint64_t)(2 * N + K_live) * 8ULL;
    uint64_t traffic_bytes = 0;
    int32_t faults_repaired = 0;
    int32_t uncorrectable_detected = 0;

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
        } else {
            __uint128_t acc = Kpad[i];
            for (int32_t p = 0; p < K_live; ++p) {
                uint64_t v = row[p];
                rp ^= v;
                col_p[p] ^= v;
                uint64_t lo = v & 0xFFFFFFFFULL;
                uint64_t hi = v >> 32;
                acc += (__uint128_t)lo * (__uint128_t)KL[p] + (__uint128_t)hi * (__uint128_t)KH[p];
                if ((p & 63) == 63) acc = mod_m61_u128(acc);
            }
            row_p[i] = rp;
            row_tag[i] = mod_m61_u128(acc);
        }
    }
    traffic_bytes += (uint64_t)n_words * 8ULL + ecc_meta_bytes;

    int32_t inject_ep = epochs / 2;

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
        if (fault_mode != 0 && ep == inject_ep) {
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
                /* 4-corner MSB-only involution: 2^63 * W == 2^63 (mod 2^64) for ALL odd W! */
                uint64_t msb = 0x8000000000000000ULL;
                state[(size_t)r1 * K_live + c1] ^= msb;
                state[(size_t)r1 * K_live + c2] ^= msb;
                state[(size_t)r2 * K_live + c1] ^= msb;
                state[(size_t)r2 * K_live + c2] ^= msb;
            }
        }

        /* 3. Fused Single-Pass Scrub */
        if ((ep + 1) % scrub_interval == 0 || ep == epochs - 1) {
            memset(e_col, 0, (size_t)K_live * sizeof(uint64_t));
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
                } else {
                    __uint128_t acc = Kpad[i];
                    for (int32_t p = 0; p < K_live; ++p) {
                        uint64_t v = row[p];
                        rp ^= v;
                        e_col[p] ^= v;
                        uint64_t lo = v & 0xFFFFFFFFULL;
                        uint64_t hi = v >> 32;
                        acc += (__uint128_t)lo * (__uint128_t)KL[p] + (__uint128_t)hi * (__uint128_t)KH[p];
                        if ((p & 63) == 63) acc = mod_m61_u128(acc);
                    }
                    computed_tag = mod_m61_u128(acc);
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

            if (bad_r_cnt == 1 && bad_c_cnt == 1 && bad_tag_cnt <= 1 && e_row[bad_r] == e_col[bad_c]) {
                size_t idx = (size_t)bad_r * K_live + bad_c;
                uint64_t bad_val = state[idx];
                state[idx] = bad_val ^ e_row[bad_r];
                const uint64_t * restrict row = state + (size_t)bad_r * K_live;
                uint64_t recheck = 0ULL;
                if (tier == 0) {
                    for (int32_t p = 0; p < K_live; ++p) recheck += row[p] * W[p];
                } else {
                    __uint128_t acc = Kpad[bad_r];
                    for (int32_t p = 0; p < K_live; ++p) {
                        uint64_t v = row[p];
                        acc += (__uint128_t)(v & 0xFFFFFFFFULL) * (__uint128_t)KL[p] +
                               (__uint128_t)(v >> 32) * (__uint128_t)KH[p];
                        if ((p & 63) == 63) acc = mod_m61_u128(acc);
                    }
                    recheck = mod_m61_u128(acc);
                }
                if (recheck == row_tag[bad_r]) {
                    faults_repaired++;
                } else {
                    state[idx] = bad_val;
                    uncorrectable_detected++;
                }
            } else if (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_tag_cnt > 0) {
                uncorrectable_detected++;
            }
        }
    }

    double t1 = now_us();

    /* SplitMix64 avalanche digest (FNV-1a over Z/2^64Z also has an MSB involution!) */
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t idx = 0; idx < n_words; ++idx) {
        h = splitmix64(h ^ state[idx]);
    }

    free(state); free(row_p); free(row_tag); free(col_p);
    free(e_row); free(e_col); free(W); free(KL); free(KH); free(Kpad);

    out->elapsed_us = t1 - t0;
    out->output_digest = h;
    out->ecc_meta_bytes = ecc_meta_bytes;
    out->traffic_bytes = traffic_bytes;
    out->faults_repaired = faults_repaired;
    out->uncorrectable_detected = uncorrectable_detected;
    return 0;
}
