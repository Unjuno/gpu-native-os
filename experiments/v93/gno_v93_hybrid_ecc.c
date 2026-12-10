/*
 * GPU-Native OS v9.3 (GNO-HYBRID-ECC-OS)
 * 2D-XOR + Position-Weighted Mod-2^64 Row-Sum Hybrid ECC (T2+)
 * & Out-of-L2 (4 MB / 16 MB) Memory-Bandwidth-Bound Pareto Crossover Benchmark.
 *
 * Closes the v9.2 4-corner identical-mask rectangle blind spot:
 *   - T2+ adds one 64-bit position-weighted row checksum:
 *       row_wsum[i] = sum_{p=0..K_live-1} state[i, p] * W[p]  (mod 2^64)
 *     where W[p] = (splitmix64(p + 1) | 1ULL) is a unique odd 64-bit weight per column.
 *   - O(1) incremental update on dirty write:
 *       old = state[i, p]; nv = old ^ delta; state[i, p] = nv;
 *       row_wsum[i] += (nv - old) * W[p];
 *   - Single fused scrub pass computes row_p, col_p, and row_wsum simultaneously
 *     with ZERO extra DRAM read traffic over T2.
 *   - Metadata overhead of T2+: (2*N + K_live) * 8 bytes:
 *       - 64x128 (64 KB):     2,048 B  (3.125% vs 100% T3 = 32.0x smaller)
 *       - 512x1024 (4 MB):   16,384 B  (0.391% vs 100% T3 = 256.0x smaller)
 *       - 1024x2048 (16 MB): 32,768 B  (0.195% vs 100% T3 = 512.0x smaller)
 *   - Honest scope boundary: W[p] is non-keyed/public, so this protects against
 *     hardware/cosmic-ray/4-corner faults, NOT a white-box cryptographic adversary.
 *
 * Compiles with: gcc -O3 -march=native -Wall -Wextra -shared -fPIC gno_v93_hybrid_ecc.c -o libgno_v93.so
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    double elapsed_us;
    uint64_t output_digest;
    uint64_t ecc_meta_bytes;
    uint64_t traffic_bytes;
    int32_t faults_repaired;
    int32_t uncorrectable_detected;
} HybridEccResult;

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t col_weight(int32_t p) {
    uint64_t z = (uint64_t)(p + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return z | 1ULL; /* odd weight: invertible mod 2^64 */
}

static inline void scrub_2d_xor_only(
    const uint64_t * restrict state,
    const uint64_t * restrict row_p,
    uint64_t * restrict e_row,
    uint64_t * restrict e_col,
    int32_t N,
    int32_t K_live,
    int32_t *out_bad_r_cnt,
    int32_t *out_bad_r
) {
    memset(e_col, 0, (size_t)K_live * sizeof(uint64_t));
    int32_t bad_r_cnt = 0, bad_r = -1;
    for (int32_t i = 0; i < N; ++i) {
        const uint64_t * restrict row = state + (size_t)i * K_live;
        uint64_t rp = 0ULL;
        for (int32_t p = 0; p < K_live; ++p) {
            uint64_t v = row[p];
            rp ^= v;
            e_col[p] ^= v;
        }
        uint64_t syn = rp ^ row_p[i];
        e_row[i] = syn;
        if (syn != 0ULL) {
            bad_r_cnt++;
            bad_r = i;
        }
    }
    *out_bad_r_cnt = bad_r_cnt;
    *out_bad_r = bad_r;
}

static inline void scrub_2d_xor_wsum(
    const uint64_t * restrict state,
    const uint64_t * restrict row_p,
    const uint64_t * restrict row_wsum,
    const uint64_t * restrict W,
    uint64_t * restrict e_row,
    uint64_t * restrict e_col,
    int32_t N,
    int32_t K_live,
    int32_t *out_bad_r_cnt,
    int32_t *out_bad_r,
    int32_t *out_bad_wsum_cnt
) {
    memset(e_col, 0, (size_t)K_live * sizeof(uint64_t));
    int32_t bad_r_cnt = 0, bad_r = -1, bad_wsum_cnt = 0;
    for (int32_t i = 0; i < N; ++i) {
        const uint64_t * restrict row = state + (size_t)i * K_live;
        uint64_t rp = 0ULL;
        uint64_t ws = 0ULL;
        for (int32_t p = 0; p < K_live; ++p) {
            uint64_t v = row[p];
            rp ^= v;
            e_col[p] ^= v;
            ws += v * W[p];
        }
        uint64_t syn = rp ^ row_p[i];
        e_row[i] = syn;
        if (syn != 0ULL) {
            bad_r_cnt++;
            bad_r = i;
        }
        if (ws != row_wsum[i]) {
            bad_wsum_cnt++;
        }
    }
    *out_bad_r_cnt = bad_r_cnt;
    *out_bad_r = bad_r;
    *out_bad_wsum_cnt = bad_wsum_cnt;
}

/*
 * tier:
 *   0 = T0_undo_only
 *   1 = T1_1d_col_parity
 *   2 = T2_2d_xor_scrub
 *   3 = T2p_2dxor_wsum (2D-XOR + position-weighted mod-2^64 row sum)
 *   4 = T3_full_mirror_dmr
 *
 * fault_mode:
 *   0 = none
 *   1 = single_word_64bit_burst
 *   2 = two_word_same_row
 *   3 = four_corner_rectangle_same_mask (0xA5A5F00D12345678)
 *   4 = four_corner_all_ones_mask       (0xFFFFFFFFFFFFFFFF)
 */
int gno_v93_run_hybrid_tier(
    int32_t N,
    int32_t K_live,
    int32_t epochs,
    int32_t dirty_per_epoch,
    int32_t scrub_interval,
    int32_t tier,
    int32_t fault_mode,
    const uint64_t *X_init,
    HybridEccResult *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0 || scrub_interval <= 0) return -1;

    size_t n_words = (size_t)N * (size_t)K_live;
    size_t alloc_bytes = ((n_words * 8 + 63) / 64) * 64;
    uint64_t * restrict state = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t * restrict row_p = (tier == 2 || tier == 3) ? (uint64_t *)calloc((size_t)N, sizeof(uint64_t)) : NULL;
    uint64_t * restrict row_wsum = (tier == 3) ? (uint64_t *)calloc((size_t)N, sizeof(uint64_t)) : NULL;
    uint64_t * restrict col_p = (tier == 1 || tier == 2 || tier == 3) ? (uint64_t *)calloc((size_t)K_live, sizeof(uint64_t)) : NULL;
    uint64_t * restrict W = (tier == 3) ? (uint64_t *)malloc((size_t)K_live * sizeof(uint64_t)) : NULL;
    uint64_t * restrict mirror = (tier == 4) ? (uint64_t *)aligned_alloc(64, alloc_bytes) : NULL;
    uint64_t * restrict e_row = (tier == 2 || tier == 3) ? (uint64_t *)malloc((size_t)N * sizeof(uint64_t)) : NULL;
    uint64_t * restrict e_col = (tier == 1 || tier == 2 || tier == 3) ? (uint64_t *)malloc((size_t)K_live * sizeof(uint64_t)) : NULL;

    if (!state ||
        (tier == 1 && (!col_p || !e_col)) ||
        (tier == 2 && (!row_p || !col_p || !e_row || !e_col)) ||
        (tier == 3 && (!row_p || !row_wsum || !col_p || !W || !e_row || !e_col)) ||
        (tier == 4 && !mirror)) {
        free(state); free(row_p); free(row_wsum); free(col_p); free(W); free(mirror); free(e_row); free(e_col);
        return -2;
    }

    memcpy(state, X_init, n_words * sizeof(uint64_t));
    if (tier == 3) {
        for (int32_t p = 0; p < K_live; ++p) W[p] = col_weight(p);
    }

    uint64_t ecc_meta_bytes = 0;
    uint64_t traffic_bytes = 0;
    int32_t faults_repaired = 0;
    int32_t uncorrectable_detected = 0;

    if (tier == 1) ecc_meta_bytes = (uint64_t)K_live * 8ULL;
    else if (tier == 2) ecc_meta_bytes = (uint64_t)(N + K_live) * 8ULL;
    else if (tier == 3) ecc_meta_bytes = (uint64_t)(2 * N + K_live) * 8ULL;
    else if (tier == 4) ecc_meta_bytes = (uint64_t)n_words * 8ULL;

    double t0 = now_us();

    /* Initialize ECC metadata */
    if (tier == 1) {
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t * restrict row = state + (size_t)i * K_live;
            for (int32_t p = 0; p < K_live; ++p) col_p[p] ^= row[p];
        }
        traffic_bytes += (uint64_t)n_words * 8ULL + (uint64_t)K_live * 8ULL;
    } else if (tier == 2) {
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t * restrict row = state + (size_t)i * K_live;
            uint64_t rp = 0ULL;
            for (int32_t p = 0; p < K_live; ++p) {
                uint64_t v = row[p];
                rp ^= v;
                col_p[p] ^= v;
            }
            row_p[i] = rp;
        }
        traffic_bytes += (uint64_t)n_words * 8ULL + (uint64_t)(N + K_live) * 8ULL;
    } else if (tier == 3) {
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t * restrict row = state + (size_t)i * K_live;
            uint64_t rp = 0ULL;
            uint64_t ws = 0ULL;
            for (int32_t p = 0; p < K_live; ++p) {
                uint64_t v = row[p];
                rp ^= v;
                col_p[p] ^= v;
                ws += v * W[p];
            }
            row_p[i] = rp;
            row_wsum[i] = ws;
        }
        traffic_bytes += (uint64_t)n_words * 8ULL + (uint64_t)(2 * N + K_live) * 8ULL;
    } else if (tier == 4) {
        memcpy(mirror, state, n_words * sizeof(uint64_t));
        traffic_bytes += (uint64_t)n_words * 16ULL;
    }

    int32_t inject_ep = epochs / 2;

    for (int32_t ep = 0; ep < epochs; ++ep) {
        /* 1. Committed dirty-actor updates (O(1) incremental parity/checksum update) */
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            int32_t p = (ep * dirty_per_epoch + m) % K_live;
            uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
            if (tier == 0) {
                for (int32_t i = 0; i < N; ++i) {
                    state[(size_t)i * K_live + p] ^= (base + (uint64_t)i * 7ULL);
                }
            } else if (tier == 1) {
                uint64_t col_acc = 0ULL;
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    state[(size_t)i * K_live + p] ^= delta;
                    col_acc ^= delta;
                }
                col_p[p] ^= col_acc;
            } else if (tier == 2) {
                uint64_t col_acc = 0ULL;
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    state[(size_t)i * K_live + p] ^= delta;
                    row_p[i] ^= delta;
                    col_acc ^= delta;
                }
                col_p[p] ^= col_acc;
            } else if (tier == 3) {
                uint64_t col_acc = 0ULL;
                uint64_t wp = W[p];
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    size_t idx = (size_t)i * K_live + p;
                    uint64_t oldv = state[idx];
                    uint64_t newv = oldv ^ delta;
                    state[idx] = newv;
                    row_p[i] ^= delta;
                    row_wsum[i] += (newv - oldv) * wp;
                    col_acc ^= delta;
                }
                col_p[p] ^= col_acc;
            } else if (tier == 4) {
                for (int32_t i = 0; i < N; ++i) {
                    uint64_t delta = base + (uint64_t)i * 7ULL;
                    size_t idx = (size_t)i * K_live + p;
                    state[idx] ^= delta;
                    mirror[idx] ^= delta;
                }
            }
            traffic_bytes += (uint64_t)N * (tier == 4 ? 32ULL : 16ULL);
        }

        /* 2. Inject silent non-dirty memory fault at mid-stream epoch */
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
                uint64_t ones = 0xFFFFFFFFFFFFFFFFULL;
                state[(size_t)r1 * K_live + c1] ^= ones;
                state[(size_t)r1 * K_live + c2] ^= ones;
                state[(size_t)r2 * K_live + c1] ^= ones;
                state[(size_t)r2 * K_live + c2] ^= ones;
            }
        }

        /* 3. Periodic ECC Scrubbing */
        if ((ep + 1) % scrub_interval == 0 || ep == epochs - 1) {
            if (tier == 1) {
                memset(e_col, 0, (size_t)K_live * sizeof(uint64_t));
                for (int32_t i = 0; i < N; ++i) {
                    const uint64_t * restrict row = state + (size_t)i * K_live;
                    for (int32_t p = 0; p < K_live; ++p) e_col[p] ^= row[p];
                }
                int32_t bad_cols = 0;
                for (int32_t p = 0; p < K_live; ++p) {
                    if ((e_col[p] ^ col_p[p]) != 0ULL) bad_cols++;
                }
                if (bad_cols > 0) uncorrectable_detected++;
                traffic_bytes += (uint64_t)n_words * 8ULL;
            } else if (tier == 2) {
                int32_t bad_r_cnt = 0, bad_r = -1;
                scrub_2d_xor_only(state, row_p, e_row, e_col, N, K_live, &bad_r_cnt, &bad_r);
                int32_t bad_c_cnt = 0, bad_c = -1;
                for (int32_t p = 0; p < K_live; ++p) {
                    e_col[p] ^= col_p[p];
                    if (e_col[p] != 0ULL) {
                        bad_c_cnt++;
                        bad_c = p;
                    }
                }
                if (bad_r_cnt == 1 && bad_c_cnt == 1 && e_row[bad_r] == e_col[bad_c]) {
                    state[(size_t)bad_r * K_live + bad_c] ^= e_row[bad_r];
                    faults_repaired++;
                } else if (bad_r_cnt > 0 || bad_c_cnt > 0) {
                    uncorrectable_detected++;
                }
                traffic_bytes += (uint64_t)n_words * 8ULL;
            } else if (tier == 3) {
                int32_t bad_r_cnt = 0, bad_r = -1, bad_wsum_cnt = 0;
                scrub_2d_xor_wsum(state, row_p, row_wsum, W, e_row, e_col, N, K_live,
                                  &bad_r_cnt, &bad_r, &bad_wsum_cnt);
                int32_t bad_c_cnt = 0, bad_c = -1;
                for (int32_t p = 0; p < K_live; ++p) {
                    e_col[p] ^= col_p[p];
                    if (e_col[p] != 0ULL) {
                        bad_c_cnt++;
                        bad_c = p;
                    }
                }
                if (bad_r_cnt == 1 && bad_c_cnt == 1 && bad_wsum_cnt <= 1 && e_row[bad_r] == e_col[bad_c]) {
                    /* Verify repaired word also satisfies row_wsum[bad_r] before accepting! */
                    size_t idx = (size_t)bad_r * K_live + bad_c;
                    uint64_t bad_val = state[idx];
                    uint64_t fixed_val = bad_val ^ e_row[bad_r];
                    state[idx] = fixed_val;
                    /* Re-verify weighted row sum for bad_r to guard against stealth multi-fault */
                    uint64_t check_ws = 0ULL;
                    const uint64_t * restrict row = state + (size_t)bad_r * K_live;
                    for (int32_t p = 0; p < K_live; ++p) check_ws += row[p] * W[p];
                    if (check_ws == row_wsum[bad_r]) {
                        faults_repaired++;
                    } else {
                        state[idx] = bad_val; /* revert and escalate */
                        uncorrectable_detected++;
                    }
                } else if (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_wsum_cnt > 0) {
                    /* Catches 2-word same-row AND 4-corner identical-mask rectangle! */
                    uncorrectable_detected++;
                }
                traffic_bytes += (uint64_t)n_words * 8ULL;
            } else if (tier == 4) {
                for (size_t idx = 0; idx < n_words; ++idx) {
                    if (state[idx] != mirror[idx]) {
                        state[idx] = mirror[idx];
                        faults_repaired++;
                    }
                }
                traffic_bytes += (uint64_t)n_words * 16ULL;
            }
        }
    }

    double t1 = now_us();

    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t idx = 0; idx < n_words; ++idx) {
        h ^= state[idx];
        h *= 0x100000001b3ULL;
    }

    free(state); free(row_p); free(row_wsum); free(col_p); free(W); free(mirror); free(e_row); free(e_col);

    out->elapsed_us = t1 - t0;
    out->output_digest = h;
    out->ecc_meta_bytes = ecc_meta_bytes;
    out->traffic_bytes = traffic_bytes;
    out->faults_repaired = faults_repaired;
    out->uncorrectable_detected = uncorrectable_detected;
    return 0;
}
