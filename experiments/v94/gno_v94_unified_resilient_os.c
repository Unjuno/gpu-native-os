/*
 * GPU-Native OS v9.4 (GNO-UNIFIED-ADAPTIVE-RESILIENT-OS)
 * End-to-End 3-Layer Defense-in-Depth Runtime:
 *   Layer 1 (v9.1): Generational-Handle Capability Isolation (rejects UAF & cross-actor writes in O(1))
 *   Layer 2 (v9.3): T2+ Hybrid ECC (2D-XOR + position-weighted mod-2^64 row checksum, O(1) update)
 *   Layer 3 (v9.4): Online Adaptive Scrub-Interval Controller (s8 <-> s1 exponential backoff)
 *
 * Policies:
 *   0 = Static_S1       (scrub every epoch: lowest MTTD/MTTR, highest clean traffic)
 *   1 = Static_S4       (scrub every 4 epochs)
 *   2 = Static_S8       (scrub every 8 epochs: lowest clean traffic, vulnerable to fault accumulation)
 *   3 = Adaptive_S8_S1  (starts at s8; snaps to s1 on any fault; relaxes 1->2->4->8 after clean cooldown)
 *
 * Scenarios:
 *   0 = clean_steady             (0 faults, 0 capability attacks)
 *   1 = boundary_fault_storm     (epochs 15, 17, 19, 21, 23, 25, 27, 29: 8 single-word bursts on hot row;
 *                                 ep=15 aligns with s8 scrub so Adaptive snaps to s1 before ep=17!)
 *   2 = midwindow_burst_boundary (epochs 17, 19, 21, 23: storm starts mid-window inside s8 cruise ->
 *                                 HONEST REACTIVE BOUNDARY: ep=17 & ep=19 collide before first s8 scrub at ep=23,
 *                                 proving reactive scrubbing detects & escalates cleanly but cannot prevent
 *                                 pre-trigger multi-fault collisions without Static_S1)
 *   3 = composed_storm_and_caps  (boundary_fault_storm + 64 UAF + 64 cross-actor unauthorized write attempts)
 *
 * Compiles with: gcc -O3 -march=native -Wall -Wextra -shared -fPIC gno_v94_unified_resilient_os.c -o libgno_v94.so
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
    int32_t scrubs_executed;
    int32_t faults_injected;
    int32_t faults_repaired;
    int32_t uncorrectable_detected;
    int32_t caps_rejected;
    int32_t final_scrub_interval;
} UnifiedOsResult;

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
    return z | 1ULL;
}

static inline int check_capability(
    const uint32_t * restrict handle_gen,
    const uint32_t * restrict actor_owner,
    int32_t col,
    uint32_t presented_gen,
    uint32_t presented_owner
) {
    return (handle_gen[col] == presented_gen && actor_owner[col] == presented_owner);
}

static inline void scrub_t2p(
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

int gno_v94_run_unified(
    int32_t N,
    int32_t K_live,
    int32_t epochs,
    int32_t dirty_per_epoch,
    int32_t policy,
    int32_t scenario,
    const uint64_t *X_init,
    UnifiedOsResult *out
) {
    if (N <= 0 || K_live <= 0 || epochs <= 0) return -1;

    size_t n_words = (size_t)N * (size_t)K_live;
    size_t alloc_bytes = ((n_words * 8 + 63) / 64) * 64;
    uint64_t * restrict state = (uint64_t *)aligned_alloc(64, alloc_bytes);
    uint64_t * restrict row_p = (uint64_t *)calloc((size_t)N, sizeof(uint64_t));
    uint64_t * restrict row_wsum = (uint64_t *)calloc((size_t)N, sizeof(uint64_t));
    uint64_t * restrict col_p = (uint64_t *)calloc((size_t)K_live, sizeof(uint64_t));
    uint64_t * restrict W = (uint64_t *)malloc((size_t)K_live * sizeof(uint64_t));
    uint64_t * restrict e_row = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
    uint64_t * restrict e_col = (uint64_t *)malloc((size_t)K_live * sizeof(uint64_t));
    uint32_t * restrict handle_gen = (uint32_t *)malloc((size_t)K_live * sizeof(uint32_t));
    uint32_t * restrict actor_owner = (uint32_t *)malloc((size_t)K_live * sizeof(uint32_t));

    if (!state || !row_p || !row_wsum || !col_p || !W || !e_row || !e_col || !handle_gen || !actor_owner) {
        free(state); free(row_p); free(row_wsum); free(col_p); free(W);
        free(e_row); free(e_col); free(handle_gen); free(actor_owner);
        return -2;
    }

    memcpy(state, X_init, n_words * sizeof(uint64_t));
    for (int32_t p = 0; p < K_live; ++p) {
        W[p] = col_weight(p);
        handle_gen[p] = 1U;
        actor_owner[p] = (uint32_t)(p & 15);
    }

    uint64_t ecc_meta_bytes = (uint64_t)(2 * N + K_live) * 8ULL;
    uint64_t traffic_bytes = 0;
    int32_t scrubs_executed = 0;
    int32_t faults_injected = 0;
    int32_t faults_repaired = 0;
    int32_t uncorrectable_detected = 0;
    int32_t caps_rejected = 0;

    int32_t cur_interval = 8;
    if (policy == 0) cur_interval = 1;
    else if (policy == 1) cur_interval = 4;
    else if (policy == 2) cur_interval = 8;
    else cur_interval = 8; /* Adaptive_S8_S1 starts in low-overhead cruise mode */

    int32_t epochs_since_scrub = 0;
    int32_t clean_scrub_streak = 0;

    double t0 = now_us();

    /* Initialize T2+ ECC metadata */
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
    traffic_bytes += (uint64_t)n_words * 8ULL + ecc_meta_bytes;

    for (int32_t ep = 0; ep < epochs; ++ep) {
        /* 0. Capability attacks in scenario 3 (64 UAF + 64 cross-actor unauthorized writes) */
        if (scenario == 3 && ep == 8) {
            for (int32_t k = 0; k < 64; ++k) {
                int32_t target_col = k % K_live;
                /* Stale-generation UAF attempt (gen 0 != live gen 1) */
                if (!check_capability(handle_gen, actor_owner, target_col, 0U, actor_owner[target_col])) {
                    caps_rejected++;
                } else {
                    state[target_col] ^= 0xDEAD0000DEAD0000ULL;
                }
                /* Cross-actor unauthorized write attempt (wrong owner) */
                if (!check_capability(handle_gen, actor_owner, target_col, handle_gen[target_col], actor_owner[target_col] ^ 1U)) {
                    caps_rejected++;
                } else {
                    state[target_col] ^= 0xBAD00000BAD00000ULL;
                }
            }
        }

        /* 1. Authorized dirty-actor updates with O(1) capability check + T2+ ECC update */
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            int32_t p = (ep * dirty_per_epoch + m) % K_live;
            if (!check_capability(handle_gen, actor_owner, p, handle_gen[p], actor_owner[p])) {
                caps_rejected++;
                continue;
            }
            uint64_t base = 0x9E3779B97F4A7C15ULL + (uint64_t)ep * 31ULL + (uint64_t)p;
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
            traffic_bytes += (uint64_t)N * 16ULL;
        }

        /* 2. Fault-storm injection (single-word 64-bit bursts on hot row r_hot) */
        int32_t r_hot = N / 3;
        if (scenario == 1 || scenario == 3) {
            /* Boundary-aligned storm: ep in {15, 17, 19, 21, 23, 25, 27, 29} */
            if (ep >= 15 && ep <= 29 && ((ep - 15) % 2 == 0)) {
                int32_t c_idx = (K_live / 4 + ((ep - 15) / 2) * 3) % K_live;
                uint64_t mask = 0xA5A5F00D12345678ULL ^ ((uint64_t)ep * 0x102030405060708ULL);
                state[(size_t)r_hot * K_live + c_idx] ^= mask;
                faults_injected++;
            }
        } else if (scenario == 2) {
            /* Mid-window adversarial storm: ep in {17, 19, 21, 23} inside s8 cruise [16..23] */
            if (ep >= 17 && ep <= 23 && ((ep - 17) % 2 == 0)) {
                int32_t c_idx = (K_live / 4 + ((ep - 17) / 2) * 3) % K_live;
                uint64_t mask = 0xCAFEBABE11223344ULL ^ ((uint64_t)ep * 0x0F0E0D0C0B0A0908ULL);
                state[(size_t)r_hot * K_live + c_idx] ^= mask;
                faults_injected++;
            }
        }

        /* 3. Periodic / Adaptive T2+ ECC Scrubbing */
        epochs_since_scrub++;
        if (epochs_since_scrub >= cur_interval || ep == epochs - 1) {
            epochs_since_scrub = 0;
            scrubs_executed++;
            int32_t bad_r_cnt = 0, bad_r = -1, bad_wsum_cnt = 0;
            scrub_t2p(state, row_p, row_wsum, W, e_row, e_col, N, K_live,
                      &bad_r_cnt, &bad_r, &bad_wsum_cnt);
            int32_t bad_c_cnt = 0, bad_c = -1;
            for (int32_t p = 0; p < K_live; ++p) {
                e_col[p] ^= col_p[p];
                if (e_col[p] != 0ULL) {
                    bad_c_cnt++;
                    bad_c = p;
                }
            }
            traffic_bytes += (uint64_t)n_words * 8ULL;

            int32_t event_found = 0;
            if (bad_r_cnt == 1 && bad_c_cnt == 1 && bad_wsum_cnt <= 1 && e_row[bad_r] == e_col[bad_c]) {
                size_t idx = (size_t)bad_r * K_live + bad_c;
                uint64_t bad_val = state[idx];
                state[idx] = bad_val ^ e_row[bad_r];
                uint64_t check_ws = 0ULL;
                const uint64_t * restrict row = state + (size_t)bad_r * K_live;
                for (int32_t p = 0; p < K_live; ++p) check_ws += row[p] * W[p];
                if (check_ws == row_wsum[bad_r]) {
                    faults_repaired++;
                } else {
                    state[idx] = bad_val;
                    uncorrectable_detected++;
                }
                event_found = 1;
            } else if (bad_r_cnt > 0 || bad_c_cnt > 0 || bad_wsum_cnt > 0) {
                uncorrectable_detected++;
                event_found = 1;
            }

            /* Layer 3: Adaptive Scrub-Interval Controller (policy == 3) */
            if (policy == 3) {
                if (event_found) {
                    cur_interval = 1;
                    clean_scrub_streak = 0;
                } else {
                    clean_scrub_streak++;
                    if (cur_interval < 8 && clean_scrub_streak >= 4) {
                        cur_interval *= 2;
                        if (cur_interval > 8) cur_interval = 8;
                        clean_scrub_streak = 0;
                    }
                }
            }
        }
    }

    double t1 = now_us();

    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t idx = 0; idx < n_words; ++idx) {
        h ^= state[idx];
        h *= 0x100000001b3ULL;
    }

    free(state); free(row_p); free(row_wsum); free(col_p); free(W);
    free(e_row); free(e_col); free(handle_gen); free(actor_owner);

    out->elapsed_us = t1 - t0;
    out->output_digest = h;
    out->ecc_meta_bytes = ecc_meta_bytes;
    out->traffic_bytes = traffic_bytes;
    out->scrubs_executed = scrubs_executed;
    out->faults_injected = faults_injected;
    out->faults_repaired = faults_repaired;
    out->uncorrectable_detected = uncorrectable_detected;
    out->caps_rejected = caps_rejected;
    out->final_scrub_interval = cur_interval;
    return 0;
}
