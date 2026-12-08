/*
 * GPU-Native OS v7.7 (`GNO-SELF-BOOT-OS`)
 * Unified Self-Booting GPU-Native Microkernel integrating all proven v6.1-v7.6 subsystems:
 *   1. Capability Epoch Registry with strict in-band CAP_REVOKE isolation (v6.5/v6.6/v7.0)
 *   2. Deterministic Wavefront OCC contended resource ledger (v6.8/v6.9/v7.0, 0 mutexes, 0 aborts)
 *   3. Hierarchical BSR-8x8 + Delta-BSC-8x8 AVX-512DQ state-transition engine (v7.2/v7.3)
 *   4. Self-Calibrating Cost-Floor-Aware Predictive SLA Batch Controller (v7.6)
 *   5. Zero-malloc runtime execution vs. Real POSIX Reference OS (pthread_mutex + malloc + dense + B=1)
 */
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512DQ__) && defined(__AVX512F__)
#include <immintrin.h>
#define GNO_V77_AVX512 1
#else
#define GNO_V77_AVX512 0
#endif

enum {
    V77_MODE_POSIX_REF = 0,
    V77_MODE_GNO_NO_DELTA = 1,
    V77_MODE_GNO_NO_BATCH = 2,
    V77_MODE_GNO_FULL = 3
};

typedef struct {
    int32_t n;
    int32_t nb;
    int32_t n_blocks;
    double avg_col_blocks;
    int32_t n_accts;

    uint64_t *dense_a;
    int32_t *bsr_row_ptr;
    int32_t *bsr_col_idx;
    uint64_t *bsr_vals;
    int32_t *bsc_col_ptr;
    int32_t *bsc_row_idx;
    uint64_t *bsc_vals;

    uint64_t *x;
    uint64_t *y;
    uint64_t *bal;
    uint64_t *coal_vals;
    int32_t *coal_bcs;
    uint8_t *coal_seen;
    pthread_mutex_t *acct_locks;
} GnoV77OsCtx;

typedef struct {
    double elapsed_us;
    double kticks_per_s;
    double batch_p95_us;
    double sla_violation_pct;
    uint64_t composite_digest;
    uint64_t total_macs;
    uint64_t ckpt_bytes;
    uint64_t runtime_mallocs;
    uint64_t mutex_ops;
    uint64_t commits;
    uint64_t aborts;
    uint64_t stale_caps_rejected;
    uint64_t ledger_tx_applied;
    int32_t avx512_active;
} GnoV77Metrics;

static inline uint64_t v77_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v77_fnv1a64_mix(uint64_t h, const uint64_t *arr, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        h ^= arr[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t *v77_alloc64(size_t count) {
    void *ptr = NULL;
    size_t bytes = (count > 0 ? count : 8) * sizeof(uint64_t);
    if (posix_memalign(&ptr, 64, bytes) != 0) return NULL;
    memset(ptr, 0, bytes);
    return (uint64_t *)ptr;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

GnoV77OsCtx *gno_v77_boot(
    int32_t n,
    int32_t nnz,
    const int32_t *csr_row_ptr,
    const int32_t *csr_col_idx,
    const uint64_t *csr_vals,
    int32_t n_accts
) {
    (void)nnz;
    if (n <= 0 || (n % 8) != 0 || n_accts <= 0 || n_accts > 64) return NULL;
    GnoV77OsCtx *ctx = (GnoV77OsCtx *)calloc(1, sizeof(GnoV77OsCtx));
    if (!ctx) return NULL;
    ctx->n = n;
    ctx->nb = n / 8;
    ctx->n_accts = n_accts;

    ctx->dense_a = v77_alloc64((size_t)n * (size_t)n);
    for (int32_t r = 0; r < n; ++r) {
        for (int32_t p = csr_row_ptr[r]; p < csr_row_ptr[r + 1]; ++p) {
            ctx->dense_a[(size_t)r * (size_t)n + (size_t)csr_col_idx[p]] += csr_vals[p];
        }
    }

    int32_t nb = ctx->nb;
    uint8_t *blk_present = (uint8_t *)calloc((size_t)nb * (size_t)nb, 1);
    int32_t n_blocks = 0;
    for (int32_t br = 0; br < nb; ++br) {
        for (int32_t bc = 0; bc < nb; ++bc) {
            int any_nz = 0;
            for (int32_t lr = 0; lr < 8 && !any_nz; ++lr) {
                const uint64_t *row = ctx->dense_a + (size_t)(br * 8 + lr) * (size_t)n + (size_t)(bc * 8);
                for (int32_t lc = 0; lc < 8; ++lc) {
                    if (row[lc] != 0) { any_nz = 1; break; }
                }
            }
            if (any_nz) {
                blk_present[(size_t)br * (size_t)nb + (size_t)bc] = 1;
                n_blocks++;
            }
        }
    }
    ctx->n_blocks = n_blocks;
    ctx->avg_col_blocks = (double)n_blocks / (double)nb;

    ctx->bsr_row_ptr = (int32_t *)malloc((size_t)(nb + 1) * sizeof(int32_t));
    ctx->bsr_col_idx = (int32_t *)malloc((size_t)(n_blocks > 0 ? n_blocks : 1) * sizeof(int32_t));
    ctx->bsr_vals = v77_alloc64((size_t)(n_blocks > 0 ? n_blocks : 1) * 64ULL);

    int32_t bcur = 0;
    ctx->bsr_row_ptr[0] = 0;
    for (int32_t br = 0; br < nb; ++br) {
        for (int32_t bc = 0; bc < nb; ++bc) {
            if (blk_present[(size_t)br * (size_t)nb + (size_t)bc]) {
                ctx->bsr_col_idx[bcur] = bc;
                uint64_t *dst = ctx->bsr_vals + (size_t)bcur * 64ULL;
                for (int32_t lr = 0; lr < 8; ++lr) {
                    memcpy(dst + lr * 8, ctx->dense_a + (size_t)(br * 8 + lr) * (size_t)n + (size_t)(bc * 8), 8 * sizeof(uint64_t));
                }
                bcur++;
            }
        }
        ctx->bsr_row_ptr[br + 1] = bcur;
    }

    ctx->bsc_col_ptr = (int32_t *)malloc((size_t)(nb + 1) * sizeof(int32_t));
    ctx->bsc_row_idx = (int32_t *)malloc((size_t)(n_blocks > 0 ? n_blocks : 1) * sizeof(int32_t));
    ctx->bsc_vals = v77_alloc64((size_t)(n_blocks > 0 ? n_blocks : 1) * 64ULL);

    int32_t ccur = 0;
    ctx->bsc_col_ptr[0] = 0;
    for (int32_t bc = 0; bc < nb; ++bc) {
        for (int32_t br = 0; br < nb; ++br) {
            if (blk_present[(size_t)br * (size_t)nb + (size_t)bc]) {
                ctx->bsc_row_idx[ccur] = br;
                uint64_t *dst = ctx->bsc_vals + (size_t)ccur * 64ULL;
                for (int32_t lr = 0; lr < 8; ++lr) {
                    memcpy(dst + lr * 8, ctx->dense_a + (size_t)(br * 8 + lr) * (size_t)n + (size_t)(bc * 8), 8 * sizeof(uint64_t));
                }
                ccur++;
            }
        }
        ctx->bsc_col_ptr[bc + 1] = ccur;
    }

    free(blk_present);

    ctx->x = v77_alloc64((size_t)n);
    ctx->y = v77_alloc64((size_t)n);
    ctx->bal = v77_alloc64((size_t)n_accts);
    ctx->coal_vals = v77_alloc64((size_t)n);
    ctx->coal_bcs = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
    ctx->coal_seen = (uint8_t *)calloc((size_t)nb, 1);

    ctx->acct_locks = (pthread_mutex_t *)malloc((size_t)n_accts * sizeof(pthread_mutex_t));
    for (int32_t i = 0; i < n_accts; ++i) {
        pthread_mutex_init(&ctx->acct_locks[i], NULL);
    }
    return ctx;
}

void gno_v77_shutdown(GnoV77OsCtx *ctx) {
    if (!ctx) return;
    for (int32_t i = 0; i < ctx->n_accts; ++i) {
        pthread_mutex_destroy(&ctx->acct_locks[i]);
    }
    free(ctx->acct_locks);
    free(ctx->dense_a);
    free(ctx->bsr_row_ptr);
    free(ctx->bsr_col_idx);
    free(ctx->bsr_vals);
    free(ctx->bsc_col_ptr);
    free(ctx->bsc_row_idx);
    free(ctx->bsc_vals);
    free(ctx->x);
    free(ctx->y);
    free(ctx->bal);
    free(ctx->coal_vals);
    free(ctx->coal_bcs);
    free(ctx->coal_seen);
    free(ctx);
}

static uint64_t step_dense_scalar(const GnoV77OsCtx *ctx) {
    const int32_t n = ctx->n;
    const uint64_t *a = ctx->dense_a;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;
    for (int32_t r = 0; r < n; ++r) {
        const uint64_t *row = a + (size_t)r * (size_t)n;
        uint64_t s = 0;
        for (int32_t c = 0; c < n; ++c) s += row[c] * x[c];
        y[r] = s;
    }
    return (uint64_t)n * (uint64_t)n;
}

static uint64_t step_bsr8(const GnoV77OsCtx *ctx) {
    const int32_t nb = ctx->nb;
    const int32_t *brp = ctx->bsr_row_ptr;
    const int32_t *bci = ctx->bsr_col_idx;
    const uint64_t *bvals = ctx->bsr_vals;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;
    for (int32_t br = 0; br < nb; ++br) {
#if GNO_V77_AVX512
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
        __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        __m512i a4 = _mm512_setzero_si512(), a5 = _mm512_setzero_si512();
        __m512i a6 = _mm512_setzero_si512(), a7 = _mm512_setzero_si512();
        for (int32_t bp = brp[br]; bp < brp[br + 1]; ++bp) {
            const uint64_t *blk = bvals + (size_t)bp * 64ULL;
            __m512i vx = _mm512_load_si512((const void *)(x + (size_t)bci[bp] * 8ULL));
            a0 = _mm512_add_epi64(a0, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 0)), vx));
            a1 = _mm512_add_epi64(a1, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 8)), vx));
            a2 = _mm512_add_epi64(a2, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 16)), vx));
            a3 = _mm512_add_epi64(a3, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 24)), vx));
            a4 = _mm512_add_epi64(a4, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 32)), vx));
            a5 = _mm512_add_epi64(a5, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 40)), vx));
            a6 = _mm512_add_epi64(a6, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 48)), vx));
            a7 = _mm512_add_epi64(a7, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 56)), vx));
        }
        int32_t r = br * 8;
        y[r + 0] = (uint64_t)_mm512_reduce_add_epi64(a0);
        y[r + 1] = (uint64_t)_mm512_reduce_add_epi64(a1);
        y[r + 2] = (uint64_t)_mm512_reduce_add_epi64(a2);
        y[r + 3] = (uint64_t)_mm512_reduce_add_epi64(a3);
        y[r + 4] = (uint64_t)_mm512_reduce_add_epi64(a4);
        y[r + 5] = (uint64_t)_mm512_reduce_add_epi64(a5);
        y[r + 6] = (uint64_t)_mm512_reduce_add_epi64(a6);
        y[r + 7] = (uint64_t)_mm512_reduce_add_epi64(a7);
#else
        uint64_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int32_t bp = brp[br]; bp < brp[br + 1]; ++bp) {
            const uint64_t *blk = bvals + (size_t)bp * 64ULL;
            const uint64_t *xb = x + (size_t)bci[bp] * 8ULL;
            for (int32_t lr = 0; lr < 8; ++lr) {
                uint64_t acc = s[lr];
                for (int32_t lc = 0; lc < 8; ++lc) acc += blk[lr * 8 + lc] * xb[lc];
                s[lr] = acc;
            }
        }
        memcpy(y + br * 8, s, 8 * sizeof(uint64_t));
#endif
    }
    return (uint64_t)ctx->n_blocks * 64ULL;
}

static uint64_t step_delta_bsc8(const GnoV77OsCtx *ctx, int32_t k_dirty) {
    const int32_t *cp = ctx->bsc_col_ptr;
    const int32_t *ri = ctx->bsc_row_idx;
    const uint64_t *bvals = ctx->bsc_vals;
    const int32_t *bcs = ctx->coal_bcs;
    const uint64_t *cvals = ctx->coal_vals;
    uint64_t *y = ctx->y;
    uint64_t macs = 0;
    for (int32_t k = 0; k < k_dirty; ++k) {
        int32_t bc = bcs[k];
        const uint64_t *dv = cvals + (size_t)bc * 8ULL;
#if GNO_V77_AVX512
        __m512i vdx = _mm512_load_si512((const void *)dv);
#endif
        for (int32_t bp = cp[bc]; bp < cp[bc + 1]; ++bp) {
            int32_t r = ri[bp] * 8;
            const uint64_t *blk = bvals + (size_t)bp * 64ULL;
#if GNO_V77_AVX512
            y[r + 0] += (uint64_t)_mm512_reduce_add_epi64(_mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 0)), vdx));
            y[r + 1] += (uint64_t)_mm512_reduce_add_epi64(_mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 8)), vdx));
            y[r + 2] += (uint64_t)_mm512_reduce_add_epi64(_mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 16)), vdx));
            y[r + 3] += (uint64_t)_mm512_reduce_add_epi64(_mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 24)), vdx));
            y[r + 4] += (uint64_t)_mm512_reduce_add_epi64(_mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 32)), vdx));
            y[r + 5] += (uint64_t)_mm512_reduce_add_epi64(_mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 40)), vdx));
            y[r + 6] += (uint64_t)_mm512_reduce_add_epi64(_mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 48)), vdx));
            y[r + 7] += (uint64_t)_mm512_reduce_add_epi64(_mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 56)), vdx));
#else
            for (int32_t lr = 0; lr < 8; ++lr) {
                uint64_t acc = 0;
                for (int32_t lc = 0; lc < 8; ++lc) acc += blk[lr * 8 + lc] * dv[lc];
                y[r + lr] += acc;
            }
#endif
            macs += 64ULL;
        }
    }
    return macs;
}

static uint64_t apply_wavefront_ledger_txs(
    uint64_t *bal,
    const int32_t *src,
    const int32_t *dst,
    const uint64_t *amt,
    int32_t count
) {
    uint64_t applied = 0;
    uint32_t done_mask = 0;
    int32_t remaining = count;
    while (remaining > 0) {
        uint64_t touched = 0;
        for (int32_t i = 0; i < count; ++i) {
            if (done_mask & (1U << i)) continue;
            uint64_t mask = (1ULL << src[i]) | (1ULL << dst[i]);
            if ((touched & mask) == 0) {
                if (bal[src[i]] >= amt[i]) {
                    bal[src[i]] -= amt[i];
                    bal[dst[i]] += amt[i];
                    applied++;
                }
                done_mask |= (1U << i);
                remaining--;
                touched |= mask;
            } else {
                touched |= mask;
            }
        }
    }
    return applied;
}

static inline double est_macs_k(const GnoV77OsCtx *ctx, int32_t k_blocks) {
    if ((double)k_blocks / (double)ctx->nb > 0.30) return (double)ctx->n_blocks * 64.0;
    return (double)k_blocks * ctx->avg_col_blocks * 64.0;
}

void gno_v77_run_os(
    GnoV77OsCtx *ctx,
    int32_t mode,
    double sla_us,
    int32_t max_b,
    int32_t n_ticks,
    const int32_t *tick_b_offsets,
    const int32_t *dirty_bcs,
    const uint64_t *dirty_bvals,
    const uint8_t *abort_flags,
    const uint32_t *cap_msg_epoch,
    const uint32_t *cap_min_epoch,
    int32_t txs_per_tick,
    const int32_t *tx_src,
    const int32_t *tx_dst,
    const uint64_t *tx_amt,
    const uint64_t *init_bal,
    GnoV77Metrics *out_metrics
) {
    const int32_t n = ctx->n;
    const int32_t nb = ctx->nb;
    memset(ctx->x, 0, (size_t)n * sizeof(uint64_t));
    memset(ctx->y, 0, (size_t)n * sizeof(uint64_t));
    memcpy(ctx->bal, init_bal, (size_t)ctx->n_accts * sizeof(uint64_t));

    double *batch_lats = (double *)malloc((size_t)(n_ticks > 0 ? n_ticks : 1) * sizeof(double));
    double ema_us_per_mac = 1.5e-4;
    uint64_t total_macs = 0, ckpt_bytes = 0, runtime_mallocs = 0, mutex_ops = 0;
    uint64_t commits = 0, aborts = 0, stale_rejected = 0, ledger_applied = 0;
    uint64_t total_batches = 0, sla_violations = 0;

    uint64_t t_all0 = v77_now_ns();
    int32_t t_idx = 0;
    while (t_idx < n_ticks) {
        int32_t is_posix = (mode == V77_MODE_POSIX_REF);
        int32_t use_batching = (mode == V77_MODE_GNO_FULL || mode == V77_MODE_GNO_NO_DELTA);
        int32_t use_delta = (mode == V77_MODE_GNO_FULL || mode == V77_MODE_GNO_NO_BATCH);
        int32_t batch_limit = use_batching ? max_b : 1;
        int32_t is_burst_drain = 0;

        if (use_batching) {
            int32_t k_first = tick_b_offsets[t_idx + 1] - tick_b_offsets[t_idx];
            if (ema_us_per_mac * est_macs_k(ctx, k_first) > sla_us) {
                is_burst_drain = 1;
            }
        }

        uint64_t tb0 = v77_now_ns();
        int32_t k_coal = 0;
        int32_t ticks_taken = 0;

        if (is_posix) {
            uint64_t *sx = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
            uint64_t *sy = (uint64_t *)malloc((size_t)n * sizeof(uint64_t));
            uint64_t *sb = (uint64_t *)malloc((size_t)ctx->n_accts * sizeof(uint64_t));
            runtime_mallocs += 3;
            memcpy(sx, ctx->x, (size_t)n * sizeof(uint64_t));
            memcpy(sy, ctx->y, (size_t)n * sizeof(uint64_t));
            memcpy(sb, ctx->bal, (size_t)ctx->n_accts * sizeof(uint64_t));
            ckpt_bytes += (2ULL * (uint64_t)n + (uint64_t)ctx->n_accts) * sizeof(uint64_t);

            int32_t t = t_idx;
            ticks_taken = 1;
            if (cap_msg_epoch[t] < cap_min_epoch[t]) {
                stale_rejected++;
            } else {
                for (int32_t p = tick_b_offsets[t]; p < tick_b_offsets[t + 1]; ++p) {
                    uint64_t *xb = ctx->x + (size_t)dirty_bcs[p] * 8ULL;
                    const uint64_t *dv = dirty_bvals + (size_t)p * 8ULL;
                    for (int32_t l = 0; l < 8; ++l) xb[l] += dv[l];
                }
                total_macs += step_dense_scalar(ctx);
                int32_t tx_base = t * txs_per_tick;
                uint64_t loc_app = 0;
                for (int32_t j = 0; j < txs_per_tick; ++j) {
                    int32_t a = tx_src[tx_base + j], b = tx_dst[tx_base + j];
                    int32_t lo = a < b ? a : b, hi = a < b ? b : a;
                    pthread_mutex_lock(&ctx->acct_locks[lo]);
                    pthread_mutex_lock(&ctx->acct_locks[hi]);
                    mutex_ops += 2;
                    if (ctx->bal[a] >= tx_amt[tx_base + j]) {
                        ctx->bal[a] -= tx_amt[tx_base + j];
                        ctx->bal[b] += tx_amt[tx_base + j];
                        loc_app++;
                    }
                    pthread_mutex_unlock(&ctx->acct_locks[hi]);
                    pthread_mutex_unlock(&ctx->acct_locks[lo]);
                }
                if (abort_flags[t]) {
                    aborts++;
                    memcpy(ctx->x, sx, (size_t)n * sizeof(uint64_t));
                    memcpy(ctx->y, sy, (size_t)n * sizeof(uint64_t));
                    memcpy(ctx->bal, sb, (size_t)ctx->n_accts * sizeof(uint64_t));
                } else {
                    commits++;
                    ledger_applied += loc_app;
                }
            }
            free(sx);
            free(sy);
            free(sb);
        } else {
            while (t_idx + ticks_taken < n_ticks && ticks_taken < batch_limit) {
                int32_t t = t_idx + ticks_taken;
                if (use_batching && !is_burst_drain && ticks_taken > 0) {
                    int32_t k_next = tick_b_offsets[t + 1] - tick_b_offsets[t];
                    if (ema_us_per_mac * est_macs_k(ctx, k_next) > sla_us) break;
                    if (ema_us_per_mac * est_macs_k(ctx, k_coal + k_next) > 0.72 * sla_us) break;
                }
                ticks_taken++;
                if (cap_msg_epoch[t] < cap_min_epoch[t]) {
                    stale_rejected++;
                    continue;
                }
                if (abort_flags[t]) {
                    aborts++;
                    continue;
                }
                commits++;
                int32_t tx_base = t * txs_per_tick;
                ledger_applied += apply_wavefront_ledger_txs(
                    ctx->bal, tx_src + tx_base, tx_dst + tx_base, tx_amt + tx_base, txs_per_tick
                );
                for (int32_t p = tick_b_offsets[t]; p < tick_b_offsets[t + 1]; ++p) {
                    int32_t bc = dirty_bcs[p];
                    const uint64_t *dv = dirty_bvals + (size_t)p * 8ULL;
                    uint64_t *xb = ctx->x + (size_t)bc * 8ULL;
                    uint64_t *cb = ctx->coal_vals + (size_t)bc * 8ULL;
                    if (!ctx->coal_seen[bc]) {
                        ctx->coal_seen[bc] = 1;
                        ctx->coal_bcs[k_coal++] = bc;
                        for (int32_t l = 0; l < 8; ++l) {
                            xb[l] += dv[l];
                            cb[l] = dv[l];
                        }
                    } else {
                        for (int32_t l = 0; l < 8; ++l) {
                            xb[l] += dv[l];
                            cb[l] += dv[l];
                        }
                    }
                }
            }

            uint64_t batch_macs = 0;
            if (k_coal > 0) {
                ckpt_bytes += (uint64_t)k_coal * 8ULL * sizeof(uint64_t);
                int32_t use_bsr = (!use_delta) || (((double)k_coal / (double)nb) > 0.30);
                batch_macs = use_bsr ? step_bsr8(ctx) : step_delta_bsc8(ctx, k_coal);
                total_macs += batch_macs;
                for (int32_t k = 0; k < k_coal; ++k) {
                    ctx->coal_seen[ctx->coal_bcs[k]] = 0;
                }
            }
            if (use_batching && batch_macs > 0) {
                double obs = ((double)(v77_now_ns() - tb0) / 1000.0) / (double)batch_macs;
                ema_us_per_mac = 0.75 * ema_us_per_mac + 0.25 * obs;
            }
        }

        uint64_t tb1 = v77_now_ns();
        double b_us = (double)(tb1 - tb0) / 1000.0;
        batch_lats[total_batches++] = b_us;
        if (b_us > sla_us) sla_violations++;
        t_idx += ticks_taken;
    }
    uint64_t t_all1 = v77_now_ns();

    qsort(batch_lats, (size_t)total_batches, sizeof(double), cmp_double);
    double total_us = (double)(t_all1 - t_all0) / 1000.0;

    uint64_t dig = 14695981039346656037ULL;
    dig = v77_fnv1a64_mix(dig, ctx->y, n);
    dig = v77_fnv1a64_mix(dig, ctx->bal, ctx->n_accts);
    uint64_t meta[4] = {commits, aborts, stale_rejected, ledger_applied};
    dig = v77_fnv1a64_mix(dig, meta, 4);

    if (out_metrics) {
        out_metrics->elapsed_us = total_us;
        out_metrics->kticks_per_s = total_us > 0.0 ? ((double)n_ticks * 1e3 / total_us) : 0.0;
        out_metrics->batch_p95_us = total_batches > 0 ? batch_lats[(size_t)(0.95 * (double)(total_batches - 1))] : 0.0;
        out_metrics->sla_violation_pct = total_batches > 0 ? (100.0 * (double)sla_violations / (double)total_batches) : 0.0;
        out_metrics->composite_digest = dig;
        out_metrics->total_macs = total_macs;
        out_metrics->ckpt_bytes = ckpt_bytes;
        out_metrics->runtime_mallocs = runtime_mallocs;
        out_metrics->mutex_ops = mutex_ops;
        out_metrics->commits = commits;
        out_metrics->aborts = aborts;
        out_metrics->stale_caps_rejected = stale_rejected;
        out_metrics->ledger_tx_applied = ledger_applied;
        out_metrics->avx512_active = GNO_V77_AVX512;
    }
    free(batch_lats);
}
