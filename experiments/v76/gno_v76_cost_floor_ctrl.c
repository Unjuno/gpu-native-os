/*
 * GPU-Native OS v7.6 (`GNO-COST-FLOOR-CTRL`)
 * Self-Calibrating Cost-Floor-Aware Predictive SLA Batch Controller
 * directly resolving the v7.5 AIMD control-theory failure when cost(B=1) > SLA.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512DQ__) && defined(__AVX512F__)
#include <immintrin.h>
#define GNO_V76_AVX512 1
#else
#define GNO_V76_AVX512 0
#endif

typedef struct {
    int32_t n;
    int32_t nb;
    int32_t n_blocks;
    double avg_col_blocks;
    int32_t *bsr_row_ptr;
    int32_t *bsr_col_idx;
    uint64_t *bsr_vals;
    int32_t *bsc_col_ptr;
    int32_t *bsc_row_idx;
    uint64_t *bsc_vals;
    uint64_t *x;
    uint64_t *y;
    uint64_t *coal_vals;
    int32_t *coal_bcs;
    uint8_t *coal_seen;
} GnoV76Ctx;

typedef struct {
    double elapsed_us;
    double kticks_per_s;
    double batch_p50_us;
    double batch_p95_us;
    double batch_p99_us;
    double sla_violation_pct;
    double avg_batch_size;
    uint64_t checksum;
    uint64_t total_macs;
    uint64_t total_batches;
    uint64_t sla_violations;
    uint64_t burst_drain_batches;
    int32_t avx512_active;
} GnoV76Metrics;

static inline uint64_t v76_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v76_fnv1a64(const uint64_t *arr, int32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t i = 0; i < n; ++i) {
        h ^= arr[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t *v76_alloc64(size_t count) {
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

GnoV76Ctx *gno_v76_create(
    int32_t n,
    int32_t nnz,
    const int32_t *csr_row_ptr,
    const int32_t *csr_col_idx,
    const uint64_t *csr_vals
) {
    (void)nnz;
    if (n <= 0 || (n % 8) != 0) return NULL;
    GnoV76Ctx *ctx = (GnoV76Ctx *)calloc(1, sizeof(GnoV76Ctx));
    if (!ctx) return NULL;
    ctx->n = n;
    ctx->nb = n / 8;

    uint64_t *dense_tmp = v76_alloc64((size_t)n * (size_t)n);
    for (int32_t r = 0; r < n; ++r) {
        for (int32_t p = csr_row_ptr[r]; p < csr_row_ptr[r + 1]; ++p) {
            dense_tmp[(size_t)r * (size_t)n + (size_t)csr_col_idx[p]] += csr_vals[p];
        }
    }

    int32_t nb = ctx->nb;
    uint8_t *blk_present = (uint8_t *)calloc((size_t)nb * (size_t)nb, 1);
    int32_t n_blocks = 0;
    for (int32_t br = 0; br < nb; ++br) {
        for (int32_t bc = 0; bc < nb; ++bc) {
            int any_nz = 0;
            for (int32_t lr = 0; lr < 8 && !any_nz; ++lr) {
                const uint64_t *row = dense_tmp + (size_t)(br * 8 + lr) * (size_t)n + (size_t)(bc * 8);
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
    ctx->bsr_vals = v76_alloc64((size_t)(n_blocks > 0 ? n_blocks : 1) * 64ULL);

    int32_t bcur = 0;
    ctx->bsr_row_ptr[0] = 0;
    for (int32_t br = 0; br < nb; ++br) {
        for (int32_t bc = 0; bc < nb; ++bc) {
            if (blk_present[(size_t)br * (size_t)nb + (size_t)bc]) {
                ctx->bsr_col_idx[bcur] = bc;
                uint64_t *dst = ctx->bsr_vals + (size_t)bcur * 64ULL;
                for (int32_t lr = 0; lr < 8; ++lr) {
                    memcpy(dst + lr * 8, dense_tmp + (size_t)(br * 8 + lr) * (size_t)n + (size_t)(bc * 8), 8 * sizeof(uint64_t));
                }
                bcur++;
            }
        }
        ctx->bsr_row_ptr[br + 1] = bcur;
    }

    ctx->bsc_col_ptr = (int32_t *)malloc((size_t)(nb + 1) * sizeof(int32_t));
    ctx->bsc_row_idx = (int32_t *)malloc((size_t)(n_blocks > 0 ? n_blocks : 1) * sizeof(int32_t));
    ctx->bsc_vals = v76_alloc64((size_t)(n_blocks > 0 ? n_blocks : 1) * 64ULL);

    int32_t ccur = 0;
    ctx->bsc_col_ptr[0] = 0;
    for (int32_t bc = 0; bc < nb; ++bc) {
        for (int32_t br = 0; br < nb; ++br) {
            if (blk_present[(size_t)br * (size_t)nb + (size_t)bc]) {
                ctx->bsc_row_idx[ccur] = br;
                uint64_t *dst = ctx->bsc_vals + (size_t)ccur * 64ULL;
                for (int32_t lr = 0; lr < 8; ++lr) {
                    memcpy(dst + lr * 8, dense_tmp + (size_t)(br * 8 + lr) * (size_t)n + (size_t)(bc * 8), 8 * sizeof(uint64_t));
                }
                ccur++;
            }
        }
        ctx->bsc_col_ptr[bc + 1] = ccur;
    }

    free(blk_present);
    free(dense_tmp);

    ctx->x = v76_alloc64((size_t)n);
    ctx->y = v76_alloc64((size_t)n);
    ctx->coal_vals = v76_alloc64((size_t)n);
    ctx->coal_bcs = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
    ctx->coal_seen = (uint8_t *)calloc((size_t)nb, 1);
    return ctx;
}

void gno_v76_destroy(GnoV76Ctx *ctx) {
    if (!ctx) return;
    free(ctx->bsr_row_ptr);
    free(ctx->bsr_col_idx);
    free(ctx->bsr_vals);
    free(ctx->bsc_col_ptr);
    free(ctx->bsc_row_idx);
    free(ctx->bsc_vals);
    free(ctx->x);
    free(ctx->y);
    free(ctx->coal_vals);
    free(ctx->coal_bcs);
    free(ctx->coal_seen);
    free(ctx);
}

static uint64_t v76_step_bsr8(const GnoV76Ctx *ctx) {
    const int32_t nb = ctx->nb;
    const int32_t *brp = ctx->bsr_row_ptr;
    const int32_t *bci = ctx->bsr_col_idx;
    const uint64_t *bvals = ctx->bsr_vals;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;
    for (int32_t br = 0; br < nb; ++br) {
#if GNO_V76_AVX512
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

static uint64_t v76_step_delta_bsc8(const GnoV76Ctx *ctx, int32_t k_dirty) {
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
#if GNO_V76_AVX512
        __m512i vdx = _mm512_load_si512((const void *)dv);
#endif
        for (int32_t bp = cp[bc]; bp < cp[bc + 1]; ++bp) {
            int32_t r = ri[bp] * 8;
            const uint64_t *blk = bvals + (size_t)bp * 64ULL;
#if GNO_V76_AVX512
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

static inline double est_macs_for_k(const GnoV76Ctx *ctx, int32_t k_blocks) {
    if ((double)k_blocks / (double)ctx->nb > 0.30) {
        return (double)ctx->n_blocks * 64.0;
    }
    return (double)k_blocks * ctx->avg_col_blocks * 64.0;
}

void gno_v76_run(
    GnoV76Ctx *ctx,
    int32_t ctrl_mode,
    int32_t init_b,
    int32_t max_b,
    double sla_us,
    int32_t n_ticks,
    const int32_t *tick_b_offsets,
    const int32_t *dirty_bcs,
    const uint64_t *dirty_bvals,
    const uint8_t *abort_flags,
    GnoV76Metrics *out_metrics
) {
    const int32_t n = ctx->n;
    const int32_t nb = ctx->nb;
    memset(ctx->x, 0, (size_t)n * sizeof(uint64_t));
    memset(ctx->y, 0, (size_t)n * sizeof(uint64_t));

    double *batch_lats = (double *)malloc((size_t)(n_ticks > 0 ? n_ticks : 1) * sizeof(double));
    int32_t cur_b = init_b > 0 ? init_b : 1;
    double ema_us_per_mac = 1.5e-4;
    uint64_t total_macs = 0, total_batches = 0, sla_violations = 0, burst_drain_batches = 0;

    uint64_t t_all0 = v76_now_ns();
    int32_t t_idx = 0;
    while (t_idx < n_ticks) {
        int32_t batch_limit = cur_b;
        int32_t is_burst_drain = 0;

        if (ctrl_mode == 2) {
            int32_t k_first = tick_b_offsets[t_idx + 1] - tick_b_offsets[t_idx];
            double est_c1 = ema_us_per_mac * est_macs_for_k(ctx, k_first);
            if (est_c1 > sla_us) {
                batch_limit = max_b;
                is_burst_drain = 1;
            } else {
                batch_limit = max_b;
            }
        }

        uint64_t tb0 = v76_now_ns();
        int32_t k_coal = 0;
        int32_t ticks_taken = 0;
        while (t_idx + ticks_taken < n_ticks && ticks_taken < batch_limit) {
            int32_t t = t_idx + ticks_taken;
            if (ctrl_mode == 2 && !is_burst_drain && ticks_taken > 0) {
                int32_t k_next = tick_b_offsets[t + 1] - tick_b_offsets[t];
                if (ema_us_per_mac * est_macs_for_k(ctx, k_next) > sla_us) {
                    break;
                }
                if (ema_us_per_mac * est_macs_for_k(ctx, k_coal + k_next) > 0.72 * sla_us) {
                    break;
                }
            }
            ticks_taken++;
            if (abort_flags && abort_flags[t]) {
                continue;
            }
            int32_t s = tick_b_offsets[t];
            int32_t e = tick_b_offsets[t + 1];
            for (int32_t p = s; p < e; ++p) {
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
        if (is_burst_drain) burst_drain_batches++;

        uint64_t batch_macs = 0;
        if (k_coal > 0) {
            int32_t use_bsr = ((double)k_coal / (double)nb) > 0.30;
            batch_macs = use_bsr ? v76_step_bsr8(ctx) : v76_step_delta_bsc8(ctx, k_coal);
            total_macs += batch_macs;
            for (int32_t k = 0; k < k_coal; ++k) {
                ctx->coal_seen[ctx->coal_bcs[k]] = 0;
            }
        }
        uint64_t tb1 = v76_now_ns();

        double b_us = (double)(tb1 - tb0) / 1000.0;
        batch_lats[total_batches++] = b_us;
        if (b_us > sla_us) sla_violations++;

        if (ctrl_mode == 1) {
            if (b_us > sla_us) {
                cur_b = cur_b / 2;
                if (cur_b < 1) cur_b = 1;
            } else if (b_us <= 0.70 * sla_us) {
                cur_b += 2;
                if (cur_b > max_b) cur_b = max_b;
            }
        } else if (ctrl_mode == 2 && batch_macs > 0) {
            double obs = b_us / (double)batch_macs;
            ema_us_per_mac = 0.75 * ema_us_per_mac + 0.25 * obs;
        }
        t_idx += ticks_taken;
    }
    uint64_t t_all1 = v76_now_ns();

    qsort(batch_lats, (size_t)total_batches, sizeof(double), cmp_double);
    double total_us = (double)(t_all1 - t_all0) / 1000.0;

    if (out_metrics) {
        out_metrics->elapsed_us = total_us;
        out_metrics->kticks_per_s = total_us > 0.0 ? ((double)n_ticks * 1e3 / total_us) : 0.0;
        out_metrics->batch_p50_us = total_batches > 0 ? batch_lats[(size_t)(0.50 * (double)(total_batches - 1))] : 0.0;
        out_metrics->batch_p95_us = total_batches > 0 ? batch_lats[(size_t)(0.95 * (double)(total_batches - 1))] : 0.0;
        out_metrics->batch_p99_us = total_batches > 0 ? batch_lats[(size_t)(0.99 * (double)(total_batches - 1))] : 0.0;
        out_metrics->sla_violation_pct = total_batches > 0 ? (100.0 * (double)sla_violations / (double)total_batches) : 0.0;
        out_metrics->avg_batch_size = total_batches > 0 ? ((double)n_ticks / (double)total_batches) : 0.0;
        out_metrics->checksum = v76_fnv1a64(ctx->y, n);
        out_metrics->total_macs = total_macs;
        out_metrics->total_batches = total_batches;
        out_metrics->sla_violations = sla_violations;
        out_metrics->burst_drain_batches = burst_drain_batches;
        out_metrics->avx512_active = GNO_V76_AVX512;
    }
    free(batch_lats);
}
