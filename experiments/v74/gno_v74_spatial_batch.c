/*
 * GPU-Native OS v7.4 (`GNO-SPATIAL-BATCH`)
 * Dynamic Micro-Batch Impulse Coalescing + Lock-Free Spatial Block-Row Partitioning (1W / 2W).
 *
 * Key first-principles properties:
 *   1. Exact mod-2^64 linearity: A * (u_0 + ... + u_{B-1}) == sum_b (A * u_b) (mod 2^64).
 *      Coalescing B ticks deduplicates repeated updates to hot OS blocks in O(B * K_dirty).
 *   2. Spatial Block-Row Partitioning: Output block rows [0, nb/2) and [nb/2, nb) are owned
 *      by disjoint persistent worker threads (64B cache-line isolated -> ZERO atomics, ZERO locks).
 *   3. Adaptive 1W/2W Work-Threshold Router: Uses 1W when estimated MACs < work_threshold to
 *      avoid spin-barrier overhead on microsecond ticks, and 2W when work >= work_threshold.
 */
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512DQ__) && defined(__AVX512F__)
#include <immintrin.h>
#define GNO_V74_AVX512 1
#else
#define GNO_V74_AVX512 0
#endif

typedef struct {
    int32_t n;
    int32_t nb;
    int32_t nnz;
    int32_t n_blocks;
    int32_t *bsr_row_ptr;
    int32_t *bsr_col_idx;
    uint64_t *bsr_vals;
    int32_t mid_br;
    int32_t *bsc_col_ptr[2];
    int32_t *bsc_row_idx[2];
    uint64_t *bsc_vals[2];

    uint64_t *x;
    uint64_t *y;

    uint64_t *coal_vals;
    int32_t *coal_bcs;
    uint8_t *coal_seen;

    pthread_t helper_thread;
    _Atomic uint64_t job_epoch __attribute__((aligned(64)));
    _Atomic uint64_t done_epoch __attribute__((aligned(64)));
    _Atomic int shutdown_flag __attribute__((aligned(64)));

    int32_t job_kind;
    int32_t job_k_dirty;
    uint64_t worker1_macs;
} GnoV74Ctx;

typedef struct {
    double elapsed_us;
    double ticks_per_sec;
    uint64_t checksum;
    uint64_t total_macs;
    uint64_t coalesced_blocks_total;
    uint64_t raw_blocks_total;
    uint64_t batches_1w;
    uint64_t batches_2w;
    int32_t avx512_active;
} GnoV74Metrics;

static inline uint64_t v74_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v74_fnv1a64(const uint64_t *arr, int32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t i = 0; i < n; ++i) {
        h ^= arr[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t *v74_alloc64(size_t count) {
    void *ptr = NULL;
    size_t bytes = (count > 0 ? count : 8) * sizeof(uint64_t);
    if (posix_memalign(&ptr, 64, bytes) != 0) return NULL;
    memset(ptr, 0, bytes);
    return (uint64_t *)ptr;
}

static uint64_t run_bsr8_range(const GnoV74Ctx *ctx, int32_t br_start, int32_t br_end) {
    const int32_t *brp = ctx->bsr_row_ptr;
    const int32_t *bci = ctx->bsr_col_idx;
    const uint64_t *bvals = ctx->bsr_vals;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;
    uint64_t macs = 0;

    for (int32_t br = br_start; br < br_end; ++br) {
#if GNO_V74_AVX512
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
            macs += 64ULL;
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
            macs += 64ULL;
        }
        memcpy(y + br * 8, s, 8 * sizeof(uint64_t));
#endif
    }
    return macs;
}

static uint64_t run_delta_bsc8_half(const GnoV74Ctx *ctx, int half, int32_t k_dirty) {
    const int32_t *cp = ctx->bsc_col_ptr[half];
    const int32_t *ri = ctx->bsc_row_idx[half];
    const uint64_t *bvals = ctx->bsc_vals[half];
    const int32_t *bcs = ctx->coal_bcs;
    const uint64_t *cvals = ctx->coal_vals;
    uint64_t *y = ctx->y;
    uint64_t macs = 0;

    for (int32_t k = 0; k < k_dirty; ++k) {
        int32_t bc = bcs[k];
        const uint64_t *dv = cvals + (size_t)bc * 8ULL;
#if GNO_V74_AVX512
        __m512i vdx = _mm512_load_si512((const void *)dv);
#endif
        for (int32_t bp = cp[bc]; bp < cp[bc + 1]; ++bp) {
            int32_t r = ri[bp] * 8;
            const uint64_t *blk = bvals + (size_t)bp * 64ULL;
#if GNO_V74_AVX512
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

static void *helper_worker_main(void *arg) {
    GnoV74Ctx *ctx = (GnoV74Ctx *)arg;
    uint64_t seen = 0;
    for (;;) {
        int spins = 0;
        while (atomic_load_explicit(&ctx->job_epoch, memory_order_acquire) == seen) {
            if (atomic_load_explicit(&ctx->shutdown_flag, memory_order_relaxed)) {
                return NULL;
            }
            if (++spins > 200000) {
                sched_yield();
                spins = 0;
            }
        }
        seen++;
        if (ctx->job_kind == 0) {
            ctx->worker1_macs = run_bsr8_range(ctx, ctx->mid_br, ctx->nb);
        } else {
            ctx->worker1_macs = run_delta_bsc8_half(ctx, 1, ctx->job_k_dirty);
        }
        atomic_store_explicit(&ctx->done_epoch, seen, memory_order_release);
    }
}

GnoV74Ctx *gno_v74_create(
    int32_t n,
    int32_t nnz,
    const int32_t *csr_row_ptr,
    const int32_t *csr_col_idx,
    const uint64_t *csr_vals
) {
    if (n <= 0 || (n % 16) != 0) return NULL;
    GnoV74Ctx *ctx = (GnoV74Ctx *)calloc(1, sizeof(GnoV74Ctx));
    if (!ctx) return NULL;
    ctx->n = n;
    ctx->nb = n / 8;
    ctx->mid_br = ctx->nb / 2;
    ctx->nnz = nnz;

    uint64_t *dense_tmp = v74_alloc64((size_t)n * (size_t)n);
    for (int32_t r = 0; r < n; ++r) {
        for (int32_t p = csr_row_ptr[r]; p < csr_row_ptr[r + 1]; ++p) {
            dense_tmp[(size_t)r * (size_t)n + (size_t)csr_col_idx[p]] += csr_vals[p];
        }
    }

    int32_t nb = ctx->nb;
    uint8_t *blk_present = (uint8_t *)calloc((size_t)nb * (size_t)nb, 1);
    int32_t n_blocks = 0, half_cnt[2] = {0, 0};
    for (int32_t br = 0; br < nb; ++br) {
        int h = (br < ctx->mid_br) ? 0 : 1;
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
                half_cnt[h]++;
            }
        }
    }
    ctx->n_blocks = n_blocks;

    ctx->bsr_row_ptr = (int32_t *)malloc((size_t)(nb + 1) * sizeof(int32_t));
    ctx->bsr_col_idx = (int32_t *)malloc((size_t)(n_blocks > 0 ? n_blocks : 1) * sizeof(int32_t));
    ctx->bsr_vals = v74_alloc64((size_t)(n_blocks > 0 ? n_blocks : 1) * 64ULL);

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

    for (int h = 0; h < 2; ++h) {
        int32_t br_lo = (h == 0) ? 0 : ctx->mid_br;
        int32_t br_hi = (h == 0) ? ctx->mid_br : nb;
        ctx->bsc_col_ptr[h] = (int32_t *)malloc((size_t)(nb + 1) * sizeof(int32_t));
        ctx->bsc_row_idx[h] = (int32_t *)malloc((size_t)(half_cnt[h] > 0 ? half_cnt[h] : 1) * sizeof(int32_t));
        ctx->bsc_vals[h] = v74_alloc64((size_t)(half_cnt[h] > 0 ? half_cnt[h] : 1) * 64ULL);
        int32_t cur = 0;
        ctx->bsc_col_ptr[h][0] = 0;
        for (int32_t bc = 0; bc < nb; ++bc) {
            for (int32_t br = br_lo; br < br_hi; ++br) {
                if (blk_present[(size_t)br * (size_t)nb + (size_t)bc]) {
                    ctx->bsc_row_idx[h][cur] = br;
                    uint64_t *dst = ctx->bsc_vals[h] + (size_t)cur * 64ULL;
                    for (int32_t lr = 0; lr < 8; ++lr) {
                        memcpy(dst + lr * 8, dense_tmp + (size_t)(br * 8 + lr) * (size_t)n + (size_t)(bc * 8), 8 * sizeof(uint64_t));
                    }
                    cur++;
                }
            }
            ctx->bsc_col_ptr[h][bc + 1] = cur;
        }
    }

    free(blk_present);
    free(dense_tmp);

    ctx->x = v74_alloc64((size_t)n);
    ctx->y = v74_alloc64((size_t)n);
    ctx->coal_vals = v74_alloc64((size_t)n);
    ctx->coal_bcs = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
    ctx->coal_seen = (uint8_t *)calloc((size_t)nb, 1);

    atomic_init(&ctx->job_epoch, 0);
    atomic_init(&ctx->done_epoch, 0);
    atomic_init(&ctx->shutdown_flag, 0);
    pthread_create(&ctx->helper_thread, NULL, helper_worker_main, ctx);
    return ctx;
}

void gno_v74_destroy(GnoV74Ctx *ctx) {
    if (!ctx) return;
    atomic_store_explicit(&ctx->shutdown_flag, 1, memory_order_release);
    pthread_join(ctx->helper_thread, NULL);
    free(ctx->bsr_row_ptr);
    free(ctx->bsr_col_idx);
    free(ctx->bsr_vals);
    for (int h = 0; h < 2; ++h) {
        free(ctx->bsc_col_ptr[h]);
        free(ctx->bsc_row_idx[h]);
        free(ctx->bsc_vals[h]);
    }
    free(ctx->x);
    free(ctx->y);
    free(ctx->coal_vals);
    free(ctx->coal_bcs);
    free(ctx->coal_seen);
    free(ctx);
}

void gno_v74_run_batched(
    GnoV74Ctx *ctx,
    int32_t batch_size,
    int32_t worker_mode,
    uint64_t work_thresh_macs,
    int32_t n_ticks,
    const int32_t *tick_b_offsets,
    const int32_t *dirty_bcs,
    const uint64_t *dirty_bvals,
    GnoV74Metrics *out_metrics
) {
    const int32_t n = ctx->n;
    const int32_t nb = ctx->nb;
    memset(ctx->x, 0, (size_t)n * sizeof(uint64_t));
    memset(ctx->y, 0, (size_t)n * sizeof(uint64_t));

    uint64_t total_macs = 0;
    uint64_t coal_blocks_total = 0, raw_blocks_total = 0;
    uint64_t batches_1w = 0, batches_2w = 0;
    uint64_t cur_epoch = atomic_load_explicit(&ctx->job_epoch, memory_order_relaxed);
    const double avg_col_blocks = (double)ctx->n_blocks / (double)nb;

    uint64_t t0 = v74_now_ns();
    for (int32_t t0_idx = 0; t0_idx < n_ticks; t0_idx += batch_size) {
        int32_t t1_idx = t0_idx + batch_size;
        if (t1_idx > n_ticks) t1_idx = n_ticks;

        int32_t k_coal = 0;
        for (int32_t t = t0_idx; t < t1_idx; ++t) {
            int32_t s = tick_b_offsets[t];
            int32_t e = tick_b_offsets[t + 1];
            raw_blocks_total += (uint64_t)(e - s);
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
        coal_blocks_total += (uint64_t)k_coal;

        int32_t use_bsr = ((double)k_coal / (double)nb) > 0.30;
        uint64_t est_macs = use_bsr
            ? (uint64_t)ctx->n_blocks * 64ULL
            : (uint64_t)((double)k_coal * avg_col_blocks * 64.0);

        int32_t use_2w = (worker_mode == 2) || (worker_mode == 0 && est_macs >= work_thresh_macs);

        if (use_2w) {
            batches_2w++;
            ctx->job_kind = use_bsr ? 0 : 1;
            ctx->job_k_dirty = k_coal;
            cur_epoch++;
            atomic_store_explicit(&ctx->job_epoch, cur_epoch, memory_order_release);

            uint64_t m0 = use_bsr
                ? run_bsr8_range(ctx, 0, ctx->mid_br)
                : run_delta_bsc8_half(ctx, 0, k_coal);

            while (atomic_load_explicit(&ctx->done_epoch, memory_order_acquire) < cur_epoch) {
                /* spin */
            }
            total_macs += m0 + ctx->worker1_macs;
        } else {
            batches_1w++;
            if (use_bsr) {
                total_macs += run_bsr8_range(ctx, 0, nb);
            } else {
                total_macs += run_delta_bsc8_half(ctx, 0, k_coal) + run_delta_bsc8_half(ctx, 1, k_coal);
            }
        }

        for (int32_t k = 0; k < k_coal; ++k) {
            ctx->coal_seen[ctx->coal_bcs[k]] = 0;
        }
    }
    uint64_t t1 = v74_now_ns();

    double us = (double)(t1 - t0) / 1000.0;
    if (out_metrics) {
        out_metrics->elapsed_us = us;
        out_metrics->ticks_per_sec = us > 0.0 ? ((double)n_ticks * 1e6 / us) : 0.0;
        out_metrics->checksum = v74_fnv1a64(ctx->y, n);
        out_metrics->total_macs = total_macs;
        out_metrics->coalesced_blocks_total = coal_blocks_total;
        out_metrics->raw_blocks_total = raw_blocks_total;
        out_metrics->batches_1w = batches_1w;
        out_metrics->batches_2w = batches_2w;
        out_metrics->avx512_active = GNO_V74_AVX512;
    }
}
