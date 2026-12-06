/*
 * GPU-Native OS v7.1 (`GNO-HIER-SPARSE-BO`)
 * Hierarchical Equivalent State-Transition Engine:
 *   Level-0: Dense 64-bit integer GEMV (AVX-512DQ 8-wide vectorized with scalar fallback)
 *   Level-1: CSR Sparse 64-bit integer SpMV
 *   Level-2: CSC Incremental Differential Delta-Propagation (O(K_dirty * d_out))
 *   Level-3: Runtime Granularity Auto-Selector (per-tick dynamic switching, zero conversion cost)
 *
 * All 4 execution modes preserve 100% bit-exact mod-2^64 integer semantics:
 *   x_t = x_{t-1} + u_t  (mod 2^64)
 *   y_t = A * x_t        (mod 2^64)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512DQ__) && defined(__AVX512F__)
#include <immintrin.h>
#define GNO_HAS_AVX512DQ 1
#else
#define GNO_HAS_AVX512DQ 0
#endif

enum {
    GNO_MODE_DENSE = 0,
    GNO_MODE_CSR = 1,
    GNO_MODE_DELTA_CSC = 2,
    GNO_MODE_ADAPTIVE = 3
};

typedef struct {
    int32_t n;
    int32_t nnz;
    /* Level-0: Dense row-major N x N matrix A */
    uint64_t *dense_a;
    /* Level-1: CSR representation of A */
    int32_t *csr_row_ptr;
    int32_t *csr_col_idx;
    uint64_t *csr_vals;
    /* Level-2: CSC representation of A (for O(K_dirty * d_out) delta propagation) */
    int32_t *csc_col_ptr;
    int32_t *csc_row_idx;
    uint64_t *csc_vals;
    /* State vectors x and y = A * x */
    uint64_t *x;
    uint64_t *y;
} GnoHierCtx;

typedef struct {
    double elapsed_us;
    uint64_t checksum;
    uint64_t total_macs;
    uint64_t dense_ticks;
    uint64_t csr_ticks;
    uint64_t delta_ticks;
    uint64_t mem_dense_bytes;
    uint64_t mem_csr_bytes;
    uint64_t mem_csc_bytes;
    int32_t avx512_active;
} GnoV71Metrics;

static inline uint64_t gno_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t gno_fnv1a64(const uint64_t *arr, int32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t i = 0; i < n; ++i) {
        h ^= arr[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t *alloc_aligned64(size_t count) {
    void *ptr = NULL;
    size_t bytes = count * sizeof(uint64_t);
    if (bytes == 0) bytes = 64;
    if (posix_memalign(&ptr, 64, bytes) != 0) return NULL;
    memset(ptr, 0, bytes);
    return (uint64_t *)ptr;
}

GnoHierCtx *gno_v71_create(
    int32_t n,
    int32_t nnz,
    const int32_t *csr_row_ptr,
    const int32_t *csr_col_idx,
    const uint64_t *csr_vals
) {
    GnoHierCtx *ctx = (GnoHierCtx *)calloc(1, sizeof(GnoHierCtx));
    if (!ctx) return NULL;
    ctx->n = n;
    ctx->nnz = nnz;

    ctx->dense_a = alloc_aligned64((size_t)n * (size_t)n);
    ctx->csr_row_ptr = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    ctx->csr_col_idx = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    ctx->csr_vals = (uint64_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(uint64_t));

    ctx->csc_col_ptr = (int32_t *)calloc((size_t)(n + 1), sizeof(int32_t));
    ctx->csc_row_idx = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    ctx->csc_vals = (uint64_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(uint64_t));

    ctx->x = alloc_aligned64((size_t)n);
    ctx->y = alloc_aligned64((size_t)n);

    if (!ctx->dense_a || !ctx->csr_row_ptr || !ctx->csr_col_idx || !ctx->csr_vals ||
        !ctx->csc_col_ptr || !ctx->csc_row_idx || !ctx->csc_vals || !ctx->x || !ctx->y) {
        return NULL;
    }

    memcpy(ctx->csr_row_ptr, csr_row_ptr, (size_t)(n + 1) * sizeof(int32_t));
    if (nnz > 0) {
        memcpy(ctx->csr_col_idx, csr_col_idx, (size_t)nnz * sizeof(int32_t));
        memcpy(ctx->csr_vals, csr_vals, (size_t)nnz * sizeof(uint64_t));
    }

    /* Populate Level-0 Dense matrix & count column degrees for Level-2 CSC */
    for (int32_t r = 0; r < n; ++r) {
        for (int32_t p = csr_row_ptr[r]; p < csr_row_ptr[r + 1]; ++p) {
            int32_t c = csr_col_idx[p];
            uint64_t v = csr_vals[p];
            ctx->dense_a[(size_t)r * (size_t)n + (size_t)c] += v;
            ctx->csc_col_ptr[c + 1]++;
        }
    }
    for (int32_t c = 0; c < n; ++c) {
        ctx->csc_col_ptr[c + 1] += ctx->csc_col_ptr[c];
    }
    int32_t *col_cursor = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    memcpy(col_cursor, ctx->csc_col_ptr, (size_t)n * sizeof(int32_t));
    for (int32_t r = 0; r < n; ++r) {
        for (int32_t p = csr_row_ptr[r]; p < csr_row_ptr[r + 1]; ++p) {
            int32_t c = csr_col_idx[p];
            int32_t dst = col_cursor[c]++;
            ctx->csc_row_idx[dst] = r;
            ctx->csc_vals[dst] = csr_vals[p];
        }
    }
    free(col_cursor);
    return ctx;
}

void gno_v71_destroy(GnoHierCtx *ctx) {
    if (!ctx) return;
    free(ctx->dense_a);
    free(ctx->csr_row_ptr);
    free(ctx->csr_col_idx);
    free(ctx->csr_vals);
    free(ctx->csc_col_ptr);
    free(ctx->csc_row_idx);
    free(ctx->csc_vals);
    free(ctx->x);
    free(ctx->y);
    free(ctx);
}

static inline uint64_t step_dense(const GnoHierCtx *ctx, int32_t unroll_factor) {
    const int32_t n = ctx->n;
    const uint64_t *a = ctx->dense_a;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;

#if GNO_HAS_AVX512DQ
    int32_t r = 0;
    if (unroll_factor >= 2) {
        for (; r + 1 < n; r += 2) {
            const uint64_t *row0 = a + (size_t)r * (size_t)n;
            const uint64_t *row1 = a + (size_t)(r + 1) * (size_t)n;
            __m512i acc0 = _mm512_setzero_si512();
            __m512i acc1 = _mm512_setzero_si512();
            int32_t c = 0;
            for (; c + 8 <= n; c += 8) {
                __m512i vx = _mm512_loadu_si512((const void *)(x + c));
                __m512i va0 = _mm512_loadu_si512((const void *)(row0 + c));
                __m512i va1 = _mm512_loadu_si512((const void *)(row1 + c));
                acc0 = _mm512_add_epi64(acc0, _mm512_mullo_epi64(va0, vx));
                acc1 = _mm512_add_epi64(acc1, _mm512_mullo_epi64(va1, vx));
            }
            uint64_t s0 = (uint64_t)_mm512_reduce_add_epi64(acc0);
            uint64_t s1 = (uint64_t)_mm512_reduce_add_epi64(acc1);
            for (; c < n; ++c) {
                s0 += row0[c] * x[c];
                s1 += row1[c] * x[c];
            }
            y[r] = s0;
            y[r + 1] = s1;
        }
    }
    for (; r < n; ++r) {
        const uint64_t *row = a + (size_t)r * (size_t)n;
        __m512i acc = _mm512_setzero_si512();
        int32_t c = 0;
        for (; c + 8 <= n; c += 8) {
            __m512i vx = _mm512_loadu_si512((const void *)(x + c));
            __m512i va = _mm512_loadu_si512((const void *)(row + c));
            acc = _mm512_add_epi64(acc, _mm512_mullo_epi64(va, vx));
        }
        uint64_t s = (uint64_t)_mm512_reduce_add_epi64(acc);
        for (; c < n; ++c) {
            s += row[c] * x[c];
        }
        y[r] = s;
    }
#else
    (void)unroll_factor;
    for (int32_t r = 0; r < n; ++r) {
        const uint64_t *row = a + (size_t)r * (size_t)n;
        uint64_t s = 0;
        for (int32_t c = 0; c < n; ++c) {
            s += row[c] * x[c];
        }
        y[r] = s;
    }
#endif
    return (uint64_t)n * (uint64_t)n;
}

static inline uint64_t step_csr(const GnoHierCtx *ctx, int32_t unroll_factor, int32_t prefetch_dist) {
    const int32_t n = ctx->n;
    const int32_t *rp = ctx->csr_row_ptr;
    const int32_t *ci = ctx->csr_col_idx;
    const uint64_t *vals = ctx->csr_vals;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;

    for (int32_t r = 0; r < n; ++r) {
        int32_t p = rp[r];
        int32_t end = rp[r + 1];
        uint64_t s0 = 0, s1 = 0;
        if (unroll_factor >= 2) {
            for (; p + 1 < end; p += 2) {
                if (prefetch_dist > 0 && p + prefetch_dist < end) {
                    __builtin_prefetch(&x[ci[p + prefetch_dist]], 0, 1);
                }
                s0 += vals[p] * x[ci[p]];
                s1 += vals[p + 1] * x[ci[p + 1]];
            }
        }
        for (; p < end; ++p) {
            s0 += vals[p] * x[ci[p]];
        }
        y[r] = s0 + s1;
    }
    return (uint64_t)ctx->nnz;
}

static inline uint64_t step_delta_csc(
    const GnoHierCtx *ctx,
    const int32_t *dirty_idx,
    const uint64_t *dirty_delta,
    int32_t k_dirty,
    int32_t unroll_factor,
    int32_t prefetch_dist
) {
    const int32_t *cp = ctx->csc_col_ptr;
    const int32_t *ri = ctx->csc_row_idx;
    const uint64_t *vals = ctx->csc_vals;
    uint64_t *y = ctx->y;
    uint64_t macs = 0;

    for (int32_t k = 0; k < k_dirty; ++k) {
        int32_t col = dirty_idx[k];
        uint64_t dv = dirty_delta[k];
        if (dv == 0) continue;
        int32_t p = cp[col];
        int32_t end = cp[col + 1];
        macs += (uint64_t)(end - p);
        if (unroll_factor >= 4) {
            for (; p + 3 < end; p += 4) {
                if (prefetch_dist > 0 && p + prefetch_dist < end) {
                    __builtin_prefetch(&y[ri[p + prefetch_dist]], 1, 1);
                }
                y[ri[p]] += vals[p] * dv;
                y[ri[p + 1]] += vals[p + 1] * dv;
                y[ri[p + 2]] += vals[p + 2] * dv;
                y[ri[p + 3]] += vals[p + 3] * dv;
            }
        } else if (unroll_factor >= 2) {
            for (; p + 1 < end; p += 2) {
                if (prefetch_dist > 0 && p + prefetch_dist < end) {
                    __builtin_prefetch(&y[ri[p + prefetch_dist]], 1, 1);
                }
                y[ri[p]] += vals[p] * dv;
                y[ri[p + 1]] += vals[p + 1] * dv;
            }
        }
        for (; p < end; ++p) {
            y[ri[p]] += vals[p] * dv;
        }
    }
    return macs;
}

void gno_v71_run_trace(
    GnoHierCtx *ctx,
    int32_t mode,
    int32_t n_ticks,
    const int32_t *tick_offsets,
    const int32_t *dirty_idx,
    const uint64_t *dirty_delta,
    double theta_delta,
    double theta_density,
    int32_t unroll_factor,
    int32_t prefetch_dist,
    uint64_t *out_y,
    GnoV71Metrics *out_metrics
) {
    const int32_t n = ctx->n;
    memset(ctx->x, 0, (size_t)n * sizeof(uint64_t));
    memset(ctx->y, 0, (size_t)n * sizeof(uint64_t));

    const double density = (double)ctx->nnz / ((double)n * (double)n);
    uint64_t total_macs = 0;
    uint64_t dense_ticks = 0, csr_ticks = 0, delta_ticks = 0;

    uint64_t t0 = gno_now_ns();
    for (int32_t t = 0; t < n_ticks; ++t) {
        int32_t start = tick_offsets[t];
        int32_t end = tick_offsets[t + 1];
        int32_t k_dirty = end - start;
        const int32_t *d_idx = dirty_idx + start;
        const uint64_t *d_val = dirty_delta + start;

        /* Apply sparse external event impulses to state x_t = x_{t-1} + u_t */
        for (int32_t k = 0; k < k_dirty; ++k) {
            ctx->x[d_idx[k]] += d_val[k];
        }

        int32_t chosen = mode;
        if (mode == GNO_MODE_ADAPTIVE) {
            double delta_ratio = (double)k_dirty / (double)n;
            if (delta_ratio <= theta_delta) {
                chosen = GNO_MODE_DELTA_CSC;
            } else if (density <= theta_density) {
                chosen = GNO_MODE_CSR;
            } else {
                chosen = GNO_MODE_DENSE;
            }
        }

        if (chosen == GNO_MODE_DENSE) {
            total_macs += step_dense(ctx, unroll_factor);
            dense_ticks++;
        } else if (chosen == GNO_MODE_CSR) {
            total_macs += step_csr(ctx, unroll_factor, prefetch_dist);
            csr_ticks++;
        } else {
            total_macs += step_delta_csc(ctx, d_idx, d_val, k_dirty, unroll_factor, prefetch_dist);
            delta_ticks++;
        }
    }
    uint64_t t1 = gno_now_ns();

    if (out_y) {
        memcpy(out_y, ctx->y, (size_t)n * sizeof(uint64_t));
    }
    if (out_metrics) {
        out_metrics->elapsed_us = (double)(t1 - t0) / 1000.0;
        out_metrics->checksum = gno_fnv1a64(ctx->y, n);
        out_metrics->total_macs = total_macs;
        out_metrics->dense_ticks = dense_ticks;
        out_metrics->csr_ticks = csr_ticks;
        out_metrics->delta_ticks = delta_ticks;
        out_metrics->mem_dense_bytes = (uint64_t)n * (uint64_t)n * sizeof(uint64_t);
        out_metrics->mem_csr_bytes = (uint64_t)(n + 1) * sizeof(int32_t) +
                                     (uint64_t)ctx->nnz * (sizeof(int32_t) + sizeof(uint64_t));
        out_metrics->mem_csc_bytes = out_metrics->mem_csr_bytes;
        out_metrics->avx512_active = GNO_HAS_AVX512DQ;
    }
}
