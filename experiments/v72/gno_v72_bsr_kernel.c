/*
 * GPU-Native OS v7.2 (`GNO-BSR-CODEGEN`)
 * Exact 64-bit Integer Block-Sparse Row (BSR-8x8) AVX-512DQ Kernel
 * + Dense AVX-512DQ + Scalar CSR + Structural Fill-Ratio Auto-Router.
 *
 * All modes compute exact y = A * x (mod 2^64) bit-identically.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512DQ__) && defined(__AVX512F__)
#include <immintrin.h>
#define GNO_V72_AVX512 1
#else
#define GNO_V72_AVX512 0
#endif

enum {
    V72_MODE_DENSE = 0,
    V72_MODE_CSR = 1,
    V72_MODE_BSR8 = 2,
    V72_MODE_AUTO = 3
};

typedef struct {
    int32_t n;
    int32_t nnz;
    int32_t nb;          /* n / 8 (block rows/cols) */
    int32_t n_blocks;    /* number of non-zero 8x8 blocks */
    double fill_ratio;   /* nnz / (n_blocks * 64) */
    double density;      /* nnz / (n * n) */
    /* Dense N x N */
    uint64_t *dense_a;
    /* CSR */
    int32_t *csr_row_ptr;
    int32_t *csr_col_idx;
    uint64_t *csr_vals;
    /* BSR-8x8: each block is 64 contiguous uint64_t (8 rows x 8 cols), 64B aligned */
    int32_t *bsr_row_ptr;
    int32_t *bsr_col_idx;
    uint64_t *bsr_vals;
    /* Vectors */
    uint64_t *x;
    uint64_t *y;
} GnoV72Ctx;

typedef struct {
    double elapsed_us;
    uint64_t checksum;
    uint64_t total_macs;
    uint64_t mem_dense_bytes;
    uint64_t mem_csr_bytes;
    uint64_t mem_bsr_bytes;
    double fill_ratio;
    int32_t n_blocks;
    int32_t chosen_mode;
    int32_t avx512_active;
} GnoV72Metrics;

static inline uint64_t v72_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v72_fnv1a64(const uint64_t *arr, int32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t i = 0; i < n; ++i) {
        h ^= arr[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t *v72_alloc64(size_t count) {
    void *ptr = NULL;
    size_t bytes = (count > 0 ? count : 8) * sizeof(uint64_t);
    if (posix_memalign(&ptr, 64, bytes) != 0) return NULL;
    memset(ptr, 0, bytes);
    return (uint64_t *)ptr;
}

GnoV72Ctx *gno_v72_create(
    int32_t n,
    int32_t nnz,
    const int32_t *csr_row_ptr,
    const int32_t *csr_col_idx,
    const uint64_t *csr_vals
) {
    if (n <= 0 || (n % 8) != 0) return NULL;
    GnoV72Ctx *ctx = (GnoV72Ctx *)calloc(1, sizeof(GnoV72Ctx));
    if (!ctx) return NULL;
    ctx->n = n;
    ctx->nnz = nnz;
    ctx->nb = n / 8;
    ctx->density = (double)nnz / ((double)n * (double)n);

    ctx->dense_a = v72_alloc64((size_t)n * (size_t)n);
    ctx->csr_row_ptr = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    ctx->csr_col_idx = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    ctx->csr_vals = (uint64_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(uint64_t));
    ctx->x = v72_alloc64((size_t)n);
    ctx->y = v72_alloc64((size_t)n);

    memcpy(ctx->csr_row_ptr, csr_row_ptr, (size_t)(n + 1) * sizeof(int32_t));
    if (nnz > 0) {
        memcpy(ctx->csr_col_idx, csr_col_idx, (size_t)nnz * sizeof(int32_t));
        memcpy(ctx->csr_vals, csr_vals, (size_t)nnz * sizeof(uint64_t));
    }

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
    ctx->fill_ratio = n_blocks > 0 ? ((double)nnz / ((double)n_blocks * 64.0)) : 0.0;
    ctx->bsr_row_ptr = (int32_t *)malloc((size_t)(nb + 1) * sizeof(int32_t));
    ctx->bsr_col_idx = (int32_t *)malloc((size_t)(n_blocks > 0 ? n_blocks : 1) * sizeof(int32_t));
    ctx->bsr_vals = v72_alloc64((size_t)(n_blocks > 0 ? n_blocks : 1) * 64ULL);

    int32_t bcur = 0;
    ctx->bsr_row_ptr[0] = 0;
    for (int32_t br = 0; br < nb; ++br) {
        for (int32_t bc = 0; bc < nb; ++bc) {
            if (blk_present[(size_t)br * (size_t)nb + (size_t)bc]) {
                ctx->bsr_col_idx[bcur] = bc;
                uint64_t *dst = ctx->bsr_vals + (size_t)bcur * 64ULL;
                for (int32_t lr = 0; lr < 8; ++lr) {
                    const uint64_t *src = ctx->dense_a + (size_t)(br * 8 + lr) * (size_t)n + (size_t)(bc * 8);
                    memcpy(dst + lr * 8, src, 8 * sizeof(uint64_t));
                }
                bcur++;
            }
        }
        ctx->bsr_row_ptr[br + 1] = bcur;
    }
    free(blk_present);
    return ctx;
}

void gno_v72_destroy(GnoV72Ctx *ctx) {
    if (!ctx) return;
    free(ctx->dense_a);
    free(ctx->csr_row_ptr);
    free(ctx->csr_col_idx);
    free(ctx->csr_vals);
    free(ctx->bsr_row_ptr);
    free(ctx->bsr_col_idx);
    free(ctx->bsr_vals);
    free(ctx->x);
    free(ctx->y);
    free(ctx);
}

static uint64_t v72_step_dense(const GnoV72Ctx *ctx) {
    const int32_t n = ctx->n;
    const uint64_t *a = ctx->dense_a;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;
#if GNO_V72_AVX512
    for (int32_t r = 0; r < n; r += 2) {
        const uint64_t *r0 = a + (size_t)r * (size_t)n;
        const uint64_t *r1 = a + (size_t)(r + 1) * (size_t)n;
        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        for (int32_t c = 0; c < n; c += 8) {
            __m512i vx = _mm512_load_si512((const void *)(x + c));
            acc0 = _mm512_add_epi64(acc0, _mm512_mullo_epi64(_mm512_load_si512((const void *)(r0 + c)), vx));
            acc1 = _mm512_add_epi64(acc1, _mm512_mullo_epi64(_mm512_load_si512((const void *)(r1 + c)), vx));
        }
        y[r] = (uint64_t)_mm512_reduce_add_epi64(acc0);
        y[r + 1] = (uint64_t)_mm512_reduce_add_epi64(acc1);
    }
#else
    for (int32_t r = 0; r < n; ++r) {
        const uint64_t *row = a + (size_t)r * (size_t)n;
        uint64_t s = 0;
        for (int32_t c = 0; c < n; ++c) s += row[c] * x[c];
        y[r] = s;
    }
#endif
    return (uint64_t)n * (uint64_t)n;
}

static uint64_t v72_step_csr(const GnoV72Ctx *ctx) {
    const int32_t n = ctx->n;
    const int32_t *rp = ctx->csr_row_ptr;
    const int32_t *ci = ctx->csr_col_idx;
    const uint64_t *vals = ctx->csr_vals;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;
    for (int32_t r = 0; r < n; ++r) {
        uint64_t s = 0;
        for (int32_t p = rp[r]; p < rp[r + 1]; ++p) {
            s += vals[p] * x[ci[p]];
        }
        y[r] = s;
    }
    return (uint64_t)ctx->nnz;
}

static uint64_t v72_step_bsr8(const GnoV72Ctx *ctx) {
    const int32_t nb = ctx->nb;
    const int32_t *brp = ctx->bsr_row_ptr;
    const int32_t *bci = ctx->bsr_col_idx;
    const uint64_t *bvals = ctx->bsr_vals;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;

#if GNO_V72_AVX512
    for (int32_t br = 0; br < nb; ++br) {
        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512();
        __m512i acc3 = _mm512_setzero_si512();
        __m512i acc4 = _mm512_setzero_si512();
        __m512i acc5 = _mm512_setzero_si512();
        __m512i acc6 = _mm512_setzero_si512();
        __m512i acc7 = _mm512_setzero_si512();
        for (int32_t bp = brp[br]; bp < brp[br + 1]; ++bp) {
            const uint64_t *blk = bvals + (size_t)bp * 64ULL;
            __m512i vx = _mm512_load_si512((const void *)(x + (size_t)bci[bp] * 8ULL));
            acc0 = _mm512_add_epi64(acc0, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 0)), vx));
            acc1 = _mm512_add_epi64(acc1, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 8)), vx));
            acc2 = _mm512_add_epi64(acc2, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 16)), vx));
            acc3 = _mm512_add_epi64(acc3, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 24)), vx));
            acc4 = _mm512_add_epi64(acc4, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 32)), vx));
            acc5 = _mm512_add_epi64(acc5, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 40)), vx));
            acc6 = _mm512_add_epi64(acc6, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 48)), vx));
            acc7 = _mm512_add_epi64(acc7, _mm512_mullo_epi64(_mm512_load_si512((const void *)(blk + 56)), vx));
        }
        int32_t base_r = br * 8;
        y[base_r + 0] = (uint64_t)_mm512_reduce_add_epi64(acc0);
        y[base_r + 1] = (uint64_t)_mm512_reduce_add_epi64(acc1);
        y[base_r + 2] = (uint64_t)_mm512_reduce_add_epi64(acc2);
        y[base_r + 3] = (uint64_t)_mm512_reduce_add_epi64(acc3);
        y[base_r + 4] = (uint64_t)_mm512_reduce_add_epi64(acc4);
        y[base_r + 5] = (uint64_t)_mm512_reduce_add_epi64(acc5);
        y[base_r + 6] = (uint64_t)_mm512_reduce_add_epi64(acc6);
        y[base_r + 7] = (uint64_t)_mm512_reduce_add_epi64(acc7);
    }
#else
    for (int32_t br = 0; br < nb; ++br) {
        uint64_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int32_t bp = brp[br]; bp < brp[br + 1]; ++bp) {
            const uint64_t *blk = bvals + (size_t)bp * 64ULL;
            const uint64_t *xb = x + (size_t)bci[bp] * 8ULL;
            for (int32_t lr = 0; lr < 8; ++lr) {
                uint64_t acc = s[lr];
                for (int32_t lc = 0; lc < 8; ++lc) {
                    acc += blk[lr * 8 + lc] * xb[lc];
                }
                s[lr] = acc;
            }
        }
        memcpy(y + br * 8, s, 8 * sizeof(uint64_t));
    }
#endif
    return (uint64_t)ctx->n_blocks * 64ULL;
}

void gno_v72_run(
    GnoV72Ctx *ctx,
    int32_t mode,
    int32_t n_iters,
    const uint64_t *x_init,
    double theta_fill,
    double theta_density,
    GnoV72Metrics *out_metrics
) {
    memcpy(ctx->x, x_init, (size_t)ctx->n * sizeof(uint64_t));
    int32_t chosen = mode;
    if (mode == V72_MODE_AUTO) {
        if (ctx->fill_ratio >= theta_fill && ctx->density < theta_density) {
            chosen = V72_MODE_BSR8;
        } else if (ctx->density < theta_density) {
            chosen = V72_MODE_CSR;
        } else {
            chosen = V72_MODE_DENSE;
        }
    }

    uint64_t macs = 0;
    uint64_t t0 = v72_now_ns();
    for (int32_t it = 0; it < n_iters; ++it) {
        if (chosen == V72_MODE_DENSE) {
            macs += v72_step_dense(ctx);
        } else if (chosen == V72_MODE_CSR) {
            macs += v72_step_csr(ctx);
        } else {
            macs += v72_step_bsr8(ctx);
        }
    }
    uint64_t t1 = v72_now_ns();

    if (out_metrics) {
        out_metrics->elapsed_us = (double)(t1 - t0) / 1000.0;
        out_metrics->checksum = v72_fnv1a64(ctx->y, ctx->n);
        out_metrics->total_macs = macs;
        out_metrics->mem_dense_bytes = (uint64_t)ctx->n * (uint64_t)ctx->n * sizeof(uint64_t);
        out_metrics->mem_csr_bytes = (uint64_t)(ctx->n + 1) * sizeof(int32_t) +
                                     (uint64_t)ctx->nnz * (sizeof(int32_t) + sizeof(uint64_t));
        out_metrics->mem_bsr_bytes = (uint64_t)(ctx->nb + 1) * sizeof(int32_t) +
                                     (uint64_t)ctx->n_blocks * (sizeof(int32_t) + 64ULL * sizeof(uint64_t));
        out_metrics->fill_ratio = ctx->fill_ratio;
        out_metrics->n_blocks = ctx->n_blocks;
        out_metrics->chosen_mode = chosen;
        out_metrics->avx512_active = GNO_V72_AVX512;
    }
}
