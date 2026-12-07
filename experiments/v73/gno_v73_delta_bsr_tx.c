/*
 * GPU-Native OS v7.3 (`GNO-DELTA-BSR-TX`)
 * Unified 4-Level Hierarchical State-Transition Engine with Transactional Rollback:
 *   Level-0: Dense AVX-512DQ GEMV
 *   Level-1: Scalar CSR SpMV
 *   Level-2: BSR-8x8 AVX-512DQ Full Block-Sparse SpMV
 *   Level-3: Delta-BSC-8x8 AVX-512DQ Incremental Block-Differential Propagation
 *   Level-4: Unified Per-Tick Auto-Dispatcher + O(K_dirty) Undo-Log Transactional Rollback
 *
 * All modes preserve 100% bit-exact mod-2^64 integer semantics across commits and aborts.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512DQ__) && defined(__AVX512F__)
#include <immintrin.h>
#define GNO_V73_AVX512 1
#else
#define GNO_V73_AVX512 0
#endif

enum {
    V73_MODE_DENSE = 0,
    V73_MODE_CSR = 1,
    V73_MODE_BSR8 = 2,
    V73_MODE_DELTA_BSC8 = 3,
    V73_MODE_AUTO = 4
};

typedef struct {
    int32_t n;
    int32_t nnz;
    int32_t nb;
    int32_t n_blocks;
    double fill_ratio;
    double density;

    uint64_t *dense_a;
    int32_t *csr_row_ptr;
    int32_t *csr_col_idx;
    uint64_t *csr_vals;
    int32_t *bsr_row_ptr;
    int32_t *bsr_col_idx;
    uint64_t *bsr_vals;
    int32_t *bsc_col_ptr;
    int32_t *bsc_row_idx;
    uint64_t *bsc_vals;

    uint64_t *x;
    uint64_t *y;
    uint64_t *snap_x;
    uint64_t *snap_y;
    uint64_t *undo_y_vals;
    int32_t *undo_y_brs;
    uint8_t *touched_br;
} GnoV73Ctx;

typedef struct {
    double elapsed_us;
    uint64_t checksum;
    uint64_t total_macs;
    uint64_t ckpt_bytes;
    uint64_t commits;
    uint64_t aborts;
    uint64_t dense_ticks;
    uint64_t csr_ticks;
    uint64_t bsr_ticks;
    uint64_t delta_bsc_ticks;
    int32_t avx512_active;
} GnoV73Metrics;

static inline uint64_t v73_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t v73_fnv1a64(const uint64_t *arr, int32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t i = 0; i < n; ++i) {
        h ^= arr[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t *v73_alloc64(size_t count) {
    void *ptr = NULL;
    size_t bytes = (count > 0 ? count : 8) * sizeof(uint64_t);
    if (posix_memalign(&ptr, 64, bytes) != 0) return NULL;
    memset(ptr, 0, bytes);
    return (uint64_t *)ptr;
}

GnoV73Ctx *gno_v73_create(
    int32_t n,
    int32_t nnz,
    const int32_t *csr_row_ptr,
    const int32_t *csr_col_idx,
    const uint64_t *csr_vals
) {
    if (n <= 0 || (n % 8) != 0) return NULL;
    GnoV73Ctx *ctx = (GnoV73Ctx *)calloc(1, sizeof(GnoV73Ctx));
    if (!ctx) return NULL;
    ctx->n = n;
    ctx->nnz = nnz;
    ctx->nb = n / 8;
    ctx->density = (double)nnz / ((double)n * (double)n);

    ctx->dense_a = v73_alloc64((size_t)n * (size_t)n);
    ctx->csr_row_ptr = (int32_t *)malloc((size_t)(n + 1) * sizeof(int32_t));
    ctx->csr_col_idx = (int32_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(int32_t));
    ctx->csr_vals = (uint64_t *)malloc((size_t)(nnz > 0 ? nnz : 1) * sizeof(uint64_t));
    ctx->x = v73_alloc64((size_t)n);
    ctx->y = v73_alloc64((size_t)n);
    ctx->snap_x = v73_alloc64((size_t)n);
    ctx->snap_y = v73_alloc64((size_t)n);
    ctx->undo_y_vals = v73_alloc64((size_t)n);
    ctx->undo_y_brs = (int32_t *)malloc((size_t)ctx->nb * sizeof(int32_t));
    ctx->touched_br = (uint8_t *)calloc((size_t)ctx->nb, 1);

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
    ctx->bsr_vals = v73_alloc64((size_t)(n_blocks > 0 ? n_blocks : 1) * 64ULL);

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

    ctx->bsc_col_ptr = (int32_t *)malloc((size_t)(nb + 1) * sizeof(int32_t));
    ctx->bsc_row_idx = (int32_t *)malloc((size_t)(n_blocks > 0 ? n_blocks : 1) * sizeof(int32_t));
    ctx->bsc_vals = v73_alloc64((size_t)(n_blocks > 0 ? n_blocks : 1) * 64ULL);

    int32_t ccur = 0;
    ctx->bsc_col_ptr[0] = 0;
    for (int32_t bc = 0; bc < nb; ++bc) {
        for (int32_t br = 0; br < nb; ++br) {
            if (blk_present[(size_t)br * (size_t)nb + (size_t)bc]) {
                ctx->bsc_row_idx[ccur] = br;
                uint64_t *dst = ctx->bsc_vals + (size_t)ccur * 64ULL;
                for (int32_t lr = 0; lr < 8; ++lr) {
                    const uint64_t *src = ctx->dense_a + (size_t)(br * 8 + lr) * (size_t)n + (size_t)(bc * 8);
                    memcpy(dst + lr * 8, src, 8 * sizeof(uint64_t));
                }
                ccur++;
            }
        }
        ctx->bsc_col_ptr[bc + 1] = ccur;
    }

    free(blk_present);
    return ctx;
}

void gno_v73_destroy(GnoV73Ctx *ctx) {
    if (!ctx) return;
    free(ctx->dense_a);
    free(ctx->csr_row_ptr);
    free(ctx->csr_col_idx);
    free(ctx->csr_vals);
    free(ctx->bsr_row_ptr);
    free(ctx->bsr_col_idx);
    free(ctx->bsr_vals);
    free(ctx->bsc_col_ptr);
    free(ctx->bsc_row_idx);
    free(ctx->bsc_vals);
    free(ctx->x);
    free(ctx->y);
    free(ctx->snap_x);
    free(ctx->snap_y);
    free(ctx->undo_y_vals);
    free(ctx->undo_y_brs);
    free(ctx->touched_br);
    free(ctx);
}

static uint64_t v73_step_dense(const GnoV73Ctx *ctx) {
    const int32_t n = ctx->n;
    const uint64_t *a = ctx->dense_a;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;
#if GNO_V73_AVX512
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

static uint64_t v73_step_csr(const GnoV73Ctx *ctx) {
    const int32_t n = ctx->n;
    const int32_t *rp = ctx->csr_row_ptr;
    const int32_t *ci = ctx->csr_col_idx;
    const uint64_t *vals = ctx->csr_vals;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;
    for (int32_t r = 0; r < n; ++r) {
        uint64_t s = 0;
        for (int32_t p = rp[r]; p < rp[r + 1]; ++p) s += vals[p] * x[ci[p]];
        y[r] = s;
    }
    return (uint64_t)ctx->nnz;
}

static uint64_t v73_step_bsr8(const GnoV73Ctx *ctx) {
    const int32_t nb = ctx->nb;
    const int32_t *brp = ctx->bsr_row_ptr;
    const int32_t *bci = ctx->bsr_col_idx;
    const uint64_t *bvals = ctx->bsr_vals;
    const uint64_t *x = ctx->x;
    uint64_t *y = ctx->y;
#if GNO_V73_AVX512
    for (int32_t br = 0; br < nb; ++br) {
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
    }
#else
    for (int32_t br = 0; br < nb; ++br) {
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
    }
#endif
    return (uint64_t)ctx->n_blocks * 64ULL;
}

static uint64_t v73_step_delta_bsc8(
    GnoV73Ctx *ctx,
    const int32_t *dirty_bcs,
    const uint64_t *dirty_bvals,
    int32_t k_dirty_blocks,
    int32_t record_undo,
    int32_t *out_undo_cnt
) {
    const int32_t *cp = ctx->bsc_col_ptr;
    const int32_t *ri = ctx->bsc_row_idx;
    const uint64_t *bvals = ctx->bsc_vals;
    uint64_t *y = ctx->y;
    uint64_t macs = 0;
    int32_t ucnt = 0;

    for (int32_t k = 0; k < k_dirty_blocks; ++k) {
        int32_t bc = dirty_bcs[k];
        const uint64_t *dv = dirty_bvals + (size_t)k * 8ULL;
#if GNO_V73_AVX512
        __m512i vdx = _mm512_loadu_si512((const void *)dv);
#endif
        for (int32_t bp = cp[bc]; bp < cp[bc + 1]; ++bp) {
            int32_t br = ri[bp];
            if (record_undo && !ctx->touched_br[br]) {
                ctx->touched_br[br] = 1;
                ctx->undo_y_brs[ucnt] = br;
                memcpy(ctx->undo_y_vals + (size_t)ucnt * 8ULL, y + (size_t)br * 8ULL, 8 * sizeof(uint64_t));
                ucnt++;
            }
            const uint64_t *blk = bvals + (size_t)bp * 64ULL;
            int32_t r = br * 8;
#if GNO_V73_AVX512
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
    if (out_undo_cnt) *out_undo_cnt = ucnt;
    return macs;
}

void gno_v73_run_tx_trace(
    GnoV73Ctx *ctx,
    int32_t mode,
    int32_t use_undo_ckpt,
    int32_t n_ticks,
    const int32_t *tick_b_offsets,
    const int32_t *dirty_bcs,
    const uint64_t *dirty_bvals,
    const uint8_t *abort_flags,
    double theta_delta_blk,
    double theta_fill,
    double theta_density,
    GnoV73Metrics *out_metrics
) {
    const int32_t n = ctx->n;
    const int32_t nb = ctx->nb;
    memset(ctx->x, 0, (size_t)n * sizeof(uint64_t));
    memset(ctx->y, 0, (size_t)n * sizeof(uint64_t));

    uint64_t total_macs = 0, ckpt_bytes = 0;
    uint64_t commits = 0, aborts = 0;
    uint64_t d_ticks = 0, c_ticks = 0, b_ticks = 0, l_ticks = 0;

    uint64_t t0 = v73_now_ns();
    for (int32_t t = 0; t < n_ticks; ++t) {
        int32_t start = tick_b_offsets[t];
        int32_t end = tick_b_offsets[t + 1];
        int32_t kb = end - start;
        const int32_t *bcs = dirty_bcs + start;
        const uint64_t *bvs = dirty_bvals + (size_t)start * 8ULL;

        int32_t chosen = mode;
        if (mode == V73_MODE_AUTO) {
            double delta_b = (double)kb / (double)nb;
            if (ctx->fill_ratio >= theta_fill && ctx->density < theta_density) {
                chosen = (delta_b <= theta_delta_blk) ? V73_MODE_DELTA_BSC8 : V73_MODE_BSR8;
            } else if (ctx->density < theta_density) {
                chosen = V73_MODE_CSR;
            } else {
                chosen = V73_MODE_DENSE;
            }
        }

        int32_t use_sparse_undo = (use_undo_ckpt && chosen == V73_MODE_DELTA_BSC8);
        if (!use_sparse_undo) {
            memcpy(ctx->snap_x, ctx->x, (size_t)n * sizeof(uint64_t));
            memcpy(ctx->snap_y, ctx->y, (size_t)n * sizeof(uint64_t));
            ckpt_bytes += 2ULL * (uint64_t)n * sizeof(uint64_t);
        }

        for (int32_t k = 0; k < kb; ++k) {
            uint64_t *xb = ctx->x + (size_t)bcs[k] * 8ULL;
            const uint64_t *dv = bvs + (size_t)k * 8ULL;
            for (int32_t lane = 0; lane < 8; ++lane) xb[lane] += dv[lane];
        }

        int32_t undo_cnt = 0;
        if (chosen == V73_MODE_DENSE) {
            total_macs += v73_step_dense(ctx);
            d_ticks++;
        } else if (chosen == V73_MODE_CSR) {
            total_macs += v73_step_csr(ctx);
            c_ticks++;
        } else if (chosen == V73_MODE_BSR8) {
            total_macs += v73_step_bsr8(ctx);
            b_ticks++;
        } else {
            total_macs += v73_step_delta_bsc8(ctx, bcs, bvs, kb, use_sparse_undo, &undo_cnt);
            l_ticks++;
            if (use_sparse_undo) {
                ckpt_bytes += (uint64_t)undo_cnt * 8ULL * sizeof(uint64_t);
            }
        }

        if (abort_flags && abort_flags[t]) {
            aborts++;
            if (use_sparse_undo) {
                for (int32_t k = 0; k < kb; ++k) {
                    uint64_t *xb = ctx->x + (size_t)bcs[k] * 8ULL;
                    const uint64_t *dv = bvs + (size_t)k * 8ULL;
                    for (int32_t lane = 0; lane < 8; ++lane) xb[lane] -= dv[lane];
                }
                for (int32_t u = 0; u < undo_cnt; ++u) {
                    int32_t br = ctx->undo_y_brs[u];
                    memcpy(ctx->y + (size_t)br * 8ULL, ctx->undo_y_vals + (size_t)u * 8ULL, 8 * sizeof(uint64_t));
                    ctx->touched_br[br] = 0;
                }
            } else {
                memcpy(ctx->x, ctx->snap_x, (size_t)n * sizeof(uint64_t));
                memcpy(ctx->y, ctx->snap_y, (size_t)n * sizeof(uint64_t));
            }
        } else {
            commits++;
            if (use_sparse_undo) {
                for (int32_t u = 0; u < undo_cnt; ++u) {
                    ctx->touched_br[ctx->undo_y_brs[u]] = 0;
                }
            }
        }
    }
    uint64_t t1 = v73_now_ns();

    if (out_metrics) {
        out_metrics->elapsed_us = (double)(t1 - t0) / 1000.0;
        out_metrics->checksum = v73_fnv1a64(ctx->y, n);
        out_metrics->total_macs = total_macs;
        out_metrics->ckpt_bytes = ckpt_bytes;
        out_metrics->commits = commits;
        out_metrics->aborts = aborts;
        out_metrics->dense_ticks = d_ticks;
        out_metrics->csr_ticks = c_ticks;
        out_metrics->bsr_ticks = b_ticks;
        out_metrics->delta_bsc_ticks = l_ticks;
        out_metrics->avx512_active = GNO_V73_AVX512;
    }
}
