/*
 * GPU-Native OS v8.2 (GNO-MAT-COMPOSE-SPLIT)
 * Exact mod-2^64 Algebraic Matrix Operator Composition (Gustavson SpGEMM with Zero-Divisor Pruning),
 * Block-Tiled Splitting (d=2, d=4), and AVX-512DQ 8-Vector Batched SpMV Engine.
 *
 * Compiles with: gcc -O3 -march=native -shared -fPIC gno_v82_compose.c -o libgno_v82.so
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512F__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define GNO_HAS_AVX512DQ 1
#else
#define GNO_HAS_AVX512DQ 0
#endif

typedef struct {
    uint32_t n;
    uint32_t nnz;
    uint32_t *row_ptr;
    uint32_t *col_idx;
    uint64_t *val;
} Csr64;

typedef struct {
    double compose_us;
    double apply_us;
    double total_us;
    uint64_t output_digest;
    uint64_t composed_nnz;
    uint64_t spgemm_macs;
    uint64_t spmv_macs;
    uint32_t passes;
} MatComposeResult;

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void free_csr(Csr64 *m) {
    free(m->row_ptr);
    free(m->col_idx);
    free(m->val);
    m->row_ptr = NULL;
    m->col_idx = NULL;
    m->val = NULL;
    m->nnz = 0;
}

static int spgemm_csr64(
    const Csr64 *A,
    const Csr64 *B,
    Csr64 *C,
    uint64_t *acc,
    uint32_t *mark,
    uint32_t *cols,
    uint64_t *macs_out
) {
    uint32_t n = A->n;
    C->n = n;
    C->row_ptr = (uint32_t *)malloc((size_t)(n + 1) * sizeof(uint32_t));
    if (!C->row_ptr) return -1;

    size_t cap = (size_t)A->nnz + (size_t)B->nnz + (size_t)n * 4 + 64;
    uint32_t *c_col = (uint32_t *)malloc(cap * sizeof(uint32_t));
    uint64_t *c_val = (uint64_t *)malloc(cap * sizeof(uint64_t));
    if (!c_col || !c_val) {
        free(C->row_ptr);
        free(c_col);
        free(c_val);
        return -2;
    }

    memset(mark, 0, (size_t)n * sizeof(uint32_t));
    uint32_t nnz = 0;
    uint64_t macs = 0;
    C->row_ptr[0] = 0;

    for (uint32_t i = 0; i < n; ++i) {
        uint32_t stamp = i + 1;
        uint32_t row_cnt = 0;
        uint32_t a_start = A->row_ptr[i];
        uint32_t a_end = A->row_ptr[i + 1];

        for (uint32_t ap = a_start; ap < a_end; ++ap) {
            uint32_t k = A->col_idx[ap];
            uint64_t a_val = A->val[ap];
            uint32_t b_start = B->row_ptr[k];
            uint32_t b_end = B->row_ptr[k + 1];

            for (uint32_t bp = b_start; bp < b_end; ++bp) {
                uint32_t j = B->col_idx[bp];
                uint64_t prod = a_val * B->val[bp];
                if (mark[j] != stamp) {
                    mark[j] = stamp;
                    acc[j] = prod;
                    cols[row_cnt++] = j;
                } else {
                    acc[j] += prod;
                }
            }
            macs += (uint64_t)(b_end - b_start);
        }

        if ((size_t)nnz + (size_t)row_cnt > cap) {
            while ((size_t)nnz + (size_t)row_cnt > cap) cap *= 2;
            uint32_t *nc = (uint32_t *)realloc(c_col, cap * sizeof(uint32_t));
            uint64_t *nv = (uint64_t *)realloc(c_val, cap * sizeof(uint64_t));
            if (!nc || !nv) {
                free(C->row_ptr);
                free(nc ? nc : c_col);
                free(nv ? nv : c_val);
                return -3;
            }
            c_col = nc;
            c_val = nv;
        }

        for (uint32_t c = 0; c < row_cnt; ++c) {
            uint32_t j = cols[c];
            uint64_t v = acc[j];
            if (v != 0ULL) {
                c_col[nnz] = j;
                c_val[nnz] = v;
                nnz++;
            }
        }
        C->row_ptr[i + 1] = nnz;
    }

    C->nnz = nnz;
    C->col_idx = c_col;
    C->val = c_val;
    *macs_out += macs;
    return 0;
}

static void spmv_batch8(
    const Csr64 *A,
    const uint64_t *X,
    uint64_t *Y,
    uint32_t K,
    uint32_t K_pad,
    uint64_t *macs_out
) {
    uint32_t n = A->n;
    for (uint32_t i = 0; i < n; ++i) {
        uint64_t *y_row = Y + (size_t)i * (size_t)K_pad;
        memset(y_row, 0, (size_t)K * sizeof(uint64_t));

        uint32_t start = A->row_ptr[i];
        uint32_t end = A->row_ptr[i + 1];
        for (uint32_t p = start; p < end; ++p) {
            uint32_t j = A->col_idx[p];
            uint64_t a_val = A->val[p];
            const uint64_t *x_row = X + (size_t)j * (size_t)K_pad;
            uint32_t k = 0;
#if GNO_HAS_AVX512DQ
            __m512i va = _mm512_set1_epi64((long long)a_val);
            for (; k + 8 <= K; k += 8) {
                __m512i vy = _mm512_loadu_si512((const void *)(y_row + k));
                __m512i vx = _mm512_loadu_si512((const void *)(x_row + k));
                __m512i vr = _mm512_add_epi64(vy, _mm512_mullo_epi64(va, vx));
                _mm512_storeu_si512((void *)(y_row + k), vr);
            }
#endif
            for (; k < K; ++k) {
                y_row[k] += a_val * x_row[k];
            }
        }
    }
    *macs_out += (uint64_t)A->nnz * (uint64_t)K;
}

static int compose_range_tree(
    const Csr64 *chain,
    uint32_t start,
    uint32_t end,
    Csr64 *out,
    uint64_t *acc,
    uint32_t *mark,
    uint32_t *cols,
    uint64_t *macs_out
) {
    uint32_t len = end - start;
    if (len == 1) {
        const Csr64 *src = &chain[start];
        out->n = src->n;
        out->nnz = src->nnz;
        out->row_ptr = (uint32_t *)malloc((size_t)(src->n + 1) * sizeof(uint32_t));
        out->col_idx = (uint32_t *)malloc((size_t)(src->nnz > 0 ? src->nnz : 1) * sizeof(uint32_t));
        out->val = (uint64_t *)malloc((size_t)(src->nnz > 0 ? src->nnz : 1) * sizeof(uint64_t));
        if (!out->row_ptr || !out->col_idx || !out->val) {
            free_csr(out);
            return -1;
        }
        memcpy(out->row_ptr, src->row_ptr, (size_t)(src->n + 1) * sizeof(uint32_t));
        if (src->nnz > 0) {
            memcpy(out->col_idx, src->col_idx, (size_t)src->nnz * sizeof(uint32_t));
            memcpy(out->val, src->val, (size_t)src->nnz * sizeof(uint64_t));
        }
        return 0;
    }
    if (len == 2) {
        return spgemm_csr64(&chain[start + 1], &chain[start], out, acc, mark, cols, macs_out);
    }

    uint32_t mid = start + len / 2;
    Csr64 first_half = {0}, second_half = {0};
    int rc = compose_range_tree(chain, start, mid, &first_half, acc, mark, cols, macs_out);
    if (rc != 0) return rc;
    rc = compose_range_tree(chain, mid, end, &second_half, acc, mark, cols, macs_out);
    if (rc != 0) {
        free_csr(&first_half);
        return rc;
    }
    rc = spgemm_csr64(&second_half, &first_half, out, acc, mark, cols, macs_out);
    free_csr(&first_half);
    free_csr(&second_half);
    return rc;
}

static uint64_t digest_matrix(const uint64_t *M, uint32_t N, uint32_t K, uint32_t K_pad) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint32_t i = 0; i < N; ++i) {
        const uint64_t *row = M + (size_t)i * (size_t)K_pad;
        for (uint32_t k = 0; k < K; ++k) {
            h ^= row[k];
            h *= 0x100000001b3ULL;
        }
    }
    return h;
}

int gno_v82_run_chain(
    uint32_t N,
    uint32_t L,
    const uint32_t *all_row_ptr,
    const uint32_t *all_col_idx,
    const uint64_t *all_val,
    const uint32_t *mat_offsets,
    const uint64_t *X_in,
    uint32_t K,
    uint32_t K_pad,
    int32_t mode,
    int32_t repeats,
    MatComposeResult *out_res
) {
    if (N == 0 || L == 0 || K == 0 || repeats <= 0) return -1;

    Csr64 *chain = (Csr64 *)calloc(L, sizeof(Csr64));
    uint64_t *acc = (uint64_t *)calloc(N, sizeof(uint64_t));
    uint32_t *mark = (uint32_t *)calloc(N, sizeof(uint32_t));
    uint32_t *cols = (uint32_t *)calloc(N, sizeof(uint32_t));
    uint64_t *buf_a = (uint64_t *)aligned_alloc(64, (size_t)N * (size_t)K_pad * sizeof(uint64_t));
    uint64_t *buf_b = (uint64_t *)aligned_alloc(64, (size_t)N * (size_t)K_pad * sizeof(uint64_t));
    if (!chain || !acc || !mark || !cols || !buf_a || !buf_b) {
        free(chain); free(acc); free(mark); free(cols); free(buf_a); free(buf_b);
        return -2;
    }

    for (uint32_t l = 0; l < L; ++l) {
        chain[l].n = N;
        chain[l].nnz = mat_offsets[l + 1] - mat_offsets[l];
        chain[l].row_ptr = (uint32_t *)(all_row_ptr + (size_t)l * (size_t)(N + 1));
        chain[l].col_idx = (uint32_t *)(all_col_idx + mat_offsets[l]);
        chain[l].val = (uint64_t *)(all_val + mat_offsets[l]);
    }

    double sum_compose_us = 0.0;
    double sum_apply_us = 0.0;
    uint64_t spgemm_macs = 0;
    uint64_t spmv_macs = 0;
    uint64_t composed_nnz = 0;
    uint32_t passes = 0;
    uint64_t final_digest = 0;

    for (int32_t r = 0; r < repeats; ++r) {
        spgemm_macs = 0;
        spmv_macs = 0;
        composed_nnz = 0;

        uint32_t num_blocks = L;
        Csr64 *blocks = NULL;
        int owns_blocks = 0;

        double tc0 = now_us();
        if (mode == 0) {
            blocks = chain;
            num_blocks = L;
            for (uint32_t l = 0; l < L; ++l) composed_nnz += chain[l].nnz;
        } else {
            uint32_t d = (mode == 1) ? 2 : ((mode == 2) ? 4 : L);
            num_blocks = (L + d - 1) / d;
            blocks = (Csr64 *)calloc(num_blocks, sizeof(Csr64));
            owns_blocks = 1;
            for (uint32_t b = 0; b < num_blocks; ++b) {
                uint32_t s = b * d;
                uint32_t e = (s + d < L) ? (s + d) : L;
                int rc = compose_range_tree(chain, s, e, &blocks[b], acc, mark, cols, &spgemm_macs);
                if (rc != 0) {
                    for (uint32_t k = 0; k < b; ++k) free_csr(&blocks[k]);
                    free(blocks);
                    free(chain); free(acc); free(mark); free(cols); free(buf_a); free(buf_b);
                    return -3;
                }
                composed_nnz += blocks[b].nnz;
            }
        }
        double tc1 = now_us();
        sum_compose_us += (tc1 - tc0);

        double ta0 = now_us();
        const uint64_t *src = X_in;
        uint64_t *dst = buf_a;
        for (uint32_t b = 0; b < num_blocks; ++b) {
            spmv_batch8(&blocks[b], src, dst, K, K_pad, &spmv_macs);
            src = dst;
            dst = (dst == buf_a) ? buf_b : buf_a;
        }
        double ta1 = now_us();
        sum_apply_us += (ta1 - ta0);
        passes = num_blocks;

        if (r == repeats - 1) {
            final_digest = digest_matrix(src, N, K, K_pad);
        }

        if (owns_blocks) {
            for (uint32_t b = 0; b < num_blocks; ++b) free_csr(&blocks[b]);
            free(blocks);
        }
    }

    out_res->compose_us = sum_compose_us / (double)repeats;
    out_res->apply_us = sum_apply_us / (double)repeats;
    out_res->total_us = (sum_compose_us + sum_apply_us) / (double)repeats;
    out_res->output_digest = final_digest;
    out_res->composed_nnz = composed_nnz;
    out_res->spgemm_macs = spgemm_macs;
    out_res->spmv_macs = spmv_macs;
    out_res->passes = passes;

    free(chain);
    free(acc);
    free(mark);
    free(cols);
    free(buf_a);
    free(buf_b);
    return 0;
}
