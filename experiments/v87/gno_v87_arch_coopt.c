/*
 * GPU-Native OS v8.7 (GNO-ARCH-META-SEARCH-V8)
 * Joint 4-Axis Whole-OS Architectural Co-Optimization Kernel
 *
 * Joint Configuration Space (64 exact mod-2^64 equivalent OS architectures):
 *   1. compose_depth d in {1, 2, 4, 8}  (exact mod-2^64 matrix operator composition)
 *   2. tile_k        t in {8, 16, 32, 64} (L1-cache-bounded batch tile granularity)
 *   3. use_compact   c in {0, 1}        (fragmented scan vs. handle-indirection compaction)
 *   4. use_undo      u in {0, 1}        (full-slab snapshot vs. O(K_dirty) differential undo log)
 *
 * Compiles with: gcc -O3 -march=native -shared -fPIC gno_v87_arch_coopt.c -o libgno_v87.so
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
    double elapsed_us;
    uint64_t output_digest;
    uint64_t ckpt_bytes;
    uint64_t gmem_bytes;
    uint64_t composed_nnz;
} ArchCooptResult;

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

typedef struct {
    int32_t n;
    int32_t *rp;
    int32_t *ci;
    uint64_t *val;
    int32_t nnz;
} Csr64;

static void csr_free(Csr64 *m) {
    free(m->rp); free(m->ci); free(m->val);
    m->rp = NULL; m->ci = NULL; m->val = NULL; m->nnz = 0;
}

/* Exact mod-2^64 Gustavson SpGEMM with zero-divisor pruning (C = A * B) */
static Csr64 csr_spgemm(const Csr64 *A, const Csr64 *B) {
    int32_t N = A->n;
    Csr64 C;
    C.n = N;
    C.rp = (int32_t *)malloc((size_t)(N + 1) * sizeof(int32_t));
    int32_t cap = (A->nnz + B->nnz) * 2 + N * 4;
    if (cap < 64) cap = 64;
    C.ci = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    C.val = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));

    int32_t *mark = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    uint64_t *acc = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
    int32_t *cols = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    for (int32_t i = 0; i < N; ++i) mark[i] = -1;

    int32_t nnz = 0;
    C.rp[0] = 0;
    for (int32_t i = 0; i < N; ++i) {
        int32_t row_cnt = 0;
        for (int32_t pa = A->rp[i]; pa < A->rp[i + 1]; ++pa) {
            int32_t k = A->ci[pa];
            uint64_t av = A->val[pa];
            for (int32_t pb = B->rp[k]; pb < B->rp[k + 1]; ++pb) {
                int32_t j = B->ci[pb];
                uint64_t prod = av * B->val[pb];
                if (mark[j] != i) {
                    mark[j] = i;
                    acc[j] = prod;
                    cols[row_cnt++] = j;
                } else {
                    acc[j] += prod;
                }
            }
        }
        /* Insertion sort small row_cnt for deterministic canonical CSR order */
        for (int32_t a = 1; a < row_cnt; ++a) {
            int32_t key = cols[a];
            int32_t b = a - 1;
            while (b >= 0 && cols[b] > key) {
                cols[b + 1] = cols[b];
                b--;
            }
            cols[b + 1] = key;
        }
        if (nnz + row_cnt > cap) {
            while (nnz + row_cnt > cap) cap *= 2;
            C.ci = (int32_t *)realloc(C.ci, (size_t)cap * sizeof(int32_t));
            C.val = (uint64_t *)realloc(C.val, (size_t)cap * sizeof(uint64_t));
        }
        for (int32_t a = 0; a < row_cnt; ++a) {
            int32_t j = cols[a];
            uint64_t v = acc[j];
            if (v != 0ULL) { /* exact zero-divisor pruning */
                C.ci[nnz] = j;
                C.val[nnz] = v;
                nnz++;
            }
        }
        C.rp[i + 1] = nnz;
    }
    C.nnz = nnz;
    free(mark); free(acc); free(cols);
    return C;
}

/* Tile-batched exact mod-2^64 SpMM: Y[0..N-1, k0..k1) = M * X[0..N-1, k0..k1) */
static void csr_spmm_tile(
    const Csr64 *M,
    const uint64_t *X,
    uint64_t *Y,
    int32_t K_stride,
    int32_t k0,
    int32_t k1
) {
    int32_t N = M->n;
    int32_t width = k1 - k0;
    for (int32_t i = 0; i < N; ++i) {
        uint64_t *yi = Y + (size_t)i * K_stride + k0;
        memset(yi, 0, (size_t)width * sizeof(uint64_t));
        for (int32_t p = M->rp[i]; p < M->rp[i + 1]; ++p) {
            int32_t j = M->ci[p];
            uint64_t a = M->val[p];
            const uint64_t *xj = X + (size_t)j * K_stride + k0;
            int32_t k = 0;
#if GNO_HAS_AVX512DQ
            __m512i va = _mm512_set1_epi64((long long)a);
            for (; k + 8 <= width; k += 8) {
                __m512i vy = _mm512_loadu_si512((const void *)(yi + k));
                __m512i vx = _mm512_loadu_si512((const void *)(xj + k));
                vy = _mm512_add_epi64(vy, _mm512_mullo_epi64(va, vx));
                _mm512_storeu_si512((void *)(yi + k), vy);
            }
#endif
            for (; k < width; ++k) {
                yi[k] += a * xj[k];
            }
        }
    }
}

int gno_v87_eval_arch(
    int32_t N,
    int32_t L,
    const int32_t *all_rp,   /* L * (N + 1) */
    const int32_t *all_ci,
    const uint64_t *all_val,
    const int32_t *mat_off,  /* L + 1 */
    const uint64_t *X_full,  /* N * K_total (row-major by reg i, then actor k) */
    const uint8_t *live_mask,/* K_total (1=live actor, 0=dead hole) */
    int32_t K_total,
    int32_t epochs,
    int32_t dirty_per_epoch,
    const int32_t *dirty_actors, /* epochs * dirty_per_epoch */
    const uint8_t *epoch_abort,  /* epochs (1=abort, 0=commit) */
    int32_t compose_depth,   /* 1, 2, 4, 8 */
    int32_t tile_k,          /* 8, 16, 32, 64 */
    int32_t use_compact,     /* 0 or 1 */
    int32_t use_undo,        /* 0 or 1 */
    ArchCooptResult *out
) {
    if (N <= 0 || L <= 0 || K_total <= 0 || compose_depth <= 0 || tile_k <= 0) return -1;

    /* Count live actors */
    int32_t live_cnt = 0;
    for (int32_t k = 0; k < K_total; ++k) if (live_mask[k]) live_cnt++;
    if (live_cnt <= 0) return -2;

    int32_t K_work = use_compact ? live_cnt : K_total;
    int32_t K_pad = ((K_work + 7) / 8) * 8;

    uint64_t *buf_a = (uint64_t *)aligned_alloc(64, (size_t)N * K_pad * sizeof(uint64_t));
    uint64_t *buf_b = (uint64_t *)aligned_alloc(64, (size_t)N * K_pad * sizeof(uint64_t));
    int32_t *a2p = (int32_t *)malloc((size_t)K_total * sizeof(int32_t));
    uint64_t *snap = use_undo ? NULL : (uint64_t *)aligned_alloc(64, (size_t)N * K_pad * sizeof(uint64_t));
    uint64_t *undo_buf = use_undo ? (uint64_t *)malloc((size_t)dirty_per_epoch * N * sizeof(uint64_t)) : NULL;
    int32_t *undo_cols = use_undo ? (int32_t *)malloc((size_t)dirty_per_epoch * sizeof(int32_t)) : NULL;

    if (!buf_a || !buf_b || !a2p || (!use_undo && !snap) || (use_undo && (!undo_buf || !undo_cols))) {
        free(buf_a); free(buf_b); free(a2p); free(snap); free(undo_buf); free(undo_cols);
        return -3;
    }

    uint64_t ckpt_bytes = 0, gmem_bytes = 0, composed_nnz = 0;
    double t0 = now_us();

    /* Step 1: Pack initial state (with or without handle-indirection compaction) */
    memset(buf_a, 0, (size_t)N * K_pad * sizeof(uint64_t));
    int32_t p_cur = 0;
    for (int32_t k = 0; k < K_total; ++k) {
        if (use_compact) {
            if (live_mask[k]) {
                a2p[k] = p_cur++;
            } else {
                a2p[k] = -1;
            }
        } else {
            a2p[k] = live_mask[k] ? k : -1;
        }
    }
    for (int32_t i = 0; i < N; ++i) {
        const uint64_t *src_row = X_full + (size_t)i * K_total;
        uint64_t *dst_row = buf_a + (size_t)i * K_pad;
        for (int32_t k = 0; k < K_total; ++k) {
            int32_t p = a2p[k];
            if (p >= 0) dst_row[p] = src_row[k];
        }
    }
    gmem_bytes += (uint64_t)N * (uint64_t)(use_compact ? live_cnt : K_total) * 8ULL;

    /* Step 2: Algebraic Operator Composition according to compose_depth d */
    int32_t d = (compose_depth > L) ? L : compose_depth;
    int32_t num_blocks = (L + d - 1) / d;
    Csr64 *blocks = (Csr64 *)calloc((size_t)num_blocks, sizeof(Csr64));
    for (int32_t b = 0; b < num_blocks; ++b) {
        int32_t l0 = b * d;
        int32_t l1 = (l0 + d < L) ? (l0 + d) : L;
        Csr64 cur;
        cur.n = N;
        cur.nnz = mat_off[l0 + 1] - mat_off[l0];
        cur.rp = (int32_t *)malloc((size_t)(N + 1) * sizeof(int32_t));
        cur.ci = (int32_t *)malloc((size_t)(cur.nnz > 0 ? cur.nnz : 1) * sizeof(int32_t));
        cur.val = (uint64_t *)malloc((size_t)(cur.nnz > 0 ? cur.nnz : 1) * sizeof(uint64_t));
        memcpy(cur.rp, all_rp + (size_t)l0 * (N + 1), (size_t)(N + 1) * sizeof(int32_t));
        if (cur.nnz > 0) {
            memcpy(cur.ci, all_ci + mat_off[l0], (size_t)cur.nnz * sizeof(int32_t));
            memcpy(cur.val, all_val + mat_off[l0], (size_t)cur.nnz * sizeof(uint64_t));
        }
        for (int32_t l = l0 + 1; l < l1; ++l) {
            Csr64 nxt;
            nxt.n = N;
            nxt.nnz = mat_off[l + 1] - mat_off[l];
            nxt.rp = (int32_t *)(all_rp + (size_t)l * (N + 1));
            nxt.ci = (int32_t *)(all_ci + mat_off[l]);
            nxt.val = (uint64_t *)(all_val + mat_off[l]);
            /* Left-multiply: T_l * cur */
            Csr64 prod = csr_spgemm(&nxt, &cur);
            csr_free(&cur);
            cur = prod;
        }
        blocks[b] = cur;
        composed_nnz += (uint64_t)cur.nnz;
    }

    /* Step 3: Execute transactional epochs (checkpoint/undo + tiled operator wave + commit/abort) */
    for (int32_t ep = 0; ep < epochs; ++ep) {
        int32_t undo_len = 0;
        if (!use_undo) {
            size_t sbytes = (size_t)N * K_pad * sizeof(uint64_t);
            memcpy(snap, buf_a, sbytes);
            ckpt_bytes += sbytes;
            gmem_bytes += sbytes * 2ULL;
        } else {
            /* Record only dirty actors before applying speculative perturbation */
            const int32_t *d_list = dirty_actors + (size_t)ep * dirty_per_epoch;
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t p = a2p[d_list[m]];
                if (p >= 0) {
                    undo_cols[undo_len] = p;
                    uint64_t *dst = undo_buf + (size_t)undo_len * N;
                    for (int32_t i = 0; i < N; ++i) dst[i] = buf_a[(size_t)i * K_pad + p];
                    undo_len++;
                    ckpt_bytes += (uint64_t)N * 8ULL;
                    gmem_bytes += (uint64_t)N * 8ULL;
                }
            }
        }

        /* Speculative perturbation on dirty actors */
        const int32_t *d_list = dirty_actors + (size_t)ep * dirty_per_epoch;
        for (int32_t m = 0; m < dirty_per_epoch; ++m) {
            int32_t p = a2p[d_list[m]];
            if (p >= 0) {
                for (int32_t i = 0; i < N; ++i) {
                    buf_a[(size_t)i * K_pad + p] ^= (0x9E3779B97F4A7C15ULL + (uint64_t)ep * 17ULL + (uint64_t)i);
                }
            }
        }

        if (epoch_abort[ep]) {
            /* Roll back speculative writes before advancing committed operator wave */
            if (!use_undo) {
                size_t sbytes = (size_t)N * K_pad * sizeof(uint64_t);
                memcpy(buf_a, snap, sbytes);
                gmem_bytes += sbytes * 2ULL;
            } else {
                for (int32_t u = undo_len - 1; u >= 0; --u) {
                    int32_t p = undo_cols[u];
                    const uint64_t *src = undo_buf + (size_t)u * N;
                    for (int32_t i = 0; i < N; ++i) buf_a[(size_t)i * K_pad + p] = src[i];
                    gmem_bytes += (uint64_t)N * 16ULL;
                }
            }
        }

        /* Tiled operator wave across [0, K_pad) in chunks of tile_k */
        for (int32_t k0 = 0; k0 < K_pad; k0 += tile_k) {
            int32_t k1 = (k0 + tile_k < K_pad) ? (k0 + tile_k) : K_pad;
            uint64_t *src = buf_a;
            uint64_t *dst = buf_b;
            for (int32_t b = 0; b < num_blocks; ++b) {
                csr_spmm_tile(&blocks[b], src, dst, K_pad, k0, k1);
                gmem_bytes += (uint64_t)blocks[b].nnz * (uint64_t)(k1 - k0) * 8ULL;
                uint64_t *tmp = src; src = dst; dst = tmp;
            }
            if (src != buf_a) {
                for (int32_t i = 0; i < N; ++i) {
                    memcpy(buf_a + (size_t)i * K_pad + k0, src + (size_t)i * K_pad + k0, (size_t)(k1 - k0) * sizeof(uint64_t));
                }
            }
        }
    }

    double t1 = now_us();

    /* Canonical logical-actor-ordered digest (invariant to all 4 architectural axes!) */
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int32_t i = 0; i < N; ++i) {
        const uint64_t *row = buf_a + (size_t)i * K_pad;
        for (int32_t k = 0; k < K_total; ++k) {
            int32_t p = a2p[k];
            if (p >= 0) {
                h ^= row[p];
                h *= 0x100000001b3ULL;
            }
        }
    }

    for (int32_t b = 0; b < num_blocks; ++b) csr_free(&blocks[b]);
    free(blocks); free(buf_a); free(buf_b); free(a2p); free(snap); free(undo_buf); free(undo_cols);

    out->elapsed_us = t1 - t0;
    out->output_digest = h;
    out->ckpt_bytes = ckpt_bytes;
    out->gmem_bytes = gmem_bytes;
    out->composed_nnz = composed_nnz;
    return 0;
}
