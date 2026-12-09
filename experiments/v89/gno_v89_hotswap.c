/*
 * GPU-Native OS v8.9 (GNO-CONTINUOUS-PHASE-OS)
 * Stateful Multi-Phase Non-Stationary OS Runtime with Zero-Downtime Atomic
 * Architecture Hot-Swap across (compose_depth, tile_k, use_compact, use_undo).
 *
 * Guarantees bit-exact mod-2^64 equivalence across arbitrary phase-boundary
 * architecture transitions (0->1 / 1->0 compaction hot-swap, undo<->snapshot,
 * compose_depth changes, tile_k changes) against an independent scalar Python oracle.
 *
 * Compiles with: gcc -O3 -march=native -shared -fPIC gno_v89_hotswap.c -o libgno_v89.so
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
    double hotswap_us;
    uint64_t output_digest;
    uint64_t ckpt_bytes;
    uint64_t gmem_bytes;
    uint64_t hotswap_bytes;
    uint64_t composed_nnz;
    int32_t layout_swaps;
} MultiPhaseResult;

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
            if (v != 0ULL) {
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

/*
 * Executes P sequential phases over a single continuous live-actor state X_full.
 * Each phase p in [0, P) has:
 *   - phase_L[p] matrices stored contiguously in all_rp / all_ci / all_val / mat_off
 *     starting at matrix index phase_mat_start[p]
 *   - phase_epochs[p] epochs starting at epoch index phase_ep_start[p]
 *   - dirty_per_epoch (constant across stream; unused entries = -1)
 *   - phase architecture: (phase_d[p], phase_t[p], phase_c[p], phase_u[p])
 */
int gno_v89_eval_multiphase(
    int32_t N,
    int32_t K_total,
    const uint64_t *X_full,      /* N * K_total */
    const uint8_t *live_mask,    /* K_total */
    int32_t num_phases,
    const int32_t *phase_mat_start, /* num_phases + 1 (in units of matrices) */
    const int32_t *all_rp,          /* total_mats * (N + 1) */
    const int32_t *all_ci,
    const uint64_t *all_val,
    const int32_t *mat_off,         /* total_mats + 1 */
    const int32_t *phase_ep_start,  /* num_phases + 1 */
    int32_t dirty_per_epoch,
    const int32_t *dirty_actors,    /* total_epochs * dirty_per_epoch */
    const uint8_t *epoch_abort,     /* total_epochs */
    const int32_t *phase_d,         /* num_phases */
    const int32_t *phase_t,         /* num_phases */
    const int32_t *phase_c,         /* num_phases */
    const int32_t *phase_u,         /* num_phases */
    MultiPhaseResult *out
) {
    if (N <= 0 || K_total <= 0 || num_phases <= 0) return -1;

    int32_t live_cnt = 0;
    for (int32_t k = 0; k < K_total; ++k) if (live_mask[k]) live_cnt++;
    if (live_cnt <= 0) return -2;

    int32_t K_pad_max = ((K_total + 7) / 8) * 8;
    int32_t K_pad_cmp = ((live_cnt + 7) / 8) * 8;

    uint64_t *buf_a = (uint64_t *)aligned_alloc(64, (size_t)N * K_pad_max * sizeof(uint64_t));
    uint64_t *buf_b = (uint64_t *)aligned_alloc(64, (size_t)N * K_pad_max * sizeof(uint64_t));
    uint64_t *snap  = (uint64_t *)aligned_alloc(64, (size_t)N * K_pad_max * sizeof(uint64_t));
    int32_t *a2p    = (int32_t *)malloc((size_t)K_total * sizeof(int32_t));
    int32_t *a2p_new = (int32_t *)malloc((size_t)K_total * sizeof(int32_t));
    uint64_t *undo_buf = (uint64_t *)malloc((size_t)(dirty_per_epoch > 0 ? dirty_per_epoch : 1) * N * sizeof(uint64_t));
    int32_t *undo_cols = (int32_t *)malloc((size_t)(dirty_per_epoch > 0 ? dirty_per_epoch : 1) * sizeof(int32_t));

    if (!buf_a || !buf_b || !snap || !a2p || !a2p_new || !undo_buf || !undo_cols) {
        free(buf_a); free(buf_b); free(snap); free(a2p); free(a2p_new); free(undo_buf); free(undo_cols);
        return -3;
    }

    uint64_t ckpt_bytes = 0, gmem_bytes = 0, hotswap_bytes = 0, composed_nnz = 0;
    double hotswap_us = 0.0;
    int32_t layout_swaps = 0;

    double t0 = now_us();

    /* Initial layout setup for phase 0 */
    int32_t cur_c = phase_c[0] ? 1 : 0;
    int32_t cur_K_pad = cur_c ? K_pad_cmp : K_pad_max;
    memset(buf_a, 0, (size_t)N * cur_K_pad * sizeof(uint64_t));
    {
        int32_t p_cur = 0;
        for (int32_t k = 0; k < K_total; ++k) {
            if (cur_c) {
                a2p[k] = live_mask[k] ? (p_cur++) : -1;
            } else {
                a2p[k] = live_mask[k] ? k : -1;
            }
        }
        for (int32_t i = 0; i < N; ++i) {
            const uint64_t *src_row = X_full + (size_t)i * K_total;
            uint64_t *dst_row = buf_a + (size_t)i * cur_K_pad;
            for (int32_t k = 0; k < K_total; ++k) {
                int32_t p = a2p[k];
                if (p >= 0) dst_row[p] = src_row[k];
            }
        }
        gmem_bytes += (uint64_t)N * (uint64_t)(cur_c ? live_cnt : K_total) * 8ULL;
    }

    for (int32_t ph = 0; ph < num_phases; ++ph) {
        int32_t new_c = phase_c[ph] ? 1 : 0;
        int32_t d_req = phase_d[ph];
        int32_t tile_k = phase_t[ph];
        int32_t use_undo = phase_u[ph] ? 1 : 0;

        /* Atomic layout hot-swap if compaction mode changed across phase boundary */
        if (ph > 0 && new_c != cur_c) {
            double hs0 = now_us();
            int32_t new_K_pad = new_c ? K_pad_cmp : K_pad_max;
            memset(buf_b, 0, (size_t)N * new_K_pad * sizeof(uint64_t));
            int32_t p_cur = 0;
            for (int32_t k = 0; k < K_total; ++k) {
                if (new_c) {
                    a2p_new[k] = live_mask[k] ? (p_cur++) : -1;
                } else {
                    a2p_new[k] = live_mask[k] ? k : -1;
                }
            }
            for (int32_t i = 0; i < N; ++i) {
                const uint64_t *src_row = buf_a + (size_t)i * cur_K_pad;
                uint64_t *dst_row = buf_b + (size_t)i * new_K_pad;
                for (int32_t k = 0; k < K_total; ++k) {
                    int32_t old_p = a2p[k];
                    if (old_p >= 0) {
                        dst_row[a2p_new[k]] = src_row[old_p];
                    }
                }
            }
            /* Swap pointers and commit new handle indirection table atomically */
            uint64_t *tmp = buf_a; buf_a = buf_b; buf_b = tmp;
            memcpy(a2p, a2p_new, (size_t)K_total * sizeof(int32_t));
            cur_c = new_c;
            cur_K_pad = new_K_pad;
            uint64_t mv = (uint64_t)N * (uint64_t)live_cnt * 16ULL;
            hotswap_bytes += mv;
            gmem_bytes += mv;
            layout_swaps++;
            hotswap_us += (now_us() - hs0);
        }

        /* Phase operator composition at depth d_req */
        int32_t m0 = phase_mat_start[ph];
        int32_t m1 = phase_mat_start[ph + 1];
        int32_t L = m1 - m0;
        int32_t d = (d_req > L) ? L : d_req;
        if (d < 1) d = 1;
        int32_t num_blocks = (L + d - 1) / d;
        Csr64 *blocks = (Csr64 *)calloc((size_t)num_blocks, sizeof(Csr64));

        for (int32_t b = 0; b < num_blocks; ++b) {
            int32_t l0 = m0 + b * d;
            int32_t l1 = (l0 + d < m1) ? (l0 + d) : m1;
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
                Csr64 prod = csr_spgemm(&nxt, &cur);
                csr_free(&cur);
                cur = prod;
            }
            blocks[b] = cur;
            composed_nnz += (uint64_t)cur.nnz;
        }

        /* Execute transactional epochs for this phase */
        int32_t ep0 = phase_ep_start[ph];
        int32_t ep1 = phase_ep_start[ph + 1];
        for (int32_t ep = ep0; ep < ep1; ++ep) {
            int32_t undo_len = 0;
            const int32_t *d_list = dirty_actors + (size_t)ep * dirty_per_epoch;
            if (!use_undo) {
                size_t sbytes = (size_t)N * cur_K_pad * sizeof(uint64_t);
                memcpy(snap, buf_a, sbytes);
                ckpt_bytes += sbytes;
                gmem_bytes += sbytes * 2ULL;
            } else {
                for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                    int32_t act = d_list[m];
                    if (act < 0 || act >= K_total) continue;
                    int32_t p = a2p[act];
                    if (p >= 0) {
                        undo_cols[undo_len] = p;
                        uint64_t *dst = undo_buf + (size_t)undo_len * N;
                        for (int32_t i = 0; i < N; ++i) dst[i] = buf_a[(size_t)i * cur_K_pad + p];
                        undo_len++;
                        ckpt_bytes += (uint64_t)N * 8ULL;
                        gmem_bytes += (uint64_t)N * 8ULL;
                    }
                }
            }

            /* Speculative perturbation */
            for (int32_t m = 0; m < dirty_per_epoch; ++m) {
                int32_t act = d_list[m];
                if (act < 0 || act >= K_total) continue;
                int32_t p = a2p[act];
                if (p >= 0) {
                    for (int32_t i = 0; i < N; ++i) {
                        buf_a[(size_t)i * cur_K_pad + p] ^= (0x9E3779B97F4A7C15ULL + (uint64_t)ep * 17ULL + (uint64_t)i);
                    }
                }
            }

            if (epoch_abort[ep]) {
                if (!use_undo) {
                    size_t sbytes = (size_t)N * cur_K_pad * sizeof(uint64_t);
                    memcpy(buf_a, snap, sbytes);
                    gmem_bytes += sbytes * 2ULL;
                } else {
                    for (int32_t u = undo_len - 1; u >= 0; --u) {
                        int32_t p = undo_cols[u];
                        const uint64_t *src = undo_buf + (size_t)u * N;
                        for (int32_t i = 0; i < N; ++i) buf_a[(size_t)i * cur_K_pad + p] = src[i];
                        gmem_bytes += (uint64_t)N * 16ULL;
                    }
                }
            }

            /* Tiled operator wave */
            for (int32_t k0 = 0; k0 < cur_K_pad; k0 += tile_k) {
                int32_t k1 = (k0 + tile_k < cur_K_pad) ? (k0 + tile_k) : cur_K_pad;
                uint64_t *src = buf_a;
                uint64_t *dst = buf_b;
                for (int32_t b = 0; b < num_blocks; ++b) {
                    csr_spmm_tile(&blocks[b], src, dst, cur_K_pad, k0, k1);
                    gmem_bytes += (uint64_t)blocks[b].nnz * (uint64_t)(k1 - k0) * 8ULL;
                    uint64_t *tmp = src; src = dst; dst = tmp;
                }
                if (src != buf_a) {
                    for (int32_t i = 0; i < N; ++i) {
                        memcpy(buf_a + (size_t)i * cur_K_pad + k0, src + (size_t)i * cur_K_pad + k0, (size_t)(k1 - k0) * sizeof(uint64_t));
                    }
                }
            }
        }

        for (int32_t b = 0; b < num_blocks; ++b) csr_free(&blocks[b]);
        free(blocks);
    }

    double t1 = now_us();

    /* Canonical logical-actor-ordered digest (invariant to all phase architectures & hot-swaps!) */
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int32_t i = 0; i < N; ++i) {
        const uint64_t *row = buf_a + (size_t)i * cur_K_pad;
        for (int32_t k = 0; k < K_total; ++k) {
            int32_t p = a2p[k];
            if (p >= 0) {
                h ^= row[p];
                h *= 0x100000001b3ULL;
            }
        }
    }

    free(buf_a); free(buf_b); free(snap); free(a2p); free(a2p_new); free(undo_buf); free(undo_cols);

    out->elapsed_us = t1 - t0;
    out->hotswap_us = hotswap_us;
    out->output_digest = h;
    out->ckpt_bytes = ckpt_bytes;
    out->gmem_bytes = gmem_bytes;
    out->hotswap_bytes = hotswap_bytes;
    out->composed_nnz = composed_nnz;
    out->layout_swaps = layout_swaps;
    return 0;
}
