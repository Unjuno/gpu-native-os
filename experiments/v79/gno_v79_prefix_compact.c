/*
 * GPU-Native OS v7.9 (`GNO-PREFIX-COMPACT-GPU`)
 * Order-Preserving 64-bit Popcount Prefix-Sum Stream Compaction +
 * Online Scan-to-Churn Adaptive Arena Controller.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512DQ__) && defined(__AVX512F__)
#include <immintrin.h>
#define GNO_V79_AVX512 1
#else
#define GNO_V79_AVX512 0
#endif

enum {
    V79_OP_ALLOC = 0,
    V79_OP_FREE = 1,
    V79_OP_SCAN = 2
};

enum {
    V79_MODE_BITMAP_ONLY = 0,
    V79_MODE_SWAP_LAST = 1,
    V79_MODE_PREFIX_ADAPTIVE = 2
};

typedef struct {
    double elapsed_us;
    uint64_t digest;
    uint64_t compaction_passes;
    uint64_t compaction_moves;
    uint64_t live_count;
    int32_t order_preserved;
    int32_t avx512_active;
} GnoV79Metrics;

static inline uint64_t v79_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t *v79_alloc64(size_t count) {
    void *ptr = NULL;
    size_t bytes = (count > 0 ? count : 8) * sizeof(uint64_t);
    if (posix_memalign(&ptr, 64, bytes) != 0) return NULL;
    memset(ptr, 0, bytes);
    return (uint64_t *)ptr;
}

static inline void v79_avx512_affine(
    uint64_t *vals,
    const uint64_t *weights,
    int32_t count,
    uint64_t mult,
    uint64_t add_c
) {
    int32_t i = 0;
#if GNO_V79_AVX512
    __m512i vm = _mm512_set1_epi64((long long)mult);
    __m512i va = _mm512_set1_epi64((long long)add_c);
    for (; i + 8 <= count; i += 8) {
        __m512i vv = _mm512_load_si512((const void *)(vals + i));
        __m512i vw = _mm512_load_si512((const void *)(weights + i));
        _mm512_store_si512((void *)(vals + i), _mm512_add_epi64(_mm512_mullo_epi64(vv, vm), _mm512_add_epi64(vw, va)));
    }
#endif
    for (; i < count; ++i) {
        vals[i] = vals[i] * mult + weights[i] + add_c;
    }
}

void gno_v79_run(
    int32_t mode,
    int32_t max_handles,
    int32_t n_ops,
    const int32_t *op_kind,
    const int32_t *op_handle,
    const uint64_t *op_arg0,
    const uint64_t *op_arg1,
    GnoV79Metrics *out_metrics
) {
    uint64_t comp_passes = 0, comp_moves = 0, live_count = 0;
    int32_t order_preserved = 1;

    uint64_t *final_vals = (uint64_t *)calloc((size_t)max_handles, sizeof(uint64_t));
    uint8_t *final_live = (uint8_t *)calloc((size_t)max_handles, 1);

    uint64_t t0 = 0, t1 = 0;
    int32_t n_words = (max_handles + 63) / 64;

    if (mode == V79_MODE_BITMAP_ONLY) {
        uint64_t *vals = v79_alloc64((size_t)max_handles);
        uint64_t *weights = v79_alloc64((size_t)max_handles);
        uint64_t *bm = (uint64_t *)calloc((size_t)n_words, sizeof(uint64_t));

        t0 = v79_now_ns();
        for (int32_t i = 0; i < n_ops; ++i) {
            int32_t k = op_kind[i];
            if (k == V79_OP_ALLOC) {
                int32_t h = op_handle[i];
                vals[h] = op_arg0[i];
                weights[h] = op_arg1[i];
                bm[h >> 6] |= (1ULL << (h & 63));
                live_count++;
            } else if (k == V79_OP_FREE) {
                int32_t h = op_handle[i];
                bm[h >> 6] &= ~(1ULL << (h & 63));
                live_count--;
            } else {
                uint64_t m = op_arg0[i], c = op_arg1[i];
                for (int32_t w = 0; w < n_words; ++w) {
                    uint64_t bits = bm[w];
                    while (bits) {
                        int32_t h = (w << 6) + __builtin_ctzll(bits);
                        vals[h] = vals[h] * m + weights[h] + c;
                        bits &= (bits - 1);
                    }
                }
            }
        }
        t1 = v79_now_ns();
        for (int32_t h = 0; h < max_handles; ++h) {
            if (bm[h >> 6] & (1ULL << (h & 63))) {
                final_vals[h] = vals[h];
                final_live[h] = 1;
            }
        }
        free(vals); free(weights); free(bm);
    } else if (mode == V79_MODE_SWAP_LAST) {
        uint64_t *vals = v79_alloc64((size_t)max_handles);
        uint64_t *weights = v79_alloc64((size_t)max_handles);
        int32_t *h2s = (int32_t *)malloc((size_t)max_handles * sizeof(int32_t));
        int32_t *s2h = (int32_t *)malloc((size_t)max_handles * sizeof(int32_t));
        memset(h2s, -1, (size_t)max_handles * sizeof(int32_t));
        int32_t dense_n = 0;

        t0 = v79_now_ns();
        for (int32_t i = 0; i < n_ops; ++i) {
            int32_t k = op_kind[i];
            if (k == V79_OP_ALLOC) {
                int32_t h = op_handle[i];
                int32_t s = dense_n++;
                vals[s] = op_arg0[i];
                weights[s] = op_arg1[i];
                h2s[h] = s;
                s2h[s] = h;
            } else if (k == V79_OP_FREE) {
                int32_t h = op_handle[i];
                int32_t s = h2s[h];
                if (s >= 0) {
                    int32_t last = --dense_n;
                    if (s != last) {
                        int32_t lh = s2h[last];
                        vals[s] = vals[last];
                        weights[s] = weights[last];
                        s2h[s] = lh;
                        h2s[lh] = s;
                        comp_moves++;
                    }
                    h2s[h] = -1;
                }
            } else {
                v79_avx512_affine(vals, weights, dense_n, op_arg0[i], op_arg1[i]);
            }
        }
        t1 = v79_now_ns();
        live_count = (uint64_t)dense_n;
        for (int32_t s = 1; s < dense_n; ++s) {
            if (s2h[s] < s2h[s - 1]) { order_preserved = 0; break; }
        }
        for (int32_t s = 0; s < dense_n; ++s) {
            final_vals[s2h[s]] = vals[s];
            final_live[s2h[s]] = 1;
        }
        free(vals); free(weights); free(h2s); free(s2h);
    } else {
        uint64_t *sparse_v = v79_alloc64((size_t)max_handles);
        uint64_t *sparse_w = v79_alloc64((size_t)max_handles);
        uint64_t *bm = (uint64_t *)calloc((size_t)n_words, sizeof(uint64_t));
        uint64_t *dense_v = v79_alloc64((size_t)max_handles);
        uint64_t *dense_w = v79_alloc64((size_t)max_handles);
        int32_t *dense_h = (int32_t *)malloc((size_t)max_handles * sizeof(int32_t));
        int32_t *word_off = (int32_t *)malloc((size_t)(n_words + 1) * sizeof(int32_t));

        int32_t dense_n = 0;
        int32_t dense_valid = 0;
        int32_t dense_dirty_writeback = 0;

        t0 = v79_now_ns();
        for (int32_t i = 0; i < n_ops; ++i) {
            int32_t k = op_kind[i];
            if (k == V79_OP_ALLOC || k == V79_OP_FREE) {
                if (dense_dirty_writeback) {
                    for (int32_t s = 0; s < dense_n; ++s) {
                        sparse_v[dense_h[s]] = dense_v[s];
                    }
                    dense_dirty_writeback = 0;
                }
                dense_valid = 0;
                int32_t h = op_handle[i];
                if (k == V79_OP_ALLOC) {
                    sparse_v[h] = op_arg0[i];
                    sparse_w[h] = op_arg1[i];
                    bm[h >> 6] |= (1ULL << (h & 63));
                    live_count++;
                } else {
                    bm[h >> 6] &= ~(1ULL << (h & 63));
                    live_count--;
                }
            } else {
                if (!dense_valid) {
                    int32_t acc = 0;
                    for (int32_t w = 0; w < n_words; ++w) {
                        word_off[w] = acc;
                        acc += __builtin_popcountll(bm[w]);
                    }
                    dense_n = acc;
                    for (int32_t w = 0; w < n_words; ++w) {
                        uint64_t bits = bm[w];
                        int32_t dst = word_off[w];
                        while (bits) {
                            int32_t h = (w << 6) + __builtin_ctzll(bits);
                            dense_v[dst] = sparse_v[h];
                            dense_w[dst] = sparse_w[h];
                            dense_h[dst] = h;
                            dst++;
                            bits &= (bits - 1);
                        }
                    }
                    comp_passes++;
                    comp_moves += (uint64_t)dense_n;
                    dense_valid = 1;
                }
                v79_avx512_affine(dense_v, dense_w, dense_n, op_arg0[i], op_arg1[i]);
                dense_dirty_writeback = 1;
            }
        }
        t1 = v79_now_ns();

        if (dense_dirty_writeback) {
            for (int32_t s = 0; s < dense_n; ++s) {
                sparse_v[dense_h[s]] = dense_v[s];
            }
        }
        for (int32_t s = 1; s < dense_n; ++s) {
            if (dense_h[s] <= dense_h[s - 1]) { order_preserved = 0; break; }
        }
        for (int32_t h = 0; h < max_handles; ++h) {
            if (bm[h >> 6] & (1ULL << (h & 63))) {
                final_vals[h] = sparse_v[h];
                final_live[h] = 1;
            }
        }
        free(sparse_v); free(sparse_w); free(bm);
        free(dense_v); free(dense_w); free(dense_h); free(word_off);
    }

    uint64_t dig = 14695981039346656037ULL;
    for (int32_t h = 0; h < max_handles; ++h) {
        if (final_live[h]) {
            dig ^= ((uint64_t)h << 32) ^ final_vals[h];
            dig *= 1099511628211ULL;
        }
    }
    free(final_vals);
    free(final_live);

    if (out_metrics) {
        out_metrics->elapsed_us = (double)(t1 - t0) / 1000.0;
        out_metrics->digest = dig;
        out_metrics->compaction_passes = comp_passes;
        out_metrics->compaction_moves = comp_moves;
        out_metrics->live_count = live_count;
        out_metrics->order_preserved = order_preserved;
        out_metrics->avx512_active = GNO_V79_AVX512;
    }
}
