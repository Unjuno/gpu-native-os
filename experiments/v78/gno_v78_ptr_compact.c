/*
 * GPU-Native OS v7.8 (`GNO-DYNAMIC-PTR-COMPACT`)
 * First-principles comparison of 4 dynamic OS object/capability memory layouts:
 *   0: `heap_ptr_chase`     -- Traditional CPU malloc/free pointer-chasing linked list
 *   1: `bitmap_sparse_slab` -- Fixed 64B-aligned SoA slab + 1-bit live bitmap (no compaction)
 *   2: `swap_last_compact`  -- O(1) swap-with-last handle-indirected dense AVX-512DQ slab (0 holes, 0 malloc)
 *   3: `lazy_compact_slab`  -- Deferred compaction triggered only when live_ratio < 0.65
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX512DQ__) && defined(__AVX512F__)
#include <immintrin.h>
#define GNO_V78_AVX512 1
#else
#define GNO_V78_AVX512 0
#endif

enum {
    V78_OP_ALLOC = 0,
    V78_OP_FREE = 1,
    V78_OP_SCAN_UPDATE = 2
};

enum {
    V78_LAYOUT_PTR_CHASE = 0,
    V78_LAYOUT_BITMAP_SLAB = 1,
    V78_LAYOUT_SWAP_LAST = 2,
    V78_LAYOUT_LAZY_COMPACT = 3
};

typedef struct HeapNode {
    int32_t handle;
    uint64_t val;
    uint64_t weight;
    struct HeapNode *prev;
    struct HeapNode *next;
} HeapNode;

typedef struct {
    double elapsed_us;
    uint64_t digest;
    uint64_t runtime_mallocs;
    uint64_t compaction_moves;
    uint64_t live_count;
    uint64_t active_scan_bytes;
    int32_t avx512_active;
} GnoV78Metrics;

static inline uint64_t v78_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t *v78_alloc64(size_t count) {
    void *ptr = NULL;
    size_t bytes = (count > 0 ? count : 8) * sizeof(uint64_t);
    if (posix_memalign(&ptr, 64, bytes) != 0) return NULL;
    memset(ptr, 0, bytes);
    return (uint64_t *)ptr;
}

static inline void dense_avx512_affine_update(
    uint64_t *vals,
    const uint64_t *weights,
    int32_t count,
    uint64_t mult,
    uint64_t add_c
) {
    int32_t i = 0;
#if GNO_V78_AVX512
    __m512i vm = _mm512_set1_epi64((long long)mult);
    __m512i va = _mm512_set1_epi64((long long)add_c);
    for (; i + 8 <= count; i += 8) {
        __m512i vv = _mm512_load_si512((const void *)(vals + i));
        __m512i vw = _mm512_load_si512((const void *)(weights + i));
        __m512i prod = _mm512_mullo_epi64(vv, vm);
        __m512i res = _mm512_add_epi64(prod, _mm512_add_epi64(vw, va));
        _mm512_store_si512((void *)(vals + i), res);
    }
#endif
    for (; i < count; ++i) {
        vals[i] = vals[i] * mult + weights[i] + add_c;
    }
}

void gno_v78_run_layout(
    int32_t layout,
    int32_t max_handles,
    int32_t n_ops,
    const int32_t *op_kind,
    const int32_t *op_handle,
    const uint64_t *op_arg0,
    const uint64_t *op_arg1,
    GnoV78Metrics *out_metrics
) {
    uint64_t runtime_mallocs = 0;
    uint64_t comp_moves = 0;
    uint64_t active_scan_bytes = 0;
    uint64_t live_count = 0;

    uint64_t *final_vals = (uint64_t *)calloc((size_t)max_handles, sizeof(uint64_t));
    uint8_t *final_live = (uint8_t *)calloc((size_t)max_handles, 1);

    uint64_t t0 = 0, t1 = 0;

    if (layout == V78_LAYOUT_PTR_CHASE) {
        HeapNode **by_handle = (HeapNode **)calloc((size_t)max_handles, sizeof(HeapNode *));
        HeapNode *head = NULL;

        t0 = v78_now_ns();
        for (int32_t i = 0; i < n_ops; ++i) {
            int32_t k = op_kind[i];
            if (k == V78_OP_ALLOC) {
                int32_t h = op_handle[i];
                HeapNode *nd = (HeapNode *)malloc(sizeof(HeapNode));
                runtime_mallocs++;
                nd->handle = h;
                nd->val = op_arg0[i];
                nd->weight = op_arg1[i];
                nd->prev = NULL;
                nd->next = head;
                if (head) head->prev = nd;
                head = nd;
                by_handle[h] = nd;
                live_count++;
            } else if (k == V78_OP_FREE) {
                int32_t h = op_handle[i];
                HeapNode *nd = by_handle[h];
                if (nd) {
                    if (nd->prev) nd->prev->next = nd->next;
                    else head = nd->next;
                    if (nd->next) nd->next->prev = nd->prev;
                    free(nd);
                    by_handle[h] = NULL;
                    live_count--;
                }
            } else {
                uint64_t mult = op_arg0[i], add_c = op_arg1[i];
                for (HeapNode *cur = head; cur != NULL; cur = cur->next) {
                    cur->val = cur->val * mult + cur->weight + add_c;
                }
                active_scan_bytes = live_count * sizeof(HeapNode);
            }
        }
        t1 = v78_now_ns();

        for (HeapNode *cur = head; cur != NULL; ) {
            final_vals[cur->handle] = cur->val;
            final_live[cur->handle] = 1;
            HeapNode *nxt = cur->next;
            free(cur);
            cur = nxt;
        }
        free(by_handle);
    } else if (layout == V78_LAYOUT_BITMAP_SLAB) {
        uint64_t *vals = v78_alloc64((size_t)max_handles);
        uint64_t *weights = v78_alloc64((size_t)max_handles);
        uint64_t *live_bm = (uint64_t *)calloc((size_t)((max_handles + 63) / 64), sizeof(uint64_t));
        int32_t n_words = (max_handles + 63) / 64;

        t0 = v78_now_ns();
        for (int32_t i = 0; i < n_ops; ++i) {
            int32_t k = op_kind[i];
            if (k == V78_OP_ALLOC) {
                int32_t h = op_handle[i];
                vals[h] = op_arg0[i];
                weights[h] = op_arg1[i];
                live_bm[h >> 6] |= (1ULL << (h & 63));
                live_count++;
            } else if (k == V78_OP_FREE) {
                int32_t h = op_handle[i];
                live_bm[h >> 6] &= ~(1ULL << (h & 63));
                live_count--;
            } else {
                uint64_t mult = op_arg0[i], add_c = op_arg1[i];
                for (int32_t w = 0; w < n_words; ++w) {
                    uint64_t bits = live_bm[w];
                    while (bits) {
                        int32_t tz = __builtin_ctzll(bits);
                        int32_t h = (w << 6) + tz;
                        vals[h] = vals[h] * mult + weights[h] + add_c;
                        bits &= (bits - 1);
                    }
                }
                active_scan_bytes = (uint64_t)max_handles * 2ULL * sizeof(uint64_t);
            }
        }
        t1 = v78_now_ns();

        for (int32_t h = 0; h < max_handles; ++h) {
            if (live_bm[h >> 6] & (1ULL << (h & 63))) {
                final_vals[h] = vals[h];
                final_live[h] = 1;
            }
        }
        free(vals);
        free(weights);
        free(live_bm);
    } else if (layout == V78_LAYOUT_SWAP_LAST) {
        uint64_t *vals = v78_alloc64((size_t)max_handles);
        uint64_t *weights = v78_alloc64((size_t)max_handles);
        int32_t *h2s = (int32_t *)malloc((size_t)max_handles * sizeof(int32_t));
        int32_t *s2h = (int32_t *)malloc((size_t)max_handles * sizeof(int32_t));
        memset(h2s, -1, (size_t)max_handles * sizeof(int32_t));
        int32_t dense_n = 0;

        t0 = v78_now_ns();
        for (int32_t i = 0; i < n_ops; ++i) {
            int32_t k = op_kind[i];
            if (k == V78_OP_ALLOC) {
                int32_t h = op_handle[i];
                int32_t s = dense_n++;
                vals[s] = op_arg0[i];
                weights[s] = op_arg1[i];
                h2s[h] = s;
                s2h[s] = h;
            } else if (k == V78_OP_FREE) {
                int32_t h = op_handle[i];
                int32_t s = h2s[h];
                if (s >= 0) {
                    int32_t last = --dense_n;
                    if (s != last) {
                        int32_t last_h = s2h[last];
                        vals[s] = vals[last];
                        weights[s] = weights[last];
                        s2h[s] = last_h;
                        h2s[last_h] = s;
                        comp_moves++;
                    }
                    h2s[h] = -1;
                }
            } else {
                dense_avx512_affine_update(vals, weights, dense_n, op_arg0[i], op_arg1[i]);
                active_scan_bytes = (uint64_t)dense_n * 2ULL * sizeof(uint64_t);
            }
        }
        t1 = v78_now_ns();
        live_count = (uint64_t)dense_n;

        for (int32_t s = 0; s < dense_n; ++s) {
            int32_t h = s2h[s];
            final_vals[h] = vals[s];
            final_live[h] = 1;
        }
        free(vals);
        free(weights);
        free(h2s);
        free(s2h);
    } else {
        uint64_t *vals = v78_alloc64((size_t)max_handles);
        uint64_t *weights = v78_alloc64((size_t)max_handles);
        int32_t *h2s = (int32_t *)malloc((size_t)max_handles * sizeof(int32_t));
        int32_t *s2h = (int32_t *)malloc((size_t)max_handles * sizeof(int32_t));
        uint8_t *slot_alive = (uint8_t *)calloc((size_t)max_handles, 1);
        memset(h2s, -1, (size_t)max_handles * sizeof(int32_t));
        int32_t hi = 0, live = 0;

        t0 = v78_now_ns();
        for (int32_t i = 0; i < n_ops; ++i) {
            int32_t k = op_kind[i];
            if (k == V78_OP_ALLOC) {
                int32_t h = op_handle[i];
                if (hi >= max_handles) {
                    int32_t dst = 0;
                    for (int32_t s = 0; s < hi; ++s) {
                        if (slot_alive[s]) {
                            if (dst != s) {
                                int32_t mh = s2h[s];
                                vals[dst] = vals[s];
                                weights[dst] = weights[s];
                                s2h[dst] = mh;
                                h2s[mh] = dst;
                                slot_alive[dst] = 1;
                                slot_alive[s] = 0;
                                comp_moves++;
                            }
                            dst++;
                        }
                    }
                    hi = dst;
                }
                int32_t s = hi++;
                vals[s] = op_arg0[i];
                weights[s] = op_arg1[i];
                h2s[h] = s;
                s2h[s] = h;
                slot_alive[s] = 1;
                live++;
            } else if (k == V78_OP_FREE) {
                int32_t h = op_handle[i];
                int32_t s = h2s[h];
                if (s >= 0) {
                    slot_alive[s] = 0;
                    h2s[h] = -1;
                    live--;
                }
            } else {
                if (hi > 64 && (double)live < 0.65 * (double)hi) {
                    int32_t dst = 0;
                    for (int32_t s = 0; s < hi; ++s) {
                        if (slot_alive[s]) {
                            if (dst != s) {
                                int32_t mh = s2h[s];
                                vals[dst] = vals[s];
                                weights[dst] = weights[s];
                                s2h[dst] = mh;
                                h2s[mh] = dst;
                                slot_alive[dst] = 1;
                                slot_alive[s] = 0;
                                comp_moves++;
                            }
                            dst++;
                        }
                    }
                    hi = dst;
                }
                dense_avx512_affine_update(vals, weights, hi, op_arg0[i], op_arg1[i]);
                active_scan_bytes = (uint64_t)hi * 2ULL * sizeof(uint64_t);
            }
        }
        t1 = v78_now_ns();
        live_count = (uint64_t)live;

        for (int32_t s = 0; s < hi; ++s) {
            if (slot_alive[s]) {
                int32_t h = s2h[s];
                final_vals[h] = vals[s];
                final_live[h] = 1;
            }
        }
        free(vals);
        free(weights);
        free(h2s);
        free(s2h);
        free(slot_alive);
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
        out_metrics->runtime_mallocs = runtime_mallocs;
        out_metrics->compaction_moves = comp_moves;
        out_metrics->live_count = live_count;
        out_metrics->active_scan_bytes = active_scan_bytes;
        out_metrics->avx512_active = GNO_V78_AVX512;
    }
}
