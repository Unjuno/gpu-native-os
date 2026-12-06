/* GPU-Native OS v6.8 Kernel (`GNO-ZERO-BARRIER-68`):
 *   - Zero-Barrier Asynchronous Per-Shard Epoch Execution (1 wake for all N epochs)
 *   - L1 Dirty-Bypass for non-barrier small tables (`per_shard_buckets <= 2048`)
 *   - Bit-exact with independent 11-opcode Pure-Python Universal OS XOR Oracle (`0/N`)
 *   Compiles cleanly with:
 *     gcc -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fPIC -shared
 *     gcc -O1 -g -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v68.h"

#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GNO_KEY_EMPTY      0ULL
#define GNO_KEY_TOMB       0xFFFFFFFFFFFFFFFFULL
#define GNO68_MAX_SHARDS   4u
#define GNO68_DIRTY_EPOCH  0x10u
#define GNO68_EVER_TOUCHED 0x80u

static inline uint64_t gno68_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t gno68_rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

static inline double gno68_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t gno68_next_pow2(uint32_t v) {
    if (v <= 16u) return 16u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static inline __attribute__((always_inline)) unsigned gno68_match4_u64(
    const uint64_t keys[4], uint64_t target
) {
#if defined(__AVX2__)
    __m256i v_keys = _mm256_load_si256((const __m256i *)keys);
    __m256i v_tgt  = _mm256_set1_epi64x((long long)target);
    __m256i cmp    = _mm256_cmpeq_epi64(v_keys, v_tgt);
    return (unsigned)_mm256_movemask_pd(_mm256_castsi256_pd(cmp));
#else
    unsigned m = 0u;
    if (keys[0] == target) m |= 1u;
    if (keys[1] == target) m |= 2u;
    if (keys[2] == target) m |= 4u;
    if (keys[3] == target) m |= 8u;
    return m;
#endif
}

static inline __attribute__((always_inline)) uint32_t gno68_probe_next(
    uint32_t b0, uint32_t step, uint32_t mask, int use_quad
) {
    if (!use_quad) return (b0 + step) & mask;
    return (b0 + ((step * (step + 1u)) >> 1)) & mask;
}

typedef struct __attribute__((aligned(64))) {
    uint64_t keys[4];
    uint64_t vals[4];
} GnoBucket64_68;

typedef struct {
    uint32_t b_idx;
    uint32_t s_idx;
    uint64_t old_key;
    uint64_t old_val;
} GnoUndo68;

typedef struct __attribute__((aligned(64))) {
    GnoBucket64_68  *buckets;
    GnoBucket64_68  *snap_buckets;
    uint8_t         *bucket_dirty;
    uint32_t        *dirty_list;
    uint32_t         dirty_list_len;
    uint32_t        *ever_list;
    uint32_t         ever_list_len;
    GnoUndo68       *undo;
    uint32_t         undo_len;
    uint32_t         undo_cap;
    int              in_tx;
    uint64_t         tx_saved_ipc_xor;
    uint64_t         snap_ipc_xor;
    uint32_t         shard_id;
    uint32_t         n_buckets;
    uint32_t         mask;
    uint32_t         use_quad;
    uint32_t         eff_k;
    int              has_tx;
    int              track_dirty;
    const GnoEpoch67 *epochs;
    uint32_t         n_epochs;
    uint64_t         out_xor;
    uint64_t         ipc_xor;
    uint64_t         kv_hash;
    double           ckpt_us;
    double           recover_us;
} GnoShard68;

static inline __attribute__((always_inline)) void shard68_mark_dirty(
    GnoShard68 *sh, uint32_t b_idx, uint32_t s_idx, int track_dirty
) {
    if (!track_dirty) return;
    uint8_t prev = sh->bucket_dirty[b_idx];
    uint8_t bit  = (uint8_t)(1u << s_idx);
    if (__builtin_expect((prev & (bit | GNO68_DIRTY_EPOCH | GNO68_EVER_TOUCHED)) != (bit | GNO68_DIRTY_EPOCH | GNO68_EVER_TOUCHED), 0)) {
        if ((prev & GNO68_DIRTY_EPOCH) == 0u) {
            sh->dirty_list[sh->dirty_list_len++] = b_idx;
        }
        if ((prev & GNO68_EVER_TOUCHED) == 0u) {
            sh->ever_list[sh->ever_list_len++] = b_idx;
        }
        sh->bucket_dirty[b_idx] = (uint8_t)(prev | bit | GNO68_DIRTY_EPOCH | GNO68_EVER_TOUCHED);
    }
}

static inline void shard68_undo_push(
    GnoShard68 *sh, uint32_t b_idx, uint32_t s_idx, uint64_t old_key, uint64_t old_val
) {
    if (__builtin_expect(sh->undo_len >= sh->undo_cap, 0)) {
        uint32_t ncap = sh->undo_cap ? (sh->undo_cap * 2u) : 256u;
        GnoUndo68 *nu = (GnoUndo68 *)realloc(sh->undo, (size_t)ncap * sizeof(GnoUndo68));
        if (!nu) return;
        sh->undo = nu;
        sh->undo_cap = ncap;
    }
    sh->undo[sh->undo_len++] = (GnoUndo68){b_idx, s_idx, old_key, old_val};
}

static inline __attribute__((always_inline)) uint64_t shard68_exec_op(
    GnoShard68 *sh,
    const GnoOp60 *op,
    uint32_t orig_idx,
    uint32_t b0,
    int use_quad,
    int hot_slot0,
    int tx_enabled,
    int track_dirty,
    uint64_t out_xor
) {
    const uint8_t opcode = op->opcode;

    if (opcode >= GNO_OP_IPC_PUSH) {
        if (opcode == GNO_OP_IPC_PUSH) {
            uint64_t dst = (uint64_t)op->flags;
            uint64_t term = gno68_splitmix64(((uint64_t)orig_idx << 16) | ((uint64_t)op->asid << 8) | (dst & 0xFFULL))
                          ^ gno68_rotl64(op->val, 23u);
            sh->ipc_xor ^= term;
            return out_xor ^ gno68_splitmix64(((uint64_t)orig_idx << 8) | 1ULL);
        }
        if (opcode == GNO_OP_TX_BEGIN) {
            sh->in_tx = 1;
            sh->undo_len = 0u;
            sh->tx_saved_ipc_xor = sh->ipc_xor;
            return out_xor ^ gno68_splitmix64(((uint64_t)orig_idx << 8) | 1ULL);
        }
        if (opcode == GNO_OP_TX_COMMIT) {
            sh->in_tx = 0;
            sh->undo_len = 0u;
            return out_xor ^ gno68_splitmix64(((uint64_t)orig_idx << 8) | 1ULL);
        }
        if (opcode == GNO_OP_TX_ABORT) {
            if (sh->in_tx) {
                GnoBucket64_68 *bks = sh->buckets;
                for (uint32_t u = sh->undo_len; u > 0u; u--) {
                    const GnoUndo68 *e = &sh->undo[u - 1u];
                    bks[e->b_idx].keys[e->s_idx] = e->old_key;
                    bks[e->b_idx].vals[e->s_idx] = e->old_val;
                }
                sh->ipc_xor = sh->tx_saved_ipc_xor;
                sh->undo_len = 0u;
                sh->in_tx = 0;
            }
            return out_xor ^ gno68_splitmix64(((uint64_t)orig_idx << 8) | 1ULL);
        }
        return out_xor ^ gno68_splitmix64((uint64_t)orig_idx << 8);
    }

    const uint64_t key = op->key;
    const uint32_t mask = sh->mask;
    const uint32_t n_buckets = sh->n_buckets;
    GnoBucket64_68 *buckets = sh->buckets;
    const int rec_tx = tx_enabled && sh->in_tx;

    if (hot_slot0) {
        GnoBucket64_68 *bk0 = &buckets[b0];
        if (__builtin_expect(bk0->keys[0] == key, 1)) {
            if (opcode == GNO_OP_PUT) {
                if (rec_tx) shard68_undo_push(sh, b0, 0u, key, bk0->vals[0]);
                bk0->vals[0] = op->val;
                shard68_mark_dirty(sh, b0, 0u, track_dirty);
                return out_xor ^ gno68_splitmix64(((uint64_t)orig_idx << 8) | 1ULL);
            }
            if (opcode == GNO_OP_ADD) {
                if (rec_tx) shard68_undo_push(sh, b0, 0u, key, bk0->vals[0]);
                uint64_t nv = bk0->vals[0] + op->val;
                bk0->vals[0] = nv;
                shard68_mark_dirty(sh, b0, 0u, track_dirty);
                return out_xor ^ gno68_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno68_rotl64(nv, 13u);
            }
            if (opcode == GNO_OP_GET) {
                return out_xor ^ gno68_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno68_rotl64(bk0->vals[0], 13u);
            }
            if (opcode == GNO_OP_CAS) {
                uint64_t cur = bk0->vals[0];
                if (cur == op->aux) {
                    if (rec_tx) shard68_undo_push(sh, b0, 0u, key, cur);
                    bk0->vals[0] = op->val;
                    shard68_mark_dirty(sh, b0, 0u, track_dirty);
                    return out_xor ^ gno68_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno68_rotl64(cur, 13u);
                }
                return out_xor ^ gno68_splitmix64((uint64_t)orig_idx << 8) ^ gno68_rotl64(cur, 13u);
            }
            if (opcode == GNO_OP_DEL) {
                if (rec_tx) shard68_undo_push(sh, b0, 0u, key, bk0->vals[0]);
                bk0->keys[0] = GNO_KEY_TOMB;
                bk0->vals[0] = 0ULL;
                shard68_mark_dirty(sh, b0, 0u, track_dirty);
                return out_xor ^ gno68_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno68_rotl64(1ULL, 13u);
            }
        }
    }

    uint8_t st = 0u;
    uint64_t rv = 0ULL;

    if (opcode == GNO_OP_GET) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno68_probe_next(b0, step, mask, use_quad);
            GnoBucket64_68 *bk = &buckets[b];
            unsigned m = gno68_match4_u64(bk->keys, key);
            if (m) { st = 1u; rv = bk->vals[(unsigned)__builtin_ctz(m)]; break; }
            if (gno68_match4_u64(bk->keys, GNO_KEY_EMPTY)) break;
        }
    } else if (opcode == GNO_OP_PUT || opcode == GNO_OP_ADD) {
        int have_tomb = 0, done = 0;
        uint32_t tomb_b = 0u, tomb_s = 0u;
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno68_probe_next(b0, step, mask, use_quad);
            GnoBucket64_68 *bk = &buckets[b];
            unsigned m = gno68_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                if (rec_tx) shard68_undo_push(sh, b, s, key, bk->vals[s]);
                if (opcode == GNO_OP_PUT) {
                    bk->vals[s] = op->val; st = 1u; rv = 0ULL;
                } else {
                    uint64_t nv = bk->vals[s] + op->val;
                    bk->vals[s] = nv; st = 1u; rv = nv;
                }
                shard68_mark_dirty(sh, b, s, track_dirty);
                done = 1;
                break;
            }
            if (!have_tomb) {
                unsigned tm = gno68_match4_u64(bk->keys, GNO_KEY_TOMB);
                if (tm) { have_tomb = 1; tomb_b = b; tomb_s = (unsigned)__builtin_ctz(tm); }
            }
            unsigned em = gno68_match4_u64(bk->keys, GNO_KEY_EMPTY);
            if (em) {
                uint32_t ins_b = have_tomb ? tomb_b : b;
                uint32_t ins_s = have_tomb ? tomb_s : (unsigned)__builtin_ctz(em);
                if (rec_tx) shard68_undo_push(sh, ins_b, ins_s, buckets[ins_b].keys[ins_s], buckets[ins_b].vals[ins_s]);
                buckets[ins_b].keys[ins_s] = key;
                buckets[ins_b].vals[ins_s] = op->val;
                shard68_mark_dirty(sh, ins_b, ins_s, track_dirty);
                st = 1u;
                rv = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
                done = 1;
                break;
            }
        }
        if (!done && have_tomb) {
            if (rec_tx) shard68_undo_push(sh, tomb_b, tomb_s, buckets[tomb_b].keys[tomb_s], buckets[tomb_b].vals[tomb_s]);
            buckets[tomb_b].keys[tomb_s] = key;
            buckets[tomb_b].vals[tomb_s] = op->val;
            shard68_mark_dirty(sh, tomb_b, tomb_s, track_dirty);
            st = 1u;
            rv = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
        }
    } else if (opcode == GNO_OP_CAS) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno68_probe_next(b0, step, mask, use_quad);
            GnoBucket64_68 *bk = &buckets[b];
            unsigned m = gno68_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                uint64_t cur = bk->vals[s];
                if (cur == op->aux) {
                    if (rec_tx) shard68_undo_push(sh, b, s, key, cur);
                    bk->vals[s] = op->val;
                    shard68_mark_dirty(sh, b, s, track_dirty);
                    st = 1u; rv = cur;
                } else {
                    st = 0u; rv = cur;
                }
                break;
            }
            if (gno68_match4_u64(bk->keys, GNO_KEY_EMPTY)) break;
        }
    } else if (opcode == GNO_OP_DEL) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno68_probe_next(b0, step, mask, use_quad);
            GnoBucket64_68 *bk = &buckets[b];
            unsigned m = gno68_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                if (rec_tx) shard68_undo_push(sh, b, s, key, bk->vals[s]);
                bk->keys[s] = GNO_KEY_TOMB;
                bk->vals[s] = 0ULL;
                shard68_mark_dirty(sh, b, s, track_dirty);
                st = 1u; rv = 1ULL;
                break;
            }
            if (gno68_match4_u64(bk->keys, GNO_KEY_EMPTY)) break;
        }
    }

    return out_xor ^ gno68_splitmix64(((uint64_t)orig_idx << 8) | (uint64_t)st) ^ gno68_rotl64(rv, 13u);
}

/* Zero-Barrier Continuous Asynchronous Per-Shard Execution Across ALL Epochs */
static __attribute__((noinline)) void shard68_run_all_epochs(GnoShard68 *sh) {
    const uint32_t sid = sh->shard_id;
    const uint32_t n_epochs = sh->n_epochs;
    const GnoEpoch67 *epochs = sh->epochs;
    const uint32_t mask = sh->mask;
    const uint32_t K = sh->eff_k;
    const int use_quad = (int)sh->use_quad;
    const int tx_en = sh->has_tx;
    const int td = sh->track_dirty;
    GnoBucket64_68 *buckets = sh->buckets;
    const uint8_t *bdirty = sh->bucket_dirty;
    uint64_t ox = 0ULL;
    double local_ckpt = 0.0;
    double local_rec = 0.0;

    for (uint32_t e = 0u; e < n_epochs; e++) {
        const GnoEpoch67 *ep = &epochs[e];
        const GnoOp60 *ops = ep->shard_ops[sid];
        const uint32_t *orig_idx = ep->shard_orig_idx[sid];
        const uint32_t cnt = ep->shard_counts[sid];

        if (cnt > 0u) {
            if (K <= 1u || cnt < K) {
                if (tx_en && !td) {
                    for (uint32_t i = 0u; i < cnt; i++) {
                        uint32_t b0 = (uint32_t)gno68_splitmix64(ops[i].key) & mask;
                        ox = shard68_exec_op(sh, &ops[i], orig_idx[i], b0, use_quad, 1, 1, 0, ox);
                    }
                } else if (!tx_en && !td) {
                    for (uint32_t i = 0u; i < cnt; i++) {
                        uint32_t b0 = (uint32_t)gno68_splitmix64(ops[i].key) & mask;
                        ox = shard68_exec_op(sh, &ops[i], orig_idx[i], b0, use_quad, 1, 0, 0, ox);
                    }
                } else if (tx_en) {
                    for (uint32_t i = 0u; i < cnt; i++) {
                        uint32_t b0 = (uint32_t)gno68_splitmix64(ops[i].key) & mask;
                        ox = shard68_exec_op(sh, &ops[i], orig_idx[i], b0, use_quad, 1, 1, 1, ox);
                    }
                } else {
                    for (uint32_t i = 0u; i < cnt; i++) {
                        uint32_t b0 = (uint32_t)gno68_splitmix64(ops[i].key) & mask;
                        ox = shard68_exec_op(sh, &ops[i], orig_idx[i], b0, use_quad, 1, 0, 1, ox);
                    }
                }
            } else {
                uint32_t pf_k = (K > 16u) ? 16u : K;
                uint32_t cur_b0[16], nxt_b0[16];
                for (uint32_t i = 0u; i < pf_k && i < cnt; i++) {
                    uint32_t b = (uint32_t)gno68_splitmix64(ops[i].key) & mask;
                    cur_b0[i] = b;
                    _mm_prefetch((const char *)&buckets[b], _MM_HINT_T0);
                    if (td) _mm_prefetch((const char *)&bdirty[b], _MM_HINT_T0);
                }
                for (uint32_t base = 0u; base < cnt; base += pf_k) {
                    uint32_t c = (base + pf_k <= cnt) ? pf_k : (cnt - base);
                    uint32_t nb = base + pf_k;
                    uint32_t nc = 0u;
                    if (nb < cnt) {
                        nc = (nb + pf_k <= cnt) ? pf_k : (cnt - nb);
                        for (uint32_t i = 0u; i < nc; i++) {
                            uint32_t b = (uint32_t)gno68_splitmix64(ops[nb + i].key) & mask;
                            nxt_b0[i] = b;
                            _mm_prefetch((const char *)&buckets[b], _MM_HINT_T0);
                            if (td) _mm_prefetch((const char *)&bdirty[b], _MM_HINT_T0);
                        }
                    }
                    for (uint32_t j = 0u; j < c; j++) {
                        uint32_t pos = base + j;
                        ox = shard68_exec_op(sh, &ops[pos], orig_idx[pos], cur_b0[j], use_quad, 0, tx_en, td, ox);
                    }
                    for (uint32_t i = 0u; i < nc; i++) cur_b0[i] = nxt_b0[i];
                }
            }
        }

        /* Asynchronous shard-local O(K_dirty) SNAPSHOT / CRASH_RECOVER (ZERO global barrier!) */
        if (ep->barrier_type == GNO67_BARRIER_SNAP) {
            double tb = gno68_now_us();
            const uint32_t dlen = sh->dirty_list_len;
            const uint32_t *dlist = sh->dirty_list;
            for (uint32_t i = 0u; i < dlen; i++) {
                uint32_t b = dlist[i];
                sh->snap_buckets[b] = buckets[b];
                sh->bucket_dirty[b] &= GNO68_EVER_TOUCHED;
            }
            sh->dirty_list_len = 0u;
            sh->snap_ipc_xor = sh->ipc_xor;
            local_ckpt += gno68_now_us() - tb;
        } else if (ep->barrier_type == GNO67_BARRIER_RECOVER) {
            double tb = gno68_now_us();
            const uint32_t dlen = sh->dirty_list_len;
            const uint32_t *dlist = sh->dirty_list;
            for (uint32_t i = 0u; i < dlen; i++) {
                uint32_t b = dlist[i];
                buckets[b] = sh->snap_buckets[b];
                sh->bucket_dirty[b] &= GNO68_EVER_TOUCHED;
            }
            sh->dirty_list_len = 0u;
            sh->ipc_xor = sh->snap_ipc_xor;
            sh->in_tx = 0;
            sh->undo_len = 0u;
            local_rec += gno68_now_us() - tb;
        }
    }

    /* Final shard kv_hash: sparse ever_list when tracked, or L1 bucket scan when bypassed */
    uint64_t kh = 0ULL;
    if (td) {
        const uint32_t elen = sh->ever_list_len;
        const uint32_t *elist = sh->ever_list;
        for (uint32_t i = 0u; i < elen; i++) {
            uint32_t b = elist[i];
            for (uint32_t sl = 0u; sl < 4u; sl++) {
                uint64_t k = buckets[b].keys[sl];
                if (k != GNO_KEY_EMPTY && k != GNO_KEY_TOMB) {
                    kh ^= gno68_splitmix64(k ^ gno68_rotl64(buckets[b].vals[sl], 17u));
                }
            }
        }
    } else {
        for (uint32_t b = 0u; b < sh->n_buckets; b++) {
            for (uint32_t sl = 0u; sl < 4u; sl++) {
                uint64_t k = buckets[b].keys[sl];
                if (k != GNO_KEY_EMPTY && k != GNO_KEY_TOMB) {
                    kh ^= gno68_splitmix64(k ^ gno68_rotl64(buckets[b].vals[sl], 17u));
                }
            }
        }
    }

    sh->out_xor = ox;
    sh->kv_hash = kh;
    sh->ckpt_us = local_ckpt;
    sh->recover_us = local_rec;
}

/* Zero-Contention Single-Wake Per-Worker Condvar Pool */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work[GNO68_MAX_SHARDS];
    pthread_cond_t  cv_done;
    pthread_t       threads[GNO68_MAX_SHARDS];
    uint32_t        n_threads;
    int             initialized;
    int             shutdown;
    uint64_t        worker_gen[GNO68_MAX_SHARDS];
    uint32_t        expected_done;
    uint32_t        done_count;
    GnoShard68     *shards;
} GnoPool68;

static GnoPool68 g_pool68 = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .initialized = 0,
    .shutdown = 0,
};

typedef struct { uint32_t tid; } WArg68;
static WArg68 g_wargs68[GNO68_MAX_SHARDS];

static void *gno68_worker(void *arg) {
    uint32_t tid = ((WArg68 *)arg)->tid;
    uint64_t seen = 0ULL;
    for (;;) {
        pthread_mutex_lock(&g_pool68.mu);
        while (!g_pool68.shutdown && g_pool68.worker_gen[tid] == seen) {
            pthread_cond_wait(&g_pool68.cv_work[tid], &g_pool68.mu);
        }
        if (g_pool68.shutdown) {
            pthread_mutex_unlock(&g_pool68.mu);
            return NULL;
        }
        seen = g_pool68.worker_gen[tid];
        GnoShard68 *sh = &g_pool68.shards[tid];
        pthread_mutex_unlock(&g_pool68.mu);

        shard68_run_all_epochs(sh);

        pthread_mutex_lock(&g_pool68.mu);
        g_pool68.done_count++;
        if (g_pool68.done_count >= g_pool68.expected_done) {
            pthread_cond_signal(&g_pool68.cv_done);
        }
        pthread_mutex_unlock(&g_pool68.mu);
    }
}

static void gno68_pool_ensure(uint32_t n_shards) {
    pthread_mutex_lock(&g_pool68.mu);
    if (!g_pool68.initialized && n_shards > 1u) {
        g_pool68.n_threads = GNO68_MAX_SHARDS - 1u;
        g_pool68.shutdown = 0;
        for (uint32_t i = 0u; i < GNO68_MAX_SHARDS; i++) {
            pthread_cond_init(&g_pool68.cv_work[i], NULL);
            g_pool68.worker_gen[i] = 0ULL;
        }
        for (uint32_t i = 0u; i < g_pool68.n_threads; i++) {
            g_wargs68[i].tid = i + 1u;
            pthread_create(&g_pool68.threads[i], NULL, gno68_worker, &g_wargs68[i]);
        }
        g_pool68.initialized = 1;
    }
    pthread_mutex_unlock(&g_pool68.mu);
}

void gno_v68_pool_shutdown(void) {
    pthread_mutex_lock(&g_pool68.mu);
    if (g_pool68.initialized) {
        g_pool68.shutdown = 1;
        for (uint32_t i = 1u; i <= g_pool68.n_threads; i++) {
            pthread_cond_signal(&g_pool68.cv_work[i]);
        }
        uint32_t nt = g_pool68.n_threads;
        pthread_mutex_unlock(&g_pool68.mu);
        for (uint32_t i = 0u; i < nt; i++) pthread_join(g_pool68.threads[i], NULL);
        pthread_mutex_lock(&g_pool68.mu);
        for (uint32_t i = 0u; i < GNO68_MAX_SHARDS; i++) {
            pthread_cond_destroy(&g_pool68.cv_work[i]);
        }
        g_pool68.initialized = 0;
        g_pool68.shutdown = 0;
    }
    pthread_mutex_unlock(&g_pool68.mu);
}

static uint32_t gno68_estimate_unique_pct(const GnoOp60 *ops, uint32_t n_ops, uint32_t mask) {
    uint64_t bloom[8] = {0};
    uint32_t sampled = 0u, unique = 0u;
    uint32_t start = (n_ops > 1024u) ? (n_ops / 3u) : 0u;
    for (uint32_t i = start; i < n_ops && sampled < 256u; i++) {
        uint32_t b = (uint32_t)gno68_splitmix64(ops[i].key) & mask;
        uint32_t idx = (b ^ (b >> 9)) & 511u;
        uint64_t bit = 1ULL << (idx & 63u);
        if (!(bloom[idx >> 6] & bit)) { bloom[idx >> 6] |= bit; unique++; }
        sampled++;
    }
    return sampled ? ((unique * 100u) / sampled) : 0u;
}

int gno_v68_run_epochs_async(
    const GnoEpoch67 *epochs,
    uint32_t n_epochs,
    uint32_t n_shards,
    uint32_t est_unique_keys,
    const GnoV67Config *cfg,
    GnoV67Result *out
) {
    if (!epochs || n_epochs == 0u || !out || n_shards < 1u || n_shards > GNO68_MAX_SHARDS) {
        return -1;
    }

    const GnoV61Config *bcfg = cfg ? &cfg->base : NULL;
    uint32_t lf = (bcfg && bcfg->load_factor_pct >= 30u && bcfg->load_factor_pct <= 90u) ? bcfg->load_factor_pct : 70u;
    uint64_t needed_slots = ((uint64_t)(est_unique_keys ? est_unique_keys : 1024u) * 100ULL + lf - 1ULL) / lf;
    if (needed_slots < 64ULL) needed_slots = 64ULL;
    uint32_t total_buckets = (bcfg && bcfg->table_buckets >= 16u)
                                 ? gno68_next_pow2(bcfg->table_buckets)
                                 : gno68_next_pow2((uint32_t)((needed_slots + 3ULL) >> 2));
    uint32_t per_shard_buckets = total_buckets / n_shards;
    if (per_shard_buckets < 16u) per_shard_buckets = 16u;

    uint32_t probe_mode = bcfg ? bcfg->probe_mode : GNO_V60_PROBE_ADAPT;
    uint32_t pt = bcfg ? bcfg->promote_thresh : 16u;
    uint32_t use_quad = (probe_mode == GNO_V60_PROBE_QUAD) ||
                        (probe_mode == GNO_V60_PROBE_ADAPT && lf >= 70u && pt <= 16u);
    int has_barriers = cfg ? (int)cfg->has_barriers : 0;
    int has_tx = cfg ? (int)cfg->has_tx : 0;
    int track_dirty = has_barriers || (per_shard_buckets > 2048u);

    GnoShard68 shards[GNO68_MAX_SHARDS];
    memset(shards, 0, sizeof(shards));
    size_t shard_bytes = (size_t)per_shard_buckets * sizeof(GnoBucket64_68);
    for (uint32_t s = 0u; s < n_shards; s++) {
        shards[s].shard_id = s;
        shards[s].n_buckets = per_shard_buckets;
        shards[s].mask = per_shard_buckets - 1u;
        shards[s].use_quad = use_quad;
        shards[s].has_tx = has_tx;
        shards[s].track_dirty = track_dirty;
        shards[s].epochs = epochs;
        shards[s].n_epochs = n_epochs;
        if (posix_memalign((void **)&shards[s].buckets, 64, shard_bytes) != 0) return -1;
        memset(shards[s].buckets, 0, shard_bytes);
        if (has_barriers) {
            if (posix_memalign((void **)&shards[s].snap_buckets, 64, shard_bytes) != 0) return -1;
            memset(shards[s].snap_buckets, 0, shard_bytes);
        }
        if (track_dirty) {
            shards[s].bucket_dirty = (uint8_t *)calloc(per_shard_buckets, sizeof(uint8_t));
            shards[s].dirty_list = (uint32_t *)malloc((size_t)per_shard_buckets * sizeof(uint32_t));
            shards[s].ever_list = (uint32_t *)malloc((size_t)per_shard_buckets * sizeof(uint32_t));
        }
    }

    if (n_shards > 1u) gno68_pool_ensure(n_shards);

    double t_start = gno68_now_us();

    uint32_t req_k = (bcfg && bcfg->prefetch_k >= 1u) ? bcfg->prefetch_k : 8u;
    uint32_t l2_gate_kb = bcfg ? bcfg->l2_gate_kb : 1024u;
    uint32_t reuse_thresh = bcfg ? bcfg->reuse_thresh_pct : 65u;
    uint32_t unique_pct = (epochs[0].shard_counts[0] > 0u)
                              ? gno68_estimate_unique_pct(epochs[0].shard_ops[0], epochs[0].shard_counts[0], per_shard_buckets - 1u)
                              : 0u;
    size_t total_table_bytes = (size_t)total_buckets * sizeof(GnoBucket64_68);
    uint32_t eff_k = (req_k > 1u && total_table_bytes >= (size_t)l2_gate_kb * 1024u && unique_pct >= reuse_thresh) ? req_k : 1u;
    for (uint32_t s = 0u; s < n_shards; s++) shards[s].eff_k = eff_k;

    if (n_shards == 1u) {
        shard68_run_all_epochs(&shards[0]);
    } else {
        pthread_mutex_lock(&g_pool68.mu);
        g_pool68.shards = shards;
        g_pool68.expected_done = n_shards - 1u;
        g_pool68.done_count = 0u;
        for (uint32_t s = 1u; s < n_shards; s++) {
            g_pool68.worker_gen[s]++;
            pthread_cond_signal(&g_pool68.cv_work[s]);
        }
        pthread_mutex_unlock(&g_pool68.mu);

        shard68_run_all_epochs(&shards[0]);

        pthread_mutex_lock(&g_pool68.mu);
        while (g_pool68.done_count < g_pool68.expected_done) {
            pthread_cond_wait(&g_pool68.cv_done, &g_pool68.mu);
        }
        pthread_mutex_unlock(&g_pool68.mu);
    }

    uint32_t total_ops = 0u;
    uint64_t barrier_out_xor = 0ULL;
    for (uint32_t e = 0u; e < n_epochs; e++) {
        for (uint32_t s = 0u; s < n_shards; s++) total_ops += epochs[e].shard_counts[s];
        if (epochs[e].barrier_type == GNO67_BARRIER_SNAP || epochs[e].barrier_type == GNO67_BARRIER_RECOVER) {
            barrier_out_xor ^= gno68_splitmix64(((uint64_t)epochs[e].barrier_orig_idx << 8) | 1ULL);
            total_ops++;
        }
    }

    uint64_t kv_hash = 0ULL, out_xor = barrier_out_xor, ipc_xor = 0ULL;
    double max_ckpt_us = 0.0, max_rec_us = 0.0;
    for (uint32_t s = 0u; s < n_shards; s++) {
        kv_hash ^= shards[s].kv_hash;
        out_xor ^= shards[s].out_xor;
        ipc_xor ^= shards[s].ipc_xor;
        if (shards[s].ckpt_us > max_ckpt_us) max_ckpt_us = shards[s].ckpt_us;
        if (shards[s].recover_us > max_rec_us) max_rec_us = shards[s].recover_us;
    }

    double elapsed_us = gno68_now_us() - t_start;
    if (elapsed_us < 1e-6) elapsed_us = 1e-6;

    memset(out, 0, sizeof(*out));
    out->n_workers = n_shards;
    out->n_ops = total_ops;
    out->n_epochs = n_epochs;
    out->prefetch_k_used = eff_k;
    out->sampled_unique_pct = unique_pct;
    out->elapsed_us = elapsed_us;
    out->ckpt_us = max_ckpt_us;
    out->recover_us = max_rec_us;
    out->m_ops_per_sec = (double)total_ops / elapsed_us;
    out->ns_per_op = (elapsed_us * 1000.0) / (double)(total_ops ? total_ops : 1u);
    out->kv_hash = kv_hash;
    out->out_xor = out_xor;
    out->ipc_xor = ipc_xor;
    out->final_uni_hash = gno68_splitmix64(kv_hash ^ gno68_rotl64(out_xor, 29u) ^ gno68_rotl64(ipc_xor, 43u));

    for (uint32_t s = 0u; s < n_shards; s++) {
        free(shards[s].buckets);
        free(shards[s].snap_buckets);
        free(shards[s].bucket_dirty);
        free(shards[s].dirty_list);
        free(shards[s].ever_list);
        free(shards[s].undo);
    }
    return 0;
}
