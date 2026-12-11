/* GPU-Native OS v6.4 Kernel (`GNO-SHARD-64`):
 *   Lock-Free Multi-Shard Spatial Partitioning + Persistent Pthread Worker Pool.
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v64.h"

#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GNO_KEY_EMPTY   0ULL
#define GNO_KEY_TOMB    0xFFFFFFFFFFFFFFFFULL
#define GNO_FNV_BASIS   0xCBF29CE484222325ULL
#define GNO_FNV_PRIME   0x100000001B3ULL
#define GNO64_MAX_SHARDS 4u

static inline uint64_t gno64_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t gno64_rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

static inline uint64_t gno64_fnv1a_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= GNO_FNV_PRIME;
    return h;
}

static inline double gno64_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t gno64_next_pow2(uint32_t v) {
    if (v <= 16u) return 16u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static inline __attribute__((always_inline)) unsigned gno64_match4_u64(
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

static inline __attribute__((always_inline)) uint32_t gno64_probe_next(
    uint32_t b0, uint32_t step, uint32_t mask, int use_quad
) {
    if (!use_quad) return (b0 + step) & mask;
    return (b0 + ((step * (step + 1u)) >> 1)) & mask;
}

typedef struct __attribute__((aligned(64))) {
    uint64_t keys[4];
    uint64_t vals[4];
} GnoBucket64_64;

typedef struct {
    uint32_t orig_idx;
    uint32_t b0;
} ShardOpRef;

typedef struct {
    uint32_t orig_idx;
    uint8_t  status;
    uint8_t  pad[3];
    uint64_t ret_val;
} ShardOutRec;

typedef struct __attribute__((aligned(64))) {
    GnoBucket64_64 *buckets;
    GnoBucket64_64 *snap_buckets;
    uint8_t        *bucket_dirty;
    uint32_t       *dirty_list;
    uint32_t        dirty_list_len;
    uint32_t        n_buckets;
    uint32_t        mask;
    uint32_t        use_quad;
    uint32_t        eff_k;

    ShardOpRef     *op_refs;
    ShardOutRec    *out_recs;
    uint32_t        op_cnt;
    uint32_t        op_cap;

    uint64_t        tombstones_reclaimed;
    uint64_t        cas_ok;
    uint64_t        cas_fail;
    uint64_t        prefetch_batches;
    uint64_t        dirty_slots_flushed;
    uint64_t        last_ckpt_dirty_slots;
    uint64_t        kv_hash;
} GnoShard64;

static inline __attribute__((always_inline)) void shard_mark_dirty(
    GnoShard64 *sh, uint32_t b_idx, uint32_t s_idx
) {
    uint8_t prev = sh->bucket_dirty[b_idx];
    uint8_t bit  = (uint8_t)(1u << s_idx);
    if (__builtin_expect((prev & bit) == 0u, 0)) {
        if (prev == 0u) sh->dirty_list[sh->dirty_list_len++] = b_idx;
        sh->bucket_dirty[b_idx] = (uint8_t)(prev | bit);
    }
}

static inline __attribute__((always_inline)) void shard_exec_kv_notx(
    GnoShard64 *sh,
    const GnoOp60 *op,
    uint32_t b0,
    int use_quad,
    int hot_slot0,
    uint8_t *st_out,
    uint64_t *rv_out
) {
    const uint64_t key = op->key;
    const uint32_t mask = sh->mask;
    const uint32_t n_buckets = sh->n_buckets;
    GnoBucket64_64 *buckets = sh->buckets;
    const uint8_t opcode = op->opcode;

    if (hot_slot0) {
        GnoBucket64_64 *bk0 = &buckets[b0];
        if (__builtin_expect(bk0->keys[0] == key, 1)) {
            if (opcode == GNO_OP_PUT) {
                bk0->vals[0] = op->val;
                shard_mark_dirty(sh, b0, 0u);
                *st_out = 1u; *rv_out = 0ULL;
                return;
            }
            if (opcode == GNO_OP_ADD) {
                uint64_t nv = bk0->vals[0] + op->val;
                bk0->vals[0] = nv;
                shard_mark_dirty(sh, b0, 0u);
                *st_out = 1u; *rv_out = nv;
                return;
            }
            if (opcode == GNO_OP_GET) {
                *st_out = 1u; *rv_out = bk0->vals[0];
                return;
            }
            if (opcode == GNO_OP_CAS) {
                uint64_t cur = bk0->vals[0];
                if (cur == op->aux) {
                    bk0->vals[0] = op->val;
                    shard_mark_dirty(sh, b0, 0u);
                    sh->cas_ok++;
                    *st_out = 1u; *rv_out = cur;
                } else {
                    sh->cas_fail++;
                    *st_out = 0u; *rv_out = cur;
                }
                return;
            }
            if (opcode == GNO_OP_DEL) {
                bk0->keys[0] = GNO_KEY_TOMB;
                bk0->vals[0] = 0ULL;
                shard_mark_dirty(sh, b0, 0u);
                *st_out = 1u; *rv_out = 1ULL;
                return;
            }
        }
    }

    if (opcode == GNO_OP_GET) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno64_probe_next(b0, step, mask, use_quad);
            GnoBucket64_64 *bk = &buckets[b];
            unsigned m = gno64_match4_u64(bk->keys, key);
            if (m) {
                *st_out = 1u;
                *rv_out = bk->vals[(unsigned)__builtin_ctz(m)];
                return;
            }
            if (gno64_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                *st_out = 0u; *rv_out = 0ULL;
                return;
            }
        }
        *st_out = 0u; *rv_out = 0ULL;
        return;
    }

    if (opcode == GNO_OP_PUT || opcode == GNO_OP_ADD) {
        int have_tomb = 0;
        uint32_t tomb_b = 0u, tomb_s = 0u;
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno64_probe_next(b0, step, mask, use_quad);
            GnoBucket64_64 *bk = &buckets[b];
            unsigned m = gno64_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                if (opcode == GNO_OP_PUT) {
                    bk->vals[s] = op->val;
                    *st_out = 1u; *rv_out = 0ULL;
                } else {
                    uint64_t nv = bk->vals[s] + op->val;
                    bk->vals[s] = nv;
                    *st_out = 1u; *rv_out = nv;
                }
                shard_mark_dirty(sh, b, s);
                return;
            }
            if (!have_tomb) {
                unsigned tm = gno64_match4_u64(bk->keys, GNO_KEY_TOMB);
                if (tm) { have_tomb = 1; tomb_b = b; tomb_s = (unsigned)__builtin_ctz(tm); }
            }
            unsigned em = gno64_match4_u64(bk->keys, GNO_KEY_EMPTY);
            if (em) {
                uint32_t ins_b = have_tomb ? tomb_b : b;
                uint32_t ins_s = have_tomb ? tomb_s : (unsigned)__builtin_ctz(em);
                if (have_tomb) sh->tombstones_reclaimed++;
                buckets[ins_b].keys[ins_s] = key;
                buckets[ins_b].vals[ins_s] = op->val;
                shard_mark_dirty(sh, ins_b, ins_s);
                *st_out = 1u;
                *rv_out = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
                return;
            }
        }
        if (have_tomb) {
            buckets[tomb_b].keys[tomb_s] = key;
            buckets[tomb_b].vals[tomb_s] = op->val;
            shard_mark_dirty(sh, tomb_b, tomb_s);
            sh->tombstones_reclaimed++;
            *st_out = 1u;
            *rv_out = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
            return;
        }
        *st_out = 0u; *rv_out = 0ULL;
        return;
    }

    if (opcode == GNO_OP_CAS) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno64_probe_next(b0, step, mask, use_quad);
            GnoBucket64_64 *bk = &buckets[b];
            unsigned m = gno64_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                uint64_t cur = bk->vals[s];
                if (cur == op->aux) {
                    bk->vals[s] = op->val;
                    shard_mark_dirty(sh, b, s);
                    sh->cas_ok++;
                    *st_out = 1u; *rv_out = cur;
                } else {
                    sh->cas_fail++;
                    *st_out = 0u; *rv_out = cur;
                }
                return;
            }
            if (gno64_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                sh->cas_fail++;
                *st_out = 0u; *rv_out = 0ULL;
                return;
            }
        }
        sh->cas_fail++;
        *st_out = 0u; *rv_out = 0ULL;
        return;
    }

    if (opcode == GNO_OP_DEL) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno64_probe_next(b0, step, mask, use_quad);
            GnoBucket64_64 *bk = &buckets[b];
            unsigned m = gno64_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                bk->keys[s] = GNO_KEY_TOMB;
                bk->vals[s] = 0ULL;
                shard_mark_dirty(sh, b, s);
                *st_out = 1u; *rv_out = 1ULL;
                return;
            }
            if (gno64_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                *st_out = 0u; *rv_out = 0ULL;
                return;
            }
        }
    }
    *st_out = 0u; *rv_out = 0ULL;
}

static __attribute__((noinline)) void shard_run_batch(GnoShard64 *sh, const GnoOp60 *ops) {
    const uint32_t cnt = sh->op_cnt;
    const uint32_t K = sh->eff_k;
    const int use_quad = (int)sh->use_quad;
    const ShardOpRef *refs = sh->op_refs;
    ShardOutRec *outs = sh->out_recs;
    GnoBucket64_64 *buckets = sh->buckets;

    if (K <= 1u || cnt < K) {
        if (use_quad) {
            for (uint32_t i = 0u; i < cnt; i++) {
                uint8_t st = 0u; uint64_t rv = 0ULL;
                shard_exec_kv_notx(sh, &ops[refs[i].orig_idx], refs[i].b0, 1, 1, &st, &rv);
                outs[i].orig_idx = refs[i].orig_idx;
                outs[i].status = st;
                outs[i].ret_val = rv;
            }
        } else {
            for (uint32_t i = 0u; i < cnt; i++) {
                uint8_t st = 0u; uint64_t rv = 0ULL;
                shard_exec_kv_notx(sh, &ops[refs[i].orig_idx], refs[i].b0, 0, 1, &st, &rv);
                outs[i].orig_idx = refs[i].orig_idx;
                outs[i].status = st;
                outs[i].ret_val = rv;
            }
        }
        return;
    }

    uint32_t pf_k = (K > 16u) ? 16u : K;
    for (uint32_t i = 0u; i < pf_k && i < cnt; i++) {
        _mm_prefetch((const char *)&buckets[refs[i].b0], _MM_HINT_T0);
    }
    for (uint32_t base = 0u; base < cnt; base += pf_k) {
        uint32_t c = (base + pf_k <= cnt) ? pf_k : (cnt - base);
        uint32_t nb = base + pf_k;
        if (nb < cnt) {
            uint32_t nc = (nb + pf_k <= cnt) ? pf_k : (cnt - nb);
            for (uint32_t i = 0u; i < nc; i++) {
                _mm_prefetch((const char *)&buckets[refs[nb + i].b0], _MM_HINT_T0);
            }
        }
        sh->prefetch_batches++;
        if (use_quad) {
            for (uint32_t j = 0u; j < c; j++) {
                uint32_t pos = base + j;
                uint8_t st = 0u; uint64_t rv = 0ULL;
                shard_exec_kv_notx(sh, &ops[refs[pos].orig_idx], refs[pos].b0, 1, 0, &st, &rv);
                outs[pos].orig_idx = refs[pos].orig_idx;
                outs[pos].status = st;
                outs[pos].ret_val = rv;
            }
        } else {
            for (uint32_t j = 0u; j < c; j++) {
                uint32_t pos = base + j;
                uint8_t st = 0u; uint64_t rv = 0ULL;
                shard_exec_kv_notx(sh, &ops[refs[pos].orig_idx], refs[pos].b0, 0, 0, &st, &rv);
                outs[pos].orig_idx = refs[pos].orig_idx;
                outs[pos].status = st;
                outs[pos].ret_val = rv;
            }
        }
    }
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[GNO64_MAX_SHARDS];
    uint32_t        n_threads;
    int             initialized;
    int             shutdown;
    uint64_t        job_gen;
    uint32_t        active_workers;
    uint32_t        done_count;
    GnoShard64     *shards;
    const GnoOp60  *ops;
} GnoWorkerPool64;

static GnoWorkerPool64 g_pool64 = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .initialized = 0,
    .shutdown = 0,
};

typedef struct { uint32_t tid; } WorkerArg64;
static WorkerArg64 g_wargs64[GNO64_MAX_SHARDS];

static void *gno64_worker_main(void *arg) {
    uint32_t tid = ((WorkerArg64 *)arg)->tid;
    uint64_t seen_gen = 0ULL;
    for (;;) {
        pthread_mutex_lock(&g_pool64.mu);
        while (!g_pool64.shutdown && g_pool64.job_gen == seen_gen) {
            pthread_cond_wait(&g_pool64.cv_work, &g_pool64.mu);
        }
        if (g_pool64.shutdown) {
            pthread_mutex_unlock(&g_pool64.mu);
            return NULL;
        }
        seen_gen = g_pool64.job_gen;
        uint32_t active = g_pool64.active_workers;
        GnoShard64 *sh = &g_pool64.shards[tid];
        const GnoOp60 *ops = g_pool64.ops;
        pthread_mutex_unlock(&g_pool64.mu);

        if (tid < active && sh->op_cnt > 0u) {
            shard_run_batch(sh, ops);
        }

        pthread_mutex_lock(&g_pool64.mu);
        g_pool64.done_count++;
        if (g_pool64.done_count >= g_pool64.n_threads) {
            pthread_cond_signal(&g_pool64.cv_done);
        }
        pthread_mutex_unlock(&g_pool64.mu);
    }
}

static void gno64_pool_ensure(uint32_t n_workers) {
    pthread_mutex_lock(&g_pool64.mu);
    if (!g_pool64.initialized && n_workers > 1u) {
        g_pool64.n_threads = GNO64_MAX_SHARDS - 1u;
        g_pool64.shutdown = 0;
        g_pool64.job_gen = 0ULL;
        for (uint32_t i = 0u; i < g_pool64.n_threads; i++) {
            g_wargs64[i].tid = i + 1u;
            pthread_create(&g_pool64.threads[i], NULL, gno64_worker_main, &g_wargs64[i]);
        }
        g_pool64.initialized = 1;
    }
    pthread_mutex_unlock(&g_pool64.mu);
}

void gno_v64_pool_shutdown(void) {
    pthread_mutex_lock(&g_pool64.mu);
    if (g_pool64.initialized) {
        g_pool64.shutdown = 1;
        pthread_cond_broadcast(&g_pool64.cv_work);
        uint32_t nt = g_pool64.n_threads;
        pthread_mutex_unlock(&g_pool64.mu);
        for (uint32_t i = 0u; i < nt; i++) {
            pthread_join(g_pool64.threads[i], NULL);
        }
        pthread_mutex_lock(&g_pool64.mu);
        g_pool64.initialized = 0;
        g_pool64.shutdown = 0;
    }
    pthread_mutex_unlock(&g_pool64.mu);
}

static uint32_t gno64_estimate_unique_pct(const GnoOp60 *ops, uint32_t n_ops, uint32_t mask) {
    uint64_t bloom[8] = {0};
    uint32_t sampled = 0u, unique = 0u;
    uint32_t start = (n_ops > 1024u) ? (n_ops / 3u) : 0u;
    for (uint32_t i = start; i < n_ops && sampled < 256u; i++) {
        if (ops[i].opcode > GNO_OP_DEL) continue;
        uint32_t b = (uint32_t)gno64_splitmix64(ops[i].key) & mask;
        uint32_t idx = (b ^ (b >> 9)) & 511u;
        uint64_t bit = 1ULL << (idx & 63u);
        if (!(bloom[idx >> 6] & bit)) {
            bloom[idx >> 6] |= bit;
            unique++;
        }
        sampled++;
    }
    return sampled ? ((unique * 100u) / sampled) : 0u;
}

typedef struct {
    uint8_t  kind;
    uint8_t  shard_id;
    uint8_t  slot_idx;
    uint8_t  pad;
    uint16_t dst_asid;
    uint32_t bucket_idx;
    uint64_t old_key;
    uint64_t old_val;
} MultiUndoRec64;

typedef struct {
    uint32_t len;
    uint32_t drops;
    uint64_t items[GNO_V60_IPC_CAP];
} IpcRing64;

static void shard_exec_kv_tx(
    GnoShard64 *sh,
    uint8_t sh_id,
    const GnoOp60 *op,
    uint32_t b0,
    MultiUndoRec64 **undo_buf,
    uint32_t *undo_len,
    uint32_t *undo_cap,
    uint8_t *st_out,
    uint64_t *rv_out
) {
    const uint64_t key = op->key;
    const uint32_t mask = sh->mask;
    const uint32_t n_buckets = sh->n_buckets;
    const int use_quad = (int)sh->use_quad;
    GnoBucket64_64 *buckets = sh->buckets;
    const uint8_t opcode = op->opcode;

    if (opcode == GNO_OP_GET) {
        shard_exec_kv_notx(sh, op, b0, use_quad, 1, st_out, rv_out);
        return;
    }

    if (*undo_len + 1u >= *undo_cap) {
        *undo_cap = (*undo_cap) ? (*undo_cap * 2u) : 1024u;
        *undo_buf = (MultiUndoRec64 *)realloc(*undo_buf, (size_t)(*undo_cap) * sizeof(MultiUndoRec64));
    }

    if (opcode == GNO_OP_PUT || opcode == GNO_OP_ADD) {
        int have_tomb = 0;
        uint32_t tomb_b = 0u, tomb_s = 0u;
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno64_probe_next(b0, step, mask, use_quad);
            GnoBucket64_64 *bk = &buckets[b];
            unsigned m = gno64_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                uint64_t old_v = bk->vals[s];
                (*undo_buf)[(*undo_len)++] = (MultiUndoRec64){0u, sh_id, (uint8_t)s, 0u, 0u, b, key, old_v};
                if (opcode == GNO_OP_PUT) {
                    bk->vals[s] = op->val; *st_out = 1u; *rv_out = 0ULL;
                } else {
                    uint64_t nv = old_v + op->val;
                    bk->vals[s] = nv; *st_out = 1u; *rv_out = nv;
                }
                shard_mark_dirty(sh, b, s);
                return;
            }
            if (!have_tomb) {
                unsigned tm = gno64_match4_u64(bk->keys, GNO_KEY_TOMB);
                if (tm) { have_tomb = 1; tomb_b = b; tomb_s = (unsigned)__builtin_ctz(tm); }
            }
            unsigned em = gno64_match4_u64(bk->keys, GNO_KEY_EMPTY);
            if (em) {
                uint32_t ins_b = have_tomb ? tomb_b : b;
                uint32_t ins_s = have_tomb ? tomb_s : (unsigned)__builtin_ctz(em);
                uint64_t prev_k = have_tomb ? GNO_KEY_TOMB : GNO_KEY_EMPTY;
                if (have_tomb) sh->tombstones_reclaimed++;
                (*undo_buf)[(*undo_len)++] = (MultiUndoRec64){0u, sh_id, (uint8_t)ins_s, 0u, 0u, ins_b, prev_k, 0ULL};
                buckets[ins_b].keys[ins_s] = key;
                buckets[ins_b].vals[ins_s] = op->val;
                shard_mark_dirty(sh, ins_b, ins_s);
                *st_out = 1u;
                *rv_out = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
                return;
            }
        }
    } else if (opcode == GNO_OP_CAS) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno64_probe_next(b0, step, mask, use_quad);
            GnoBucket64_64 *bk = &buckets[b];
            unsigned m = gno64_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                uint64_t cur = bk->vals[s];
                if (cur == op->aux) {
                    (*undo_buf)[(*undo_len)++] = (MultiUndoRec64){0u, sh_id, (uint8_t)s, 0u, 0u, b, key, cur};
                    bk->vals[s] = op->val;
                    shard_mark_dirty(sh, b, s);
                    sh->cas_ok++;
                    *st_out = 1u; *rv_out = cur;
                } else {
                    sh->cas_fail++;
                    *st_out = 0u; *rv_out = cur;
                }
                return;
            }
            if (gno64_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                sh->cas_fail++; *st_out = 0u; *rv_out = 0ULL; return;
            }
        }
        sh->cas_fail++; *st_out = 0u; *rv_out = 0ULL; return;
    } else if (opcode == GNO_OP_DEL) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno64_probe_next(b0, step, mask, use_quad);
            GnoBucket64_64 *bk = &buckets[b];
            unsigned m = gno64_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                (*undo_buf)[(*undo_len)++] = (MultiUndoRec64){0u, sh_id, (uint8_t)s, 0u, 0u, b, key, bk->vals[s]};
                bk->keys[s] = GNO_KEY_TOMB;
                bk->vals[s] = 0ULL;
                shard_mark_dirty(sh, b, s);
                *st_out = 1u; *rv_out = 1ULL;
                return;
            }
            if (gno64_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                *st_out = 0u; *rv_out = 0ULL; return;
            }
        }
    }
    *st_out = 0u; *rv_out = 0ULL;
}

int gno_v64_run_trace(
    uint32_t mode,
    const GnoOp60 *ops,
    uint32_t n_ops,
    uint32_t est_unique_keys,
    const GnoV64Config *cfg,
    GnoV61Result *out
) {
    if (!ops || !out) return -1;
    (void)mode;

    uint32_t n_shards = (cfg && cfg->n_workers >= 2u) ? cfg->n_workers : 1u;
    if (n_shards >= 4u) n_shards = 4u;
    else if (n_shards >= 2u) n_shards = 2u;
    else n_shards = 1u;
    uint32_t shard_mask = n_shards - 1u;

    const GnoV61Config *bcfg = cfg ? &cfg->base : NULL;
    uint32_t lf = (bcfg && bcfg->load_factor_pct >= 30u && bcfg->load_factor_pct <= 90u)
                      ? bcfg->load_factor_pct
                      : 70u;
    uint64_t needed_slots = ((uint64_t)(est_unique_keys ? est_unique_keys : 1024u) * 100ULL + lf - 1ULL) / lf;
    if (needed_slots < 64ULL) needed_slots = 64ULL;
    uint32_t total_buckets = (bcfg && bcfg->table_buckets >= 16u)
                                 ? gno64_next_pow2(bcfg->table_buckets)
                                 : gno64_next_pow2((uint32_t)((needed_slots + 3ULL) >> 2));
    uint32_t per_shard_buckets = total_buckets / n_shards;
    if (per_shard_buckets < 16u) per_shard_buckets = 16u;

    uint32_t probe_mode = bcfg ? bcfg->probe_mode : GNO_V60_PROBE_ADAPT;
    uint32_t pt = bcfg ? bcfg->promote_thresh : 16u;
    uint32_t use_quad = (probe_mode == GNO_V60_PROBE_QUAD) ||
                        (probe_mode == GNO_V60_PROBE_ADAPT && lf >= 70u && pt <= 16u);

    GnoShard64 shards[GNO64_MAX_SHARDS];
    memset(shards, 0, sizeof(shards));
    size_t shard_bytes = (size_t)per_shard_buckets * sizeof(GnoBucket64_64);
    uint32_t op_cap_init = (n_ops / n_shards) + 2048u;
    if (op_cap_init < 2048u) op_cap_init = 2048u;

    for (uint32_t s = 0u; s < n_shards; s++) {
        shards[s].n_buckets = per_shard_buckets;
        shards[s].mask = per_shard_buckets - 1u;
        shards[s].use_quad = use_quad;
        if (posix_memalign((void **)&shards[s].buckets, 64, shard_bytes) != 0) return -1;
        if (posix_memalign((void **)&shards[s].snap_buckets, 64, shard_bytes) != 0) return -1;
        memset(shards[s].buckets, 0, shard_bytes);
        memset(shards[s].snap_buckets, 0, shard_bytes);
        shards[s].bucket_dirty = (uint8_t *)calloc(per_shard_buckets, sizeof(uint8_t));
        shards[s].dirty_list = (uint32_t *)malloc((size_t)per_shard_buckets * sizeof(uint32_t));
        shards[s].op_cap = op_cap_init;
        shards[s].op_refs = (ShardOpRef *)malloc((size_t)op_cap_init * sizeof(ShardOpRef));
        shards[s].out_recs = (ShardOutRec *)malloc((size_t)op_cap_init * sizeof(ShardOutRec));
    }

    IpcRing64 *ipc = (IpcRing64 *)calloc(GNO_V60_MAX_ASIDS, sizeof(IpcRing64));
    IpcRing64 *snap_ipc = (IpcRing64 *)calloc(GNO_V60_MAX_ASIDS, sizeof(IpcRing64));
    uint32_t undo_cap = 2048u, undo_len = 0u;
    MultiUndoRec64 *undo_buf = (MultiUndoRec64 *)malloc((size_t)undo_cap * sizeof(MultiUndoRec64));

    if (n_shards > 1u) gno64_pool_ensure(n_shards);

    double t_start = gno64_now_us();

    uint32_t req_k = (bcfg && bcfg->prefetch_k >= 1u) ? bcfg->prefetch_k : 8u;
    uint32_t l2_gate_kb = bcfg ? bcfg->l2_gate_kb : 1024u;
    uint32_t reuse_thresh = bcfg ? bcfg->reuse_thresh_pct : 65u;
    uint32_t unique_pct = gno64_estimate_unique_pct(ops, n_ops, total_buckets - 1u);
    size_t total_table_bytes = (size_t)total_buckets * sizeof(GnoBucket64_64);

    uint32_t eff_k = 1u;
    if (req_k > 1u && total_table_bytes >= (size_t)l2_gate_kb * 1024u && unique_pct >= reuse_thresh) {
        eff_k = req_k;
    }
    for (uint32_t s = 0u; s < n_shards; s++) shards[s].eff_k = eff_k;

    int in_tx = 0;
    uint64_t out_hash = GNO_FNV_BASIS;
    double ckpt_us = 0.0, recover_us = 0.0;
    uint64_t tx_commits = 0ULL, tx_aborts = 0ULL;
    uint64_t ipc_pushed = 0ULL, ipc_dropped = 0ULL;
    uint64_t snapshots_taken = 0ULL, recoveries_done = 0ULL;

    uint32_t i = 0u;
    while (i < n_ops) {
        if (ops[i].opcode <= GNO_OP_DEL && !in_tx) {
            uint32_t j = i;
            while (j < n_ops && ops[j].opcode <= GNO_OP_DEL) j++;
            uint32_t run_len = j - i;

            if (n_shards == 1u || run_len < 2048u) {
                for (uint32_t k = i; k < j; k++) {
                    uint64_t h = gno64_splitmix64(ops[k].key);
                    uint32_t sid = (uint32_t)(h >> 56) & shard_mask;
                    GnoShard64 *sh = &shards[sid];
                    uint8_t st = 0u; uint64_t rv = 0ULL;
                    shard_exec_kv_notx(sh, &ops[k], (uint32_t)h & sh->mask, (int)sh->use_quad, 1, &st, &rv);
                    out_hash = gno64_fnv1a_u64(out_hash, ((uint64_t)k << 8) | (uint64_t)st);
                    out_hash = gno64_fnv1a_u64(out_hash, rv);
                }
            } else {
                for (uint32_t s = 0u; s < n_shards; s++) shards[s].op_cnt = 0u;
                for (uint32_t k = i; k < j; k++) {
                    uint64_t h = gno64_splitmix64(ops[k].key);
                    uint32_t sid = (uint32_t)(h >> 56) & shard_mask;
                    GnoShard64 *sh = &shards[sid];
                    if (__builtin_expect(sh->op_cnt >= sh->op_cap, 0)) {
                        sh->op_cap *= 2u;
                        sh->op_refs = (ShardOpRef *)realloc(sh->op_refs, (size_t)sh->op_cap * sizeof(ShardOpRef));
                        sh->out_recs = (ShardOutRec *)realloc(sh->out_recs, (size_t)sh->op_cap * sizeof(ShardOutRec));
                    }
                    uint32_t pos = sh->op_cnt++;
                    sh->op_refs[pos].orig_idx = k;
                    sh->op_refs[pos].b0 = (uint32_t)h & sh->mask;
                }

                pthread_mutex_lock(&g_pool64.mu);
                g_pool64.shards = shards;
                g_pool64.ops = ops;
                g_pool64.active_workers = n_shards;
                g_pool64.done_count = 0u;
                g_pool64.job_gen++;
                pthread_cond_broadcast(&g_pool64.cv_work);
                pthread_mutex_unlock(&g_pool64.mu);

                if (shards[0].op_cnt > 0u) {
                    shard_run_batch(&shards[0], ops);
                }

                pthread_mutex_lock(&g_pool64.mu);
                while (g_pool64.done_count < g_pool64.n_threads) {
                    pthread_cond_wait(&g_pool64.cv_done, &g_pool64.mu);
                }
                pthread_mutex_unlock(&g_pool64.mu);

                uint32_t ptr[GNO64_MAX_SHARDS] = {0};
                for (uint32_t k = i; k < j; k++) {
                    for (uint32_t s = 0u; s < n_shards; s++) {
                        uint32_t p = ptr[s];
                        if (p < shards[s].op_cnt && shards[s].out_recs[p].orig_idx == k) {
                            out_hash = gno64_fnv1a_u64(out_hash, ((uint64_t)k << 8) | (uint64_t)shards[s].out_recs[p].status);
                            out_hash = gno64_fnv1a_u64(out_hash, shards[s].out_recs[p].ret_val);
                            ptr[s] = p + 1u;
                            break;
                        }
                    }
                }
            }
            i = j;
            continue;
        }

        const GnoOp60 *op = &ops[i];
        uint8_t st = 1u;
        uint64_t rv = 0ULL;

        if (op->opcode <= GNO_OP_DEL) {
            uint64_t h = gno64_splitmix64(op->key);
            uint32_t sid = (uint32_t)(h >> 56) & shard_mask;
            GnoShard64 *sh = &shards[sid];
            shard_exec_kv_tx(sh, (uint8_t)sid, op, (uint32_t)h & sh->mask, &undo_buf, &undo_len, &undo_cap, &st, &rv);
        } else if (op->opcode == GNO_OP_IPC_PUSH) {
            uint16_t dst = (uint16_t)(op->flags & 63u);
            uint64_t entry = ((uint64_t)op->asid << 56) | (op->val & 0x00FFFFFFFFFFFFFFULL);
            IpcRing64 *ring = &ipc[dst];
            if (ring->len < GNO_V60_IPC_CAP) {
                ring->items[ring->len++] = entry;
                if (in_tx) {
                    if (undo_len + 1u >= undo_cap) {
                        undo_cap *= 2u;
                        undo_buf = (MultiUndoRec64 *)realloc(undo_buf, (size_t)undo_cap * sizeof(MultiUndoRec64));
                    }
                    undo_buf[undo_len++] = (MultiUndoRec64){1u, 0u, 0u, 0u, dst, 0u, 0ULL, 0ULL};
                }
                ipc_pushed++;
                st = 1u; rv = (uint64_t)ring->len;
            } else {
                ring->drops++;
                if (in_tx) {
                    if (undo_len + 1u >= undo_cap) {
                        undo_cap *= 2u;
                        undo_buf = (MultiUndoRec64 *)realloc(undo_buf, (size_t)undo_cap * sizeof(MultiUndoRec64));
                    }
                    undo_buf[undo_len++] = (MultiUndoRec64){2u, 0u, 0u, 0u, dst, 0u, 0ULL, 0ULL};
                }
                ipc_dropped++;
                st = 0u; rv = (uint64_t)GNO_V60_IPC_CAP;
            }
        } else if (op->opcode == GNO_OP_TX_BEGIN) {
            in_tx = 1; undo_len = 0u; rv = (uint64_t)op->tx_id;
        } else if (op->opcode == GNO_OP_TX_COMMIT) {
            in_tx = 0; undo_len = 0u; tx_commits++; rv = (uint64_t)op->tx_id;
        } else if (op->opcode == GNO_OP_TX_ABORT) {
            while (undo_len > 0u) {
                MultiUndoRec64 u = undo_buf[--undo_len];
                if (u.kind == 0u) {
                    GnoShard64 *sh = &shards[u.shard_id];
                    sh->buckets[u.bucket_idx].keys[u.slot_idx] = u.old_key;
                    sh->buckets[u.bucket_idx].vals[u.slot_idx] = u.old_val;
                    shard_mark_dirty(sh, u.bucket_idx, u.slot_idx);
                } else if (u.kind == 1u) {
                    if (ipc[u.dst_asid].len > 0u) ipc[u.dst_asid].len--;
                } else if (u.kind == 2u) {
                    if (ipc[u.dst_asid].drops > 0u) ipc[u.dst_asid].drops--;
                }
            }
            in_tx = 0; tx_aborts++; rv = (uint64_t)op->tx_id;
        } else if (op->opcode == GNO_OP_SNAPSHOT) {
            double tc0 = gno64_now_us();
            if (in_tx) {
                while (undo_len > 0u) {
                    MultiUndoRec64 u = undo_buf[--undo_len];
                    if (u.kind == 0u) {
                        GnoShard64 *sh = &shards[u.shard_id];
                        sh->buckets[u.bucket_idx].keys[u.slot_idx] = u.old_key;
                        sh->buckets[u.bucket_idx].vals[u.slot_idx] = u.old_val;
                        shard_mark_dirty(sh, u.bucket_idx, u.slot_idx);
                    } else if (u.kind == 1u) {
                        if (ipc[u.dst_asid].len > 0u) ipc[u.dst_asid].len--;
                    } else if (u.kind == 2u) {
                        if (ipc[u.dst_asid].drops > 0u) ipc[u.dst_asid].drops--;
                    }
                }
                in_tx = 0;
            }
            for (uint32_t s = 0u; s < n_shards; s++) {
                GnoShard64 *sh = &shards[s];
                uint64_t flushed = 0ULL;
                for (uint32_t d = 0u; d < sh->dirty_list_len; d++) {
                    uint32_t b = sh->dirty_list[d];
                    uint8_t m = sh->bucket_dirty[b];
                    sh->bucket_dirty[b] = 0u;
                    while (m) {
                        unsigned sl = (unsigned)__builtin_ctz((unsigned)m);
                        m &= (uint8_t)(m - 1u);
                        sh->snap_buckets[b].keys[sl] = sh->buckets[b].keys[sl];
                        sh->snap_buckets[b].vals[sl] = sh->buckets[b].vals[sl];
                        flushed++;
                    }
                }
                sh->dirty_list_len = 0u;
                sh->last_ckpt_dirty_slots = flushed;
                sh->dirty_slots_flushed += flushed;
            }
            for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
                snap_ipc[a].len = ipc[a].len;
                snap_ipc[a].drops = ipc[a].drops;
                if (ipc[a].len > 0u) memcpy(snap_ipc[a].items, ipc[a].items, (size_t)ipc[a].len * sizeof(uint64_t));
            }
            snapshots_taken++;
            ckpt_us += (gno64_now_us() - tc0);
            rv = op->aux;
        } else if (op->opcode == GNO_OP_CRASH_RECOVER) {
            double tr0 = gno64_now_us();
            undo_len = 0u; in_tx = 0;
            for (uint32_t s = 0u; s < n_shards; s++) {
                GnoShard64 *sh = &shards[s];
                for (uint32_t d = 0u; d < sh->dirty_list_len; d++) {
                    uint32_t b = sh->dirty_list[d];
                    uint8_t m = sh->bucket_dirty[b];
                    sh->bucket_dirty[b] = 0u;
                    while (m) {
                        unsigned sl = (unsigned)__builtin_ctz((unsigned)m);
                        m &= (uint8_t)(m - 1u);
                        sh->buckets[b].keys[sl] = sh->snap_buckets[b].keys[sl];
                        sh->buckets[b].vals[sl] = sh->snap_buckets[b].vals[sl];
                    }
                }
                sh->dirty_list_len = 0u;
            }
            for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
                ipc[a].len = snap_ipc[a].len;
                ipc[a].drops = snap_ipc[a].drops;
                if (snap_ipc[a].len > 0u) memcpy(ipc[a].items, snap_ipc[a].items, (size_t)snap_ipc[a].len * sizeof(uint64_t));
            }
            recoveries_done++;
            recover_us += (gno64_now_us() - tr0);
            rv = op->aux;
        }

        out_hash = gno64_fnv1a_u64(out_hash, ((uint64_t)i << 8) | (uint64_t)st);
        out_hash = gno64_fnv1a_u64(out_hash, rv);
        i++;
    }

    double elapsed_us = gno64_now_us() - t_start;
    if (elapsed_us < 1e-6) elapsed_us = 1e-6;

    uint64_t kv_hash = 0ULL;
    uint64_t total_dirty_flushed = 0ULL, last_dirty = 0ULL, tombs = 0ULL, cas_ok = 0ULL, cas_fail = 0ULL, pf_b = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        GnoShard64 *sh = &shards[s];
        for (uint32_t b = 0u; b < sh->n_buckets; b++) {
            for (uint32_t sl = 0u; sl < 4u; sl++) {
                uint64_t k = sh->buckets[b].keys[sl];
                if (k != GNO_KEY_EMPTY && k != GNO_KEY_TOMB) {
                    kv_hash ^= gno64_splitmix64(k ^ gno64_rotl64(sh->buckets[b].vals[sl], 17u));
                }
            }
        }
        total_dirty_flushed += sh->dirty_slots_flushed;
        last_dirty += sh->last_ckpt_dirty_slots;
        tombs += sh->tombstones_reclaimed;
        cas_ok += sh->cas_ok;
        cas_fail += sh->cas_fail;
        pf_b += sh->prefetch_batches;
    }

    uint64_t ipc_hash = GNO_FNV_BASIS;
    for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
        ipc_hash = gno64_fnv1a_u64(ipc_hash, (uint64_t)a);
        ipc_hash = gno64_fnv1a_u64(ipc_hash, (uint64_t)ipc[a].len);
        ipc_hash = gno64_fnv1a_u64(ipc_hash, (uint64_t)ipc[a].drops);
        for (uint32_t m = 0u; m < ipc[a].len; m++) ipc_hash = gno64_fnv1a_u64(ipc_hash, ipc[a].items[m]);
    }
    uint64_t final_hash = gno64_splitmix64(kv_hash ^ gno64_rotl64(ipc_hash, 21u) ^ gno64_rotl64(out_hash, 43u));

    memset(out, 0, sizeof(*out));
    out->base.mode = GNO_V60_MODE_GNO_PIPE;
    out->base.n_ops = n_ops;
    out->base.table_buckets = per_shard_buckets * n_shards;
    out->base.prefetch_k_used = eff_k;
    out->base.elapsed_us = elapsed_us;
    out->base.exec_us = elapsed_us - ckpt_us - recover_us;
    if (out->base.exec_us < 0.0) out->base.exec_us = 0.0;
    out->base.ckpt_us = ckpt_us;
    out->base.recover_us = recover_us;
    out->base.m_ops_per_sec = (double)n_ops / elapsed_us;
    out->base.ns_per_op = (elapsed_us * 1000.0) / (double)(n_ops ? n_ops : 1u);
    out->base.kv_hash = kv_hash;
    out->base.ipc_hash = ipc_hash;
    out->base.out_hash = out_hash;
    out->base.final_hash = final_hash;
    out->base.dirty_slots_flushed = total_dirty_flushed;
    out->base.last_ckpt_dirty_slots = last_dirty;
    out->base.tombstones_reclaimed = tombs;
    out->base.cas_ok = cas_ok;
    out->base.cas_fail = cas_fail;
    out->base.tx_commits = tx_commits;
    out->base.tx_aborts = tx_aborts;
    out->base.ipc_pushed = ipc_pushed;
    out->base.ipc_dropped = ipc_dropped;
    out->base.prefetch_batches = pf_b;
    out->base.snapshots_taken = snapshots_taken;
    out->base.recoveries_done = recoveries_done;
    out->sampled_unique_pct = unique_pct;

    for (uint32_t s = 0u; s < n_shards; s++) {
        free(shards[s].buckets);
        free(shards[s].snap_buckets);
        free(shards[s].bucket_dirty);
        free(shards[s].dirty_list);
        free(shards[s].op_refs);
        free(shards[s].out_recs);
    }
    free(ipc);
    free(snap_ipc);
    free(undo_buf);
    return 0;
}
