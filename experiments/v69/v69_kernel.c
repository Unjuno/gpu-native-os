/* GPU-Native OS v6.9 Kernel (`GNO-DRIFT-REBAL-69`):
 *   Online Space-Saving Drift Rebalancing + O(|Delta H|) Bit-Exact Shard Migration.
 *   Compiles cleanly with:
 *     gcc -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fPIC -shared
 *     gcc -O1 -g -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v69.h"

#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GNO_KEY_EMPTY    0ULL
#define GNO_KEY_TOMB     0xFFFFFFFFFFFFFFFFULL
#define GNO69_MAX_SHARDS 4u

static inline uint64_t gno69_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t gno69_rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

static inline double gno69_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t gno69_next_pow2(uint32_t v) {
    if (v <= 16u) return 16u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static inline __attribute__((always_inline)) unsigned gno69_match4_u64(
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

static inline __attribute__((always_inline)) uint32_t gno69_probe_next(
    uint32_t b0, uint32_t step, uint32_t mask, int use_quad
) {
    if (!use_quad) return (b0 + step) & mask;
    return (b0 + ((step * (step + 1u)) >> 1)) & mask;
}

typedef struct __attribute__((aligned(64))) {
    uint64_t keys[4];
    uint64_t vals[4];
} GnoBucket64_69;

typedef struct __attribute__((aligned(64))) {
    GnoBucket64_69 *buckets;
    uint32_t        n_buckets;
    uint32_t        mask;
    uint32_t        use_quad;
    const GnoOp60  *ops;
    const uint32_t *orig_idx;
    uint32_t        op_cnt;
    uint64_t        out_xor;
    uint64_t        kv_hash;
} GnoShard69;

static int shard69_extract_key(GnoShard69 *sh, uint64_t key, uint64_t *out_val) {
    uint32_t b0 = (uint32_t)gno69_splitmix64(key) & sh->mask;
    int uq = (int)sh->use_quad;
    for (uint32_t step = 0u; step < sh->n_buckets; step++) {
        uint32_t b = (step == 0u) ? b0 : gno69_probe_next(b0, step, sh->mask, uq);
        GnoBucket64_69 *bk = &sh->buckets[b];
        unsigned m = gno69_match4_u64(bk->keys, key);
        if (m) {
            unsigned s = (unsigned)__builtin_ctz(m);
            *out_val = bk->vals[s];
            bk->keys[s] = GNO_KEY_TOMB;
            bk->vals[s] = 0ULL;
            return 1;
        }
        if (gno69_match4_u64(bk->keys, GNO_KEY_EMPTY)) break;
    }
    return 0;
}

static void shard69_insert_migrated(GnoShard69 *sh, uint64_t key, uint64_t val) {
    uint32_t b0 = (uint32_t)gno69_splitmix64(key) & sh->mask;
    int uq = (int)sh->use_quad;
    int have_tomb = 0;
    uint32_t tomb_b = 0u, tomb_s = 0u;
    for (uint32_t step = 0u; step < sh->n_buckets; step++) {
        uint32_t b = (step == 0u) ? b0 : gno69_probe_next(b0, step, sh->mask, uq);
        GnoBucket64_69 *bk = &sh->buckets[b];
        unsigned m = gno69_match4_u64(bk->keys, key);
        if (m) {
            bk->vals[(unsigned)__builtin_ctz(m)] = val;
            return;
        }
        if (!have_tomb) {
            unsigned tm = gno69_match4_u64(bk->keys, GNO_KEY_TOMB);
            if (tm) { have_tomb = 1; tomb_b = b; tomb_s = (unsigned)__builtin_ctz(tm); }
        }
        unsigned em = gno69_match4_u64(bk->keys, GNO_KEY_EMPTY);
        if (em) {
            uint32_t ib = have_tomb ? tomb_b : b;
            uint32_t is = have_tomb ? tomb_s : (unsigned)__builtin_ctz(em);
            sh->buckets[ib].keys[is] = key;
            sh->buckets[ib].vals[is] = val;
            return;
        }
    }
    if (have_tomb) {
        sh->buckets[tomb_b].keys[tomb_s] = key;
        sh->buckets[tomb_b].vals[tomb_s] = val;
    }
}

static inline __attribute__((always_inline)) uint64_t shard69_exec_kv(
    GnoShard69 *sh, const GnoOp60 *op, uint32_t orig_idx, uint32_t b0, int use_quad, uint64_t out_xor
) {
    const uint64_t key = op->key;
    const uint32_t mask = sh->mask;
    const uint32_t n_buckets = sh->n_buckets;
    GnoBucket64_69 *buckets = sh->buckets;
    const uint8_t opcode = op->opcode;

    GnoBucket64_69 *bk0 = &buckets[b0];
    if (__builtin_expect(bk0->keys[0] == key, 1)) {
        if (opcode == GNO_OP_PUT) {
            bk0->vals[0] = op->val;
            return out_xor ^ gno69_splitmix64(((uint64_t)orig_idx << 8) | 1ULL);
        }
        if (opcode == GNO_OP_ADD) {
            uint64_t nv = bk0->vals[0] + op->val;
            bk0->vals[0] = nv;
            return out_xor ^ gno69_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno69_rotl64(nv, 13u);
        }
        if (opcode == GNO_OP_GET) {
            return out_xor ^ gno69_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno69_rotl64(bk0->vals[0], 13u);
        }
        if (opcode == GNO_OP_CAS) {
            uint64_t cur = bk0->vals[0];
            if (cur == op->aux) {
                bk0->vals[0] = op->val;
                return out_xor ^ gno69_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno69_rotl64(cur, 13u);
            }
            return out_xor ^ gno69_splitmix64((uint64_t)orig_idx << 8) ^ gno69_rotl64(cur, 13u);
        }
        if (opcode == GNO_OP_DEL) {
            bk0->keys[0] = GNO_KEY_TOMB;
            bk0->vals[0] = 0ULL;
            return out_xor ^ gno69_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno69_rotl64(1ULL, 13u);
        }
    }

    uint8_t st = 0u;
    uint64_t rv = 0ULL;
    if (opcode == GNO_OP_GET) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno69_probe_next(b0, step, mask, use_quad);
            GnoBucket64_69 *bk = &buckets[b];
            unsigned m = gno69_match4_u64(bk->keys, key);
            if (m) { st = 1u; rv = bk->vals[(unsigned)__builtin_ctz(m)]; break; }
            if (gno69_match4_u64(bk->keys, GNO_KEY_EMPTY)) break;
        }
    } else if (opcode == GNO_OP_PUT || opcode == GNO_OP_ADD) {
        int have_tomb = 0, done = 0;
        uint32_t tomb_b = 0u, tomb_s = 0u;
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno69_probe_next(b0, step, mask, use_quad);
            GnoBucket64_69 *bk = &buckets[b];
            unsigned m = gno69_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                if (opcode == GNO_OP_PUT) { bk->vals[s] = op->val; st = 1u; rv = 0ULL; }
                else { uint64_t nv = bk->vals[s] + op->val; bk->vals[s] = nv; st = 1u; rv = nv; }
                done = 1;
                break;
            }
            if (!have_tomb) {
                unsigned tm = gno69_match4_u64(bk->keys, GNO_KEY_TOMB);
                if (tm) { have_tomb = 1; tomb_b = b; tomb_s = (unsigned)__builtin_ctz(tm); }
            }
            unsigned em = gno69_match4_u64(bk->keys, GNO_KEY_EMPTY);
            if (em) {
                uint32_t ib = have_tomb ? tomb_b : b;
                uint32_t is = have_tomb ? tomb_s : (unsigned)__builtin_ctz(em);
                buckets[ib].keys[is] = key;
                buckets[ib].vals[is] = op->val;
                st = 1u; rv = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
                done = 1;
                break;
            }
        }
        if (!done && have_tomb) {
            buckets[tomb_b].keys[tomb_s] = key;
            buckets[tomb_b].vals[tomb_s] = op->val;
            st = 1u; rv = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
        }
    } else if (opcode == GNO_OP_CAS) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno69_probe_next(b0, step, mask, use_quad);
            GnoBucket64_69 *bk = &buckets[b];
            unsigned m = gno69_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                uint64_t cur = bk->vals[s];
                if (cur == op->aux) { bk->vals[s] = op->val; st = 1u; rv = cur; }
                else { st = 0u; rv = cur; }
                break;
            }
            if (gno69_match4_u64(bk->keys, GNO_KEY_EMPTY)) break;
        }
    } else if (opcode == GNO_OP_DEL) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno69_probe_next(b0, step, mask, use_quad);
            GnoBucket64_69 *bk = &buckets[b];
            unsigned m = gno69_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                bk->keys[s] = GNO_KEY_TOMB; bk->vals[s] = 0ULL;
                st = 1u; rv = 1ULL;
                break;
            }
            if (gno69_match4_u64(bk->keys, GNO_KEY_EMPTY)) break;
        }
    }
    return out_xor ^ gno69_splitmix64(((uint64_t)orig_idx << 8) | (uint64_t)st) ^ gno69_rotl64(rv, 13u);
}

static __attribute__((noinline)) void shard69_run_epoch(GnoShard69 *sh) {
    const GnoOp60 *ops = sh->ops;
    const uint32_t *orig_idx = sh->orig_idx;
    const uint32_t cnt = sh->op_cnt;
    const uint32_t mask = sh->mask;
    const int use_quad = (int)sh->use_quad;
    uint64_t ox = sh->out_xor;
    for (uint32_t i = 0u; i < cnt; i++) {
        uint32_t b0 = (uint32_t)gno69_splitmix64(ops[i].key) & mask;
        ox = shard69_exec_kv(sh, &ops[i], orig_idx[i], b0, use_quad, ox);
    }
    sh->out_xor = ox;
}

static void shard69_finalize_kv_hash(GnoShard69 *sh) {
    uint64_t kh = 0ULL;
    for (uint32_t b = 0u; b < sh->n_buckets; b++) {
        for (uint32_t sl = 0u; sl < 4u; sl++) {
            uint64_t k = sh->buckets[b].keys[sl];
            if (k != GNO_KEY_EMPTY && k != GNO_KEY_TOMB) {
                kh ^= gno69_splitmix64(k ^ gno69_rotl64(sh->buckets[b].vals[sl], 17u));
            }
        }
    }
    sh->kv_hash = kh;
}

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work[GNO69_MAX_SHARDS];
    pthread_cond_t  cv_done;
    pthread_t       threads[GNO69_MAX_SHARDS];
    uint32_t        n_threads;
    int             initialized;
    int             shutdown;
    uint64_t        worker_gen[GNO69_MAX_SHARDS];
    uint32_t        action;
    uint32_t        expected_done;
    uint32_t        done_count;
    GnoShard69     *shards;
} GnoPool69;

static GnoPool69 g_pool69 = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .initialized = 0,
    .shutdown = 0,
};

typedef struct { uint32_t tid; } WArg69;
static WArg69 g_wargs69[GNO69_MAX_SHARDS];

static void *gno69_worker(void *arg) {
    uint32_t tid = ((WArg69 *)arg)->tid;
    uint64_t seen = 0ULL;
    for (;;) {
        pthread_mutex_lock(&g_pool69.mu);
        while (!g_pool69.shutdown && g_pool69.worker_gen[tid] == seen) {
            pthread_cond_wait(&g_pool69.cv_work[tid], &g_pool69.mu);
        }
        if (g_pool69.shutdown) {
            pthread_mutex_unlock(&g_pool69.mu);
            return NULL;
        }
        seen = g_pool69.worker_gen[tid];
        uint32_t act = g_pool69.action;
        GnoShard69 *sh = &g_pool69.shards[tid];
        pthread_mutex_unlock(&g_pool69.mu);

        if (act == 1u && sh->op_cnt > 0u) shard69_run_epoch(sh);
        else if (act == 2u) shard69_finalize_kv_hash(sh);

        pthread_mutex_lock(&g_pool69.mu);
        g_pool69.done_count++;
        if (g_pool69.done_count >= g_pool69.expected_done) {
            pthread_cond_signal(&g_pool69.cv_done);
        }
        pthread_mutex_unlock(&g_pool69.mu);
    }
}

static void gno69_pool_ensure(uint32_t n_shards) {
    pthread_mutex_lock(&g_pool69.mu);
    if (!g_pool69.initialized && n_shards > 1u) {
        g_pool69.n_threads = GNO69_MAX_SHARDS - 1u;
        g_pool69.shutdown = 0;
        for (uint32_t i = 0u; i < GNO69_MAX_SHARDS; i++) {
            pthread_cond_init(&g_pool69.cv_work[i], NULL);
            g_pool69.worker_gen[i] = 0ULL;
        }
        for (uint32_t i = 0u; i < g_pool69.n_threads; i++) {
            g_wargs69[i].tid = i + 1u;
            pthread_create(&g_pool69.threads[i], NULL, gno69_worker, &g_wargs69[i]);
        }
        g_pool69.initialized = 1;
    }
    pthread_mutex_unlock(&g_pool69.mu);
}

void gno_v69_pool_shutdown(void) {
    pthread_mutex_lock(&g_pool69.mu);
    if (g_pool69.initialized) {
        g_pool69.shutdown = 1;
        for (uint32_t i = 1u; i <= g_pool69.n_threads; i++) {
            pthread_cond_signal(&g_pool69.cv_work[i]);
        }
        uint32_t nt = g_pool69.n_threads;
        pthread_mutex_unlock(&g_pool69.mu);
        for (uint32_t i = 0u; i < nt; i++) pthread_join(g_pool69.threads[i], NULL);
        pthread_mutex_lock(&g_pool69.mu);
        for (uint32_t i = 0u; i < GNO69_MAX_SHARDS; i++) {
            pthread_cond_destroy(&g_pool69.cv_work[i]);
        }
        g_pool69.initialized = 0;
        g_pool69.shutdown = 0;
    }
    pthread_mutex_unlock(&g_pool69.mu);
}

static void gno69_dispatch(GnoShard69 *shards, uint32_t n_shards, uint32_t act) {
    if (n_shards == 1u) {
        if (act == 1u && shards[0].op_cnt > 0u) shard69_run_epoch(&shards[0]);
        else if (act == 2u) shard69_finalize_kv_hash(&shards[0]);
        return;
    }
    pthread_mutex_lock(&g_pool69.mu);
    g_pool69.shards = shards;
    g_pool69.action = act;
    g_pool69.expected_done = n_shards - 1u;
    g_pool69.done_count = 0u;
    for (uint32_t s = 1u; s < n_shards; s++) {
        g_pool69.worker_gen[s]++;
        pthread_cond_signal(&g_pool69.cv_work[s]);
    }
    pthread_mutex_unlock(&g_pool69.mu);

    if (act == 1u && shards[0].op_cnt > 0u) shard69_run_epoch(&shards[0]);
    else if (act == 2u) shard69_finalize_kv_hash(&shards[0]);

    pthread_mutex_lock(&g_pool69.mu);
    while (g_pool69.done_count < g_pool69.expected_done) {
        pthread_cond_wait(&g_pool69.cv_done, &g_pool69.mu);
    }
    pthread_mutex_unlock(&g_pool69.mu);
}

int gno_v69_run_mig_epochs(
    const GnoMigEpoch69 *epochs,
    uint32_t n_epochs,
    uint32_t n_shards,
    uint32_t est_unique_keys,
    const GnoV61Config *bcfg,
    GnoV69Result *out
) {
    if (!epochs || n_epochs == 0u || !out || n_shards < 1u || n_shards > GNO69_MAX_SHARDS) {
        return -1;
    }

    uint32_t lf = (bcfg && bcfg->load_factor_pct >= 30u && bcfg->load_factor_pct <= 90u) ? bcfg->load_factor_pct : 70u;
    uint64_t needed_slots = ((uint64_t)(est_unique_keys ? est_unique_keys : 1024u) * 100ULL + lf - 1ULL) / lf;
    if (needed_slots < 64ULL) needed_slots = 64ULL;
    uint32_t total_buckets = (bcfg && bcfg->table_buckets >= 16u)
                                 ? gno69_next_pow2(bcfg->table_buckets)
                                 : gno69_next_pow2((uint32_t)((needed_slots + 3ULL) >> 2));
    uint32_t per_shard_buckets = total_buckets / n_shards;
    if (per_shard_buckets < 16u) per_shard_buckets = 16u;

    uint32_t probe_mode = bcfg ? bcfg->probe_mode : GNO_V60_PROBE_ADAPT;
    uint32_t pt = bcfg ? bcfg->promote_thresh : 16u;
    uint32_t use_quad = (probe_mode == GNO_V60_PROBE_QUAD) ||
                        (probe_mode == GNO_V60_PROBE_ADAPT && lf >= 70u && pt <= 16u);

    GnoShard69 shards[GNO69_MAX_SHARDS];
    memset(shards, 0, sizeof(shards));
    size_t shard_bytes = (size_t)per_shard_buckets * sizeof(GnoBucket64_69);
    for (uint32_t s = 0u; s < n_shards; s++) {
        shards[s].n_buckets = per_shard_buckets;
        shards[s].mask = per_shard_buckets - 1u;
        shards[s].use_quad = use_quad;
        if (posix_memalign((void **)&shards[s].buckets, 64, shard_bytes) != 0) return -1;
        memset(shards[s].buckets, 0, shard_bytes);
    }

    if (n_shards > 1u) gno69_pool_ensure(n_shards);

    double t_start = gno69_now_us();
    double mig_us = 0.0;
    uint32_t total_migs = 0u;
    uint32_t total_ops = 0u;

    for (uint32_t e = 0u; e < n_epochs; e++) {
        const GnoMigEpoch69 *ep = &epochs[e];
        if (ep->n_migrations > 0u && ep->migrations != NULL && n_shards > 1u) {
            double tm = gno69_now_us();
            for (uint32_t m = 0u; m < ep->n_migrations; m++) {
                const GnoMigEntry69 *me = &ep->migrations[m];
                if (me->src_shard < n_shards && me->dst_shard < n_shards && me->src_shard != me->dst_shard) {
                    uint64_t val = 0ULL;
                    if (shard69_extract_key(&shards[me->src_shard], me->key, &val)) {
                        shard69_insert_migrated(&shards[me->dst_shard], me->key, val);
                        total_migs++;
                    }
                }
            }
            mig_us += gno69_now_us() - tm;
        }
        uint32_t ep_ops = 0u;
        for (uint32_t s = 0u; s < n_shards; s++) {
            shards[s].ops = ep->shard_ops[s];
            shards[s].orig_idx = ep->shard_orig_idx[s];
            shards[s].op_cnt = ep->shard_counts[s];
            ep_ops += ep->shard_counts[s];
        }
        total_ops += ep_ops;
        if (ep_ops > 0u) gno69_dispatch(shards, n_shards, 1u);
    }

    gno69_dispatch(shards, n_shards, 2u);

    uint64_t kv_hash = 0ULL, out_xor = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        kv_hash ^= shards[s].kv_hash;
        out_xor ^= shards[s].out_xor;
    }

    double elapsed_us = gno69_now_us() - t_start;
    if (elapsed_us < 1e-6) elapsed_us = 1e-6;

    memset(out, 0, sizeof(*out));
    out->n_workers = n_shards;
    out->n_ops = total_ops;
    out->n_epochs = n_epochs;
    out->total_migrations = total_migs;
    out->elapsed_us = elapsed_us;
    out->migration_us = mig_us;
    out->m_ops_per_sec = (double)total_ops / elapsed_us;
    out->ns_per_op = (elapsed_us * 1000.0) / (double)(total_ops ? total_ops : 1u);
    out->kv_hash = kv_hash;
    out->out_xor = out_xor;
    out->final_uni_hash = gno69_splitmix64(kv_hash ^ gno69_rotl64(out_xor, 29u));

    for (uint32_t s = 0u; s < n_shards; s++) free(shards[s].buckets);
    return 0;
}
