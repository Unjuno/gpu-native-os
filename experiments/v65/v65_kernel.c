/* GPU-Native OS v6.5 Kernel (`GNO-ZEROSCATTER-65`):
 *   Zero-Scatter Per-Shard Submission Rings + Zero-Merge Associative XOR Output Digest.
 *   Compiles cleanly with:
 *     gcc -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fPIC -shared
 *     gcc -O1 -g -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v65.h"

#include <immintrin.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GNO_KEY_EMPTY    0ULL
#define GNO_KEY_TOMB     0xFFFFFFFFFFFFFFFFULL
#define GNO65_MAX_SHARDS 4u

static inline uint64_t gno65_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t gno65_rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

static inline double gno65_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t gno65_next_pow2(uint32_t v) {
    if (v <= 16u) return 16u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static inline __attribute__((always_inline)) unsigned gno65_match4_u64(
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

static inline __attribute__((always_inline)) uint32_t gno65_probe_next(
    uint32_t b0, uint32_t step, uint32_t mask, int use_quad
) {
    if (!use_quad) return (b0 + step) & mask;
    return (b0 + ((step * (step + 1u)) >> 1)) & mask;
}

typedef struct __attribute__((aligned(64))) {
    uint64_t keys[4];
    uint64_t vals[4];
} GnoBucket64_65;

typedef struct __attribute__((aligned(64))) {
    GnoBucket64_65 *buckets;
    uint8_t        *bucket_dirty;
    uint32_t       *dirty_list;
    uint32_t        dirty_list_len;
    uint32_t        n_buckets;
    uint32_t        mask;
    uint32_t        use_quad;
    uint32_t        eff_k;
    const GnoOp60  *ops;
    const uint32_t *orig_idx;
    uint32_t        op_cnt;
    uint64_t        out_xor;
    uint64_t        kv_hash;
} GnoShard65;

static inline __attribute__((always_inline)) void shard65_mark_dirty(
    GnoShard65 *sh, uint32_t b_idx, uint32_t s_idx
) {
    uint8_t prev = sh->bucket_dirty[b_idx];
    uint8_t bit  = (uint8_t)(1u << s_idx);
    if (__builtin_expect((prev & bit) == 0u, 0)) {
        if (prev == 0u) sh->dirty_list[sh->dirty_list_len++] = b_idx;
        sh->bucket_dirty[b_idx] = (uint8_t)(prev | bit);
    }
}

static inline __attribute__((always_inline)) uint64_t shard65_exec_kv(
    GnoShard65 *sh,
    const GnoOp60 *op,
    uint32_t orig_idx,
    uint32_t b0,
    int use_quad,
    int hot_slot0,
    uint64_t out_xor
) {
    const uint64_t key = op->key;
    const uint32_t mask = sh->mask;
    const uint32_t n_buckets = sh->n_buckets;
    GnoBucket64_65 *buckets = sh->buckets;
    const uint8_t opcode = op->opcode;

    if (hot_slot0) {
        GnoBucket64_65 *bk0 = &buckets[b0];
        if (__builtin_expect(bk0->keys[0] == key, 1)) {
            if (opcode == GNO_OP_PUT) {
                bk0->vals[0] = op->val;
                shard65_mark_dirty(sh, b0, 0u);
                return out_xor ^ gno65_splitmix64(((uint64_t)orig_idx << 8) | 1ULL);
            }
            if (opcode == GNO_OP_ADD) {
                uint64_t nv = bk0->vals[0] + op->val;
                bk0->vals[0] = nv;
                shard65_mark_dirty(sh, b0, 0u);
                return out_xor ^ gno65_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno65_rotl64(nv, 13u);
            }
            if (opcode == GNO_OP_GET) {
                return out_xor ^ gno65_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno65_rotl64(bk0->vals[0], 13u);
            }
            if (opcode == GNO_OP_CAS) {
                uint64_t cur = bk0->vals[0];
                if (cur == op->aux) {
                    bk0->vals[0] = op->val;
                    shard65_mark_dirty(sh, b0, 0u);
                    return out_xor ^ gno65_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno65_rotl64(cur, 13u);
                }
                return out_xor ^ gno65_splitmix64((uint64_t)orig_idx << 8) ^ gno65_rotl64(cur, 13u);
            }
            if (opcode == GNO_OP_DEL) {
                bk0->keys[0] = GNO_KEY_TOMB;
                bk0->vals[0] = 0ULL;
                shard65_mark_dirty(sh, b0, 0u);
                return out_xor ^ gno65_splitmix64(((uint64_t)orig_idx << 8) | 1ULL) ^ gno65_rotl64(1ULL, 13u);
            }
        }
    }

    uint8_t st = 0u;
    uint64_t rv = 0ULL;

    if (opcode == GNO_OP_GET) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno65_probe_next(b0, step, mask, use_quad);
            GnoBucket64_65 *bk = &buckets[b];
            unsigned m = gno65_match4_u64(bk->keys, key);
            if (m) { st = 1u; rv = bk->vals[(unsigned)__builtin_ctz(m)]; break; }
            if (gno65_match4_u64(bk->keys, GNO_KEY_EMPTY)) break;
        }
    } else if (opcode == GNO_OP_PUT || opcode == GNO_OP_ADD) {
        int have_tomb = 0, done = 0;
        uint32_t tomb_b = 0u, tomb_s = 0u;
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno65_probe_next(b0, step, mask, use_quad);
            GnoBucket64_65 *bk = &buckets[b];
            unsigned m = gno65_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                if (opcode == GNO_OP_PUT) {
                    bk->vals[s] = op->val; st = 1u; rv = 0ULL;
                } else {
                    uint64_t nv = bk->vals[s] + op->val;
                    bk->vals[s] = nv; st = 1u; rv = nv;
                }
                shard65_mark_dirty(sh, b, s);
                done = 1;
                break;
            }
            if (!have_tomb) {
                unsigned tm = gno65_match4_u64(bk->keys, GNO_KEY_TOMB);
                if (tm) { have_tomb = 1; tomb_b = b; tomb_s = (unsigned)__builtin_ctz(tm); }
            }
            unsigned em = gno65_match4_u64(bk->keys, GNO_KEY_EMPTY);
            if (em) {
                uint32_t ins_b = have_tomb ? tomb_b : b;
                uint32_t ins_s = have_tomb ? tomb_s : (unsigned)__builtin_ctz(em);
                buckets[ins_b].keys[ins_s] = key;
                buckets[ins_b].vals[ins_s] = op->val;
                shard65_mark_dirty(sh, ins_b, ins_s);
                st = 1u;
                rv = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
                done = 1;
                break;
            }
        }
        if (!done && have_tomb) {
            buckets[tomb_b].keys[tomb_s] = key;
            buckets[tomb_b].vals[tomb_s] = op->val;
            shard65_mark_dirty(sh, tomb_b, tomb_s);
            st = 1u;
            rv = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
        }
    } else if (opcode == GNO_OP_CAS) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno65_probe_next(b0, step, mask, use_quad);
            GnoBucket64_65 *bk = &buckets[b];
            unsigned m = gno65_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                uint64_t cur = bk->vals[s];
                if (cur == op->aux) {
                    bk->vals[s] = op->val;
                    shard65_mark_dirty(sh, b, s);
                    st = 1u; rv = cur;
                } else {
                    st = 0u; rv = cur;
                }
                break;
            }
            if (gno65_match4_u64(bk->keys, GNO_KEY_EMPTY)) break;
        }
    } else if (opcode == GNO_OP_DEL) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno65_probe_next(b0, step, mask, use_quad);
            GnoBucket64_65 *bk = &buckets[b];
            unsigned m = gno65_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                bk->keys[s] = GNO_KEY_TOMB;
                bk->vals[s] = 0ULL;
                shard65_mark_dirty(sh, b, s);
                st = 1u; rv = 1ULL;
                break;
            }
            if (gno65_match4_u64(bk->keys, GNO_KEY_EMPTY)) break;
        }
    }

    return out_xor ^ gno65_splitmix64(((uint64_t)orig_idx << 8) | (uint64_t)st) ^ gno65_rotl64(rv, 13u);
}

static __attribute__((noinline)) void shard65_execute_direct(GnoShard65 *sh) {
    const GnoOp60 *ops = sh->ops;
    const uint32_t *orig_idx = sh->orig_idx;
    const uint32_t cnt = sh->op_cnt;
    const uint32_t mask = sh->mask;
    const uint32_t K = sh->eff_k;
    const int use_quad = (int)sh->use_quad;
    GnoBucket64_65 *buckets = sh->buckets;
    uint64_t ox = 0ULL;

    if (K <= 1u || cnt < K) {
        if (use_quad) {
            for (uint32_t i = 0u; i < cnt; i++) {
                uint32_t b0 = (uint32_t)gno65_splitmix64(ops[i].key) & mask;
                ox = shard65_exec_kv(sh, &ops[i], orig_idx[i], b0, 1, 1, ox);
            }
        } else {
            for (uint32_t i = 0u; i < cnt; i++) {
                uint32_t b0 = (uint32_t)gno65_splitmix64(ops[i].key) & mask;
                ox = shard65_exec_kv(sh, &ops[i], orig_idx[i], b0, 0, 1, ox);
            }
        }
    } else {
        uint32_t pf_k = (K > 16u) ? 16u : K;
        uint32_t cur_b0[16], nxt_b0[16];
        for (uint32_t i = 0u; i < pf_k && i < cnt; i++) {
            uint32_t b = (uint32_t)gno65_splitmix64(ops[i].key) & mask;
            cur_b0[i] = b;
            _mm_prefetch((const char *)&buckets[b], _MM_HINT_T0);
        }
        for (uint32_t base = 0u; base < cnt; base += pf_k) {
            uint32_t c = (base + pf_k <= cnt) ? pf_k : (cnt - base);
            uint32_t nb = base + pf_k;
            uint32_t nc = 0u;
            if (nb < cnt) {
                nc = (nb + pf_k <= cnt) ? pf_k : (cnt - nb);
                for (uint32_t i = 0u; i < nc; i++) {
                    uint32_t b = (uint32_t)gno65_splitmix64(ops[nb + i].key) & mask;
                    nxt_b0[i] = b;
                    _mm_prefetch((const char *)&buckets[b], _MM_HINT_T0);
                }
            }
            if (use_quad) {
                for (uint32_t j = 0u; j < c; j++) {
                    uint32_t pos = base + j;
                    ox = shard65_exec_kv(sh, &ops[pos], orig_idx[pos], cur_b0[j], 1, 0, ox);
                }
            } else {
                for (uint32_t j = 0u; j < c; j++) {
                    uint32_t pos = base + j;
                    ox = shard65_exec_kv(sh, &ops[pos], orig_idx[pos], cur_b0[j], 0, 0, ox);
                }
            }
            for (uint32_t i = 0u; i < nc; i++) cur_b0[i] = nxt_b0[i];
        }
    }

    uint64_t kh = 0ULL;
    for (uint32_t b = 0u; b < sh->n_buckets; b++) {
        for (uint32_t sl = 0u; sl < 4u; sl++) {
            uint64_t k = buckets[b].keys[sl];
            if (k != GNO_KEY_EMPTY && k != GNO_KEY_TOMB) {
                kh ^= gno65_splitmix64(k ^ gno65_rotl64(buckets[b].vals[sl], 17u));
            }
        }
    }
    sh->out_xor = ox;
    sh->kv_hash = kh;
}

/* Persistent Worker Pool */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[GNO65_MAX_SHARDS];
    uint32_t        n_threads;
    int             initialized;
    int             shutdown;
    uint64_t        job_gen;
    uint32_t        active_shards;
    uint32_t        done_count;
    GnoShard65     *shards;
} GnoPool65;

static GnoPool65 g_pool65 = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
    .initialized = 0,
    .shutdown = 0,
};

typedef struct { uint32_t tid; } WArg65;
static WArg65 g_wargs65[GNO65_MAX_SHARDS];

static void *gno65_worker(void *arg) {
    uint32_t tid = ((WArg65 *)arg)->tid;
    uint64_t seen = 0ULL;
    for (;;) {
        pthread_mutex_lock(&g_pool65.mu);
        while (!g_pool65.shutdown && g_pool65.job_gen == seen) {
            pthread_cond_wait(&g_pool65.cv_work, &g_pool65.mu);
        }
        if (g_pool65.shutdown) {
            pthread_mutex_unlock(&g_pool65.mu);
            return NULL;
        }
        seen = g_pool65.job_gen;
        uint32_t active = g_pool65.active_shards;
        GnoShard65 *sh = &g_pool65.shards[tid];
        pthread_mutex_unlock(&g_pool65.mu);

        if (tid < active && sh->op_cnt > 0u) {
            shard65_execute_direct(sh);
        }

        pthread_mutex_lock(&g_pool65.mu);
        g_pool65.done_count++;
        if (g_pool65.done_count >= g_pool65.n_threads) {
            pthread_cond_signal(&g_pool65.cv_done);
        }
        pthread_mutex_unlock(&g_pool65.mu);
    }
}

static void gno65_pool_ensure(uint32_t n_shards) {
    pthread_mutex_lock(&g_pool65.mu);
    if (!g_pool65.initialized && n_shards > 1u) {
        g_pool65.n_threads = GNO65_MAX_SHARDS - 1u;
        g_pool65.shutdown = 0;
        g_pool65.job_gen = 0ULL;
        for (uint32_t i = 0u; i < g_pool65.n_threads; i++) {
            g_wargs65[i].tid = i + 1u;
            pthread_create(&g_pool65.threads[i], NULL, gno65_worker, &g_wargs65[i]);
        }
        g_pool65.initialized = 1;
    }
    pthread_mutex_unlock(&g_pool65.mu);
}

void gno_v65_pool_shutdown(void) {
    pthread_mutex_lock(&g_pool65.mu);
    if (g_pool65.initialized) {
        g_pool65.shutdown = 1;
        pthread_cond_broadcast(&g_pool65.cv_work);
        uint32_t nt = g_pool65.n_threads;
        pthread_mutex_unlock(&g_pool65.mu);
        for (uint32_t i = 0u; i < nt; i++) pthread_join(g_pool65.threads[i], NULL);
        pthread_mutex_lock(&g_pool65.mu);
        g_pool65.initialized = 0;
        g_pool65.shutdown = 0;
    }
    pthread_mutex_unlock(&g_pool65.mu);
}

static uint32_t gno65_estimate_unique_pct(const GnoOp60 *ops, uint32_t n_ops, uint32_t mask) {
    uint64_t bloom[8] = {0};
    uint32_t sampled = 0u, unique = 0u;
    uint32_t start = (n_ops > 1024u) ? (n_ops / 3u) : 0u;
    for (uint32_t i = start; i < n_ops && sampled < 256u; i++) {
        uint32_t b = (uint32_t)gno65_splitmix64(ops[i].key) & mask;
        uint32_t idx = (b ^ (b >> 9)) & 511u;
        uint64_t bit = 1ULL << (idx & 63u);
        if (!(bloom[idx >> 6] & bit)) { bloom[idx >> 6] |= bit; unique++; }
        sampled++;
    }
    return sampled ? ((unique * 100u) / sampled) : 0u;
}

int gno_v65_run_presharded(
    const GnoOp60 *const *shard_ops,
    const uint32_t *const *shard_orig_idx,
    const uint32_t *shard_counts,
    uint32_t n_shards,
    uint32_t est_unique_keys,
    const GnoV65Config *cfg,
    GnoV65Result *out
) {
    if (!shard_ops || !shard_orig_idx || !shard_counts || !out || n_shards < 1u || n_shards > GNO65_MAX_SHARDS) {
        return -1;
    }

    const GnoV61Config *bcfg = cfg ? &cfg->base : NULL;
    uint32_t lf = (bcfg && bcfg->load_factor_pct >= 30u && bcfg->load_factor_pct <= 90u) ? bcfg->load_factor_pct : 70u;
    uint64_t needed_slots = ((uint64_t)(est_unique_keys ? est_unique_keys : 1024u) * 100ULL + lf - 1ULL) / lf;
    if (needed_slots < 64ULL) needed_slots = 64ULL;
    uint32_t total_buckets = (bcfg && bcfg->table_buckets >= 16u)
                                 ? gno65_next_pow2(bcfg->table_buckets)
                                 : gno65_next_pow2((uint32_t)((needed_slots + 3ULL) >> 2));
    uint32_t per_shard_buckets = total_buckets / n_shards;
    if (per_shard_buckets < 16u) per_shard_buckets = 16u;

    uint32_t probe_mode = bcfg ? bcfg->probe_mode : GNO_V60_PROBE_ADAPT;
    uint32_t pt = bcfg ? bcfg->promote_thresh : 16u;
    uint32_t use_quad = (probe_mode == GNO_V60_PROBE_QUAD) ||
                        (probe_mode == GNO_V60_PROBE_ADAPT && lf >= 70u && pt <= 16u);

    GnoShard65 shards[GNO65_MAX_SHARDS];
    memset(shards, 0, sizeof(shards));
    size_t shard_bytes = (size_t)per_shard_buckets * sizeof(GnoBucket64_65);
    uint32_t total_ops = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) {
        shards[s].n_buckets = per_shard_buckets;
        shards[s].mask = per_shard_buckets - 1u;
        shards[s].use_quad = use_quad;
        shards[s].ops = shard_ops[s];
        shards[s].orig_idx = shard_orig_idx[s];
        shards[s].op_cnt = shard_counts[s];
        total_ops += shard_counts[s];
        if (posix_memalign((void **)&shards[s].buckets, 64, shard_bytes) != 0) return -1;
        memset(shards[s].buckets, 0, shard_bytes);
        shards[s].bucket_dirty = (uint8_t *)calloc(per_shard_buckets, sizeof(uint8_t));
        shards[s].dirty_list = (uint32_t *)malloc((size_t)per_shard_buckets * sizeof(uint32_t));
    }

    if (n_shards > 1u) gno65_pool_ensure(n_shards);

    double t_start = gno65_now_us();

    uint32_t req_k = (bcfg && bcfg->prefetch_k >= 1u) ? bcfg->prefetch_k : 8u;
    uint32_t l2_gate_kb = bcfg ? bcfg->l2_gate_kb : 1024u;
    uint32_t reuse_thresh = bcfg ? bcfg->reuse_thresh_pct : 65u;
    uint32_t unique_pct = gno65_estimate_unique_pct(shard_ops[0], shard_counts[0], per_shard_buckets - 1u);
    size_t total_table_bytes = (size_t)total_buckets * sizeof(GnoBucket64_65);
    uint32_t eff_k = (req_k > 1u && total_table_bytes >= (size_t)l2_gate_kb * 1024u && unique_pct >= reuse_thresh) ? req_k : 1u;
    for (uint32_t s = 0u; s < n_shards; s++) shards[s].eff_k = eff_k;

    if (n_shards == 1u) {
        shard65_execute_direct(&shards[0]);
    } else {
        pthread_mutex_lock(&g_pool65.mu);
        g_pool65.shards = shards;
        g_pool65.active_shards = n_shards;
        g_pool65.done_count = 0u;
        g_pool65.job_gen++;
        pthread_cond_broadcast(&g_pool65.cv_work);
        pthread_mutex_unlock(&g_pool65.mu);

        if (shards[0].op_cnt > 0u) shard65_execute_direct(&shards[0]);

        pthread_mutex_lock(&g_pool65.mu);
        while (g_pool65.done_count < g_pool65.n_threads) {
            pthread_cond_wait(&g_pool65.cv_done, &g_pool65.mu);
        }
        pthread_mutex_unlock(&g_pool65.mu);
    }

    /* Zero-Merge O(S) associative XOR reduction */
    uint64_t kv_hash = 0ULL, out_xor = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        kv_hash ^= shards[s].kv_hash;
        out_xor ^= shards[s].out_xor;
    }

    double elapsed_us = gno65_now_us() - t_start;
    if (elapsed_us < 1e-6) elapsed_us = 1e-6;

    memset(out, 0, sizeof(*out));
    out->n_workers = n_shards;
    out->n_ops = total_ops;
    out->prefetch_k_used = eff_k;
    out->sampled_unique_pct = unique_pct;
    out->elapsed_us = elapsed_us;
    out->m_ops_per_sec = (double)total_ops / elapsed_us;
    out->ns_per_op = (elapsed_us * 1000.0) / (double)(total_ops ? total_ops : 1u);
    out->kv_hash = kv_hash;
    out->out_xor = out_xor;
    out->final_xor_hash = gno65_splitmix64(kv_hash ^ gno65_rotl64(out_xor, 29u));

    for (uint32_t s = 0u; s < n_shards; s++) {
        free(shards[s].buckets);
        free(shards[s].bucket_dirty);
        free(shards[s].dirty_list);
    }
    return 0;
}
