/* GPU-Native OS v6.2 Kernel (`GNO-DUAL-PATH`):
 *   - Hot Path (`K=1`): Slot-0 speculative check, zero per-op telemetry stores,
 *     deferred 4-bit slot dirty-mask + flat `dirty_list`, always-inlined specialized loop.
 *   - Cold Path (`K=4/8/16`): Pure AVX2 4-way SIMD match (ZERO Slot-0 misprediction
 *     branch on miss-heavy `read_heavy_kv` & `massive_sparse`), lookahead `_mm_prefetch(T0)`.
 *   - Online 64B L1 bloom-filter locality gate automatically dispatches Hot vs Cold path.
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v62.h"

#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define GNO_KEY_EMPTY   0ULL
#define GNO_KEY_TOMB    0xFFFFFFFFFFFFFFFFULL
#define GNO_FNV_BASIS   0xCBF29CE484222325ULL
#define GNO_FNV_PRIME   0x100000001B3ULL

static inline uint64_t gno62_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t gno62_rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

static inline uint64_t gno62_fnv1a_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= GNO_FNV_PRIME;
    return h;
}

static inline double gno62_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t gno62_next_pow2(uint32_t v) {
    if (v <= 16u) return 16u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static uint32_t gno62_choose_buckets(uint32_t est_unique, const GnoV61Config *cfg) {
    if (cfg && cfg->table_buckets >= 16u) {
        return gno62_next_pow2(cfg->table_buckets);
    }
    uint32_t lf = (cfg && cfg->load_factor_pct >= 30u && cfg->load_factor_pct <= 90u)
                      ? cfg->load_factor_pct
                      : 70u;
    uint64_t needed_slots = ((uint64_t)(est_unique ? est_unique : 1024u) * 100ULL + lf - 1ULL) / lf;
    if (needed_slots < 64ULL) needed_slots = 64ULL;
    uint32_t buckets = (uint32_t)((needed_slots + 3ULL) >> 2);
    return gno62_next_pow2(buckets < 16u ? 16u : buckets);
}

typedef struct __attribute__((aligned(64))) {
    uint64_t keys[4];
    uint64_t vals[4];
} GnoBucket64_62;

_Static_assert(sizeof(GnoBucket64_62) == 64, "GnoBucket64_62 must be 64B");

#define UNDO62_KV        0u
#define UNDO62_IPC_PUSH  1u
#define UNDO62_IPC_DROP  2u

typedef struct {
    uint8_t  kind;
    uint8_t  slot_idx;
    uint16_t dst_asid;
    uint32_t bucket_idx;
    uint64_t old_key;
    uint64_t old_val;
} GnoUndoRec62;

typedef struct {
    uint32_t len;
    uint32_t drops;
    uint64_t items[GNO_V60_IPC_CAP];
} GnoIpcRing62;

typedef struct {
    GnoBucket64_62 *buckets;
    GnoBucket64_62 *snap_buckets;
    uint8_t        *bucket_dirty;
    uint32_t       *dirty_list;
    uint32_t        dirty_list_len;
    uint32_t        dirty_list_peak;
    uint32_t        n_buckets;
    uint32_t        mask;
    uint32_t        use_quad;

    GnoIpcRing62   *ipc;
    GnoIpcRing62   *snap_ipc;

    GnoUndoRec62   *undo_buf;
    uint32_t        undo_cap;
    uint32_t        undo_len;
    int             in_tx;

    uint64_t dirty_slots_flushed;
    uint64_t last_ckpt_dirty_slots;
    uint64_t tombstones_reclaimed;
    uint64_t cas_ok;
    uint64_t cas_fail;
    uint64_t tx_commits;
    uint64_t tx_aborts;
    uint64_t ipc_pushed;
    uint64_t ipc_dropped;
    uint64_t prefetch_batches;
    uint64_t snapshots_taken;
    uint64_t recoveries_done;
} GnoRuntime62;

static inline __attribute__((always_inline)) void gno62_mark_dirty(
    GnoRuntime62 *rt, uint32_t b_idx, uint32_t s_idx
) {
    uint8_t prev = rt->bucket_dirty[b_idx];
    uint8_t bit  = (uint8_t)(1u << s_idx);
    if (__builtin_expect((prev & bit) == 0u, 0)) {
        if (prev == 0u) {
            rt->dirty_list[rt->dirty_list_len++] = b_idx;
            if (rt->dirty_list_len > rt->dirty_list_peak) {
                rt->dirty_list_peak = rt->dirty_list_len;
            }
        }
        rt->bucket_dirty[b_idx] = (uint8_t)(prev | bit);
    }
}

static inline void gno62_push_undo(GnoRuntime62 *rt, GnoUndoRec62 rec) {
    if (!rt->in_tx) return;
    if (__builtin_expect(rt->undo_len >= rt->undo_cap, 0)) {
        uint32_t new_cap = rt->undo_cap ? rt->undo_cap * 2u : 1024u;
        GnoUndoRec62 *nb = (GnoUndoRec62 *)realloc(rt->undo_buf, (size_t)new_cap * sizeof(GnoUndoRec62));
        if (!nb) return;
        rt->undo_buf = nb;
        rt->undo_cap = new_cap;
    }
    rt->undo_buf[rt->undo_len++] = rec;
}

static inline __attribute__((always_inline)) unsigned gno62_match4_u64(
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

static inline __attribute__((always_inline)) uint32_t gno62_probe_next(
    uint32_t b0, uint32_t step, uint32_t mask, int use_quad
) {
    if (!use_quad) return (b0 + step) & mask;
    return (b0 + ((step * (step + 1u)) >> 1)) & mask;
}

static inline void gno62_tx_abort_internal(GnoRuntime62 *rt) {
    if (!rt->in_tx) return;
    while (rt->undo_len > 0u) {
        GnoUndoRec62 r = rt->undo_buf[--rt->undo_len];
        if (r.kind == UNDO62_KV) {
            rt->buckets[r.bucket_idx].keys[r.slot_idx] = r.old_key;
            rt->buckets[r.bucket_idx].vals[r.slot_idx] = r.old_val;
            gno62_mark_dirty(rt, r.bucket_idx, r.slot_idx);
        } else if (r.kind == UNDO62_IPC_PUSH) {
            if (rt->ipc[r.dst_asid].len > 0u) rt->ipc[r.dst_asid].len--;
        } else if (r.kind == UNDO62_IPC_DROP) {
            if (rt->ipc[r.dst_asid].drops > 0u) rt->ipc[r.dst_asid].drops--;
        }
    }
    rt->in_tx = 0;
}

static void gno62_snapshot_internal(GnoRuntime62 *rt) {
    if (rt->in_tx) gno62_tx_abort_internal(rt);
    uint64_t flushed = 0ULL;
    const uint32_t n_dirty = rt->dirty_list_len;
    for (uint32_t i = 0u; i < n_dirty; i++) {
        uint32_t b = rt->dirty_list[i];
        uint8_t m = rt->bucket_dirty[b];
        rt->bucket_dirty[b] = 0u;
        while (m) {
            unsigned s = (unsigned)__builtin_ctz((unsigned)m);
            m &= (uint8_t)(m - 1u);
            rt->snap_buckets[b].keys[s] = rt->buckets[b].keys[s];
            rt->snap_buckets[b].vals[s] = rt->buckets[b].vals[s];
            flushed++;
        }
    }
    rt->dirty_list_len = 0u;
    for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
        rt->snap_ipc[a].len = rt->ipc[a].len;
        rt->snap_ipc[a].drops = rt->ipc[a].drops;
        if (rt->ipc[a].len > 0u) {
            memcpy(rt->snap_ipc[a].items, rt->ipc[a].items, (size_t)rt->ipc[a].len * sizeof(uint64_t));
        }
    }
    rt->last_ckpt_dirty_slots = flushed;
    rt->dirty_slots_flushed += flushed;
    rt->snapshots_taken++;
}

static void gno62_recover_internal(GnoRuntime62 *rt) {
    rt->undo_len = 0u;
    rt->in_tx = 0;
    const uint32_t n_dirty = rt->dirty_list_len;
    for (uint32_t i = 0u; i < n_dirty; i++) {
        uint32_t b = rt->dirty_list[i];
        uint8_t m = rt->bucket_dirty[b];
        rt->bucket_dirty[b] = 0u;
        while (m) {
            unsigned s = (unsigned)__builtin_ctz((unsigned)m);
            m &= (uint8_t)(m - 1u);
            rt->buckets[b].keys[s] = rt->snap_buckets[b].keys[s];
            rt->buckets[b].vals[s] = rt->snap_buckets[b].vals[s];
        }
    }
    rt->dirty_list_len = 0u;
    for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
        rt->ipc[a].len = rt->snap_ipc[a].len;
        rt->ipc[a].drops = rt->snap_ipc[a].drops;
        if (rt->snap_ipc[a].len > 0u) {
            memcpy(rt->ipc[a].items, rt->snap_ipc[a].items, (size_t)rt->snap_ipc[a].len * sizeof(uint64_t));
        }
    }
    rt->recoveries_done++;
}

static inline __attribute__((always_inline)) void gno62_exec_kv_core(
    GnoRuntime62 *rt,
    const GnoOp60 *op,
    uint32_t b0,
    int use_quad,
    int hot_slot0,
    uint8_t *status_out,
    uint64_t *ret_out
) {
    const uint64_t key = op->key;
    const uint32_t mask = rt->mask;
    const uint32_t n_buckets = rt->n_buckets;
    GnoBucket64_62 *buckets = rt->buckets;
    const uint8_t opcode = op->opcode;

    if (hot_slot0) {
        GnoBucket64_62 *bk0 = &buckets[b0];
        if (__builtin_expect(bk0->keys[0] == key, 1)) {
            switch (opcode) {
                case GNO_OP_PUT:
                    if (__builtin_expect(rt->in_tx, 0)) {
                        gno62_push_undo(rt, (GnoUndoRec62){UNDO62_KV, 0u, 0u, b0, key, bk0->vals[0]});
                    }
                    bk0->vals[0] = op->val;
                    gno62_mark_dirty(rt, b0, 0u);
                    *status_out = 1u;
                    *ret_out = 0ULL;
                    return;
                case GNO_OP_ADD: {
                    uint64_t old_v = bk0->vals[0];
                    if (__builtin_expect(rt->in_tx, 0)) {
                        gno62_push_undo(rt, (GnoUndoRec62){UNDO62_KV, 0u, 0u, b0, key, old_v});
                    }
                    uint64_t nv = old_v + op->val;
                    bk0->vals[0] = nv;
                    gno62_mark_dirty(rt, b0, 0u);
                    *status_out = 1u;
                    *ret_out = nv;
                    return;
                }
                case GNO_OP_GET:
                    *status_out = 1u;
                    *ret_out = bk0->vals[0];
                    return;
                case GNO_OP_CAS: {
                    uint64_t cur = bk0->vals[0];
                    if (cur == op->aux) {
                        if (__builtin_expect(rt->in_tx, 0)) {
                            gno62_push_undo(rt, (GnoUndoRec62){UNDO62_KV, 0u, 0u, b0, key, cur});
                        }
                        bk0->vals[0] = op->val;
                        gno62_mark_dirty(rt, b0, 0u);
                        rt->cas_ok++;
                        *status_out = 1u;
                        *ret_out = cur;
                    } else {
                        rt->cas_fail++;
                        *status_out = 0u;
                        *ret_out = cur;
                    }
                    return;
                }
                case GNO_OP_DEL:
                    if (__builtin_expect(rt->in_tx, 0)) {
                        gno62_push_undo(rt, (GnoUndoRec62){UNDO62_KV, 0u, 0u, b0, key, bk0->vals[0]});
                    }
                    bk0->keys[0] = GNO_KEY_TOMB;
                    bk0->vals[0] = 0ULL;
                    gno62_mark_dirty(rt, b0, 0u);
                    *status_out = 1u;
                    *ret_out = 1ULL;
                    return;
                default:
                    break;
            }
        }
    }

    if (opcode == GNO_OP_GET) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno62_probe_next(b0, step, mask, use_quad);
            GnoBucket64_62 *bk = &buckets[b];
            unsigned m = gno62_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                *status_out = 1u;
                *ret_out = bk->vals[s];
                return;
            }
            if (gno62_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                *status_out = 0u;
                *ret_out = 0ULL;
                return;
            }
        }
        *status_out = 0u;
        *ret_out = 0ULL;
        return;
    }

    if (opcode == GNO_OP_PUT || opcode == GNO_OP_ADD) {
        int have_tomb = 0;
        uint32_t tomb_b = 0u, tomb_s = 0u;
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno62_probe_next(b0, step, mask, use_quad);
            GnoBucket64_62 *bk = &buckets[b];
            unsigned m = gno62_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                uint64_t old_v = bk->vals[s];
                if (__builtin_expect(rt->in_tx, 0)) {
                    gno62_push_undo(rt, (GnoUndoRec62){UNDO62_KV, (uint8_t)s, 0u, b, key, old_v});
                }
                if (opcode == GNO_OP_PUT) {
                    bk->vals[s] = op->val;
                    *status_out = 1u;
                    *ret_out = 0ULL;
                } else {
                    uint64_t nv = old_v + op->val;
                    bk->vals[s] = nv;
                    *status_out = 1u;
                    *ret_out = nv;
                }
                gno62_mark_dirty(rt, b, s);
                return;
            }
            if (!have_tomb) {
                unsigned tm = gno62_match4_u64(bk->keys, GNO_KEY_TOMB);
                if (tm) {
                    have_tomb = 1;
                    tomb_b = b;
                    tomb_s = (unsigned)__builtin_ctz(tm);
                }
            }
            unsigned em = gno62_match4_u64(bk->keys, GNO_KEY_EMPTY);
            if (em) {
                uint32_t ins_b, ins_s;
                uint64_t prev_k;
                if (have_tomb) {
                    ins_b = tomb_b;
                    ins_s = tomb_s;
                    prev_k = GNO_KEY_TOMB;
                    rt->tombstones_reclaimed++;
                } else {
                    ins_b = b;
                    ins_s = (unsigned)__builtin_ctz(em);
                    prev_k = GNO_KEY_EMPTY;
                }
                if (__builtin_expect(rt->in_tx, 0)) {
                    gno62_push_undo(rt, (GnoUndoRec62){UNDO62_KV, (uint8_t)ins_s, 0u, ins_b, prev_k, 0ULL});
                }
                buckets[ins_b].keys[ins_s] = key;
                buckets[ins_b].vals[ins_s] = op->val;
                gno62_mark_dirty(rt, ins_b, ins_s);
                *status_out = 1u;
                *ret_out = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
                return;
            }
        }
        if (have_tomb) {
            if (__builtin_expect(rt->in_tx, 0)) {
                gno62_push_undo(rt, (GnoUndoRec62){UNDO62_KV, (uint8_t)tomb_s, 0u, tomb_b, GNO_KEY_TOMB, 0ULL});
            }
            buckets[tomb_b].keys[tomb_s] = key;
            buckets[tomb_b].vals[tomb_s] = op->val;
            gno62_mark_dirty(rt, tomb_b, tomb_s);
            rt->tombstones_reclaimed++;
            *status_out = 1u;
            *ret_out = (opcode == GNO_OP_PUT) ? 0ULL : op->val;
            return;
        }
        *status_out = 0u;
        *ret_out = 0ULL;
        return;
    }

    if (opcode == GNO_OP_CAS) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno62_probe_next(b0, step, mask, use_quad);
            GnoBucket64_62 *bk = &buckets[b];
            unsigned m = gno62_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                uint64_t cur = bk->vals[s];
                if (cur == op->aux) {
                    if (__builtin_expect(rt->in_tx, 0)) {
                        gno62_push_undo(rt, (GnoUndoRec62){UNDO62_KV, (uint8_t)s, 0u, b, key, cur});
                    }
                    bk->vals[s] = op->val;
                    gno62_mark_dirty(rt, b, s);
                    rt->cas_ok++;
                    *status_out = 1u;
                    *ret_out = cur;
                } else {
                    rt->cas_fail++;
                    *status_out = 0u;
                    *ret_out = cur;
                }
                return;
            }
            if (gno62_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                rt->cas_fail++;
                *status_out = 0u;
                *ret_out = 0ULL;
                return;
            }
        }
        rt->cas_fail++;
        *status_out = 0u;
        *ret_out = 0ULL;
        return;
    }

    if (opcode == GNO_OP_DEL) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno62_probe_next(b0, step, mask, use_quad);
            GnoBucket64_62 *bk = &buckets[b];
            unsigned m = gno62_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                if (__builtin_expect(rt->in_tx, 0)) {
                    gno62_push_undo(rt, (GnoUndoRec62){UNDO62_KV, (uint8_t)s, 0u, b, key, bk->vals[s]});
                }
                bk->keys[s] = GNO_KEY_TOMB;
                bk->vals[s] = 0ULL;
                gno62_mark_dirty(rt, b, s);
                *status_out = 1u;
                *ret_out = 1ULL;
                return;
            }
            if (gno62_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                *status_out = 0u;
                *ret_out = 0ULL;
                return;
            }
        }
        *status_out = 0u;
        *ret_out = 0ULL;
        return;
    }
    *status_out = 0u;
    *ret_out = 0ULL;
}

static uint32_t gno62_estimate_unique_pct(const GnoOp60 *ops, uint32_t n_ops, uint32_t mask) {
    uint64_t bloom[8] = {0};
    uint32_t sampled = 0u, unique = 0u;
    uint32_t start = (n_ops > 1024u) ? (n_ops / 3u) : 0u;
    for (uint32_t i = start; i < n_ops && sampled < 256u; i++) {
        if (ops[i].opcode > GNO_OP_DEL) continue;
        uint32_t b = (uint32_t)gno62_splitmix64(ops[i].key) & mask;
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

static __attribute__((noinline)) uint64_t gno62_run_hot_k1(
    GnoRuntime62 *rt, const GnoOp60 *ops, uint32_t start_idx, uint32_t run_len, int use_quad, uint64_t out_hash
) {
    const uint32_t mask = rt->mask;
    if (use_quad) {
        for (uint32_t j = 0u; j < run_len; j++) {
            uint32_t idx = start_idx + j;
            const GnoOp60 *op = &ops[idx];
            uint32_t b0 = (uint32_t)gno62_splitmix64(op->key) & mask;
            uint8_t st = 0u;
            uint64_t rv = 0ULL;
            gno62_exec_kv_core(rt, op, b0, 1, 1, &st, &rv);
            out_hash = gno62_fnv1a_u64(out_hash, ((uint64_t)idx << 8) | (uint64_t)st);
            out_hash = gno62_fnv1a_u64(out_hash, rv);
        }
    } else {
        for (uint32_t j = 0u; j < run_len; j++) {
            uint32_t idx = start_idx + j;
            const GnoOp60 *op = &ops[idx];
            uint32_t b0 = (uint32_t)gno62_splitmix64(op->key) & mask;
            uint8_t st = 0u;
            uint64_t rv = 0ULL;
            gno62_exec_kv_core(rt, op, b0, 0, 1, &st, &rv);
            out_hash = gno62_fnv1a_u64(out_hash, ((uint64_t)idx << 8) | (uint64_t)st);
            out_hash = gno62_fnv1a_u64(out_hash, rv);
        }
    }
    return out_hash;
}

static __attribute__((noinline)) uint64_t gno62_run_cold_pipe(
    GnoRuntime62 *rt, const GnoOp60 *ops, uint32_t start_idx, uint32_t run_len,
    uint32_t K, int use_quad, uint64_t out_hash
) {
    const uint32_t mask = rt->mask;
    GnoBucket64_62 *buckets = rt->buckets;
    if (K > 16u) K = 16u;
    uint32_t cur_b0[16];
    uint32_t nxt_b0[16];

    uint32_t first_cnt = (run_len < K) ? run_len : K;
    for (uint32_t i = 0u; i < first_cnt; i++) {
        uint32_t b = (uint32_t)gno62_splitmix64(ops[start_idx + i].key) & mask;
        cur_b0[i] = b;
        _mm_prefetch((const char *)&buckets[b], _MM_HINT_T0);
    }

    for (uint32_t base = 0u; base < run_len; base += K) {
        uint32_t cnt = (base + K <= run_len) ? K : (run_len - base);
        uint32_t nxt_base = base + K;
        uint32_t nxt_cnt = 0u;
        if (nxt_base < run_len) {
            nxt_cnt = (nxt_base + K <= run_len) ? K : (run_len - nxt_base);
            for (uint32_t i = 0u; i < nxt_cnt; i++) {
                uint32_t b = (uint32_t)gno62_splitmix64(ops[start_idx + nxt_base + i].key) & mask;
                nxt_b0[i] = b;
                _mm_prefetch((const char *)&buckets[b], _MM_HINT_T0);
            }
        }
        rt->prefetch_batches++;

        if (use_quad) {
            for (uint32_t j = 0u; j < cnt; j++) {
                uint32_t idx = start_idx + base + j;
                uint8_t st = 0u;
                uint64_t rv = 0ULL;
                gno62_exec_kv_core(rt, &ops[idx], cur_b0[j], 1, 0, &st, &rv);
                out_hash = gno62_fnv1a_u64(out_hash, ((uint64_t)idx << 8) | (uint64_t)st);
                out_hash = gno62_fnv1a_u64(out_hash, rv);
            }
        } else {
            for (uint32_t j = 0u; j < cnt; j++) {
                uint32_t idx = start_idx + base + j;
                uint8_t st = 0u;
                uint64_t rv = 0ULL;
                gno62_exec_kv_core(rt, &ops[idx], cur_b0[j], 0, 0, &st, &rv);
                out_hash = gno62_fnv1a_u64(out_hash, ((uint64_t)idx << 8) | (uint64_t)st);
                out_hash = gno62_fnv1a_u64(out_hash, rv);
            }
        }

        for (uint32_t i = 0u; i < nxt_cnt; i++) {
            cur_b0[i] = nxt_b0[i];
        }
    }
    return out_hash;
}

static uint64_t gno62_compute_kv_hash(const GnoBucket64_62 *buckets, uint32_t n_buckets) {
    uint64_t kh = 0ULL;
    for (uint32_t b = 0u; b < n_buckets; b++) {
        for (uint32_t s = 0u; s < 4u; s++) {
            uint64_t k = buckets[b].keys[s];
            if (k != GNO_KEY_EMPTY && k != GNO_KEY_TOMB) {
                kh ^= gno62_splitmix64(k ^ gno62_rotl64(buckets[b].vals[s], 17u));
            }
        }
    }
    return kh;
}

static uint64_t gno62_compute_ipc_hash(const GnoIpcRing62 *ipc) {
    uint64_t h = GNO_FNV_BASIS;
    for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
        h = gno62_fnv1a_u64(h, (uint64_t)a);
        h = gno62_fnv1a_u64(h, (uint64_t)ipc[a].len);
        h = gno62_fnv1a_u64(h, (uint64_t)ipc[a].drops);
        for (uint32_t i = 0u; i < ipc[a].len; i++) {
            h = gno62_fnv1a_u64(h, ipc[a].items[i]);
        }
    }
    return h;
}

int gno_v62_run_trace(
    uint32_t mode,
    const GnoOp60 *ops,
    uint32_t n_ops,
    uint32_t est_unique_keys,
    const GnoV61Config *cfg,
    GnoV61Result *out
) {
    if (!ops || !out) return -1;
    (void)mode;

    GnoRuntime62 rt;
    memset(&rt, 0, sizeof(rt));

    rt.n_buckets = gno62_choose_buckets(est_unique_keys, cfg);
    rt.mask = rt.n_buckets - 1u;

    uint32_t probe_mode = cfg ? cfg->probe_mode : GNO_V60_PROBE_ADAPT;
    uint32_t lf = cfg ? cfg->load_factor_pct : 70u;
    uint32_t pt = cfg ? cfg->promote_thresh : 16u;
    rt.use_quad = (probe_mode == GNO_V60_PROBE_QUAD) ||
                  (probe_mode == GNO_V60_PROBE_ADAPT && lf >= 70u && pt <= 16u);

    size_t table_bytes = (size_t)rt.n_buckets * sizeof(GnoBucket64_62);
    if (posix_memalign((void **)&rt.buckets, 64, table_bytes) != 0) return -1;
    if (posix_memalign((void **)&rt.snap_buckets, 64, table_bytes) != 0) {
        free(rt.buckets);
        return -1;
    }
    memset(rt.buckets, 0, table_bytes);
    memset(rt.snap_buckets, 0, table_bytes);

    rt.bucket_dirty = (uint8_t *)calloc(rt.n_buckets, sizeof(uint8_t));
    rt.dirty_list   = (uint32_t *)malloc((size_t)rt.n_buckets * sizeof(uint32_t));
    rt.ipc          = (GnoIpcRing62 *)calloc(GNO_V60_MAX_ASIDS, sizeof(GnoIpcRing62));
    rt.snap_ipc     = (GnoIpcRing62 *)calloc(GNO_V60_MAX_ASIDS, sizeof(GnoIpcRing62));
    rt.undo_cap     = 2048u;
    rt.undo_buf     = (GnoUndoRec62 *)malloc((size_t)rt.undo_cap * sizeof(GnoUndoRec62));

    if (!rt.bucket_dirty || !rt.dirty_list || !rt.ipc || !rt.snap_ipc || !rt.undo_buf) {
        free(rt.buckets);
        free(rt.snap_buckets);
        free(rt.bucket_dirty);
        free(rt.dirty_list);
        free(rt.ipc);
        free(rt.snap_ipc);
        free(rt.undo_buf);
        return -1;
    }

    double t_start = gno62_now_us();

    uint32_t req_k = (cfg && cfg->prefetch_k >= 1u) ? cfg->prefetch_k : 8u;
    uint32_t l2_gate_kb = cfg ? cfg->l2_gate_kb : 1024u;
    uint32_t reuse_thresh = cfg ? cfg->reuse_thresh_pct : 65u;
    uint32_t unique_pct = gno62_estimate_unique_pct(ops, n_ops, rt.mask);

    uint32_t eff_k = 1u;
    if (req_k > 1u &&
        table_bytes >= (size_t)l2_gate_kb * 1024u &&
        unique_pct >= reuse_thresh) {
        eff_k = req_k;
    }

    uint64_t out_hash = GNO_FNV_BASIS;
    double ckpt_us = 0.0;
    double recover_us = 0.0;

    uint32_t i = 0u;
    while (i < n_ops) {
        if (ops[i].opcode <= GNO_OP_DEL) {
            uint32_t j = i;
            while (j < n_ops && ops[j].opcode <= GNO_OP_DEL) j++;
            uint32_t run_len = j - i;
            if (eff_k <= 1u || run_len < eff_k) {
                out_hash = gno62_run_hot_k1(&rt, ops, i, run_len, (int)rt.use_quad, out_hash);
            } else {
                out_hash = gno62_run_cold_pipe(&rt, ops, i, run_len, eff_k, (int)rt.use_quad, out_hash);
            }
            i = j;
            continue;
        }

        const GnoOp60 *op = &ops[i];
        uint8_t st = 1u;
        uint64_t rv = 0ULL;
        switch (op->opcode) {
            case GNO_OP_IPC_PUSH: {
                uint16_t dst = (uint16_t)(op->flags & 63u);
                uint64_t entry = ((uint64_t)op->asid << 56) | (op->val & 0x00FFFFFFFFFFFFFFULL);
                GnoIpcRing62 *ring = &rt.ipc[dst];
                if (ring->len < GNO_V60_IPC_CAP) {
                    ring->items[ring->len++] = entry;
                    if (__builtin_expect(rt.in_tx, 0)) {
                        gno62_push_undo(&rt, (GnoUndoRec62){UNDO62_IPC_PUSH, 0u, dst, 0u, 0ULL, 0ULL});
                    }
                    rt.ipc_pushed++;
                    st = 1u;
                    rv = (uint64_t)ring->len;
                } else {
                    ring->drops++;
                    if (__builtin_expect(rt.in_tx, 0)) {
                        gno62_push_undo(&rt, (GnoUndoRec62){UNDO62_IPC_DROP, 0u, dst, 0u, 0ULL, 0ULL});
                    }
                    rt.ipc_dropped++;
                    st = 0u;
                    rv = (uint64_t)GNO_V60_IPC_CAP;
                }
                break;
            }
            case GNO_OP_TX_BEGIN:
                rt.in_tx = 1;
                rt.undo_len = 0u;
                rv = (uint64_t)op->tx_id;
                break;
            case GNO_OP_TX_COMMIT:
                rt.in_tx = 0;
                rt.undo_len = 0u;
                rt.tx_commits++;
                rv = (uint64_t)op->tx_id;
                break;
            case GNO_OP_TX_ABORT:
                gno62_tx_abort_internal(&rt);
                rt.tx_aborts++;
                rv = (uint64_t)op->tx_id;
                break;
            case GNO_OP_SNAPSHOT: {
                double tc0 = gno62_now_us();
                gno62_snapshot_internal(&rt);
                ckpt_us += (gno62_now_us() - tc0);
                rv = op->aux;
                break;
            }
            case GNO_OP_CRASH_RECOVER: {
                double tr0 = gno62_now_us();
                gno62_recover_internal(&rt);
                recover_us += (gno62_now_us() - tr0);
                rv = op->aux;
                break;
            }
            default:
                st = 0u;
                rv = 0ULL;
                break;
        }
        out_hash = gno62_fnv1a_u64(out_hash, ((uint64_t)i << 8) | (uint64_t)st);
        out_hash = gno62_fnv1a_u64(out_hash, rv);
        i++;
    }

    double elapsed_us = gno62_now_us() - t_start;
    if (elapsed_us < 1e-6) elapsed_us = 1e-6;

    uint64_t kv_hash = gno62_compute_kv_hash(rt.buckets, rt.n_buckets);
    uint64_t ipc_hash = gno62_compute_ipc_hash(rt.ipc);
    uint64_t final_hash = gno62_splitmix64(kv_hash ^ gno62_rotl64(ipc_hash, 21u) ^ gno62_rotl64(out_hash, 43u));

    memset(out, 0, sizeof(*out));
    out->base.mode = GNO_V60_MODE_GNO_PIPE;
    out->base.n_ops = n_ops;
    out->base.table_buckets = rt.n_buckets;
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
    out->base.dirty_slots_flushed = rt.dirty_slots_flushed;
    out->base.last_ckpt_dirty_slots = rt.last_ckpt_dirty_slots;
    out->base.tombstones_reclaimed = rt.tombstones_reclaimed;
    out->base.cas_ok = rt.cas_ok;
    out->base.cas_fail = rt.cas_fail;
    out->base.tx_commits = rt.tx_commits;
    out->base.tx_aborts = rt.tx_aborts;
    out->base.ipc_pushed = rt.ipc_pushed;
    out->base.ipc_dropped = rt.ipc_dropped;
    out->base.prefetch_batches = rt.prefetch_batches;
    out->base.snapshots_taken = rt.snapshots_taken;
    out->base.recoveries_done = rt.recoveries_done;
    out->sampled_unique_pct = unique_pct;
    out->dirty_list_peak = rt.dirty_list_peak;

    free(rt.buckets);
    free(rt.snap_buckets);
    free(rt.bucket_dirty);
    free(rt.dirty_list);
    free(rt.ipc);
    free(rt.snap_ipc);
    free(rt.undo_buf);
    return 0;
}
