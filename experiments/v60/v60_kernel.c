/* GPU-Native OS v6.0 Kernel (`GNO-UNI / GNO-PIPE`) + Fair POSIX Baseline (`posix_pipe_criu`)
 *
 * Compiles cleanly with:
 *   gcc -O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror -fPIC -shared
 *   gcc -O1 -g -std=c11 -pthread -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer
 */
#define _POSIX_C_SOURCE 200809L

#include "kernel_abi_v60.h"

#include <errno.h>
#include <fcntl.h>
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define GNO_KEY_EMPTY   0ULL
#define GNO_KEY_TOMB    0xFFFFFFFFFFFFFFFFULL
#define GNO_FNV_BASIS   0xCBF29CE484222325ULL
#define GNO_FNV_PRIME   0x100000001B3ULL

/* -------------------------------------------------------------------------
 * Hashing & Timing Utilities
 * ------------------------------------------------------------------------- */
static inline uint64_t gno_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t gno_rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

static inline uint64_t gno_fnv1a_u64(uint64_t h, uint64_t v) {
    h ^= v;
    h *= GNO_FNV_PRIME;
    return h;
}

static inline double gno_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static uint32_t gno_next_pow2(uint32_t v) {
    if (v <= 16u) return 16u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static uint32_t gno_choose_buckets(uint32_t est_unique, const GnoV60Config *cfg) {
    if (cfg && cfg->table_buckets >= 16u) {
        return gno_next_pow2(cfg->table_buckets);
    }
    uint32_t lf = (cfg && cfg->load_factor_pct >= 30u && cfg->load_factor_pct <= 90u)
                      ? cfg->load_factor_pct
                      : 70u;
    uint64_t needed_slots = ((uint64_t)(est_unique ? est_unique : 1024u) * 100ULL + lf - 1ULL) / lf;
    /* Add extra headroom for tombstones & safety */
    if (needed_slots < 64ULL) needed_slots = 64ULL;
    uint32_t buckets = (uint32_t)((needed_slots + 3ULL) >> 2);
    return gno_next_pow2(buckets < 16u ? 16u : buckets);
}

/* -------------------------------------------------------------------------
 * 64-Byte Cache-Line-Aligned 4-Way SIMD Bucket
 * ------------------------------------------------------------------------- */
typedef struct __attribute__((aligned(64))) {
    uint64_t keys[4]; /* 0 = EMPTY, UINT64_MAX = TOMB, else LIVE */
    uint64_t vals[4]; /* exact 64-bit value */
} GnoBucket64;

_Static_assert(sizeof(GnoBucket64) == 64, "GnoBucket64 must be exactly 64 bytes");

/* -------------------------------------------------------------------------
 * Undo Log & IPC Ring Structures
 * ------------------------------------------------------------------------- */
#define UNDO_KV        0u
#define UNDO_IPC_PUSH  1u
#define UNDO_IPC_DROP  2u

typedef struct {
    uint8_t  kind;
    uint8_t  slot_idx;
    uint16_t dst_asid;
    uint32_t bucket_idx;
    uint64_t old_key;
    uint64_t old_val;
} GnoUndoRec;

typedef struct {
    uint32_t len;
    uint32_t drops;
    uint64_t items[GNO_V60_IPC_CAP];
} GnoIpcRing;

typedef struct {
    GnoBucket64 *buckets;
    GnoBucket64 *snap_buckets;
    uint64_t    *dirty_l0;     /* 1 bit per slot (4 * n_buckets bits) */
    uint64_t    *dirty_l1;     /* 1 bit per 64 words of dirty_l0 */
    uint32_t     n_buckets;
    uint32_t     mask;
    uint32_t     l0_words;
    uint32_t     l1_words;
    uint32_t     use_quad;

    GnoIpcRing  *ipc;
    GnoIpcRing  *snap_ipc;

    GnoUndoRec  *undo_buf;
    uint32_t     undo_cap;
    uint32_t     undo_len;
    int          in_tx;

    /* Telemetry */
    uint64_t dirty_slots_flushed;
    uint64_t last_ckpt_dirty_slots;
    uint64_t tombstones_reclaimed;
    uint64_t cas_ok;
    uint64_t cas_fail;
    uint64_t tx_commits;
    uint64_t tx_aborts;
    uint64_t ipc_pushed;
    uint64_t ipc_dropped;
    uint64_t hazard_reprobes;
    uint64_t prefetch_batches;
    uint64_t snapshots_taken;
    uint64_t recoveries_done;
    uint64_t overflow_probes;
} GnoRuntime;

static inline void gno_mark_slot_dirty(GnoRuntime *rt, uint32_t b_idx, uint32_t s_idx) {
    uint32_t slot_id = (b_idx << 2) | s_idx;
    uint32_t w = slot_id >> 6;
    uint64_t bit = 1ULL << (slot_id & 63u);
    if (!(rt->dirty_l0[w] & bit)) {
        rt->dirty_l0[w] |= bit;
        rt->dirty_l1[w >> 6] |= (1ULL << (w & 63u));
    }
}

static inline void gno_push_undo(GnoRuntime *rt, GnoUndoRec rec) {
    if (!rt->in_tx) return;
    if (rt->undo_len >= rt->undo_cap) {
        uint32_t new_cap = rt->undo_cap ? rt->undo_cap * 2u : 1024u;
        GnoUndoRec *nb = (GnoUndoRec *)realloc(rt->undo_buf, (size_t)new_cap * sizeof(GnoUndoRec));
        if (!nb) return;
        rt->undo_buf = nb;
        rt->undo_cap = new_cap;
    }
    rt->undo_buf[rt->undo_len++] = rec;
}

/* SIMD 4-way 64-bit key match using AVX2 when available, else portable unrolled C */
static inline unsigned gno_match4_u64(const uint64_t keys[4], uint64_t target) {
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

static inline uint32_t gno_probe_next(uint32_t b0, uint32_t step, uint32_t mask, int use_quad) {
    if (!use_quad) {
        return (b0 + step) & mask;
    }
    /* Triangular numbers mod 2^p form an exact bijection over [0, 2^p - 1] */
    uint32_t off = (step * (step + 1u)) >> 1;
    return (b0 + off) & mask;
}

static inline void gno_tx_abort_internal(GnoRuntime *rt) {
    if (!rt->in_tx) return;
    while (rt->undo_len > 0u) {
        GnoUndoRec r = rt->undo_buf[--rt->undo_len];
        if (r.kind == UNDO_KV) {
            rt->buckets[r.bucket_idx].keys[r.slot_idx] = r.old_key;
            rt->buckets[r.bucket_idx].vals[r.slot_idx] = r.old_val;
            gno_mark_slot_dirty(rt, r.bucket_idx, r.slot_idx);
        } else if (r.kind == UNDO_IPC_PUSH) {
            if (rt->ipc[r.dst_asid].len > 0u) {
                rt->ipc[r.dst_asid].len--;
            }
        } else if (r.kind == UNDO_IPC_DROP) {
            if (rt->ipc[r.dst_asid].drops > 0u) {
                rt->ipc[r.dst_asid].drops--;
            }
        }
    }
    rt->in_tx = 0;
}

static void gno_snapshot_internal(GnoRuntime *rt) {
    if (rt->in_tx) {
        gno_tx_abort_internal(rt);
    }
    uint64_t flushed = 0ULL;
    for (uint32_t l1 = 0u; l1 < rt->l1_words; l1++) {
        uint64_t m1 = rt->dirty_l1[l1];
        if (!m1) continue;
        rt->dirty_l1[l1] = 0ULL;
        while (m1) {
            unsigned bit1 = (unsigned)__builtin_ctzll(m1);
            m1 &= (m1 - 1ULL);
            uint32_t w = (l1 << 6) | bit1;
            if (w >= rt->l0_words) continue;
            uint64_t m0 = rt->dirty_l0[w];
            rt->dirty_l0[w] = 0ULL;
            while (m0) {
                unsigned bit0 = (unsigned)__builtin_ctzll(m0);
                m0 &= (m0 - 1ULL);
                uint32_t slot_id = (w << 6) | bit0;
                uint32_t b_idx = slot_id >> 2;
                uint32_t s_idx = slot_id & 3u;
                rt->snap_buckets[b_idx].keys[s_idx] = rt->buckets[b_idx].keys[s_idx];
                rt->snap_buckets[b_idx].vals[s_idx] = rt->buckets[b_idx].vals[s_idx];
                flushed++;
            }
        }
    }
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

static void gno_recover_internal(GnoRuntime *rt) {
    rt->undo_len = 0u;
    rt->in_tx = 0;
    for (uint32_t l1 = 0u; l1 < rt->l1_words; l1++) {
        uint64_t m1 = rt->dirty_l1[l1];
        if (!m1) continue;
        rt->dirty_l1[l1] = 0ULL;
        while (m1) {
            unsigned bit1 = (unsigned)__builtin_ctzll(m1);
            m1 &= (m1 - 1ULL);
            uint32_t w = (l1 << 6) | bit1;
            if (w >= rt->l0_words) continue;
            uint64_t m0 = rt->dirty_l0[w];
            rt->dirty_l0[w] = 0ULL;
            while (m0) {
                unsigned bit0 = (unsigned)__builtin_ctzll(m0);
                m0 &= (m0 - 1ULL);
                uint32_t slot_id = (w << 6) | bit0;
                uint32_t b_idx = slot_id >> 2;
                uint32_t s_idx = slot_id & 3u;
                rt->buckets[b_idx].keys[s_idx] = rt->snap_buckets[b_idx].keys[s_idx];
                rt->buckets[b_idx].vals[s_idx] = rt->snap_buckets[b_idx].vals[s_idx];
            }
        }
    }
    for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
        rt->ipc[a].len = rt->snap_ipc[a].len;
        rt->ipc[a].drops = rt->snap_ipc[a].drops;
        if (rt->snap_ipc[a].len > 0u) {
            memcpy(rt->ipc[a].items, rt->snap_ipc[a].items, (size_t)rt->snap_ipc[a].len * sizeof(uint64_t));
        }
    }
    rt->recoveries_done++;
}

/* Execute a single KV op with hoisted `use_quad` */
static inline void gno_exec_kv_op(
    GnoRuntime *rt,
    const GnoOp60 *op,
    uint32_t b0,
    int use_quad,
    uint8_t *status_out,
    uint64_t *ret_out
) {
    const uint64_t key = op->key;
    const uint32_t mask = rt->mask;
    const uint32_t n_buckets = rt->n_buckets;
    GnoBucket64 *buckets = rt->buckets;

    if (op->opcode == GNO_OP_GET) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno_probe_next(b0, step, mask, use_quad);
            GnoBucket64 *bk = &buckets[b];
            unsigned m = gno_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                *status_out = 1u;
                *ret_out = bk->vals[s];
                return;
            }
            if (gno_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                *status_out = 0u;
                *ret_out = 0ULL;
                return;
            }
            rt->overflow_probes++;
        }
        *status_out = 0u;
        *ret_out = 0ULL;
        return;
    }

    if (op->opcode == GNO_OP_PUT || op->opcode == GNO_OP_ADD) {
        int have_tomb = 0;
        uint32_t tomb_b = 0u, tomb_s = 0u;
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno_probe_next(b0, step, mask, use_quad);
            GnoBucket64 *bk = &buckets[b];
            unsigned m = gno_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                uint64_t old_v = bk->vals[s];
                if (rt->in_tx) {
                    GnoUndoRec u = {UNDO_KV, (uint8_t)s, 0u, b, key, old_v};
                    gno_push_undo(rt, u);
                }
                if (op->opcode == GNO_OP_PUT) {
                    bk->vals[s] = op->val;
                    *status_out = 1u;
                    *ret_out = 0ULL;
                } else {
                    uint64_t nv = old_v + op->val;
                    bk->vals[s] = nv;
                    *status_out = 1u;
                    *ret_out = nv;
                }
                gno_mark_slot_dirty(rt, b, s);
                return;
            }
            if (!have_tomb) {
                unsigned tm = gno_match4_u64(bk->keys, GNO_KEY_TOMB);
                if (tm) {
                    have_tomb = 1;
                    tomb_b = b;
                    tomb_s = (unsigned)__builtin_ctz(tm);
                }
            }
            unsigned em = gno_match4_u64(bk->keys, GNO_KEY_EMPTY);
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
                if (rt->in_tx) {
                    GnoUndoRec u = {UNDO_KV, (uint8_t)ins_s, 0u, ins_b, prev_k, 0ULL};
                    gno_push_undo(rt, u);
                }
                buckets[ins_b].keys[ins_s] = key;
                buckets[ins_b].vals[ins_s] = op->val;
                gno_mark_slot_dirty(rt, ins_b, ins_s);
                *status_out = 1u;
                *ret_out = (op->opcode == GNO_OP_PUT) ? 0ULL : op->val;
                return;
            }
            rt->overflow_probes++;
        }
        /* Table had tombstones and zero empty slots: reuse first tombstone */
        if (have_tomb) {
            if (rt->in_tx) {
                GnoUndoRec u = {UNDO_KV, (uint8_t)tomb_s, 0u, tomb_b, GNO_KEY_TOMB, 0ULL};
                gno_push_undo(rt, u);
            }
            buckets[tomb_b].keys[tomb_s] = key;
            buckets[tomb_b].vals[tomb_s] = op->val;
            gno_mark_slot_dirty(rt, tomb_b, tomb_s);
            rt->tombstones_reclaimed++;
            *status_out = 1u;
            *ret_out = (op->opcode == GNO_OP_PUT) ? 0ULL : op->val;
            return;
        }
        *status_out = 0u;
        *ret_out = 0ULL;
        return;
    }

    if (op->opcode == GNO_OP_CAS) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno_probe_next(b0, step, mask, use_quad);
            GnoBucket64 *bk = &buckets[b];
            unsigned m = gno_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                uint64_t cur = bk->vals[s];
                if (cur == op->aux) {
                    if (rt->in_tx) {
                        GnoUndoRec u = {UNDO_KV, (uint8_t)s, 0u, b, key, cur};
                        gno_push_undo(rt, u);
                    }
                    bk->vals[s] = op->val;
                    gno_mark_slot_dirty(rt, b, s);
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
            if (gno_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                rt->cas_fail++;
                *status_out = 0u;
                *ret_out = 0ULL;
                return;
            }
            rt->overflow_probes++;
        }
        rt->cas_fail++;
        *status_out = 0u;
        *ret_out = 0ULL;
        return;
    }

    if (op->opcode == GNO_OP_DEL) {
        for (uint32_t step = 0u; step < n_buckets; step++) {
            uint32_t b = (step == 0u) ? b0 : gno_probe_next(b0, step, mask, use_quad);
            GnoBucket64 *bk = &buckets[b];
            unsigned m = gno_match4_u64(bk->keys, key);
            if (m) {
                unsigned s = (unsigned)__builtin_ctz(m);
                if (rt->in_tx) {
                    GnoUndoRec u = {UNDO_KV, (uint8_t)s, 0u, b, key, bk->vals[s]};
                    gno_push_undo(rt, u);
                }
                bk->keys[s] = GNO_KEY_TOMB;
                bk->vals[s] = 0ULL;
                gno_mark_slot_dirty(rt, b, s);
                *status_out = 1u;
                *ret_out = 1ULL;
                return;
            }
            if (gno_match4_u64(bk->keys, GNO_KEY_EMPTY)) {
                *status_out = 0u;
                *ret_out = 0ULL;
                return;
            }
            rt->overflow_probes++;
        }
        *status_out = 0u;
        *ret_out = 0ULL;
        return;
    }

    *status_out = 0u;
    *ret_out = 0ULL;
}

/* Loop-hoisted K-way pipelined prefetch KV runner (noinline per probe mode) */
static __attribute__((noinline)) uint64_t gno_run_kv_pipelined(
    GnoRuntime *rt,
    const GnoOp60 *ops,
    uint32_t start_idx,
    uint32_t run_len,
    uint32_t K,
    int use_quad,
    uint64_t out_hash
) {
    const uint32_t mask = rt->mask;
    GnoBucket64 *buckets = rt->buckets;

    if (K <= 1u || run_len < K) {
        for (uint32_t j = 0u; j < run_len; j++) {
            uint32_t idx = start_idx + j;
            const GnoOp60 *op = &ops[idx];
            uint32_t b0 = (uint32_t)gno_splitmix64(op->key) & mask;
            uint8_t st = 0u;
            uint64_t rv = 0ULL;
            gno_exec_kv_op(rt, op, b0, use_quad, &st, &rv);
            out_hash = gno_fnv1a_u64(out_hash, ((uint64_t)idx << 8) | (uint64_t)st);
            out_hash = gno_fnv1a_u64(out_hash, rv);
        }
        return out_hash;
    }

    if (K > 16u) K = 16u;
    uint32_t cur_b0[16];
    uint32_t nxt_b0[16];

    /* Prime Stage 1 for first batch */
    uint32_t first_cnt = (run_len < K) ? run_len : K;
    for (uint32_t i = 0u; i < first_cnt; i++) {
        uint32_t b = (uint32_t)gno_splitmix64(ops[start_idx + i].key) & mask;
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
                uint32_t b = (uint32_t)gno_splitmix64(ops[start_idx + nxt_base + i].key) & mask;
                nxt_b0[i] = b;
                _mm_prefetch((const char *)&buckets[b], _MM_HINT_T0);
            }
        }
        rt->prefetch_batches++;

        /* Stage 2 & 3: Strict in-order commit (zero speculative stale reads; O(1) adjacent-lane hazard telemetry) */
        uint32_t prev_b = 0xFFFFFFFFu;
        for (uint32_t j = 0u; j < cnt; j++) {
            uint32_t idx = start_idx + base + j;
            const GnoOp60 *op = &ops[idx];
            uint32_t bj = cur_b0[j];
            if (j > 0u && bj == prev_b) {
                rt->hazard_reprobes++;
            }
            prev_b = bj;
            uint8_t st = 0u;
            uint64_t rv = 0ULL;
            gno_exec_kv_op(rt, op, bj, use_quad, &st, &rv);
            out_hash = gno_fnv1a_u64(out_hash, ((uint64_t)idx << 8) | (uint64_t)st);
            out_hash = gno_fnv1a_u64(out_hash, rv);
        }

        for (uint32_t i = 0u; i < nxt_cnt; i++) {
            cur_b0[i] = nxt_b0[i];
        }
    }
    return out_hash;
}

static uint64_t gno_compute_kv_hash(const GnoBucket64 *buckets, uint32_t n_buckets) {
    uint64_t kh = 0ULL;
    for (uint32_t b = 0u; b < n_buckets; b++) {
        for (uint32_t s = 0u; s < 4u; s++) {
            uint64_t k = buckets[b].keys[s];
            if (k != GNO_KEY_EMPTY && k != GNO_KEY_TOMB) {
                kh ^= gno_splitmix64(k ^ gno_rotl64(buckets[b].vals[s], 17u));
            }
        }
    }
    return kh;
}

static uint64_t gno_compute_ipc_hash(const GnoIpcRing *ipc) {
    uint64_t h = GNO_FNV_BASIS;
    for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
        h = gno_fnv1a_u64(h, (uint64_t)a);
        h = gno_fnv1a_u64(h, (uint64_t)ipc[a].len);
        h = gno_fnv1a_u64(h, (uint64_t)ipc[a].drops);
        for (uint32_t i = 0u; i < ipc[a].len; i++) {
            h = gno_fnv1a_u64(h, ipc[a].items[i]);
        }
    }
    return h;
}

static int gno_run_pipe_mode(
    const GnoOp60 *ops,
    uint32_t n_ops,
    uint32_t est_unique_keys,
    const GnoV60Config *cfg,
    GnoV60Result *out
) {
    GnoRuntime rt;
    memset(&rt, 0, sizeof(rt));

    rt.n_buckets = gno_choose_buckets(est_unique_keys, cfg);
    rt.mask = rt.n_buckets - 1u;
    uint32_t total_slots = rt.n_buckets * 4u;
    rt.l0_words = (total_slots + 63u) >> 6;
    rt.l1_words = (rt.l0_words + 63u) >> 6;

    uint32_t probe_mode = cfg ? cfg->probe_mode : GNO_V60_PROBE_ADAPT;
    uint32_t lf = cfg ? cfg->load_factor_pct : 70u;
    uint32_t pt = cfg ? cfg->promote_thresh : 16u;
    rt.use_quad = (probe_mode == GNO_V60_PROBE_QUAD) ||
                  (probe_mode == GNO_V60_PROBE_ADAPT && lf >= 70u && pt <= 16u);

    uint32_t req_k = (cfg && cfg->prefetch_k >= 1u) ? cfg->prefetch_k : 8u;
    uint32_t l2_gate_kb = cfg ? cfg->l2_gate_kb : 0u;
    size_t table_bytes = (size_t)rt.n_buckets * sizeof(GnoBucket64);
    uint32_t eff_k = (req_k > 1u && table_bytes >= (size_t)l2_gate_kb * 1024u) ? req_k : 1u;

    if (posix_memalign((void **)&rt.buckets, 64, table_bytes) != 0) return -1;
    if (posix_memalign((void **)&rt.snap_buckets, 64, table_bytes) != 0) {
        free(rt.buckets);
        return -1;
    }
    memset(rt.buckets, 0, table_bytes);
    memset(rt.snap_buckets, 0, table_bytes);

    rt.dirty_l0 = (uint64_t *)calloc(rt.l0_words, sizeof(uint64_t));
    rt.dirty_l1 = (uint64_t *)calloc(rt.l1_words, sizeof(uint64_t));
    rt.ipc      = (GnoIpcRing *)calloc(GNO_V60_MAX_ASIDS, sizeof(GnoIpcRing));
    rt.snap_ipc = (GnoIpcRing *)calloc(GNO_V60_MAX_ASIDS, sizeof(GnoIpcRing));
    rt.undo_cap = 2048u;
    rt.undo_buf = (GnoUndoRec *)malloc((size_t)rt.undo_cap * sizeof(GnoUndoRec));

    if (!rt.dirty_l0 || !rt.dirty_l1 || !rt.ipc || !rt.snap_ipc || !rt.undo_buf) {
        free(rt.buckets);
        free(rt.snap_buckets);
        free(rt.dirty_l0);
        free(rt.dirty_l1);
        free(rt.ipc);
        free(rt.snap_ipc);
        free(rt.undo_buf);
        return -1;
    }

    uint64_t out_hash = GNO_FNV_BASIS;
    double t_start = gno_now_us();
    double ckpt_us = 0.0;
    double recover_us = 0.0;

    uint32_t i = 0u;
    while (i < n_ops) {
        if (ops[i].opcode <= GNO_OP_DEL) {
            uint32_t j = i;
            while (j < n_ops && ops[j].opcode <= GNO_OP_DEL) {
                j++;
            }
            uint32_t run_len = j - i;
            if (rt.use_quad) {
                out_hash = gno_run_kv_pipelined(&rt, ops, i, run_len, eff_k, 1, out_hash);
            } else {
                out_hash = gno_run_kv_pipelined(&rt, ops, i, run_len, eff_k, 0, out_hash);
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
                GnoIpcRing *ring = &rt.ipc[dst];
                if (ring->len < GNO_V60_IPC_CAP) {
                    ring->items[ring->len++] = entry;
                    if (rt.in_tx) {
                        GnoUndoRec u = {UNDO_IPC_PUSH, 0u, dst, 0u, 0ULL, 0ULL};
                        gno_push_undo(&rt, u);
                    }
                    rt.ipc_pushed++;
                    st = 1u;
                    rv = (uint64_t)ring->len;
                } else {
                    ring->drops++;
                    if (rt.in_tx) {
                        GnoUndoRec u = {UNDO_IPC_DROP, 0u, dst, 0u, 0ULL, 0ULL};
                        gno_push_undo(&rt, u);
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
                st = 1u;
                rv = (uint64_t)op->tx_id;
                break;
            case GNO_OP_TX_COMMIT:
                rt.in_tx = 0;
                rt.undo_len = 0u;
                rt.tx_commits++;
                st = 1u;
                rv = (uint64_t)op->tx_id;
                break;
            case GNO_OP_TX_ABORT:
                gno_tx_abort_internal(&rt);
                rt.tx_aborts++;
                st = 1u;
                rv = (uint64_t)op->tx_id;
                break;
            case GNO_OP_SNAPSHOT: {
                double tc0 = gno_now_us();
                gno_snapshot_internal(&rt);
                ckpt_us += (gno_now_us() - tc0);
                st = 1u;
                rv = op->aux;
                break;
            }
            case GNO_OP_CRASH_RECOVER: {
                double tr0 = gno_now_us();
                gno_recover_internal(&rt);
                recover_us += (gno_now_us() - tr0);
                st = 1u;
                rv = op->aux;
                break;
            }
            default:
                st = 0u;
                rv = 0ULL;
                break;
        }
        out_hash = gno_fnv1a_u64(out_hash, ((uint64_t)i << 8) | (uint64_t)st);
        out_hash = gno_fnv1a_u64(out_hash, rv);
        i++;
    }

    double elapsed_us = gno_now_us() - t_start;
    if (elapsed_us < 1e-6) elapsed_us = 1e-6;

    uint64_t kv_hash = gno_compute_kv_hash(rt.buckets, rt.n_buckets);
    uint64_t ipc_hash = gno_compute_ipc_hash(rt.ipc);
    uint64_t final_hash = gno_splitmix64(kv_hash ^ gno_rotl64(ipc_hash, 21u) ^ gno_rotl64(out_hash, 43u));

    memset(out, 0, sizeof(*out));
    out->mode = GNO_V60_MODE_GNO_PIPE;
    out->n_ops = n_ops;
    out->table_buckets = rt.n_buckets;
    out->prefetch_k_used = eff_k;
    out->elapsed_us = elapsed_us;
    out->exec_us = elapsed_us - ckpt_us - recover_us;
    if (out->exec_us < 0.0) out->exec_us = 0.0;
    out->ckpt_us = ckpt_us;
    out->recover_us = recover_us;
    out->m_ops_per_sec = (double)n_ops / elapsed_us;
    out->ns_per_op = (elapsed_us * 1000.0) / (double)(n_ops ? n_ops : 1u);
    out->kv_hash = kv_hash;
    out->ipc_hash = ipc_hash;
    out->out_hash = out_hash;
    out->final_hash = final_hash;
    out->dirty_slots_flushed = rt.dirty_slots_flushed;
    out->last_ckpt_dirty_slots = rt.last_ckpt_dirty_slots;
    out->tombstones_reclaimed = rt.tombstones_reclaimed;
    out->cas_ok = rt.cas_ok;
    out->cas_fail = rt.cas_fail;
    out->tx_commits = rt.tx_commits;
    out->tx_aborts = rt.tx_aborts;
    out->ipc_pushed = rt.ipc_pushed;
    out->ipc_dropped = rt.ipc_dropped;
    out->hazard_reprobes = rt.hazard_reprobes;
    out->prefetch_batches = rt.prefetch_batches;
    out->snapshots_taken = rt.snapshots_taken;
    out->recoveries_done = rt.recoveries_done;
    out->overflow_probes = rt.overflow_probes;

    free(rt.buckets);
    free(rt.snap_buckets);
    free(rt.dirty_l0);
    free(rt.dirty_l1);
    free(rt.ipc);
    free(rt.snap_ipc);
    free(rt.undo_buf);
    return 0;
}

typedef struct {
    uint64_t key;
    uint64_t val;
} PosixSlot;

static int gno_run_posix_mode(
    const GnoOp60 *ops,
    uint32_t n_ops,
    uint32_t est_unique_keys,
    const GnoV60Config *cfg,
    GnoV60Result *out
) {
    uint32_t n_buckets = gno_choose_buckets(est_unique_keys, cfg);
    uint32_t n_slots = n_buckets * 4u;
    uint32_t slot_mask = n_slots - 1u;
    size_t table_bytes = (size_t)n_slots * sizeof(PosixSlot);
    size_t n_pages = (table_bytes + 4095u) / 4096u;
    if (n_pages == 0u) n_pages = 1u;

    PosixSlot *slots = (PosixSlot *)calloc(n_slots, sizeof(PosixSlot));
    uint8_t *dirty_pages = (uint8_t *)calloc(n_pages, sizeof(uint8_t));
    GnoIpcRing *ipc = (GnoIpcRing *)calloc(GNO_V60_MAX_ASIDS, sizeof(GnoIpcRing));
    GnoIpcRing *snap_ipc = (GnoIpcRing *)calloc(GNO_V60_MAX_ASIDS, sizeof(GnoIpcRing));
    uint32_t undo_cap = 2048u;
    GnoUndoRec *undo_buf = (GnoUndoRec *)malloc((size_t)undo_cap * sizeof(GnoUndoRec));

    int pipe_fds[GNO_V60_MAX_ASIDS][2];
    for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
        pipe_fds[a][0] = -1;
        pipe_fds[a][1] = -1;
        if (pipe(pipe_fds[a]) == 0) {
            int fl0 = fcntl(pipe_fds[a][0], F_GETFL, 0);
            int fl1 = fcntl(pipe_fds[a][1], F_GETFL, 0);
            if (fl0 >= 0) (void)fcntl(pipe_fds[a][0], F_SETFL, fl0 | O_NONBLOCK);
            if (fl1 >= 0) (void)fcntl(pipe_fds[a][1], F_SETFL, fl1 | O_NONBLOCK);
        }
    }

    char tmp_path[] = "/tmp/gno_v60_criu_XXXXXX";
    int snap_fd = mkstemp(tmp_path);
    if (snap_fd >= 0) {
        (void)unlink(tmp_path);
        if (ftruncate(snap_fd, (off_t)(n_pages * 4096u)) != 0) {
            /* fallback ignored */
        }
    }

    if (!slots || !dirty_pages || !ipc || !snap_ipc || !undo_buf || snap_fd < 0) {
        free(slots);
        free(dirty_pages);
        free(ipc);
        free(snap_ipc);
        free(undo_buf);
        if (snap_fd >= 0) close(snap_fd);
        for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
            if (pipe_fds[a][0] >= 0) close(pipe_fds[a][0]);
            if (pipe_fds[a][1] >= 0) close(pipe_fds[a][1]);
        }
        return -1;
    }

    uint32_t undo_len = 0u;
    int in_tx = 0;
    uint64_t out_hash = GNO_FNV_BASIS;
    uint64_t cas_ok = 0ULL, cas_fail = 0ULL;
    uint64_t tx_commits = 0ULL, tx_aborts = 0ULL;
    uint64_t ipc_pushed = 0ULL, ipc_dropped = 0ULL;
    uint64_t snapshots_taken = 0ULL, recoveries_done = 0ULL;
    uint64_t pages_flushed = 0ULL;

    double t_start = gno_now_us();
    double ckpt_us = 0.0;
    double recover_us = 0.0;

    for (uint32_t i = 0u; i < n_ops; i++) {
        const GnoOp60 *op = &ops[i];
        uint8_t st = 0u;
        uint64_t rv = 0ULL;

        if (op->opcode == GNO_OP_GET) {
            uint32_t pos = (uint32_t)gno_splitmix64(op->key) & slot_mask;
            for (uint32_t step = 0u; step < n_slots; step++) {
                uint32_t idx = (pos + step) & slot_mask;
                uint64_t k = slots[idx].key;
                if (k == op->key) {
                    st = 1u;
                    rv = slots[idx].val;
                    break;
                }
                if (k == GNO_KEY_EMPTY) break;
            }
        } else if (op->opcode == GNO_OP_PUT || op->opcode == GNO_OP_ADD) {
            uint32_t pos = (uint32_t)gno_splitmix64(op->key) & slot_mask;
            int have_tomb = 0;
            uint32_t tomb_idx = 0u;
            for (uint32_t step = 0u; step < n_slots; step++) {
                uint32_t idx = (pos + step) & slot_mask;
                uint64_t k = slots[idx].key;
                if (k == op->key) {
                    uint64_t old_v = slots[idx].val;
                    if (in_tx) {
                        if (undo_len >= undo_cap) {
                            undo_cap *= 2u;
                            undo_buf = (GnoUndoRec *)realloc(undo_buf, (size_t)undo_cap * sizeof(GnoUndoRec));
                        }
                        undo_buf[undo_len++] = (GnoUndoRec){UNDO_KV, 0u, 0u, idx, k, old_v};
                    }
                    if (op->opcode == GNO_OP_PUT) {
                        slots[idx].val = op->val;
                        st = 1u;
                        rv = 0ULL;
                    } else {
                        uint64_t nv = old_v + op->val;
                        slots[idx].val = nv;
                        st = 1u;
                        rv = nv;
                    }
                    dirty_pages[(idx * sizeof(PosixSlot)) >> 12] = 1u;
                    break;
                }
                if (k == GNO_KEY_TOMB && !have_tomb) {
                    have_tomb = 1;
                    tomb_idx = idx;
                }
                if (k == GNO_KEY_EMPTY) {
                    uint32_t ins = have_tomb ? tomb_idx : idx;
                    uint64_t prev_k = have_tomb ? GNO_KEY_TOMB : GNO_KEY_EMPTY;
                    if (in_tx) {
                        if (undo_len >= undo_cap) {
                            undo_cap *= 2u;
                            undo_buf = (GnoUndoRec *)realloc(undo_buf, (size_t)undo_cap * sizeof(GnoUndoRec));
                        }
                        undo_buf[undo_len++] = (GnoUndoRec){UNDO_KV, 0u, 0u, ins, prev_k, 0ULL};
                    }
                    slots[ins].key = op->key;
                    slots[ins].val = op->val;
                    dirty_pages[(ins * sizeof(PosixSlot)) >> 12] = 1u;
                    st = 1u;
                    rv = (op->opcode == GNO_OP_PUT) ? 0ULL : op->val;
                    break;
                }
            }
        } else if (op->opcode == GNO_OP_CAS) {
            uint32_t pos = (uint32_t)gno_splitmix64(op->key) & slot_mask;
            for (uint32_t step = 0u; step < n_slots; step++) {
                uint32_t idx = (pos + step) & slot_mask;
                uint64_t k = slots[idx].key;
                if (k == op->key) {
                    uint64_t cur = slots[idx].val;
                    if (cur == op->aux) {
                        if (in_tx) {
                            if (undo_len >= undo_cap) {
                                undo_cap *= 2u;
                                undo_buf = (GnoUndoRec *)realloc(undo_buf, (size_t)undo_cap * sizeof(GnoUndoRec));
                            }
                            undo_buf[undo_len++] = (GnoUndoRec){UNDO_KV, 0u, 0u, idx, k, cur};
                        }
                        slots[idx].val = op->val;
                        dirty_pages[(idx * sizeof(PosixSlot)) >> 12] = 1u;
                        cas_ok++;
                        st = 1u;
                        rv = cur;
                    } else {
                        cas_fail++;
                        st = 0u;
                        rv = cur;
                    }
                    break;
                }
                if (k == GNO_KEY_EMPTY) {
                    cas_fail++;
                    break;
                }
            }
        } else if (op->opcode == GNO_OP_DEL) {
            uint32_t pos = (uint32_t)gno_splitmix64(op->key) & slot_mask;
            for (uint32_t step = 0u; step < n_slots; step++) {
                uint32_t idx = (pos + step) & slot_mask;
                uint64_t k = slots[idx].key;
                if (k == op->key) {
                    if (in_tx) {
                        if (undo_len >= undo_cap) {
                            undo_cap *= 2u;
                            undo_buf = (GnoUndoRec *)realloc(undo_buf, (size_t)undo_cap * sizeof(GnoUndoRec));
                        }
                        undo_buf[undo_len++] = (GnoUndoRec){UNDO_KV, 0u, 0u, idx, k, slots[idx].val};
                    }
                    slots[idx].key = GNO_KEY_TOMB;
                    slots[idx].val = 0ULL;
                    dirty_pages[(idx * sizeof(PosixSlot)) >> 12] = 1u;
                    st = 1u;
                    rv = 1ULL;
                    break;
                }
                if (k == GNO_KEY_EMPTY) break;
            }
        } else if (op->opcode == GNO_OP_IPC_PUSH) {
            uint16_t dst = (uint16_t)(op->flags & 63u);
            uint64_t entry = ((uint64_t)op->asid << 56) | (op->val & 0x00FFFFFFFFFFFFFFULL);
            GnoIpcRing *ring = &ipc[dst];
            if (ring->len < GNO_V60_IPC_CAP) {
                uint64_t wire = entry;
                if (pipe_fds[dst][1] >= 0 && pipe_fds[dst][0] >= 0) {
                    ssize_t w = write(pipe_fds[dst][1], &wire, sizeof(wire));
                    if (w == (ssize_t)sizeof(wire)) {
                        ssize_t r = read(pipe_fds[dst][0], &wire, sizeof(wire));
                        (void)r;
                    }
                }
                ring->items[ring->len++] = wire;
                if (in_tx) {
                    if (undo_len >= undo_cap) {
                        undo_cap *= 2u;
                        undo_buf = (GnoUndoRec *)realloc(undo_buf, (size_t)undo_cap * sizeof(GnoUndoRec));
                    }
                    undo_buf[undo_len++] = (GnoUndoRec){UNDO_IPC_PUSH, 0u, dst, 0u, 0ULL, 0ULL};
                }
                ipc_pushed++;
                st = 1u;
                rv = (uint64_t)ring->len;
            } else {
                ring->drops++;
                if (in_tx) {
                    if (undo_len >= undo_cap) {
                        undo_cap *= 2u;
                        undo_buf = (GnoUndoRec *)realloc(undo_buf, (size_t)undo_cap * sizeof(GnoUndoRec));
                    }
                    undo_buf[undo_len++] = (GnoUndoRec){UNDO_IPC_DROP, 0u, dst, 0u, 0ULL, 0ULL};
                }
                ipc_dropped++;
                st = 0u;
                rv = (uint64_t)GNO_V60_IPC_CAP;
            }
        } else if (op->opcode == GNO_OP_TX_BEGIN) {
            in_tx = 1;
            undo_len = 0u;
            st = 1u;
            rv = (uint64_t)op->tx_id;
        } else if (op->opcode == GNO_OP_TX_COMMIT) {
            in_tx = 0;
            undo_len = 0u;
            tx_commits++;
            st = 1u;
            rv = (uint64_t)op->tx_id;
        } else if (op->opcode == GNO_OP_TX_ABORT) {
            while (undo_len > 0u) {
                GnoUndoRec u = undo_buf[--undo_len];
                if (u.kind == UNDO_KV) {
                    slots[u.bucket_idx].key = u.old_key;
                    slots[u.bucket_idx].val = u.old_val;
                    dirty_pages[(u.bucket_idx * sizeof(PosixSlot)) >> 12] = 1u;
                } else if (u.kind == UNDO_IPC_PUSH) {
                    if (ipc[u.dst_asid].len > 0u) ipc[u.dst_asid].len--;
                } else if (u.kind == UNDO_IPC_DROP) {
                    if (ipc[u.dst_asid].drops > 0u) ipc[u.dst_asid].drops--;
                }
            }
            in_tx = 0;
            tx_aborts++;
            st = 1u;
            rv = (uint64_t)op->tx_id;
        } else if (op->opcode == GNO_OP_SNAPSHOT) {
            double tc0 = gno_now_us();
            if (in_tx) {
                while (undo_len > 0u) {
                    GnoUndoRec u = undo_buf[--undo_len];
                    if (u.kind == UNDO_KV) {
                        slots[u.bucket_idx].key = u.old_key;
                        slots[u.bucket_idx].val = u.old_val;
                        dirty_pages[(u.bucket_idx * sizeof(PosixSlot)) >> 12] = 1u;
                    } else if (u.kind == UNDO_IPC_PUSH) {
                        if (ipc[u.dst_asid].len > 0u) ipc[u.dst_asid].len--;
                    } else if (u.kind == UNDO_IPC_DROP) {
                        if (ipc[u.dst_asid].drops > 0u) ipc[u.dst_asid].drops--;
                    }
                }
                in_tx = 0;
            }
            const uint8_t *base_ptr = (const uint8_t *)slots;
            for (size_t p = 0u; p < n_pages; p++) {
                if (!dirty_pages[p]) continue;
                size_t off = p * 4096u;
                size_t len = (off + 4096u <= table_bytes) ? 4096u : (table_bytes - off);
                ssize_t pw = pwrite(snap_fd, base_ptr + off, len, (off_t)off);
                (void)pw;
                dirty_pages[p] = 0u;
                pages_flushed++;
            }
            for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
                snap_ipc[a].len = ipc[a].len;
                snap_ipc[a].drops = ipc[a].drops;
                if (ipc[a].len > 0u) {
                    memcpy(snap_ipc[a].items, ipc[a].items, (size_t)ipc[a].len * sizeof(uint64_t));
                }
            }
            snapshots_taken++;
            ckpt_us += (gno_now_us() - tc0);
            st = 1u;
            rv = op->aux;
        } else if (op->opcode == GNO_OP_CRASH_RECOVER) {
            double tr0 = gno_now_us();
            undo_len = 0u;
            in_tx = 0;
            uint8_t *base_ptr = (uint8_t *)slots;
            for (size_t p = 0u; p < n_pages; p++) {
                if (!dirty_pages[p]) continue;
                size_t off = p * 4096u;
                size_t len = (off + 4096u <= table_bytes) ? 4096u : (table_bytes - off);
                ssize_t pr = pread(snap_fd, base_ptr + off, len, (off_t)off);
                (void)pr;
                dirty_pages[p] = 0u;
            }
            for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
                ipc[a].len = snap_ipc[a].len;
                ipc[a].drops = snap_ipc[a].drops;
                if (snap_ipc[a].len > 0u) {
                    memcpy(ipc[a].items, snap_ipc[a].items, (size_t)snap_ipc[a].len * sizeof(uint64_t));
                }
            }
            recoveries_done++;
            recover_us += (gno_now_us() - tr0);
            st = 1u;
            rv = op->aux;
        }

        out_hash = gno_fnv1a_u64(out_hash, ((uint64_t)i << 8) | (uint64_t)st);
        out_hash = gno_fnv1a_u64(out_hash, rv);
    }

    double elapsed_us = gno_now_us() - t_start;
    if (elapsed_us < 1e-6) elapsed_us = 1e-6;

    uint64_t kv_hash = 0ULL;
    for (uint32_t s = 0u; s < n_slots; s++) {
        uint64_t k = slots[s].key;
        if (k != GNO_KEY_EMPTY && k != GNO_KEY_TOMB) {
            kv_hash ^= gno_splitmix64(k ^ gno_rotl64(slots[s].val, 17u));
        }
    }
    uint64_t ipc_hash = gno_compute_ipc_hash(ipc);
    uint64_t final_hash = gno_splitmix64(kv_hash ^ gno_rotl64(ipc_hash, 21u) ^ gno_rotl64(out_hash, 43u));

    memset(out, 0, sizeof(*out));
    out->mode = GNO_V60_MODE_POSIX;
    out->n_ops = n_ops;
    out->table_buckets = n_buckets;
    out->prefetch_k_used = 1u;
    out->elapsed_us = elapsed_us;
    out->exec_us = elapsed_us - ckpt_us - recover_us;
    if (out->exec_us < 0.0) out->exec_us = 0.0;
    out->ckpt_us = ckpt_us;
    out->recover_us = recover_us;
    out->m_ops_per_sec = (double)n_ops / elapsed_us;
    out->ns_per_op = (elapsed_us * 1000.0) / (double)(n_ops ? n_ops : 1u);
    out->kv_hash = kv_hash;
    out->ipc_hash = ipc_hash;
    out->out_hash = out_hash;
    out->final_hash = final_hash;
    out->cas_ok = cas_ok;
    out->cas_fail = cas_fail;
    out->tx_commits = tx_commits;
    out->tx_aborts = tx_aborts;
    out->ipc_pushed = ipc_pushed;
    out->ipc_dropped = ipc_dropped;
    out->snapshots_taken = snapshots_taken;
    out->recoveries_done = recoveries_done;
    out->posix_pages_flushed = pages_flushed;

    free(slots);
    free(dirty_pages);
    free(ipc);
    free(snap_ipc);
    free(undo_buf);
    close(snap_fd);
    for (uint32_t a = 0u; a < GNO_V60_MAX_ASIDS; a++) {
        if (pipe_fds[a][0] >= 0) close(pipe_fds[a][0]);
        if (pipe_fds[a][1] >= 0) close(pipe_fds[a][1]);
    }
    return 0;
}

int gno_v60_run_trace(
    uint32_t mode,
    const GnoOp60 *ops,
    uint32_t n_ops,
    uint32_t est_unique_keys,
    const GnoV60Config *cfg,
    GnoV60Result *out
) {
    if (!ops || !out) return -1;
    if (mode == GNO_V60_MODE_POSIX) {
        return gno_run_posix_mode(ops, n_ops, est_unique_keys, cfg, out);
    }
    return gno_run_pipe_mode(ops, n_ops, est_unique_keys, cfg, out);
}
