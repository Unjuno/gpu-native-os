#define _POSIX_C_SOURCE 200809L
#include "kernel_abi_v78.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline uint64_t rotl64(uint64_t x, unsigned int r) {
    return (x << r) | (x >> (64u - r));
}

static inline uint64_t kv_hash_term(uint64_t k, uint64_t v) {
    return splitmix64(k ^ rotl64(v, 17u));
}

static inline uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 256u) return 256u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

/* ---------------- Persistent 64B-Aligned Transactional Shard KV Table ---------------- */

typedef struct {
    uint64_t key;
    uint64_t val;
    uint8_t  state;
} KvSlot;

typedef struct {
    uint32_t slot;
    uint8_t  prev_state;
    uint64_t prev_key;
    uint64_t prev_val;
} UndoEntry;

typedef struct {
    KvSlot    *slots;
    uint32_t   cap;
    uint32_t   mask;

    uint32_t  *touched;
    uint8_t   *touched_mark;
    uint32_t   touched_len;

    UndoEntry *undo;
    uint32_t   undo_len;
    uint32_t   undo_cap;

    uint64_t   kv_hash;
    uint64_t   snap_kv_hash;
    uint64_t   ipc_xor;
    uint64_t   snap_ipc_xor;

    uint8_t    in_tx;
    uint32_t   tx_undo_mark;
    uint64_t   tx_kv_hash;
    uint64_t   tx_ipc_xor;
    uint32_t   tx_commits;
    uint32_t   tx_aborts;

    uint32_t  *routed_idx;
    uint32_t   routed_cap;
    uint8_t    _cache_pad[64];
} __attribute__((aligned(64))) KvShard;

static int shard_init(KvShard *s, uint32_t cap, uint32_t max_insts, int need_routing) {
    memset(s, 0, sizeof(*s));
    s->cap = cap;
    s->mask = cap - 1u;
    s->slots = (KvSlot *)calloc(cap, sizeof(KvSlot));
    s->touched = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    s->touched_mark = (uint8_t *)calloc(cap, sizeof(uint8_t));
    s->undo_cap = (max_insts > 1024u) ? max_insts : 1024u;
    s->undo = (UndoEntry *)malloc((size_t)s->undo_cap * sizeof(UndoEntry));
    if (need_routing) {
        s->routed_cap = (max_insts > 1024u) ? max_insts : 1024u;
        s->routed_idx = (uint32_t *)malloc((size_t)s->routed_cap * sizeof(uint32_t));
    }
    if (!s->slots || !s->touched || !s->touched_mark || !s->undo || (need_routing && !s->routed_idx)) {
        return -1;
    }
    return 0;
}

static void shard_destroy(KvShard *s) {
    free(s->slots);
    free(s->touched);
    free(s->touched_mark);
    free(s->undo);
    free(s->routed_idx);
    memset(s, 0, sizeof(*s));
}

static void shard_reset(KvShard *s) {
    for (uint32_t i = 0; i < s->touched_len; i++) {
        uint32_t idx = s->touched[i];
        s->slots[idx].state = 0;
        s->slots[idx].key = 0;
        s->slots[idx].val = 0;
        s->touched_mark[idx] = 0;
    }
    s->touched_len = 0;
    s->undo_len = 0;
    s->kv_hash = 0;
    s->snap_kv_hash = 0;
    s->ipc_xor = 0;
    s->snap_ipc_xor = 0;
    s->in_tx = 0;
    s->tx_undo_mark = 0;
    s->tx_kv_hash = 0;
    s->tx_ipc_xor = 0;
    s->tx_commits = 0;
    s->tx_aborts = 0;
}

static inline void shard_push_undo(KvShard *s, uint32_t slot) {
    if (s->undo_len >= s->undo_cap) {
        uint32_t new_cap = s->undo_cap * 2u;
        UndoEntry *nb = (UndoEntry *)realloc(s->undo, (size_t)new_cap * sizeof(UndoEntry));
        if (!nb) return;
        s->undo = nb;
        s->undo_cap = new_cap;
    }
    UndoEntry *e = &s->undo[s->undo_len++];
    e->slot = slot;
    e->prev_state = s->slots[slot].state;
    e->prev_key = s->slots[slot].key;
    e->prev_val = s->slots[slot].val;
    if (!s->touched_mark[slot]) {
        s->touched_mark[slot] = 1;
        s->touched[s->touched_len++] = slot;
    }
}

static inline uint32_t shard_find_slot(const KvShard *s, uint64_t k, uint32_t *first_tomb_out) {
    uint32_t idx = (uint32_t)(splitmix64(k) & s->mask);
    uint32_t first_tomb = UINT32_MAX;
    for (uint32_t probe = 0; probe < s->cap; probe++) {
        uint8_t st = s->slots[idx].state;
        if (st == 0) {
            if (first_tomb_out) *first_tomb_out = (first_tomb != UINT32_MAX) ? first_tomb : idx;
            return UINT32_MAX;
        }
        if (st == 1) {
            if (s->slots[idx].key == k) return idx;
        } else if (first_tomb == UINT32_MAX) {
            first_tomb = idx;
        }
        idx = (idx + 1u) & s->mask;
    }
    if (first_tomb_out) *first_tomb_out = first_tomb;
    return UINT32_MAX;
}

static inline void shard_put(KvShard *s, uint64_t k, uint64_t v) {
    uint32_t ins = UINT32_MAX;
    uint32_t found = shard_find_slot(s, k, &ins);
    if (found != UINT32_MAX) {
        uint64_t old_v = s->slots[found].val;
        if (old_v == v) return;
        shard_push_undo(s, found);
        s->kv_hash ^= kv_hash_term(k, old_v) ^ kv_hash_term(k, v);
        s->slots[found].val = v;
    } else if (ins != UINT32_MAX) {
        shard_push_undo(s, ins);
        s->slots[ins].state = 1;
        s->slots[ins].key = k;
        s->slots[ins].val = v;
        s->kv_hash ^= kv_hash_term(k, v);
    }
}

static inline void shard_add(KvShard *s, uint64_t k, uint64_t delta) {
    uint32_t ins = UINT32_MAX;
    uint32_t found = shard_find_slot(s, k, &ins);
    if (found != UINT32_MAX) {
        uint64_t old_v = s->slots[found].val;
        uint64_t new_v = old_v + delta;
        shard_push_undo(s, found);
        s->kv_hash ^= kv_hash_term(k, old_v) ^ kv_hash_term(k, new_v);
        s->slots[found].val = new_v;
    } else if (ins != UINT32_MAX) {
        shard_push_undo(s, ins);
        s->slots[ins].state = 1;
        s->slots[ins].key = k;
        s->slots[ins].val = delta;
        s->kv_hash ^= kv_hash_term(k, delta);
    }
}

static inline void shard_cas(KvShard *s, uint64_t k, uint64_t expected, uint64_t new_v) {
    uint32_t found = shard_find_slot(s, k, NULL);
    if (found != UINT32_MAX && s->slots[found].val == expected) {
        shard_push_undo(s, found);
        s->kv_hash ^= kv_hash_term(k, expected) ^ kv_hash_term(k, new_v);
        s->slots[found].val = new_v;
    }
}

static inline void shard_del(KvShard *s, uint64_t k) {
    uint32_t found = shard_find_slot(s, k, NULL);
    if (found != UINT32_MAX) {
        uint64_t old_v = s->slots[found].val;
        shard_push_undo(s, found);
        s->kv_hash ^= kv_hash_term(k, old_v);
        s->slots[found].state = 2;
        s->slots[found].key = 0;
        s->slots[found].val = 0;
    }
}

static inline void shard_tx_begin(KvShard *s) {
    if (!s->in_tx) {
        s->in_tx = 1;
        s->tx_undo_mark = s->undo_len;
        s->tx_kv_hash = s->kv_hash;
        s->tx_ipc_xor = s->ipc_xor;
    }
}

static inline void shard_tx_commit(KvShard *s) {
    if (s->in_tx) {
        s->in_tx = 0;
        s->tx_commits++;
    }
}

static inline void shard_tx_abort(KvShard *s) {
    if (!s->in_tx) return;
    while (s->undo_len > s->tx_undo_mark) {
        const UndoEntry *e = &s->undo[--s->undo_len];
        s->slots[e->slot].state = e->prev_state;
        s->slots[e->slot].key = e->prev_key;
        s->slots[e->slot].val = e->prev_val;
    }
    s->kv_hash = s->tx_kv_hash;
    s->ipc_xor = s->tx_ipc_xor;
    s->in_tx = 0;
    s->tx_aborts++;
}

static inline void shard_snapshot(KvShard *s) {
    if (s->in_tx) shard_tx_abort(s);
    s->undo_len = 0;
    s->snap_kv_hash = s->kv_hash;
    s->snap_ipc_xor = s->ipc_xor;
}

static inline void shard_crash_recover(KvShard *s) {
    s->in_tx = 0;
    for (uint32_t i = s->undo_len; i > 0u; i--) {
        const UndoEntry *e = &s->undo[i - 1u];
        s->slots[e->slot].state = e->prev_state;
        s->slots[e->slot].key = e->prev_key;
        s->slots[e->slot].val = e->prev_val;
    }
    s->undo_len = 0;
    s->kv_hash = s->snap_kv_hash;
    s->ipc_xor = s->snap_ipc_xor;
}

static inline void shard_exec_os_inst(KvShard *s, const GnoV78FlatInst *inst, uint32_t global_idx) {
    switch (inst->op) {
        case GNO_V78_OP_PUT: shard_put(s, inst->key_or_coeff, inst->val_or_imm); break;
        case GNO_V78_OP_GET: {
            volatile uint32_t _slot = shard_find_slot(s, inst->key_or_coeff, NULL);
            (void)_slot;
            break;
        }
        case GNO_V78_OP_ADD: shard_add(s, inst->key_or_coeff, inst->val_or_imm); break;
        case GNO_V78_OP_CAS: shard_cas(s, inst->key_or_coeff, inst->aux, inst->val_or_imm); break;
        case GNO_V78_OP_DEL: shard_del(s, inst->key_or_coeff); break;
        case GNO_V78_OP_IPC_PUSH: {
            uint64_t hdr = (((uint64_t)global_idx) << 16)
                         | (((uint64_t)(inst->a & 0xFFu)) << 8)
                         | ((uint64_t)(inst->b & 0xFFu));
            s->ipc_xor ^= splitmix64(hdr) ^ rotl64(inst->val_or_imm, 23u);
            break;
        }
        case GNO_V78_OP_IPC_XOR_CONST:
            s->ipc_xor ^= inst->val_or_imm;
            break;
        case GNO_V78_OP_TX_BEGIN: shard_tx_begin(s); break;
        case GNO_V78_OP_TX_COMMIT: shard_tx_commit(s); break;
        case GNO_V78_OP_TX_ABORT: shard_tx_abort(s); break;
        case GNO_V78_OP_SNAPSHOT: shard_snapshot(s); break;
        case GNO_V78_OP_CRASH_RECOVER: shard_crash_recover(s); break;
        default: break;
    }
}

/* ---------------- Exact uint64 (mod 2^64) Matrix Algebra & Recursive Multi-Loop Extractor ---------------- */

static inline int mat_inst_eq(const GnoV78FlatInst *x, const GnoV78FlatInst *y) {
    return (x->op == y->op)
        && (x->a == y->a)
        && (x->b == y->b)
        && (x->key_or_coeff == y->key_or_coeff)
        && (x->val_or_imm == y->val_or_imm);
}

static inline void mat_identity(uint64_t *M, uint32_t N) {
    memset(M, 0, (size_t)N * (size_t)N * sizeof(uint64_t));
    for (uint32_t i = 0u; i < N; i++) M[i * N + i] = 1ULL;
}

static void mat_mul_mod64(const uint64_t *A, const uint64_t *B, uint64_t *C, uint32_t N) {
    memset(C, 0, (size_t)N * (size_t)N * sizeof(uint64_t));
    for (uint32_t i = 0u; i < N; i++) {
        const uint64_t *a_row = &A[i * N];
        uint64_t *c_row = &C[i * N];
        for (uint32_t k = 0u; k < N; k++) {
            uint64_t aik = a_row[k];
            if (aik == 0ULL) continue;
            const uint64_t *b_row = &B[k * N];
            for (uint32_t j = 0u; j < N; j++) c_row[j] += aik * b_row[j];
        }
    }
}

static void mat_left_apply_ops(uint64_t *M, const GnoV78FlatInst *body, uint32_t body_len, uint32_t reg_dim) {
    const uint32_t N = reg_dim + 1u;
    for (uint32_t i = 0u; i < body_len; i++) {
        uint32_t moc = (uint32_t)body[i].op - GNO_V78_OP_MAT_BASE;
        uint32_t dst = (uint32_t)body[i].a % reg_dim;
        uint32_t src = (uint32_t)body[i].b % reg_dim;
        uint64_t coeff = body[i].key_or_coeff;
        uint64_t imm = body[i].val_or_imm;
        uint64_t *d_row = &M[dst * N];
        const uint64_t *s_row = &M[src * N];
        switch (moc) {
            case 0u:
                memset(d_row, 0, (size_t)N * sizeof(uint64_t));
                d_row[reg_dim] = imm;
                break;
            case 1u:
                d_row[reg_dim] += imm;
                break;
            case 2u:
                for (uint32_t j = 0u; j < N; j++) d_row[j] += coeff * s_row[j];
                break;
            case 3u:
                if (dst != src) memcpy(d_row, s_row, (size_t)N * sizeof(uint64_t));
                d_row[reg_dim] += imm;
                break;
            case 4u:
                for (uint32_t j = 0u; j < N; j++) d_row[j] *= coeff;
                d_row[reg_dim] += imm;
                break;
            default:
                break;
        }
    }
}

static void mat_left_apply_loop(
    uint64_t *M_super,
    const GnoV78FlatInst *body,
    uint32_t body_len,
    uint32_t repeats,
    uint32_t reg_dim
) {
    if (repeats == 1u) {
        mat_left_apply_ops(M_super, body, body_len, reg_dim);
        return;
    }
    const uint32_t N = reg_dim + 1u;
    uint64_t B[(GNO_V78_MAX_REG_DIM + 1u) * (GNO_V78_MAX_REG_DIM + 1u)];
    uint64_t P[(GNO_V78_MAX_REG_DIM + 1u) * (GNO_V78_MAX_REG_DIM + 1u)];
    uint64_t T[(GNO_V78_MAX_REG_DIM + 1u) * (GNO_V78_MAX_REG_DIM + 1u)];

    mat_identity(B, N);
    mat_left_apply_ops(B, body, body_len, reg_dim);
    mat_identity(P, N);

    uint32_t e = repeats;
    while (e > 0u) {
        if (e & 1u) {
            mat_mul_mod64(P, B, T, N);
            memcpy(P, T, (size_t)N * (size_t)N * sizeof(uint64_t));
        }
        e >>= 1u;
        if (e > 0u) {
            mat_mul_mod64(B, B, T, N);
            memcpy(B, T, (size_t)N * (size_t)N * sizeof(uint64_t));
        }
    }
    mat_mul_mod64(P, M_super, T, N);
    memcpy(M_super, T, (size_t)N * (size_t)N * sizeof(uint64_t));
}

static inline void apply_super_matrix_vec(const uint64_t *M, uint64_t *regs, uint32_t reg_dim) {
    const uint32_t N = reg_dim + 1u;
    uint64_t out_regs[GNO_V78_MAX_REG_DIM];
    for (uint32_t i = 0u; i < reg_dim; i++) {
        const uint64_t *row = &M[i * N];
        uint64_t acc = row[reg_dim];
        for (uint32_t j = 0u; j < reg_dim; j++) acc += row[j] * regs[j];
        out_regs[i] = acc;
    }
    memcpy(regs, out_regs, (size_t)reg_dim * sizeof(uint64_t));
}

static inline void apply_affine_sparse(
    const GnoV78FlatInst *body,
    uint32_t body_len,
    uint64_t *regs,
    uint32_t reg_dim
) {
    for (uint32_t i = 0u; i < body_len; i++) {
        uint32_t moc = (uint32_t)body[i].op - GNO_V78_OP_MAT_BASE;
        uint32_t dst = (uint32_t)body[i].a % reg_dim;
        uint32_t src = (uint32_t)body[i].b % reg_dim;
        uint64_t coeff = body[i].key_or_coeff;
        uint64_t imm = body[i].val_or_imm;
        switch (moc) {
            case 0u: regs[dst] = imm; break;
            case 1u: regs[dst] += imm; break;
            case 2u: regs[dst] += coeff * regs[src]; break;
            case 3u: regs[dst] = regs[src] + imm; break;
            case 4u: regs[dst] = coeff * regs[dst] + imm; break;
            default: break;
        }
    }
}

static int verify_full_period(const GnoV78FlatInst *blk, uint32_t len, uint32_t p) {
    if (!mat_inst_eq(&blk[0], &blk[p])) return 0;
    if (!mat_inst_eq(&blk[0], &blk[len - p])) return 0;
    if (!mat_inst_eq(&blk[p - 1u], &blk[len - 1u])) return 0;
    if (p > 1u && !mat_inst_eq(&blk[p >> 1], &blk[p + (p >> 1)])) return 0;
    if (memcmp(blk, blk + p, (size_t)(len - p) * sizeof(GnoV78FlatInst)) == 0) return 1;
    for (uint32_t i = 0u; i < len - p; i++) {
        if (!mat_inst_eq(&blk[i], &blk[i + p])) return 0;
    }
    return 1;
}

static int detect_full_block_period(const GnoV78FlatInst *blk, uint32_t len, uint32_t *out_p, uint32_t *out_reps) {
    if (len < 4u) return 0;
    uint32_t small_divs[512], large_divs[512];
    uint32_t n_small = 0u, n_large = 0u;
    for (uint32_t d = 1u; (uint64_t)d * (uint64_t)d <= (uint64_t)len; d++) {
        if ((len % d) == 0u) {
            if (d <= len / 2u && n_small < 512u) small_divs[n_small++] = d;
            uint32_t q = len / d;
            if (q != d && q <= len / 2u && n_large < 512u) large_divs[n_large++] = q;
        }
    }
    for (uint32_t i = 0u; i < n_small; i++) {
        if (verify_full_period(blk, len, small_divs[i])) {
            *out_p = small_divs[i];
            *out_reps = len / small_divs[i];
            return 1;
        }
    }
    for (uint32_t i = n_large; i > 0u; i--) {
        if (verify_full_period(blk, len, large_divs[i - 1u])) {
            *out_p = large_divs[i - 1u];
            *out_reps = len / large_divs[i - 1u];
            return 1;
        }
    }
    return 0;
}

static int extract_interior_periodic_run(
    const GnoV78FlatInst *blk,
    uint32_t len,
    uint32_t *out_run_start,
    uint32_t *out_p,
    uint32_t *out_reps
) {
    if (len < 64u) return 0;
    const uint32_t anchors[3] = { len / 2u, len / 4u, (3u * len) / 4u };
    const uint32_t max_period = 2048u;
    for (uint32_t ai = 0u; ai < 3u; ai++) {
        uint32_t a = anchors[ai];
        if (a + 4u >= len) continue;
        uint32_t max_p = (len - a) / 2u;
        if (max_p > max_period) max_p = max_period;
        uint64_t a_key = blk[a].key_or_coeff;
        uint8_t  a_op  = blk[a].op;
        for (uint32_t p = 1u; p <= max_p; p++) {
            if (blk[a + p].op != a_op || blk[a + p].key_or_coeff != a_key) continue;
            if (!mat_inst_eq(&blk[a], &blk[a + p])) continue;
            if (p > 1u && !mat_inst_eq(&blk[a + 1u], &blk[a + p + 1u])) continue;
            int ok = (memcmp(&blk[a], &blk[a + p], (size_t)p * sizeof(GnoV78FlatInst)) == 0);
            if (!ok) {
                ok = 1;
                for (uint32_t k = 0u; k < p; k++) {
                    if (!mat_inst_eq(&blk[a + k], &blk[a + p + k])) { ok = 0; break; }
                }
            }
            if (!ok) continue;
            uint32_t rs = a;
            while (rs >= p && memcmp(&blk[rs - p], &blk[rs], (size_t)p * sizeof(GnoV78FlatInst)) == 0) rs -= p;
            while (rs > 0u && mat_inst_eq(&blk[rs - 1u], &blk[rs - 1u + p])) rs--;
            uint32_t re = a + 2u * p;
            uint32_t chunk = p * 64u;
            while (re + chunk <= len && memcmp(&blk[re - p], &blk[re], (size_t)chunk * sizeof(GnoV78FlatInst)) == 0) re += chunk;
            while (re + p <= len && memcmp(&blk[re - p], &blk[re], (size_t)p * sizeof(GnoV78FlatInst)) == 0) re += p;
            while (re < len && mat_inst_eq(&blk[re - p], &blk[re])) re++;
            uint32_t reps = (re - rs) / p;
            if (reps >= 4u) {
                *out_run_start = rs;
                *out_p = p;
                *out_reps = reps;
                return 1;
            }
        }
    }
    return 0;
}

typedef struct {
    uint32_t start;
    uint32_t body_len;
    uint32_t repeats;
} AffineSeg;

typedef struct {
    AffineSeg *segs;
    uint32_t   len;
    uint32_t   cap;
    uint32_t   loops_found;
    uint32_t   folded_ops;
} SegList;

static void seg_push(SegList *sl, uint32_t start, uint32_t body_len, uint32_t repeats) {
    if (sl->len >= sl->cap) {
        uint32_t nc = (sl->cap == 0u) ? 64u : sl->cap * 2u;
        AffineSeg *nb = (AffineSeg *)realloc(sl->segs, (size_t)nc * sizeof(AffineSeg));
        if (!nb) return;
        sl->segs = nb;
        sl->cap = nc;
    }
    sl->segs[sl->len].start = start;
    sl->segs[sl->len].body_len = body_len;
    sl->segs[sl->len].repeats = repeats;
    sl->len++;
    sl->folded_ops += body_len;
    if (repeats > 1u) sl->loops_found++;
}

static void decompose_affine_recursive(
    const GnoV78FlatInst *insts,
    uint32_t start,
    uint32_t len,
    uint32_t depth,
    SegList *sl
) {
    if (len == 0u) return;
    if (len < 16u || depth >= 10u) {
        seg_push(sl, start, len, 1u);
        return;
    }
    uint32_t p = len, reps = 1u;
    if (detect_full_block_period(&insts[start], len, &p, &reps)) {
        seg_push(sl, start, p, reps);
        return;
    }
    uint32_t rs = 0u;
    if (extract_interior_periodic_run(&insts[start], len, &rs, &p, &reps)) {
        uint32_t core_len = p * reps;
        uint32_t ep_start = rs + core_len;
        if (rs > 0u) decompose_affine_recursive(insts, start, rs, depth + 1u, sl);
        seg_push(sl, start + rs, p, reps);
        if (ep_start < len) decompose_affine_recursive(insts, start + ep_start, len - ep_start, depth + 1u, sl);
    } else {
        seg_push(sl, start, len, 1u);
    }
}

/* ---------------- Algebraic OS Compiler (Pass 1: TX/Crash DCE, Pass 2: Monoid Coalescing + IPC Folding) ---------------- */

typedef struct {
    uint64_t key;
    uint64_t val;
    uint8_t  state; /* 0 = EMPTY, 1 = PUT, 2 = ADD, 3 = DEL */
} CoalesceSlot;

typedef struct {
    CoalesceSlot *slots;
    uint32_t      cap;
    uint32_t      mask;
    uint32_t     *touched;
    uint8_t      *touched_mark;
    uint32_t      touched_len;
} CoalesceTable;

static int coalesce_init(CoalesceTable *ct, uint32_t cap) {
    ct->cap = cap;
    ct->mask = cap - 1u;
    ct->slots = (CoalesceSlot *)calloc(cap, sizeof(CoalesceSlot));
    ct->touched = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    ct->touched_mark = (uint8_t *)calloc(cap, sizeof(uint8_t));
    ct->touched_len = 0u;
    return (ct->slots && ct->touched && ct->touched_mark) ? 0 : -1;
}

static void coalesce_destroy(CoalesceTable *ct) {
    free(ct->slots);
    free(ct->touched);
    free(ct->touched_mark);
    memset(ct, 0, sizeof(*ct));
}

static inline void coalesce_reset(CoalesceTable *ct) {
    for (uint32_t i = 0u; i < ct->touched_len; i++) {
        uint32_t idx = ct->touched[i];
        ct->slots[idx].state = 0;
        ct->touched_mark[idx] = 0;
    }
    ct->touched_len = 0u;
}

static inline uint32_t coalesce_slot_for(CoalesceTable *ct, uint64_t k) {
    uint32_t idx = (uint32_t)(splitmix64(k) & ct->mask);
    for (uint32_t probe = 0u; probe < ct->cap; probe++) {
        uint8_t st = ct->slots[idx].state;
        if (st == 0) {
            ct->slots[idx].key = k;
            if (!ct->touched_mark[idx]) {
                ct->touched_mark[idx] = 1;
                ct->touched[ct->touched_len++] = idx;
            }
            return idx;
        }
        if (ct->slots[idx].key == k) return idx;
        idx = (idx + 1u) & ct->mask;
    }
    return UINT32_MAX;
}

typedef enum {
    NODE_OS_OPT_BLOCK = 0,
    NODE_AFFINE_SPARSE = 1,
    NODE_SUPER_MATRIX = 2,
    NODE_BRIDGE = 3
} DagNodeKind;

typedef struct {
    DagNodeKind kind;
    uint32_t    start_idx;
    uint32_t    len;
    uint32_t    mat_idx;
    uint32_t    opt_off;
    uint32_t    opt_len;
    uint32_t    tx_commits_delta;
    uint32_t    tx_aborts_delta;
    uint32_t    shard_off[GNO_V78_MAX_SHARDS];
    uint32_t    shard_len[GNO_V78_MAX_SHARDS];
    uint8_t     bridge_op;
    uint8_t     bridge_arg;
} DagNode;

typedef struct {
    GnoV78Session *sess;
    uint32_t       shard_id;
} WorkerArg;

struct GnoV78Session {
    uint32_t  n_shards;
    uint32_t  max_insts;
    KvShard   shards[GNO_V78_MAX_SHARDS];

    DagNode  *nodes;
    uint32_t  n_nodes;
    uint32_t  nodes_cap;

    GnoV78FlatInst *opt_os_buf;
    uint32_t        opt_os_len;
    uint32_t        opt_os_cap;

    uint32_t       *pass1_idx;
    uint32_t        pass1_cap;
    CoalesceTable   ct;

    uint64_t *super_mats;
    uint32_t  n_super_mats;
    uint32_t  super_mats_cap;

    uint32_t  detected_loops;
    uint32_t  total_os_raw;
    uint32_t  total_os_compiled;
    uint32_t  total_affine_raw;
    uint32_t  total_affine_folded;

    pthread_t       threads[GNO_V78_MAX_SHARDS];
    WorkerArg       worker_args[GNO_V78_MAX_SHARDS];
    pthread_mutex_t mu;
    pthread_cond_t  job_cv;
    pthread_cond_t  done_cv;
    uint64_t        job_gen;
    uint32_t        done_count;
    int             stop;
    const DagNode  *cur_node;
};

static inline uint32_t shard_of_key(uint64_t k, uint32_t n_shards) {
    if (n_shards <= 1u) return 0u;
    return (uint32_t)(splitmix64(k) % n_shards);
}

static void opt_os_push(GnoV78Session *sess, GnoV78FlatInst inst) {
    if (sess->opt_os_len >= sess->opt_os_cap) {
        uint32_t nc = (sess->opt_os_cap == 0u) ? 4096u : sess->opt_os_cap * 2u;
        GnoV78FlatInst *nb = (GnoV78FlatInst *)realloc(sess->opt_os_buf, (size_t)nc * sizeof(GnoV78FlatInst));
        if (!nb) return;
        sess->opt_os_buf = nb;
        sess->opt_os_cap = nc;
    }
    sess->opt_os_buf[sess->opt_os_len++] = inst;
}

static void flush_coalesce_epoch(GnoV78Session *sess, uint64_t epoch_ipc_xor) {
    if (epoch_ipc_xor != 0ULL) {
        GnoV78FlatInst ix;
        memset(&ix, 0, sizeof(ix));
        ix.op = GNO_V78_OP_IPC_XOR_CONST;
        ix.val_or_imm = epoch_ipc_xor;
        opt_os_push(sess, ix);
    }
    CoalesceTable *ct = &sess->ct;
    for (uint32_t i = 0u; i < ct->touched_len; i++) {
        CoalesceSlot *cs = &ct->slots[ct->touched[i]];
        if (cs->state == 0) continue;
        GnoV78FlatInst out;
        memset(&out, 0, sizeof(out));
        out.key_or_coeff = cs->key;
        out.val_or_imm = cs->val;
        if (cs->state == 1) out.op = GNO_V78_OP_PUT;
        else if (cs->state == 2) out.op = GNO_V78_OP_ADD;
        else out.op = GNO_V78_OP_DEL;
        opt_os_push(sess, out);
    }
    coalesce_reset(ct);
}

static void compile_os_block_algebraic(
    GnoV78Session *sess,
    const GnoV78FlatInst *insts,
    uint32_t start,
    uint32_t end,
    DagNode *nd
) {
    uint32_t len = end - start;
    if (len > sess->pass1_cap) {
        uint32_t *nb = (uint32_t *)realloc(sess->pass1_idx, (size_t)len * sizeof(uint32_t));
        if (!nb) return;
        sess->pass1_idx = nb;
        sess->pass1_cap = len;
    }

    uint32_t *p1 = sess->pass1_idx;
    uint32_t p1_len = 0u;
    int in_tx = 0;
    uint32_t tx_mark = 0u;
    int32_t snap_pos = -1;
    uint32_t tx_commits = 0u;
    uint32_t tx_aborts = 0u;

    for (uint32_t j = start; j < end; j++) {
        uint8_t op = insts[j].op;
        if (op == GNO_V78_OP_GET) {
            continue;
        } else if (op == GNO_V78_OP_TX_BEGIN) {
            if (!in_tx) {
                in_tx = 1;
                tx_mark = p1_len;
            }
        } else if (op == GNO_V78_OP_TX_COMMIT) {
            if (in_tx) {
                in_tx = 0;
                tx_commits++;
            }
        } else if (op == GNO_V78_OP_TX_ABORT) {
            if (in_tx) {
                p1_len = tx_mark;
                in_tx = 0;
                tx_aborts++;
            }
        } else if (op == GNO_V78_OP_SNAPSHOT) {
            if (in_tx) {
                p1_len = tx_mark;
                in_tx = 0;
                tx_aborts++;
            }
            p1[p1_len++] = j;
            snap_pos = (int32_t)p1_len;
        } else if (op == GNO_V78_OP_CRASH_RECOVER) {
            in_tx = 0;
            if (snap_pos >= 0) {
                p1_len = (uint32_t)snap_pos;
            } else {
                p1_len = 0u;
                p1[p1_len++] = j;
            }
        } else {
            p1[p1_len++] = j;
        }
    }

    nd->opt_off = sess->opt_os_len;
    nd->tx_commits_delta = tx_commits;
    nd->tx_aborts_delta = tx_aborts;

    uint64_t epoch_ipc_xor = 0ULL;
    uint32_t limit = in_tx ? tx_mark : p1_len;

    for (uint32_t k = 0u; k < limit; k++) {
        uint32_t gidx = p1[k];
        const GnoV78FlatInst *ins = &insts[gidx];
        uint8_t op = ins->op;
        if (op == GNO_V78_OP_SNAPSHOT || op == GNO_V78_OP_CRASH_RECOVER) {
            flush_coalesce_epoch(sess, epoch_ipc_xor);
            epoch_ipc_xor = 0ULL;
            opt_os_push(sess, *ins);
        } else if (op == GNO_V78_OP_IPC_PUSH) {
            uint64_t hdr = (((uint64_t)gidx) << 16)
                         | (((uint64_t)(ins->a & 0xFFu)) << 8)
                         | ((uint64_t)(ins->b & 0xFFu));
            epoch_ipc_xor ^= splitmix64(hdr) ^ rotl64(ins->val_or_imm, 23u);
        } else if (op == GNO_V78_OP_PUT) {
            uint32_t slot = coalesce_slot_for(&sess->ct, ins->key_or_coeff);
            if (slot != UINT32_MAX) {
                sess->ct.slots[slot].state = 1;
                sess->ct.slots[slot].val = ins->val_or_imm;
            } else {
                flush_coalesce_epoch(sess, epoch_ipc_xor);
                epoch_ipc_xor = 0ULL;
                opt_os_push(sess, *ins);
            }
        } else if (op == GNO_V78_OP_ADD) {
            uint32_t slot = coalesce_slot_for(&sess->ct, ins->key_or_coeff);
            if (slot != UINT32_MAX) {
                CoalesceSlot *cs = &sess->ct.slots[slot];
                if (cs->state == 0) {
                    cs->state = 2;
                    cs->val = ins->val_or_imm;
                } else if (cs->state == 1) {
                    cs->val += ins->val_or_imm;
                } else if (cs->state == 2) {
                    cs->val += ins->val_or_imm;
                } else {
                    cs->state = 1;
                    cs->val = ins->val_or_imm;
                }
            } else {
                flush_coalesce_epoch(sess, epoch_ipc_xor);
                epoch_ipc_xor = 0ULL;
                opt_os_push(sess, *ins);
            }
        } else if (op == GNO_V78_OP_DEL) {
            uint32_t slot = coalesce_slot_for(&sess->ct, ins->key_or_coeff);
            if (slot != UINT32_MAX) {
                sess->ct.slots[slot].state = 3;
                sess->ct.slots[slot].val = 0ULL;
            } else {
                flush_coalesce_epoch(sess, epoch_ipc_xor);
                epoch_ipc_xor = 0ULL;
                opt_os_push(sess, *ins);
            }
        } else if (op == GNO_V78_OP_CAS) {
            uint32_t slot = coalesce_slot_for(&sess->ct, ins->key_or_coeff);
            if (slot != UINT32_MAX) {
                CoalesceSlot *cs = &sess->ct.slots[slot];
                if (cs->state == 1) {
                    if (cs->val == ins->aux) cs->val = ins->val_or_imm;
                } else if (cs->state == 3) {
                    /* no-op */
                } else {
                    if (cs->state == 2) {
                        GnoV78FlatInst add_op;
                        memset(&add_op, 0, sizeof(add_op));
                        add_op.op = GNO_V78_OP_ADD;
                        add_op.key_or_coeff = cs->key;
                        add_op.val_or_imm = cs->val;
                        opt_os_push(sess, add_op);
                        cs->state = 0;
                    }
                    opt_os_push(sess, *ins);
                }
            } else {
                flush_coalesce_epoch(sess, epoch_ipc_xor);
                epoch_ipc_xor = 0ULL;
                opt_os_push(sess, *ins);
            }
        }
    }
    flush_coalesce_epoch(sess, epoch_ipc_xor);

    if (in_tx) {
        GnoV78FlatInst tb;
        memset(&tb, 0, sizeof(tb));
        tb.op = GNO_V78_OP_TX_BEGIN;
        opt_os_push(sess, tb);
        for (uint32_t k = tx_mark; k < p1_len; k++) {
            uint32_t gidx = p1[k];
            const GnoV78FlatInst *ins = &insts[gidx];
            if (ins->op == GNO_V78_OP_IPC_PUSH) {
                uint64_t hdr = (((uint64_t)gidx) << 16)
                             | (((uint64_t)(ins->a & 0xFFu)) << 8)
                             | ((uint64_t)(ins->b & 0xFFu));
                GnoV78FlatInst ix;
                memset(&ix, 0, sizeof(ix));
                ix.op = GNO_V78_OP_IPC_XOR_CONST;
                ix.val_or_imm = splitmix64(hdr) ^ rotl64(ins->val_or_imm, 23u);
                opt_os_push(sess, ix);
            } else {
                opt_os_push(sess, *ins);
            }
        }
    }

    nd->opt_len = sess->opt_os_len - nd->opt_off;
    sess->total_os_compiled += nd->opt_len;
}

static void run_shard_os_node(GnoV78Session *sess, uint32_t sid, const DagNode *node) {
    KvShard *sh = &sess->shards[sid];
    const GnoV78FlatInst *buf = sess->opt_os_buf;
    if (sess->n_shards == 1u) {
        uint32_t end = node->opt_off + node->opt_len;
        for (uint32_t j = node->opt_off; j < end; j++) {
            shard_exec_os_inst(sh, &buf[j], j);
        }
    } else {
        uint32_t off = node->shard_off[sid];
        uint32_t len = node->shard_len[sid];
        const uint32_t *ridx = &sh->routed_idx[off];
        for (uint32_t i = 0u; i < len; i++) {
            uint32_t oidx = ridx[i];
            shard_exec_os_inst(sh, &buf[oidx], oidx);
        }
    }
    if (sid == 0u) {
        sh->tx_commits += node->tx_commits_delta;
        sh->tx_aborts += node->tx_aborts_delta;
    }
}

static void *worker_main(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg;
    GnoV78Session *sess = wa->sess;
    uint32_t sid = wa->shard_id;
    uint64_t seen_gen = 0ULL;

    for (;;) {
        pthread_mutex_lock(&sess->mu);
        while (!sess->stop && sess->job_gen == seen_gen) {
            pthread_cond_wait(&sess->job_cv, &sess->mu);
        }
        if (sess->stop) {
            pthread_mutex_unlock(&sess->mu);
            break;
        }
        seen_gen = sess->job_gen;
        const DagNode *node = sess->cur_node;
        pthread_mutex_unlock(&sess->mu);

        run_shard_os_node(sess, sid, node);

        pthread_mutex_lock(&sess->mu);
        sess->done_count++;
        if (sess->done_count == sess->n_shards - 1u) pthread_cond_signal(&sess->done_cv);
        pthread_mutex_unlock(&sess->mu);
    }
    return NULL;
}

GnoV78Session *gno_v78_session_create(uint32_t n_shards, uint32_t est_unique_keys, uint32_t max_insts) {
    if (n_shards < 1u) n_shards = 1u;
    if (n_shards > GNO_V78_MAX_SHARDS) n_shards = GNO_V78_MAX_SHARDS;

    GnoV78Session *sess = (GnoV78Session *)calloc(1, sizeof(GnoV78Session));
    if (!sess) return NULL;
    sess->n_shards = n_shards;
    sess->max_insts = (max_insts > 1024u) ? max_insts : 1024u;

    uint32_t per_shard_est = (est_unique_keys + n_shards - 1u) / n_shards;
    uint32_t cap = next_pow2_u32(per_shard_est * 4u);
    if (cap < 2048u) cap = 2048u;

    int need_routing = (n_shards > 1u) ? 1 : 0;
    for (uint32_t s = 0u; s < n_shards; s++) {
        if (shard_init(&sess->shards[s], cap, sess->max_insts, need_routing) != 0) {
            gno_v78_session_destroy(sess);
            return NULL;
        }
    }

    uint32_t ct_cap = next_pow2_u32(est_unique_keys * 4u);
    if (ct_cap < 4096u) ct_cap = 4096u;
    if (coalesce_init(&sess->ct, ct_cap) != 0) {
        gno_v78_session_destroy(sess);
        return NULL;
    }

    sess->nodes_cap = 1024u;
    sess->nodes = (DagNode *)malloc((size_t)sess->nodes_cap * sizeof(DagNode));
    sess->opt_os_cap = 8192u;
    sess->opt_os_buf = (GnoV78FlatInst *)malloc((size_t)sess->opt_os_cap * sizeof(GnoV78FlatInst));
    sess->pass1_cap = 32768u;
    sess->pass1_idx = (uint32_t *)malloc((size_t)sess->pass1_cap * sizeof(uint32_t));
    sess->super_mats_cap = 64u;
    size_t mat_stride = (size_t)(GNO_V78_MAX_REG_DIM + 1u) * (size_t)(GNO_V78_MAX_REG_DIM + 1u);
    sess->super_mats = (uint64_t *)malloc((size_t)sess->super_mats_cap * mat_stride * sizeof(uint64_t));

    if (!sess->nodes || !sess->opt_os_buf || !sess->pass1_idx || !sess->super_mats) {
        gno_v78_session_destroy(sess);
        return NULL;
    }

    pthread_mutex_init(&sess->mu, NULL);
    pthread_cond_init(&sess->job_cv, NULL);
    pthread_cond_init(&sess->done_cv, NULL);

    for (uint32_t s = 1u; s < n_shards; s++) {
        sess->worker_args[s].sess = sess;
        sess->worker_args[s].shard_id = s;
        pthread_create(&sess->threads[s], NULL, worker_main, &sess->worker_args[s]);
    }
    return sess;
}

void gno_v78_session_destroy(GnoV78Session *sess) {
    if (!sess) return;
    if (sess->n_shards > 1u) {
        pthread_mutex_lock(&sess->mu);
        sess->stop = 1;
        pthread_cond_broadcast(&sess->job_cv);
        pthread_mutex_unlock(&sess->mu);
        for (uint32_t s = 1u; s < sess->n_shards; s++) {
            if (sess->threads[s]) pthread_join(sess->threads[s], NULL);
        }
    }
    pthread_mutex_destroy(&sess->mu);
    pthread_cond_destroy(&sess->job_cv);
    pthread_cond_destroy(&sess->done_cv);

    for (uint32_t s = 0u; s < sess->n_shards; s++) shard_destroy(&sess->shards[s]);
    coalesce_destroy(&sess->ct);
    free(sess->nodes);
    free(sess->opt_os_buf);
    free(sess->pass1_idx);
    free(sess->super_mats);
    free(sess);
}

static void ensure_routed_cap(KvShard *sh, uint32_t needed) {
    if (needed <= sh->routed_cap) return;
    uint32_t nc = sh->routed_cap * 2u;
    while (nc < needed) nc *= 2u;
    uint32_t *nb = (uint32_t *)realloc(sh->routed_idx, (size_t)nc * sizeof(uint32_t));
    if (nb) {
        sh->routed_idx = nb;
        sh->routed_cap = nc;
    }
}

static DagNode *push_dag_node(GnoV78Session *sess) {
    if (sess->n_nodes >= sess->nodes_cap) {
        uint32_t nc = sess->nodes_cap * 2u;
        DagNode *nb = (DagNode *)realloc(sess->nodes, (size_t)nc * sizeof(DagNode));
        if (!nb) return NULL;
        sess->nodes = nb;
        sess->nodes_cap = nc;
    }
    DagNode *nd = &sess->nodes[sess->n_nodes++];
    memset(nd, 0, sizeof(*nd));
    return nd;
}

static uint64_t *alloc_super_matrix(GnoV78Session *sess, uint32_t *out_idx) {
    const size_t mat_stride = (size_t)(GNO_V78_MAX_REG_DIM + 1u) * (size_t)(GNO_V78_MAX_REG_DIM + 1u);
    if (sess->n_super_mats >= sess->super_mats_cap) {
        uint32_t nc = sess->super_mats_cap * 2u;
        uint64_t *nb = (uint64_t *)realloc(sess->super_mats, (size_t)nc * mat_stride * sizeof(uint64_t));
        if (!nb) return NULL;
        sess->super_mats = nb;
        sess->super_mats_cap = nc;
    }
    uint32_t idx = sess->n_super_mats++;
    *out_idx = idx;
    return &sess->super_mats[(size_t)idx * mat_stride];
}

static int compile_dag_internal(
    GnoV78Session *sess,
    const GnoV78FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim
) {
    sess->n_nodes = 0u;
    sess->opt_os_len = 0u;
    sess->n_super_mats = 0u;
    sess->detected_loops = 0u;
    sess->total_os_raw = 0u;
    sess->total_os_compiled = 0u;
    sess->total_affine_raw = 0u;
    sess->total_affine_folded = 0u;

    uint32_t shard_cursor[GNO_V78_MAX_SHARDS];
    memset(shard_cursor, 0, sizeof(shard_cursor));
    const uint32_t S = sess->n_shards;

    uint32_t i = 0u;
    while (i < n_insts) {
        uint8_t oc = insts[i].op;
        if (oc <= GNO_V78_OP_CRASH_RECOVER) {
            uint32_t start = i;
            while (i < n_insts && insts[i].op <= GNO_V78_OP_CRASH_RECOVER) i++;
            sess->total_os_raw += (i - start);

            DagNode *nd = push_dag_node(sess);
            if (!nd) return -1;
            nd->kind = NODE_OS_OPT_BLOCK;
            nd->start_idx = start;
            nd->len = i - start;

            compile_os_block_algebraic(sess, insts, start, i, nd);

            if (S > 1u) {
                for (uint32_t s = 0u; s < S; s++) nd->shard_off[s] = shard_cursor[s];
                uint32_t oend = nd->opt_off + nd->opt_len;
                for (uint32_t oj = nd->opt_off; oj < oend; oj++) {
                    uint8_t jop = sess->opt_os_buf[oj].op;
                    if (jop >= GNO_V78_OP_TX_BEGIN && jop <= GNO_V78_OP_CRASH_RECOVER) {
                        for (uint32_t s = 0u; s < S; s++) {
                            ensure_routed_cap(&sess->shards[s], shard_cursor[s] + 1u);
                            sess->shards[s].routed_idx[shard_cursor[s]++] = oj;
                        }
                    } else if (jop == GNO_V78_OP_IPC_XOR_CONST) {
                        ensure_routed_cap(&sess->shards[0], shard_cursor[0] + 1u);
                        sess->shards[0].routed_idx[shard_cursor[0]++] = oj;
                    } else {
                        uint32_t sid = shard_of_key(sess->opt_os_buf[oj].key_or_coeff, S);
                        ensure_routed_cap(&sess->shards[sid], shard_cursor[sid] + 1u);
                        sess->shards[sid].routed_idx[shard_cursor[sid]++] = oj;
                    }
                }
                for (uint32_t s = 0u; s < S; s++) nd->shard_len[s] = shard_cursor[s] - nd->shard_off[s];
            }
        } else if (oc >= GNO_V78_OP_MAT_BASE && oc <= GNO_V78_OP_MAT_END) {
            uint32_t start = i;
            while (i < n_insts && insts[i].op >= GNO_V78_OP_MAT_BASE && insts[i].op <= GNO_V78_OP_MAT_END) i++;
            uint32_t len = i - start;
            sess->total_affine_raw += len;

            SegList sl;
            memset(&sl, 0, sizeof(sl));
            decompose_affine_recursive(insts, start, len, 0u, &sl);
            sess->detected_loops += sl.loops_found;
            sess->total_affine_folded += sl.folded_ops;

            if (sl.loops_found > 0u) {
                uint32_t mat_idx = 0u;
                uint64_t *M = alloc_super_matrix(sess, &mat_idx);
                if (!M) { free(sl.segs); return -1; }
                mat_identity(M, reg_dim + 1u);
                for (uint32_t si = 0u; si < sl.len; si++) {
                    mat_left_apply_loop(M, &insts[sl.segs[si].start], sl.segs[si].body_len, sl.segs[si].repeats, reg_dim);
                }
                DagNode *nd = push_dag_node(sess);
                if (!nd) { free(sl.segs); return -1; }
                nd->kind = NODE_SUPER_MATRIX;
                nd->start_idx = start;
                nd->len = len;
                nd->mat_idx = mat_idx;
            } else {
                DagNode *nd = push_dag_node(sess);
                if (!nd) { free(sl.segs); return -1; }
                nd->kind = NODE_AFFINE_SPARSE;
                nd->start_idx = start;
                nd->len = len;
            }
            free(sl.segs);
        } else if (oc == GNO_V78_OP_BRIDGE_H2R || oc == GNO_V78_OP_BRIDGE_R2K) {
            DagNode *nd = push_dag_node(sess);
            if (!nd) return -1;
            nd->kind = NODE_BRIDGE;
            nd->start_idx = i;
            nd->len = 1u;
            nd->bridge_op = oc;
            nd->bridge_arg = insts[i].a;
            i++;
        } else {
            i++;
        }
    }
    return 0;
}

static inline uint64_t finalize_reg_hash(const uint64_t *regs, uint32_t reg_dim) {
    uint64_t reg_h = 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0u; i < reg_dim; i++) {
        reg_h ^= splitmix64((((uint64_t)i) << 32) ^ rotl64(regs[i], (i & 31u) + 1u));
    }
    return splitmix64(reg_h);
}

static int execute_dag_internal(
    GnoV78Session *sess,
    const GnoV78FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    GnoV78Result *out_res
) {
    const uint32_t S = sess->n_shards;
    const size_t mat_stride = (size_t)(GNO_V78_MAX_REG_DIM + 1u) * (size_t)(GNO_V78_MAX_REG_DIM + 1u);
    for (uint32_t s = 0u; s < S; s++) shard_reset(&sess->shards[s]);
    uint64_t regs[GNO_V78_MAX_REG_DIM];
    memset(regs, 0, sizeof(regs));

    double os_us = 0.0, affine_us = 0.0, bridge_us = 0.0;
    double t_exec0 = now_us();

    for (uint32_t ni = 0u; ni < sess->n_nodes; ni++) {
        const DagNode *nd = &sess->nodes[ni];
        if (nd->kind == NODE_OS_OPT_BLOCK) {
            double t0 = now_us();
            if (S == 1u) {
                run_shard_os_node(sess, 0u, nd);
            } else {
                pthread_mutex_lock(&sess->mu);
                sess->cur_node = nd;
                sess->done_count = 0u;
                sess->job_gen++;
                pthread_cond_broadcast(&sess->job_cv);
                pthread_mutex_unlock(&sess->mu);

                run_shard_os_node(sess, 0u, nd);

                pthread_mutex_lock(&sess->mu);
                while (sess->done_count < S - 1u) pthread_cond_wait(&sess->done_cv, &sess->mu);
                pthread_mutex_unlock(&sess->mu);
            }
            os_us += now_us() - t0;
        } else if (nd->kind == NODE_SUPER_MATRIX) {
            double t0 = now_us();
            const uint64_t *M = &sess->super_mats[(size_t)nd->mat_idx * mat_stride];
            apply_super_matrix_vec(M, regs, reg_dim);
            affine_us += now_us() - t0;
        } else if (nd->kind == NODE_AFFINE_SPARSE) {
            double t0 = now_us();
            apply_affine_sparse(&insts[nd->start_idx], nd->len, regs, reg_dim);
            affine_us += now_us() - t0;
        } else if (nd->kind == NODE_BRIDGE) {
            double t0 = now_us();
            if (nd->bridge_op == GNO_V78_OP_BRIDGE_H2R) {
                uint64_t kh = 0ULL;
                for (uint32_t s = 0u; s < S; s++) kh ^= sess->shards[s].kv_hash;
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    regs[r] = splitmix64(kh ^ ((uint64_t)(r + 1u) * 0x9E3779B97F4A7C15ULL));
                }
            } else if (nd->bridge_op == GNO_V78_OP_BRIDGE_R2K) {
                uint64_t phase_tag = (uint64_t)(nd->bridge_arg & 0xFFu);
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    uint64_t key = (1ULL << 48) | ((phase_tag + 1ULL) << 16) | (uint64_t)r;
                    uint32_t sid = shard_of_key(key, S);
                    shard_put(&sess->shards[sid], key, regs[r]);
                }
            }
            bridge_us += now_us() - t0;
        }
    }

    double exec_total_us = now_us() - t_exec0;
    uint64_t final_kv_hash = 0ULL, final_ipc_xor = 0ULL;
    for (uint32_t s = 0u; s < S; s++) {
        final_kv_hash ^= sess->shards[s].kv_hash;
        final_ipc_xor ^= sess->shards[s].ipc_xor;
    }
    uint64_t final_reg_hash = finalize_reg_hash(regs, reg_dim);
    uint64_t vm_digest = splitmix64(final_kv_hash ^ rotl64(final_reg_hash, 23u));

    out_res->mode = GNO_V78_MODE_ALGEBRAIC_JIT;
    out_res->n_shards = S;
    out_res->reg_dim = reg_dim;
    out_res->total_insts = n_insts;
    out_res->dag_nodes = sess->n_nodes;
    out_res->detected_loops = sess->detected_loops;
    out_res->super_matrices_built = sess->n_super_mats;
    out_res->total_os_raw = sess->total_os_raw;
    out_res->total_os_compiled = sess->total_os_compiled;
    out_res->total_affine_raw = sess->total_affine_raw;
    out_res->total_affine_folded = sess->total_affine_folded;
    out_res->tx_commits = sess->shards[0].tx_commits;
    out_res->tx_aborts = sess->shards[0].tx_aborts;
    out_res->exec_os_us = os_us;
    out_res->exec_affine_us = affine_us;
    out_res->exec_bridge_us = bridge_us;
    out_res->exec_total_us = exec_total_us;
    out_res->kv_hash = final_kv_hash;
    out_res->reg_hash = final_reg_hash;
    out_res->vm_digest = vm_digest;
    out_res->ipc_xor = final_ipc_xor;
    return 0;
}

static int execute_scalar_flat_baseline(
    GnoV78Session *sess,
    const GnoV78FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    GnoV78Result *out_res
) {
    KvShard *sh = &sess->shards[0];
    shard_reset(sh);
    uint64_t regs[GNO_V78_MAX_REG_DIM];
    memset(regs, 0, sizeof(regs));

    double t0 = now_us();
    for (uint32_t i = 0u; i < n_insts; i++) {
        uint8_t oc = insts[i].op;
        if (oc <= GNO_V78_OP_CRASH_RECOVER) {
            shard_exec_os_inst(sh, &insts[i], i);
        } else if (oc >= GNO_V78_OP_MAT_BASE && oc <= GNO_V78_OP_MAT_END) {
            uint32_t moc = (uint32_t)oc - GNO_V78_OP_MAT_BASE;
            uint32_t dst = (uint32_t)insts[i].a % reg_dim;
            uint32_t src = (uint32_t)insts[i].b % reg_dim;
            uint64_t coeff = insts[i].key_or_coeff;
            uint64_t imm = insts[i].val_or_imm;
            switch (moc) {
                case 0u: regs[dst] = imm; break;
                case 1u: regs[dst] += imm; break;
                case 2u: regs[dst] += coeff * regs[src]; break;
                case 3u: regs[dst] = regs[src] + imm; break;
                case 4u: regs[dst] = coeff * regs[dst] + imm; break;
                default: break;
            }
        } else if (oc == GNO_V78_OP_BRIDGE_H2R) {
            uint64_t kh = sh->kv_hash;
            for (uint32_t r = 0u; r < reg_dim; r++) {
                regs[r] = splitmix64(kh ^ ((uint64_t)(r + 1u) * 0x9E3779B97F4A7C15ULL));
            }
        } else if (oc == GNO_V78_OP_BRIDGE_R2K) {
            uint64_t phase_tag = (uint64_t)(insts[i].a & 0xFFu);
            for (uint32_t r = 0u; r < reg_dim; r++) {
                uint64_t key = (1ULL << 48) | ((phase_tag + 1ULL) << 16) | (uint64_t)r;
                shard_put(sh, key, regs[r]);
            }
        }
    }
    double exec_total_us = now_us() - t0;

    uint64_t final_kv_hash = sh->kv_hash;
    uint64_t final_reg_hash = finalize_reg_hash(regs, reg_dim);
    uint64_t vm_digest = splitmix64(final_kv_hash ^ rotl64(final_reg_hash, 23u));

    memset(out_res, 0, sizeof(*out_res));
    out_res->mode = GNO_V78_MODE_SCALAR_FLAT;
    out_res->n_shards = 1u;
    out_res->reg_dim = reg_dim;
    out_res->total_insts = n_insts;
    out_res->tx_commits = sh->tx_commits;
    out_res->tx_aborts = sh->tx_aborts;
    out_res->exec_total_us = exec_total_us;
    out_res->e2e_total_us = exec_total_us;
    out_res->kv_hash = final_kv_hash;
    out_res->reg_hash = final_reg_hash;
    out_res->vm_digest = vm_digest;
    out_res->ipc_xor = sh->ipc_xor;
    return 0;
}

int gno_v78_compile_only(
    GnoV78Session *sess,
    const GnoV78FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    GnoV78Result *out_res
) {
    if (!sess || !insts || !out_res || reg_dim == 0u || reg_dim > GNO_V78_MAX_REG_DIM) return -1;
    double t0 = now_us();
    int rc = compile_dag_internal(sess, insts, n_insts, reg_dim);
    double c_us = now_us() - t0;
    if (rc != 0) return rc;
    memset(out_res, 0, sizeof(*out_res));
    out_res->mode = GNO_V78_MODE_ALGEBRAIC_JIT;
    out_res->n_shards = sess->n_shards;
    out_res->reg_dim = reg_dim;
    out_res->total_insts = n_insts;
    out_res->dag_nodes = sess->n_nodes;
    out_res->detected_loops = sess->detected_loops;
    out_res->super_matrices_built = sess->n_super_mats;
    out_res->total_os_raw = sess->total_os_raw;
    out_res->total_os_compiled = sess->total_os_compiled;
    out_res->total_affine_raw = sess->total_affine_raw;
    out_res->total_affine_folded = sess->total_affine_folded;
    out_res->compile_us = c_us;
    return 0;
}

int gno_v78_execute_compiled(
    GnoV78Session *sess,
    const GnoV78FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    GnoV78Result *out_res
) {
    if (!sess || !insts || !out_res || reg_dim == 0u || reg_dim > GNO_V78_MAX_REG_DIM) return -1;
    int rc = execute_dag_internal(sess, insts, n_insts, reg_dim, out_res);
    out_res->compile_us = 0.0;
    out_res->e2e_total_us = out_res->exec_total_us;
    return rc;
}

int gno_v78_run_stream(
    GnoV78Session *sess,
    const GnoV78FlatInst *insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    uint32_t mode,
    GnoV78Result *out_res
) {
    if (!sess || !insts || !out_res || reg_dim == 0u || reg_dim > GNO_V78_MAX_REG_DIM) return -1;
    if (mode == GNO_V78_MODE_SCALAR_FLAT) {
        return execute_scalar_flat_baseline(sess, insts, n_insts, reg_dim, out_res);
    }
    double t0 = now_us();
    int rc = compile_dag_internal(sess, insts, n_insts, reg_dim);
    double c_us = now_us() - t0;
    if (rc != 0) return rc;
    rc = execute_dag_internal(sess, insts, n_insts, reg_dim, out_res);
    out_res->compile_us = c_us;
    out_res->e2e_total_us = c_us + out_res->exec_total_us;
    return rc;
}
