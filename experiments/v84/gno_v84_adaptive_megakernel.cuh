#ifndef GNO_V84_ADAPTIVE_MEGAKERNEL_CUH
#define GNO_V84_ADAPTIVE_MEGAKERNEL_CUH

/*
 * GPU-Native OS v8.4 (`GNO-V84-ADAPTIVE-TOMBSTONE-COALESCING-OS`):
 *   1. Adaptive Tombstone-Scrubbing & Dynamic 2x-Growth Pair-SoA SwissTable-16:
 *      - Tracks per-shard `live_count`, `tomb_count`, `rehash_count`, `grow_count`,
 *        and exact `total_probes` / `max_probe_steps`.
 *      - Whenever `!sh->in_tx && sh->undo_len == 0u` and `(live + tomb) * 100 >= cap * REHASH_OCC_PCT`:
 *          * If `live * 100 >= cap * 60`: dynamically grows shard capacity 2x (`cap -> 2 * cap`).
 *          * Else: scrubs all tombstones in-place (`tomb_count -> 0`, same capacity),
 *            restoring O(1) SwissTable probe length under persistent OS create/delete churn.
 *      - Preserves bit-exact commutative XOR `kv_hash` across every rehash/growth event.
 *   2. Paired with Compile-Time Exact 4-State Algebraic Shard-Span Coalescing (`PUT`/`ADD`/`DEL`
 *      reduction mod 2^64 with `CAS` per-key barriers) and Static Undo-Log Elision.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __CUDACC__
  #define GNO84_HD __host__ __device__ __forceinline__
  #define GNO84_DEV __device__ __forceinline__
  #define GNO84_GLOBAL __global__
#else
  #if defined(__SSE2__)
    #include <emmintrin.h>
  #endif
  #define GNO84_HD static inline
  #define GNO84_DEV static inline
  #define GNO84_GLOBAL static inline
#endif

static constexpr uint32_t GNO_V84_OP_PUT           = 0u;
static constexpr uint32_t GNO_V84_OP_GET           = 1u;
static constexpr uint32_t GNO_V84_OP_ADD           = 2u;
static constexpr uint32_t GNO_V84_OP_CAS           = 3u;
static constexpr uint32_t GNO_V84_OP_DEL           = 4u;
static constexpr uint32_t GNO_V84_OP_IPC_PUSH      = 5u;
static constexpr uint32_t GNO_V84_OP_TX_BEGIN      = 6u;
static constexpr uint32_t GNO_V84_OP_TX_COMMIT     = 7u;
static constexpr uint32_t GNO_V84_OP_TX_ABORT      = 8u;
static constexpr uint32_t GNO_V84_OP_SNAPSHOT      = 9u;
static constexpr uint32_t GNO_V84_OP_CRASH_RECOVER = 10u;
static constexpr uint32_t GNO_V84_OP_MAT_BASE      = 16u;
static constexpr uint32_t GNO_V84_OP_BRIDGE_H2R    = 21u;
static constexpr uint32_t GNO_V84_OP_BRIDGE_R2K    = 22u;

static constexpr uint32_t GNO_V84_NODE_OS_SHARDED  = 0u;
static constexpr uint32_t GNO_V84_NODE_OS_BARRIER  = 1u;
static constexpr uint32_t GNO_V84_NODE_AFF_SPARSE  = 2u;
static constexpr uint32_t GNO_V84_NODE_SUPER_MAT   = 3u;
static constexpr uint32_t GNO_V84_NODE_BRIDGE      = 4u;

static constexpr uint8_t  GNO_V84_CTRL_EMPTY       = 0x00u;
static constexpr uint8_t  GNO_V84_CTRL_TOMB        = 0x01u;

static constexpr uint32_t GNO_V84_MAX_SHARDS       = 8u;
static constexpr uint32_t GNO_V84_MAX_REG_DIM      = 64u;

struct GnoV84Inst {
    uint8_t  op;
    uint8_t  a;
    uint16_t b;
    uint32_t c;
    uint64_t key_or_coeff;
    uint64_t val_or_imm;
    uint64_t aux;
};

struct GnoV84DagNode {
    uint32_t kind;
    uint32_t off;
    uint32_t len;
    uint32_t aux_id;
    uint32_t bridge_arg;
    uint32_t needs_undo;
    uint32_t tx_commits_delta;
    uint32_t tx_aborts_delta;
    uint64_t ipc_xor_delta;
};

struct GnoV84ShardSpan {
    uint32_t off;
    uint32_t len;
};

struct alignas(16) GnoV84KvPair {
    uint64_t key;
    uint64_t val;
};

struct GnoV84Undo {
    uint32_t slot;
    uint8_t  prev_ctrl;
    uint64_t prev_key;
    uint64_t prev_val;
};

struct alignas(64) GnoV84ShardState {
    uint8_t       *ctrl;
    GnoV84KvPair  *pairs;
    uint8_t       *scratch_ctrl;
    GnoV84KvPair  *scratch_pairs;
    uint32_t       cap;
    uint32_t       mask;
    uint32_t       live_count;
    uint32_t       tomb_count;
    uint32_t       rehash_count;
    uint32_t       grow_count;
    uint64_t       total_probes;
    uint32_t       max_probe_steps;
    uint32_t       kv_ops_exec;
    uint32_t       dropped_inserts;
    GnoV84Undo    *undo;
    uint32_t       undo_len;
    uint32_t       undo_cap;
    uint64_t       kv_hash;
    uint64_t       snap_kv_hash;
    uint32_t       tx_undo_mark;
    uint64_t       tx_kv_hash;
    uint32_t       tx_live_count;
    uint32_t       tx_tomb_count;
    uint32_t       snap_live_count;
    uint32_t       snap_tomb_count;
    uint8_t        in_tx;
    uint8_t        owns_dynamic;
};

struct alignas(64) GnoV84GlobalState {
    uint32_t         n_shards;
    uint32_t         reg_dim;
    GnoV84ShardState shards[GNO_V84_MAX_SHARDS];
    uint64_t         ipc_xor;
    uint64_t         snap_ipc_xor;
    uint64_t         tx_ipc_xor;
    uint8_t          in_tx;
    uint32_t         tx_commits;
    uint32_t         tx_aborts;
    uint64_t         regs[GNO_V84_MAX_REG_DIM];
    uint64_t         final_kv_hash;
    uint64_t         final_reg_hash;
    uint64_t         final_vm_digest;
    uint64_t         final_ipc_xor;
};

GNO84_HD uint64_t gno_v84_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

GNO84_HD uint64_t gno_v84_rotl64(uint64_t x, unsigned int r) {
    return (x << r) | (x >> (64u - r));
}

GNO84_HD uint64_t gno_v84_kv_term(uint64_t k, uint64_t v) {
    return gno_v84_splitmix64(k ^ gno_v84_rotl64(v, 17u));
}

GNO84_HD uint32_t gno_v84_shard_of_key(uint64_t k, uint32_t n_shards) {
    return static_cast<uint32_t>(gno_v84_splitmix64(k) & static_cast<uint64_t>(n_shards - 1u));
}

GNO84_HD uint8_t gno_v84_tag_of_hash(uint64_t h) {
    return static_cast<uint8_t>(0x80u | ((h >> 57) & 0x7Fu));
}

GNO84_DEV void gno_v84_set_ctrl(uint8_t *ctrl, uint32_t cap, uint32_t idx, uint8_t c) {
    ctrl[idx] = c;
    if (idx < 16u) ctrl[cap + idx] = c;
}

GNO84_DEV void gno_v84_push_undo(GnoV84ShardState *sh, uint32_t slot) {
    if (sh->undo && sh->undo_len < sh->undo_cap) {
        GnoV84Undo &e = sh->undo[sh->undo_len++];
        e.slot = slot;
        e.prev_ctrl = sh->ctrl[slot];
        e.prev_key = sh->pairs[slot].key;
        e.prev_val = sh->pairs[slot].val;
    }
}

GNO84_DEV void gno_v84_rehash_shard(GnoV84ShardState *sh, uint32_t new_cap) {
    const uint32_t old_cap = sh->cap;
    const uint32_t new_mask = new_cap - 1u;
    uint8_t *dst_ctrl = nullptr;
    GnoV84KvPair *dst_pairs = nullptr;

    if (new_cap == old_cap && sh->scratch_ctrl && sh->scratch_pairs) {
        dst_ctrl = sh->scratch_ctrl;
        dst_pairs = sh->scratch_pairs;
        memset(dst_ctrl, 0, new_cap + 16u);
    } else {
#ifdef __CUDACC__
        return; /* Device dynamic malloc avoided; CUDA uses pre-sized scratch for same-cap scrub */
#else
        dst_ctrl = static_cast<uint8_t *>(calloc(new_cap + 16u, sizeof(uint8_t)));
        dst_pairs = static_cast<GnoV84KvPair *>(calloc(new_cap, sizeof(GnoV84KvPair)));
        if (!dst_ctrl || !dst_pairs) {
            free(dst_ctrl);
            free(dst_pairs);
            return;
        }
#endif
    }

    for (uint32_t i = 0u; i < old_cap; i++) {
        uint8_t c = sh->ctrl[i];
        if (c >= 0x80u) {
            const GnoV84KvPair kv = sh->pairs[i];
            uint64_t h = gno_v84_splitmix64(kv.key);
            uint32_t idx = static_cast<uint32_t>((h >> 8) & new_mask);
            while (dst_ctrl[idx] != GNO_V84_CTRL_EMPTY) {
                idx = (idx + 1u) & new_mask;
            }
            gno_v84_set_ctrl(dst_ctrl, new_cap, idx, c);
            dst_pairs[idx] = kv;
        }
    }

    if (new_cap == old_cap && sh->scratch_ctrl && sh->scratch_pairs) {
        /* Swap active and scratch buffers in O(1) */
        uint8_t *old_c = sh->ctrl;
        GnoV84KvPair *old_p = sh->pairs;
        sh->ctrl = dst_ctrl;
        sh->pairs = dst_pairs;
        sh->scratch_ctrl = old_c;
        sh->scratch_pairs = old_p;
    } else {
#ifndef __CUDACC__
        if (sh->owns_dynamic) {
            free(sh->ctrl);
            free(sh->pairs);
            free(sh->scratch_ctrl);
            free(sh->scratch_pairs);
        }
        sh->ctrl = dst_ctrl;
        sh->pairs = dst_pairs;
        sh->scratch_ctrl = static_cast<uint8_t *>(calloc(new_cap + 16u, sizeof(uint8_t)));
        sh->scratch_pairs = static_cast<GnoV84KvPair *>(calloc(new_cap, sizeof(GnoV84KvPair)));
        sh->cap = new_cap;
        sh->mask = new_mask;
        sh->owns_dynamic = 1u;
        sh->grow_count++;
#endif
    }
    sh->tomb_count = 0u;
    sh->rehash_count++;
}

template <uint32_t REHASH_OCC_PCT>
GNO84_DEV void gno_v84_maybe_rehash(GnoV84ShardState *sh) {
    if constexpr (REHASH_OCC_PCT > 0u) {
        if (!sh->in_tx && sh->undo_len == 0u) {
            const uint64_t occ = static_cast<uint64_t>(sh->live_count + sh->tomb_count);
            if (occ * 100ULL >= static_cast<uint64_t>(sh->cap) * static_cast<uint64_t>(REHASH_OCC_PCT)) {
                uint32_t target_cap = (static_cast<uint64_t>(sh->live_count) * 100ULL >= static_cast<uint64_t>(sh->cap) * 60ULL)
                    ? (sh->cap << 1) : sh->cap;
                gno_v84_rehash_shard(sh, target_cap);
            }
        }
    }
}

GNO84_DEV uint32_t gno_v84_find_slot(
    GnoV84ShardState *sh,
    uint64_t k,
    uint64_t h,
    uint32_t *first_tomb_out
) {
    const uint8_t tag = gno_v84_tag_of_hash(h);
    uint32_t g = static_cast<uint32_t>((h >> 8) & sh->mask);
    uint32_t first_tomb = 0xFFFFFFFFu;
    const uint32_t n_groups = (sh->cap + 15u) >> 4;
    sh->kv_ops_exec++;

#if !defined(__CUDACC__) && defined(__SSE2__)
    const __m128i v_tag   = _mm_set1_epi8(static_cast<char>(tag));
    const __m128i v_empty = _mm_setzero_si128();
    const __m128i v_tomb  = _mm_set1_epi8(static_cast<char>(GNO_V84_CTRL_TOMB));

    for (uint32_t step = 0u; step < n_groups; step++) {
        __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sh->ctrl + g));
        uint32_t mm = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_tag)));
        while (mm) {
            uint32_t b = static_cast<uint32_t>(__builtin_ctz(mm));
            uint32_t idx = (g + b) & sh->mask;
            if (sh->pairs[idx].key == k) {
                uint32_t ps = step + 1u;
                sh->total_probes += ps;
                if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                return idx;
            }
            mm &= (mm - 1u);
        }
        if (first_tomb == 0xFFFFFFFFu) {
            uint32_t tm = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_tomb)));
            if (tm) first_tomb = (g + static_cast<uint32_t>(__builtin_ctz(tm))) & sh->mask;
        }
        uint32_t em = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_empty)));
        if (em) {
            uint32_t ps = step + 1u;
            sh->total_probes += ps;
            if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
            if (first_tomb_out) {
                uint32_t eidx = (g + static_cast<uint32_t>(__builtin_ctz(em))) & sh->mask;
                *first_tomb_out = (first_tomb != 0xFFFFFFFFu) ? first_tomb : eidx;
            }
            return 0xFFFFFFFFu;
        }
        g = (g + 16u) & sh->mask;
    }
#else
    for (uint32_t step = 0u; step < n_groups; step++) {
        for (uint32_t b = 0u; b < 16u; b++) {
            uint8_t c = sh->ctrl[g + b];
            if (c == tag) {
                uint32_t idx = (g + b) & sh->mask;
                if (sh->pairs[idx].key == k) {
                    uint32_t ps = step + 1u;
                    sh->total_probes += ps;
                    if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                    return idx;
                }
            } else if (c == GNO_V84_CTRL_TOMB) {
                if (first_tomb == 0xFFFFFFFFu) first_tomb = (g + b) & sh->mask;
            } else if (c == GNO_V84_CTRL_EMPTY) {
                uint32_t ps = step + 1u;
                sh->total_probes += ps;
                if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                if (first_tomb_out) {
                    uint32_t eidx = (g + b) & sh->mask;
                    *first_tomb_out = (first_tomb != 0xFFFFFFFFu) ? first_tomb : eidx;
                }
                return 0xFFFFFFFFu;
            }
        }
        g = (g + 16u) & sh->mask;
    }
#endif
    sh->total_probes += n_groups;
    if (n_groups > sh->max_probe_steps) sh->max_probe_steps = n_groups;
    if (first_tomb_out) *first_tomb_out = first_tomb;
    return 0xFFFFFFFFu;
}

template <uint32_t REHASH_OCC_PCT, bool NEEDS_UNDO>
GNO84_DEV void gno_v84_put(GnoV84ShardState *sh, uint64_t k, uint64_t v) {
    gno_v84_maybe_rehash<REHASH_OCC_PCT>(sh);
    uint64_t h = gno_v84_splitmix64(k);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v84_find_slot(sh, k, h, &ins);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->pairs[found].val;
        if (old_v == v) return;
        if constexpr (NEEDS_UNDO) gno_v84_push_undo(sh, found);
        sh->kv_hash ^= gno_v84_kv_term(k, old_v) ^ gno_v84_kv_term(k, v);
        sh->pairs[found].val = v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v84_push_undo(sh, ins);
        if (sh->ctrl[ins] == GNO_V84_CTRL_TOMB) sh->tomb_count--;
        gno_v84_set_ctrl(sh->ctrl, sh->cap, ins, gno_v84_tag_of_hash(h));
        sh->pairs[ins] = GnoV84KvPair{k, v};
        sh->live_count++;
        sh->kv_hash ^= gno_v84_kv_term(k, v);
    } else {
        sh->dropped_inserts++;
    }
}

template <uint32_t REHASH_OCC_PCT, bool NEEDS_UNDO>
GNO84_DEV void gno_v84_add(GnoV84ShardState *sh, uint64_t k, uint64_t delta) {
    gno_v84_maybe_rehash<REHASH_OCC_PCT>(sh);
    uint64_t h = gno_v84_splitmix64(k);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v84_find_slot(sh, k, h, &ins);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->pairs[found].val;
        uint64_t new_v = old_v + delta;
        if constexpr (NEEDS_UNDO) gno_v84_push_undo(sh, found);
        sh->kv_hash ^= gno_v84_kv_term(k, old_v) ^ gno_v84_kv_term(k, new_v);
        sh->pairs[found].val = new_v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v84_push_undo(sh, ins);
        if (sh->ctrl[ins] == GNO_V84_CTRL_TOMB) sh->tomb_count--;
        gno_v84_set_ctrl(sh->ctrl, sh->cap, ins, gno_v84_tag_of_hash(h));
        sh->pairs[ins] = GnoV84KvPair{k, delta};
        sh->live_count++;
        sh->kv_hash ^= gno_v84_kv_term(k, delta);
    } else {
        sh->dropped_inserts++;
    }
}

template <bool NEEDS_UNDO>
GNO84_DEV void gno_v84_cas(GnoV84ShardState *sh, uint64_t k, uint64_t exp_v, uint64_t new_v) {
    uint64_t h = gno_v84_splitmix64(k);
    uint32_t found = gno_v84_find_slot(sh, k, h, nullptr);
    if (found != 0xFFFFFFFFu && sh->pairs[found].val == exp_v) {
        if constexpr (NEEDS_UNDO) gno_v84_push_undo(sh, found);
        sh->kv_hash ^= gno_v84_kv_term(k, exp_v) ^ gno_v84_kv_term(k, new_v);
        sh->pairs[found].val = new_v;
    }
}

template <uint32_t REHASH_OCC_PCT, bool NEEDS_UNDO>
GNO84_DEV void gno_v84_del(GnoV84ShardState *sh, uint64_t k) {
    uint64_t h = gno_v84_splitmix64(k);
    uint32_t found = gno_v84_find_slot(sh, k, h, nullptr);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->pairs[found].val;
        if constexpr (NEEDS_UNDO) gno_v84_push_undo(sh, found);
        sh->kv_hash ^= gno_v84_kv_term(k, old_v);
        gno_v84_set_ctrl(sh->ctrl, sh->cap, found, GNO_V84_CTRL_TOMB);
        sh->pairs[found] = GnoV84KvPair{0ULL, 0ULL};
        sh->live_count--;
        sh->tomb_count++;
        gno_v84_maybe_rehash<REHASH_OCC_PCT>(sh);
    }
}

template <uint32_t REHASH_OCC_PCT, bool NEEDS_UNDO, uint32_t PF_DIST>
GNO84_DEV void gno_v84_exec_shard_span(
    GnoV84ShardState *sh,
    const GnoV84Inst *ops,
    uint32_t off,
    uint32_t len
) {
    const uint32_t end = off + len;
    for (uint32_t j = off; j < end; j++) {
#if !defined(__CUDACC__)
        if constexpr (PF_DIST > 0u) {
            if (j + PF_DIST < end) {
                uint64_t ph = gno_v84_splitmix64(ops[j + PF_DIST].key_or_coeff);
                uint32_t pg = static_cast<uint32_t>((ph >> 8) & sh->mask);
                __builtin_prefetch(sh->ctrl + pg, 1, 3);
                __builtin_prefetch(sh->pairs + pg, 1, 3);
            }
        }
#endif
        const GnoV84Inst &ins = ops[j];
        switch (ins.op) {
            case GNO_V84_OP_PUT: gno_v84_put<REHASH_OCC_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
            case GNO_V84_OP_ADD: gno_v84_add<REHASH_OCC_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
            case GNO_V84_OP_CAS: gno_v84_cas<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.aux, ins.val_or_imm); break;
            case GNO_V84_OP_DEL: gno_v84_del<REHASH_OCC_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff); break;
            default: break;
        }
    }
}

GNO84_DEV void gno_v84_shard_barrier_op(GnoV84ShardState *sh, uint32_t op) {
    if (op == GNO_V84_OP_TX_BEGIN) {
        if (!sh->in_tx) {
            sh->in_tx = 1u;
            sh->tx_undo_mark = sh->undo_len;
            sh->tx_kv_hash = sh->kv_hash;
            sh->tx_live_count = sh->live_count;
            sh->tx_tomb_count = sh->tomb_count;
        }
    } else if (op == GNO_V84_OP_TX_COMMIT) {
        sh->in_tx = 0u;
    } else if (op == GNO_V84_OP_TX_ABORT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                const GnoV84Undo &e = sh->undo[--sh->undo_len];
                gno_v84_set_ctrl(sh->ctrl, sh->cap, e.slot, e.prev_ctrl);
                sh->pairs[e.slot] = GnoV84KvPair{e.prev_key, e.prev_val};
            }
            sh->kv_hash = sh->tx_kv_hash;
            sh->live_count = sh->tx_live_count;
            sh->tomb_count = sh->tx_tomb_count;
            sh->in_tx = 0u;
        }
    } else if (op == GNO_V84_OP_SNAPSHOT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                const GnoV84Undo &e = sh->undo[--sh->undo_len];
                gno_v84_set_ctrl(sh->ctrl, sh->cap, e.slot, e.prev_ctrl);
                sh->pairs[e.slot] = GnoV84KvPair{e.prev_key, e.prev_val};
            }
            sh->kv_hash = sh->tx_kv_hash;
            sh->live_count = sh->tx_live_count;
            sh->tomb_count = sh->tx_tomb_count;
            sh->in_tx = 0u;
        }
        sh->undo_len = 0u;
        sh->snap_kv_hash = sh->kv_hash;
        sh->snap_live_count = sh->live_count;
        sh->snap_tomb_count = sh->tomb_count;
    } else if (op == GNO_V84_OP_CRASH_RECOVER) {
        sh->in_tx = 0u;
        for (uint32_t i = sh->undo_len; i > 0u; i--) {
            const GnoV84Undo &e = sh->undo[i - 1u];
            gno_v84_set_ctrl(sh->ctrl, sh->cap, e.slot, e.prev_ctrl);
            sh->pairs[e.slot] = GnoV84KvPair{e.prev_key, e.prev_val};
        }
        sh->undo_len = 0u;
        sh->kv_hash = sh->snap_kv_hash;
        sh->live_count = sh->snap_live_count;
        sh->tomb_count = sh->snap_tomb_count;
    }
}

GNO84_HD uint64_t gno_v84_reduce_kv_hash(const GnoV84GlobalState *st) {
    uint64_t h = 0ULL;
    for (uint32_t s = 0u; s < st->n_shards; s++) h ^= st->shards[s].kv_hash;
    return h;
}

template <uint32_t REHASH_OCC_PCT, uint32_t PF_DIST>
GNO84_GLOBAL void gno_v84_execute_dag(
    const GnoV84DagNode *nodes,
    uint32_t n_nodes,
    const GnoV84ShardSpan *spans,
    const GnoV84Inst *sharded_os_buf,
    const GnoV84Inst *raw_affine_buf,
    const uint64_t *super_mats,
    GnoV84GlobalState *st
) {
    const uint32_t S = st->n_shards;
    const uint32_t reg_dim = st->reg_dim;
    const uint32_t N = reg_dim + 1u;
    const uint32_t mat_stride = N * N;

#ifdef __CUDACC__
    const uint32_t sid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    __shared__ uint64_t sh_out[GNO_V84_MAX_REG_DIM];
#endif

    for (uint32_t ni = 0u; ni < n_nodes; ni++) {
        const GnoV84DagNode &nd = nodes[ni];
        if (nd.kind == GNO_V84_NODE_OS_SHARDED) {
#ifdef __CUDACC__
            if (sid < S && lane == 0u) {
                const GnoV84ShardSpan sp = spans[nd.off + sid];
                if (nd.needs_undo) gno_v84_exec_shard_span<REHASH_OCC_PCT, true, 0u>(&st->shards[sid], sharded_os_buf, sp.off, sp.len);
                else gno_v84_exec_shard_span<REHASH_OCC_PCT, false, 0u>(&st->shards[sid], sharded_os_buf, sp.off, sp.len);
                if (sid == 0u) {
                    st->ipc_xor ^= nd.ipc_xor_delta;
                    st->tx_commits += nd.tx_commits_delta;
                    st->tx_aborts += nd.tx_aborts_delta;
                }
            }
            __syncthreads();
#else
            for (uint32_t s = 0u; s < S; s++) {
                const GnoV84ShardSpan sp = spans[nd.off + s];
                if (nd.needs_undo) gno_v84_exec_shard_span<REHASH_OCC_PCT, true, PF_DIST>(&st->shards[s], sharded_os_buf, sp.off, sp.len);
                else gno_v84_exec_shard_span<REHASH_OCC_PCT, false, PF_DIST>(&st->shards[s], sharded_os_buf, sp.off, sp.len);
            }
            st->ipc_xor ^= nd.ipc_xor_delta;
            st->tx_commits += nd.tx_commits_delta;
            st->tx_aborts += nd.tx_aborts_delta;
#endif
        } else if (nd.kind == GNO_V84_NODE_OS_BARRIER) {
#ifdef __CUDACC__
            if (sid < S && lane == 0u) gno_v84_shard_barrier_op(&st->shards[sid], nd.aux_id);
            if (sid == 0u && lane == 0u) {
#else
            for (uint32_t s = 0u; s < S; s++) gno_v84_shard_barrier_op(&st->shards[s], nd.aux_id);
            {
#endif
                if (nd.aux_id == GNO_V84_OP_TX_BEGIN && !st->in_tx) {
                    st->in_tx = 1u;
                    st->tx_ipc_xor = st->ipc_xor;
                } else if (nd.aux_id == GNO_V84_OP_TX_COMMIT && st->in_tx) {
                    st->in_tx = 0u;
                    st->tx_commits++;
                } else if (nd.aux_id == GNO_V84_OP_TX_ABORT && st->in_tx) {
                    st->ipc_xor = st->tx_ipc_xor;
                    st->in_tx = 0u;
                    st->tx_aborts++;
                } else if (nd.aux_id == GNO_V84_OP_SNAPSHOT) {
                    if (st->in_tx) {
                        st->ipc_xor = st->tx_ipc_xor;
                        st->in_tx = 0u;
                        st->tx_aborts++;
                    }
                    st->snap_ipc_xor = st->ipc_xor;
                } else if (nd.aux_id == GNO_V84_OP_CRASH_RECOVER) {
                    st->in_tx = 0u;
                    st->ipc_xor = st->snap_ipc_xor;
                }
            }
#ifdef __CUDACC__
            __syncthreads();
#endif
        } else if (nd.kind == GNO_V84_NODE_SUPER_MAT) {
            const uint64_t *M = &super_mats[nd.aux_id * mat_stride];
#ifdef __CUDACC__
            if (sid == 0u) {
                if (lane < reg_dim) {
                    const uint64_t *row = &M[lane * N];
                    uint64_t acc = row[reg_dim];
                    for (uint32_t j = 0u; j < reg_dim; j++) acc += row[j] * st->regs[j];
                    sh_out[lane] = acc;
                }
                __syncthreads();
                if (lane < reg_dim) st->regs[lane] = sh_out[lane];
            }
            __syncthreads();
#else
            uint64_t out_r[GNO_V84_MAX_REG_DIM];
            for (uint32_t r = 0u; r < reg_dim; r++) {
                const uint64_t *row = &M[r * N];
                uint64_t acc = row[reg_dim];
                for (uint32_t j = 0u; j < reg_dim; j++) acc += row[j] * st->regs[j];
                out_r[r] = acc;
            }
            for (uint32_t r = 0u; r < reg_dim; r++) st->regs[r] = out_r[r];
#endif
        } else if (nd.kind == GNO_V84_NODE_AFF_SPARSE) {
#ifdef __CUDACC__
            if (sid == 0u && lane == 0u) {
#endif
                for (uint32_t j = nd.off; j < nd.off + nd.len; j++) {
                    const GnoV84Inst &ins = raw_affine_buf[j];
                    uint32_t moc = static_cast<uint32_t>(ins.op) - GNO_V84_OP_MAT_BASE;
                    uint32_t dst = static_cast<uint32_t>(ins.a) % reg_dim;
                    uint32_t src = static_cast<uint32_t>(ins.b) % reg_dim;
                    switch (moc) {
                        case 0u: st->regs[dst] = ins.val_or_imm; break;
                        case 1u: st->regs[dst] += ins.val_or_imm; break;
                        case 2u: st->regs[dst] += ins.key_or_coeff * st->regs[src]; break;
                        case 3u: st->regs[dst] = st->regs[src] + ins.val_or_imm; break;
                        case 4u: st->regs[dst] = ins.key_or_coeff * st->regs[dst] + ins.val_or_imm; break;
                        default: break;
                    }
                }
#ifdef __CUDACC__
            }
            __syncthreads();
#endif
        } else if (nd.kind == GNO_V84_NODE_BRIDGE) {
            if (nd.aux_id == GNO_V84_OP_BRIDGE_H2R) {
#ifdef __CUDACC__
                if (sid == 0u && lane < reg_dim) {
                    uint64_t kh = gno_v84_reduce_kv_hash(st);
                    st->regs[lane] = gno_v84_splitmix64(
                        kh ^ (static_cast<uint64_t>(lane + 1u) * 0x9E3779B97F4A7C15ULL)
                    );
                }
                __syncthreads();
#else
                uint64_t kh = gno_v84_reduce_kv_hash(st);
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    st->regs[r] = gno_v84_splitmix64(
                        kh ^ (static_cast<uint64_t>(r + 1u) * 0x9E3779B97F4A7C15ULL)
                    );
                }
#endif
            } else if (nd.aux_id == GNO_V84_OP_BRIDGE_R2K) {
                uint64_t ptag = static_cast<uint64_t>(nd.bridge_arg & 0xFFu);
#ifdef __CUDACC__
                if (sid < S && lane == 0u) {
                    for (uint32_t r = 0u; r < reg_dim; r++) {
                        uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                        if (gno_v84_shard_of_key(key, S) == sid) {
                            if (nd.needs_undo) gno_v84_put<REHASH_OCC_PCT, true>(&st->shards[sid], key, st->regs[r]);
                            else gno_v84_put<REHASH_OCC_PCT, false>(&st->shards[sid], key, st->regs[r]);
                        }
                    }
                }
                __syncthreads();
#else
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                    uint32_t s = gno_v84_shard_of_key(key, S);
                    if (nd.needs_undo) gno_v84_put<REHASH_OCC_PCT, true>(&st->shards[s], key, st->regs[r]);
                    else gno_v84_put<REHASH_OCC_PCT, false>(&st->shards[s], key, st->regs[r]);
                }
#endif
            }
        }
    }

#ifdef __CUDACC__
    if (sid == 0u && lane == 0u) {
#endif
        uint64_t reg_h = 0x9E3779B97F4A7C15ULL;
        for (uint32_t i = 0u; i < reg_dim; i++) {
            reg_h ^= gno_v84_splitmix64((static_cast<uint64_t>(i) << 32) ^ gno_v84_rotl64(st->regs[i], (i & 31u) + 1u));
        }
        st->final_kv_hash = gno_v84_reduce_kv_hash(st);
        st->final_reg_hash = gno_v84_splitmix64(reg_h);
        st->final_vm_digest = gno_v84_splitmix64(st->final_kv_hash ^ gno_v84_rotl64(st->final_reg_hash, 23u));
        st->final_ipc_xor = st->ipc_xor;
#ifdef __CUDACC__
    }
#endif
}

#endif /* GNO_V84_ADAPTIVE_MEGAKERNEL_CUH */
