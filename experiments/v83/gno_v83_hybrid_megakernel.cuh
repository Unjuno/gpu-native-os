#ifndef GNO_V83_HYBRID_MEGAKERNEL_CUH
#define GNO_V83_HYBRID_MEGAKERNEL_CUH

/*
 * GPU-Native OS v8.3 (`GNO-V83-PAIR-SOA-HYBRID-MEGAKERNEL`):
 *   1. Pair-SoA SwissTable-16 KV Engine (`GNO_V83_LAYOUT_SWISS16_PAIR`, 17 bytes/slot):
 *      - Keeps 16-byte SIMD/warp control metadata (`ctrl[cap + 16]`, 1B/slot, 7-bit H2 tag)
 *        separate from data, while packing `{key, val}` into `alignas(16) GnoV83KvPair[cap]` (16B/slot).
 *      - Cuts active memory/prefetch streams from 3 (`ctrl + keys + vals` in v8.2 Split-SoA)
 *        to 2 (`ctrl + kv_pair`), halving data-array cache misses on hits/updates while preserving
 *        `-29.2%` KV RAM reduction vs 24B/slot AoS and enabling 128-bit coalesced GPU loads (`LDG.E.128`).
 *   2. Unified Compile-Time Hybrid Memory-Hierarchy Dispatch (`template <uint32_t LAYOUT, uint32_t PF_DIST>`):
 *      - `LAYOUT = 0` (`AOS`): 24B/slot single-stream AoS for L1/L2-resident working sets.
 *      - `LAYOUT = 1` (`SWISS16_SPLIT`): 17B/slot 3-stream Split-SoA (v8.2 ablation baseline).
 *      - `LAYOUT = 2` (`SWISS16_PAIR`): 17B/slot 2-stream Pair-SoA (v8.3 L2/L3/DRAM engine).
 *   3. Preserves exact 64-bit unsigned arithmetic (`mod 2^64`), Backward Rollback-Liveness Static
 *      Undo-Log Elision (`NEEDS_UNDO = false` -> 0 B undo RAM), and O(S) XOR `kv_hash` reduction.
 */

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
  #define GNO83_HD __host__ __device__ __forceinline__
  #define GNO83_DEV __device__ __forceinline__
  #define GNO83_GLOBAL __global__
#else
  #if defined(__SSE2__)
    #include <emmintrin.h>
  #endif
  #define GNO83_HD static inline
  #define GNO83_DEV static inline
  #define GNO83_GLOBAL static inline
#endif

static constexpr uint32_t GNO_V83_LAYOUT_AOS           = 0u;
static constexpr uint32_t GNO_V83_LAYOUT_SWISS16_SPLIT = 1u;
static constexpr uint32_t GNO_V83_LAYOUT_SWISS16_PAIR  = 2u;

static constexpr uint32_t GNO_V83_OP_PUT           = 0u;
static constexpr uint32_t GNO_V83_OP_GET           = 1u;
static constexpr uint32_t GNO_V83_OP_ADD           = 2u;
static constexpr uint32_t GNO_V83_OP_CAS           = 3u;
static constexpr uint32_t GNO_V83_OP_DEL           = 4u;
static constexpr uint32_t GNO_V83_OP_IPC_PUSH      = 5u;
static constexpr uint32_t GNO_V83_OP_TX_BEGIN      = 6u;
static constexpr uint32_t GNO_V83_OP_TX_COMMIT     = 7u;
static constexpr uint32_t GNO_V83_OP_TX_ABORT      = 8u;
static constexpr uint32_t GNO_V83_OP_SNAPSHOT      = 9u;
static constexpr uint32_t GNO_V83_OP_CRASH_RECOVER = 10u;
static constexpr uint32_t GNO_V83_OP_MAT_BASE      = 16u;
static constexpr uint32_t GNO_V83_OP_BRIDGE_H2R    = 21u;
static constexpr uint32_t GNO_V83_OP_BRIDGE_R2K    = 22u;

static constexpr uint32_t GNO_V83_NODE_OS_SHARDED  = 0u;
static constexpr uint32_t GNO_V83_NODE_OS_BARRIER  = 1u;
static constexpr uint32_t GNO_V83_NODE_AFF_SPARSE  = 2u;
static constexpr uint32_t GNO_V83_NODE_SUPER_MAT   = 3u;
static constexpr uint32_t GNO_V83_NODE_BRIDGE      = 4u;

static constexpr uint8_t  GNO_V83_CTRL_EMPTY       = 0x00u;
static constexpr uint8_t  GNO_V83_CTRL_TOMB        = 0x01u;
static constexpr uint8_t  GNO_V83_AOS_OCC          = 0x01u;
static constexpr uint8_t  GNO_V83_AOS_TOMB         = 0x02u;

static constexpr uint32_t GNO_V83_MAX_SHARDS       = 8u;
static constexpr uint32_t GNO_V83_MAX_REG_DIM      = 64u;

struct GnoV83Inst {
    uint8_t  op;
    uint8_t  a;
    uint16_t b;
    uint32_t c;
    uint64_t key_or_coeff;
    uint64_t val_or_imm;
    uint64_t aux;
};

struct GnoV83DagNode {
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

struct GnoV83ShardSpan {
    uint32_t off;
    uint32_t len;
};

struct GnoV83AosSlot {
    uint64_t key;
    uint64_t val;
    uint8_t  state;
};

struct alignas(16) GnoV83KvPair {
    uint64_t key;
    uint64_t val;
};

struct GnoV83Undo {
    uint32_t slot;
    uint8_t  prev_meta;
    uint64_t prev_key;
    uint64_t prev_val;
};

struct alignas(64) GnoV83ShardState {
    GnoV83AosSlot *aos;    /* LAYOUT_AOS: cap * 24 bytes */
    uint8_t       *ctrl;   /* LAYOUT_SWISS16_*: cap + 16 bytes */
    uint64_t      *keys;   /* LAYOUT_SWISS16_SPLIT: cap * 8 bytes */
    uint64_t      *vals;   /* LAYOUT_SWISS16_SPLIT: cap * 8 bytes */
    GnoV83KvPair  *pairs;  /* LAYOUT_SWISS16_PAIR: cap * 16 bytes */
    uint32_t       cap;
    uint32_t       mask;
    GnoV83Undo    *undo;
    uint32_t       undo_len;
    uint32_t       undo_cap;
    uint64_t       kv_hash;
    uint64_t       snap_kv_hash;
    uint32_t       tx_undo_mark;
    uint64_t       tx_kv_hash;
    uint8_t        in_tx;
};

struct alignas(64) GnoV83GlobalState {
    uint32_t         n_shards;
    uint32_t         reg_dim;
    GnoV83ShardState shards[GNO_V83_MAX_SHARDS];
    uint64_t         ipc_xor;
    uint64_t         snap_ipc_xor;
    uint64_t         tx_ipc_xor;
    uint8_t          in_tx;
    uint32_t         tx_commits;
    uint32_t         tx_aborts;
    uint64_t         regs[GNO_V83_MAX_REG_DIM];
    uint64_t         final_kv_hash;
    uint64_t         final_reg_hash;
    uint64_t         final_vm_digest;
    uint64_t         final_ipc_xor;
};

GNO83_HD uint64_t gno_v83_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

GNO83_HD uint64_t gno_v83_rotl64(uint64_t x, unsigned int r) {
    return (x << r) | (x >> (64u - r));
}

GNO83_HD uint64_t gno_v83_kv_term(uint64_t k, uint64_t v) {
    return gno_v83_splitmix64(k ^ gno_v83_rotl64(v, 17u));
}

GNO83_HD uint32_t gno_v83_shard_of_key(uint64_t k, uint32_t n_shards) {
    return static_cast<uint32_t>(gno_v83_splitmix64(k) & static_cast<uint64_t>(n_shards - 1u));
}

GNO83_HD uint8_t gno_v83_tag_of_hash(uint64_t h) {
    return static_cast<uint8_t>(0x80u | ((h >> 57) & 0x7Fu));
}

GNO83_DEV void gno_v83_set_ctrl(GnoV83ShardState *sh, uint32_t idx, uint8_t c) {
    sh->ctrl[idx] = c;
    if (idx < 16u) sh->ctrl[sh->cap + idx] = c;
}

template <uint32_t LAYOUT>
GNO83_DEV void gno_v83_push_undo(GnoV83ShardState *sh, uint32_t slot) {
    if (sh->undo && sh->undo_len < sh->undo_cap) {
        GnoV83Undo &e = sh->undo[sh->undo_len++];
        e.slot = slot;
        if constexpr (LAYOUT == GNO_V83_LAYOUT_AOS) {
            e.prev_meta = sh->aos[slot].state;
            e.prev_key = sh->aos[slot].key;
            e.prev_val = sh->aos[slot].val;
        } else if constexpr (LAYOUT == GNO_V83_LAYOUT_SWISS16_SPLIT) {
            e.prev_meta = sh->ctrl[slot];
            e.prev_key = sh->keys[slot];
            e.prev_val = sh->vals[slot];
        } else {
            e.prev_meta = sh->ctrl[slot];
            e.prev_key = sh->pairs[slot].key;
            e.prev_val = sh->pairs[slot].val;
        }
    }
}

template <uint32_t LAYOUT>
GNO83_DEV void gno_v83_restore_undo(GnoV83ShardState *sh, const GnoV83Undo &e) {
    if constexpr (LAYOUT == GNO_V83_LAYOUT_AOS) {
        sh->aos[e.slot].state = e.prev_meta;
        sh->aos[e.slot].key = e.prev_key;
        sh->aos[e.slot].val = e.prev_val;
    } else if constexpr (LAYOUT == GNO_V83_LAYOUT_SWISS16_SPLIT) {
        gno_v83_set_ctrl(sh, e.slot, e.prev_meta);
        sh->keys[e.slot] = e.prev_key;
        sh->vals[e.slot] = e.prev_val;
    } else {
        gno_v83_set_ctrl(sh, e.slot, e.prev_meta);
        sh->pairs[e.slot].key = e.prev_key;
        sh->pairs[e.slot].val = e.prev_val;
    }
}

template <uint32_t LAYOUT>
GNO83_DEV uint32_t gno_v83_find_slot(
    const GnoV83ShardState *sh,
    uint64_t k,
    uint64_t h,
    uint32_t *first_tomb_out
) {
    if constexpr (LAYOUT == GNO_V83_LAYOUT_AOS) {
        uint32_t idx = static_cast<uint32_t>((h >> 8) & sh->mask);
        uint32_t first_tomb = 0xFFFFFFFFu;
        for (uint32_t step = 0u; step < sh->cap; step++) {
            const GnoV83AosSlot &sl = sh->aos[idx];
            if (sl.state == 0u) {
                if (first_tomb_out) *first_tomb_out = (first_tomb != 0xFFFFFFFFu) ? first_tomb : idx;
                return 0xFFFFFFFFu;
            }
            if (sl.state == GNO_V83_AOS_OCC && sl.key == k) return idx;
            if (sl.state == GNO_V83_AOS_TOMB && first_tomb == 0xFFFFFFFFu) first_tomb = idx;
            idx = (idx + 1u) & sh->mask;
        }
        if (first_tomb_out) *first_tomb_out = first_tomb;
        return 0xFFFFFFFFu;
    } else {
        const uint8_t tag = gno_v83_tag_of_hash(h);
        uint32_t g = static_cast<uint32_t>((h >> 8) & sh->mask);
        uint32_t first_tomb = 0xFFFFFFFFu;
        const uint32_t n_groups = (sh->cap + 15u) >> 4;

#if !defined(__CUDACC__) && defined(__SSE2__)
        const __m128i v_tag   = _mm_set1_epi8(static_cast<char>(tag));
        const __m128i v_empty = _mm_setzero_si128();
        const __m128i v_tomb  = _mm_set1_epi8(static_cast<char>(GNO_V83_CTRL_TOMB));

        for (uint32_t step = 0u; step < n_groups; step++) {
            __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sh->ctrl + g));
            uint32_t mm = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_tag)));
            while (mm) {
                uint32_t b = static_cast<uint32_t>(__builtin_ctz(mm));
                uint32_t idx = (g + b) & sh->mask;
                uint64_t slot_key = (LAYOUT == GNO_V83_LAYOUT_SWISS16_SPLIT)
                    ? sh->keys[idx] : sh->pairs[idx].key;
                if (slot_key == k) return idx;
                mm &= (mm - 1u);
            }
            if (first_tomb == 0xFFFFFFFFu) {
                uint32_t tm = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_tomb)));
                if (tm) first_tomb = (g + static_cast<uint32_t>(__builtin_ctz(tm))) & sh->mask;
            }
            uint32_t em = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_empty)));
            if (em) {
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
                    uint64_t slot_key = (LAYOUT == GNO_V83_LAYOUT_SWISS16_SPLIT)
                        ? sh->keys[idx] : sh->pairs[idx].key;
                    if (slot_key == k) return idx;
                } else if (c == GNO_V83_CTRL_TOMB) {
                    if (first_tomb == 0xFFFFFFFFu) first_tomb = (g + b) & sh->mask;
                } else if (c == GNO_V83_CTRL_EMPTY) {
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
        if (first_tomb_out) *first_tomb_out = first_tomb;
        return 0xFFFFFFFFu;
    }
}

template <uint32_t LAYOUT>
GNO83_DEV uint64_t gno_v83_get_val(const GnoV83ShardState *sh, uint32_t idx) {
    if constexpr (LAYOUT == GNO_V83_LAYOUT_AOS) return sh->aos[idx].val;
    else if constexpr (LAYOUT == GNO_V83_LAYOUT_SWISS16_SPLIT) return sh->vals[idx];
    else return sh->pairs[idx].val;
}

template <uint32_t LAYOUT>
GNO83_DEV void gno_v83_set_val(GnoV83ShardState *sh, uint32_t idx, uint64_t v) {
    if constexpr (LAYOUT == GNO_V83_LAYOUT_AOS) sh->aos[idx].val = v;
    else if constexpr (LAYOUT == GNO_V83_LAYOUT_SWISS16_SPLIT) sh->vals[idx] = v;
    else sh->pairs[idx].val = v;
}

template <uint32_t LAYOUT>
GNO83_DEV void gno_v83_insert_at(GnoV83ShardState *sh, uint32_t idx, uint64_t h, uint64_t k, uint64_t v) {
    if constexpr (LAYOUT == GNO_V83_LAYOUT_AOS) {
        sh->aos[idx].state = GNO_V83_AOS_OCC;
        sh->aos[idx].key = k;
        sh->aos[idx].val = v;
    } else if constexpr (LAYOUT == GNO_V83_LAYOUT_SWISS16_SPLIT) {
        gno_v83_set_ctrl(sh, idx, gno_v83_tag_of_hash(h));
        sh->keys[idx] = k;
        sh->vals[idx] = v;
    } else {
        gno_v83_set_ctrl(sh, idx, gno_v83_tag_of_hash(h));
        sh->pairs[idx] = GnoV83KvPair{k, v};
    }
}

template <uint32_t LAYOUT>
GNO83_DEV void gno_v83_erase_at(GnoV83ShardState *sh, uint32_t idx) {
    if constexpr (LAYOUT == GNO_V83_LAYOUT_AOS) {
        sh->aos[idx].state = GNO_V83_AOS_TOMB;
        sh->aos[idx].key = 0ULL;
        sh->aos[idx].val = 0ULL;
    } else if constexpr (LAYOUT == GNO_V83_LAYOUT_SWISS16_SPLIT) {
        gno_v83_set_ctrl(sh, idx, GNO_V83_CTRL_TOMB);
        sh->keys[idx] = 0ULL;
        sh->vals[idx] = 0ULL;
    } else {
        gno_v83_set_ctrl(sh, idx, GNO_V83_CTRL_TOMB);
        sh->pairs[idx] = GnoV83KvPair{0ULL, 0ULL};
    }
}

template <uint32_t LAYOUT, bool NEEDS_UNDO>
GNO83_DEV void gno_v83_put(GnoV83ShardState *sh, uint64_t k, uint64_t v) {
    uint64_t h = gno_v83_splitmix64(k);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v83_find_slot<LAYOUT>(sh, k, h, &ins);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = gno_v83_get_val<LAYOUT>(sh, found);
        if (old_v == v) return;
        if constexpr (NEEDS_UNDO) gno_v83_push_undo<LAYOUT>(sh, found);
        sh->kv_hash ^= gno_v83_kv_term(k, old_v) ^ gno_v83_kv_term(k, v);
        gno_v83_set_val<LAYOUT>(sh, found, v);
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v83_push_undo<LAYOUT>(sh, ins);
        gno_v83_insert_at<LAYOUT>(sh, ins, h, k, v);
        sh->kv_hash ^= gno_v83_kv_term(k, v);
    }
}

template <uint32_t LAYOUT, bool NEEDS_UNDO>
GNO83_DEV void gno_v83_add(GnoV83ShardState *sh, uint64_t k, uint64_t delta) {
    uint64_t h = gno_v83_splitmix64(k);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v83_find_slot<LAYOUT>(sh, k, h, &ins);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = gno_v83_get_val<LAYOUT>(sh, found);
        uint64_t new_v = old_v + delta;
        if constexpr (NEEDS_UNDO) gno_v83_push_undo<LAYOUT>(sh, found);
        sh->kv_hash ^= gno_v83_kv_term(k, old_v) ^ gno_v83_kv_term(k, new_v);
        gno_v83_set_val<LAYOUT>(sh, found, new_v);
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v83_push_undo<LAYOUT>(sh, ins);
        gno_v83_insert_at<LAYOUT>(sh, ins, h, k, delta);
        sh->kv_hash ^= gno_v83_kv_term(k, delta);
    }
}

template <uint32_t LAYOUT, bool NEEDS_UNDO>
GNO83_DEV void gno_v83_cas(GnoV83ShardState *sh, uint64_t k, uint64_t exp_v, uint64_t new_v) {
    uint64_t h = gno_v83_splitmix64(k);
    uint32_t found = gno_v83_find_slot<LAYOUT>(sh, k, h, nullptr);
    if (found != 0xFFFFFFFFu && gno_v83_get_val<LAYOUT>(sh, found) == exp_v) {
        if constexpr (NEEDS_UNDO) gno_v83_push_undo<LAYOUT>(sh, found);
        sh->kv_hash ^= gno_v83_kv_term(k, exp_v) ^ gno_v83_kv_term(k, new_v);
        gno_v83_set_val<LAYOUT>(sh, found, new_v);
    }
}

template <uint32_t LAYOUT, bool NEEDS_UNDO>
GNO83_DEV void gno_v83_del(GnoV83ShardState *sh, uint64_t k) {
    uint64_t h = gno_v83_splitmix64(k);
    uint32_t found = gno_v83_find_slot<LAYOUT>(sh, k, h, nullptr);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = gno_v83_get_val<LAYOUT>(sh, found);
        if constexpr (NEEDS_UNDO) gno_v83_push_undo<LAYOUT>(sh, found);
        sh->kv_hash ^= gno_v83_kv_term(k, old_v);
        gno_v83_erase_at<LAYOUT>(sh, found);
    }
}

template <uint32_t LAYOUT, bool NEEDS_UNDO, uint32_t PF_DIST>
GNO83_DEV void gno_v83_exec_shard_span(
    GnoV83ShardState *sh,
    const GnoV83Inst *ops,
    uint32_t off,
    uint32_t len
) {
    const uint32_t end = off + len;
    for (uint32_t j = off; j < end; j++) {
#if !defined(__CUDACC__)
        if constexpr (PF_DIST > 0u) {
            if (j + PF_DIST < end) {
                uint64_t ph = gno_v83_splitmix64(ops[j + PF_DIST].key_or_coeff);
                uint32_t pg = static_cast<uint32_t>((ph >> 8) & sh->mask);
                if constexpr (LAYOUT == GNO_V83_LAYOUT_AOS) {
                    __builtin_prefetch(sh->aos + pg, 1, 3);
                } else if constexpr (LAYOUT == GNO_V83_LAYOUT_SWISS16_SPLIT) {
                    __builtin_prefetch(sh->ctrl + pg, 1, 3);
                    __builtin_prefetch(sh->keys + pg, 1, 3);
                    __builtin_prefetch(sh->vals + pg, 1, 3);
                } else {
                    __builtin_prefetch(sh->ctrl + pg, 1, 3);
                    __builtin_prefetch(sh->pairs + pg, 1, 3);
                }
            }
        }
#endif
        const GnoV83Inst &ins = ops[j];
        switch (ins.op) {
            case GNO_V83_OP_PUT: gno_v83_put<LAYOUT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
            case GNO_V83_OP_ADD: gno_v83_add<LAYOUT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
            case GNO_V83_OP_CAS: gno_v83_cas<LAYOUT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.aux, ins.val_or_imm); break;
            case GNO_V83_OP_DEL: gno_v83_del<LAYOUT, NEEDS_UNDO>(sh, ins.key_or_coeff); break;
            default: break;
        }
    }
}

template <uint32_t LAYOUT>
GNO83_DEV void gno_v83_shard_barrier_op(GnoV83ShardState *sh, uint32_t op) {
    if (op == GNO_V83_OP_TX_BEGIN) {
        if (!sh->in_tx) {
            sh->in_tx = 1u;
            sh->tx_undo_mark = sh->undo_len;
            sh->tx_kv_hash = sh->kv_hash;
        }
    } else if (op == GNO_V83_OP_TX_COMMIT) {
        sh->in_tx = 0u;
    } else if (op == GNO_V83_OP_TX_ABORT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                gno_v83_restore_undo<LAYOUT>(sh, sh->undo[--sh->undo_len]);
            }
            sh->kv_hash = sh->tx_kv_hash;
            sh->in_tx = 0u;
        }
    } else if (op == GNO_V83_OP_SNAPSHOT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                gno_v83_restore_undo<LAYOUT>(sh, sh->undo[--sh->undo_len]);
            }
            sh->kv_hash = sh->tx_kv_hash;
            sh->in_tx = 0u;
        }
        sh->undo_len = 0u;
        sh->snap_kv_hash = sh->kv_hash;
    } else if (op == GNO_V83_OP_CRASH_RECOVER) {
        sh->in_tx = 0u;
        for (uint32_t i = sh->undo_len; i > 0u; i--) {
            gno_v83_restore_undo<LAYOUT>(sh, sh->undo[i - 1u]);
        }
        sh->undo_len = 0u;
        sh->kv_hash = sh->snap_kv_hash;
    }
}

GNO83_HD uint64_t gno_v83_reduce_kv_hash(const GnoV83GlobalState *st) {
    uint64_t h = 0ULL;
    for (uint32_t s = 0u; s < st->n_shards; s++) h ^= st->shards[s].kv_hash;
    return h;
}

template <uint32_t LAYOUT, uint32_t PF_DIST>
GNO83_GLOBAL void gno_v83_execute_dag(
    const GnoV83DagNode *nodes,
    uint32_t n_nodes,
    const GnoV83ShardSpan *spans,
    const GnoV83Inst *sharded_os_buf,
    const GnoV83Inst *raw_affine_buf,
    const uint64_t *super_mats,
    GnoV83GlobalState *st
) {
    const uint32_t S = st->n_shards;
    const uint32_t reg_dim = st->reg_dim;
    const uint32_t N = reg_dim + 1u;
    const uint32_t mat_stride = N * N;

#ifdef __CUDACC__
    const uint32_t sid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    __shared__ uint64_t sh_out[GNO_V83_MAX_REG_DIM];
#endif

    for (uint32_t ni = 0u; ni < n_nodes; ni++) {
        const GnoV83DagNode &nd = nodes[ni];
        if (nd.kind == GNO_V83_NODE_OS_SHARDED) {
#ifdef __CUDACC__
            if (sid < S && lane == 0u) {
                const GnoV83ShardSpan sp = spans[nd.off + sid];
                if (nd.needs_undo) gno_v83_exec_shard_span<LAYOUT, true, 0u>(&st->shards[sid], sharded_os_buf, sp.off, sp.len);
                else gno_v83_exec_shard_span<LAYOUT, false, 0u>(&st->shards[sid], sharded_os_buf, sp.off, sp.len);
                if (sid == 0u) {
                    st->ipc_xor ^= nd.ipc_xor_delta;
                    st->tx_commits += nd.tx_commits_delta;
                    st->tx_aborts += nd.tx_aborts_delta;
                }
            }
            __syncthreads();
#else
            for (uint32_t s = 0u; s < S; s++) {
                const GnoV83ShardSpan sp = spans[nd.off + s];
                if (nd.needs_undo) gno_v83_exec_shard_span<LAYOUT, true, PF_DIST>(&st->shards[s], sharded_os_buf, sp.off, sp.len);
                else gno_v83_exec_shard_span<LAYOUT, false, PF_DIST>(&st->shards[s], sharded_os_buf, sp.off, sp.len);
            }
            st->ipc_xor ^= nd.ipc_xor_delta;
            st->tx_commits += nd.tx_commits_delta;
            st->tx_aborts += nd.tx_aborts_delta;
#endif
        } else if (nd.kind == GNO_V83_NODE_OS_BARRIER) {
#ifdef __CUDACC__
            if (sid < S && lane == 0u) gno_v83_shard_barrier_op<LAYOUT>(&st->shards[sid], nd.aux_id);
            if (sid == 0u && lane == 0u) {
#else
            for (uint32_t s = 0u; s < S; s++) gno_v83_shard_barrier_op<LAYOUT>(&st->shards[s], nd.aux_id);
            {
#endif
                if (nd.aux_id == GNO_V83_OP_TX_BEGIN && !st->in_tx) {
                    st->in_tx = 1u;
                    st->tx_ipc_xor = st->ipc_xor;
                } else if (nd.aux_id == GNO_V83_OP_TX_COMMIT && st->in_tx) {
                    st->in_tx = 0u;
                    st->tx_commits++;
                } else if (nd.aux_id == GNO_V83_OP_TX_ABORT && st->in_tx) {
                    st->ipc_xor = st->tx_ipc_xor;
                    st->in_tx = 0u;
                    st->tx_aborts++;
                } else if (nd.aux_id == GNO_V83_OP_SNAPSHOT) {
                    if (st->in_tx) {
                        st->ipc_xor = st->tx_ipc_xor;
                        st->in_tx = 0u;
                        st->tx_aborts++;
                    }
                    st->snap_ipc_xor = st->ipc_xor;
                } else if (nd.aux_id == GNO_V83_OP_CRASH_RECOVER) {
                    st->in_tx = 0u;
                    st->ipc_xor = st->snap_ipc_xor;
                }
            }
#ifdef __CUDACC__
            __syncthreads();
#endif
        } else if (nd.kind == GNO_V83_NODE_SUPER_MAT) {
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
            uint64_t out_r[GNO_V83_MAX_REG_DIM];
            for (uint32_t r = 0u; r < reg_dim; r++) {
                const uint64_t *row = &M[r * N];
                uint64_t acc = row[reg_dim];
                for (uint32_t j = 0u; j < reg_dim; j++) acc += row[j] * st->regs[j];
                out_r[r] = acc;
            }
            for (uint32_t r = 0u; r < reg_dim; r++) st->regs[r] = out_r[r];
#endif
        } else if (nd.kind == GNO_V83_NODE_AFF_SPARSE) {
#ifdef __CUDACC__
            if (sid == 0u && lane == 0u) {
#endif
                for (uint32_t j = nd.off; j < nd.off + nd.len; j++) {
                    const GnoV83Inst &ins = raw_affine_buf[j];
                    uint32_t moc = static_cast<uint32_t>(ins.op) - GNO_V83_OP_MAT_BASE;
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
        } else if (nd.kind == GNO_V83_NODE_BRIDGE) {
            if (nd.aux_id == GNO_V83_OP_BRIDGE_H2R) {
#ifdef __CUDACC__
                if (sid == 0u && lane < reg_dim) {
                    uint64_t kh = gno_v83_reduce_kv_hash(st);
                    st->regs[lane] = gno_v83_splitmix64(
                        kh ^ (static_cast<uint64_t>(lane + 1u) * 0x9E3779B97F4A7C15ULL)
                    );
                }
                __syncthreads();
#else
                uint64_t kh = gno_v83_reduce_kv_hash(st);
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    st->regs[r] = gno_v83_splitmix64(
                        kh ^ (static_cast<uint64_t>(r + 1u) * 0x9E3779B97F4A7C15ULL)
                    );
                }
#endif
            } else if (nd.aux_id == GNO_V83_OP_BRIDGE_R2K) {
                uint64_t ptag = static_cast<uint64_t>(nd.bridge_arg & 0xFFu);
#ifdef __CUDACC__
                if (sid < S && lane == 0u) {
                    for (uint32_t r = 0u; r < reg_dim; r++) {
                        uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                        if (gno_v83_shard_of_key(key, S) == sid) {
                            if (nd.needs_undo) gno_v83_put<LAYOUT, true>(&st->shards[sid], key, st->regs[r]);
                            else gno_v83_put<LAYOUT, false>(&st->shards[sid], key, st->regs[r]);
                        }
                    }
                }
                __syncthreads();
#else
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                    uint32_t s = gno_v83_shard_of_key(key, S);
                    if (nd.needs_undo) gno_v83_put<LAYOUT, true>(&st->shards[s], key, st->regs[r]);
                    else gno_v83_put<LAYOUT, false>(&st->shards[s], key, st->regs[r]);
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
            reg_h ^= gno_v83_splitmix64((static_cast<uint64_t>(i) << 32) ^ gno_v83_rotl64(st->regs[i], (i & 31u) + 1u));
        }
        st->final_kv_hash = gno_v83_reduce_kv_hash(st);
        st->final_reg_hash = gno_v83_splitmix64(reg_h);
        st->final_vm_digest = gno_v83_splitmix64(st->final_kv_hash ^ gno_v83_rotl64(st->final_reg_hash, 23u));
        st->final_ipc_xor = st->ipc_xor;
#ifdef __CUDACC__
    }
#endif
}

#endif /* GNO_V83_HYBRID_MEGAKERNEL_CUH */
