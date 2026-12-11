#ifndef GNO_V85_NATIVE_SLAB_OS_CUH
#define GNO_V85_NATIVE_SLAB_OS_CUH

/*
 * GPU-Native OS v8.5 (`GNO-V85-NATIVE-COALESCER-SLAB-OS`):
 *   1. Zero-Allocation Ping-Pong Geometric Slab Arena (`GnoV85ShardState`):
 *      - Pre-reserves 2 contiguous ping-pong buffers (`buf_ctrl[0..1]`, `buf_pairs[0..1]`) of `max_cap`.
 *      - Active capacity starts at `init_cap` (touching only `init_cap * 17 B` of cache) and supports
 *        BOTH O(1) same-capacity tombstone scrubbing AND O(1) 2x geometric growth (`cap -> 2 * cap`)
 *        with ZERO `malloc`/`calloc`/`free` during execution — 100% unified across CPU and CUDA SM80/SM90.
 *   2. Native C++17 / CUDA-Compatible Streaming Compiler (`gno_v85_native_coalesce_stream`):
 *      - O(1)-space backward-liveness Dead-`SNAPSHOT` elision (`last_crash_idx`).
 *      - Flat open-addressed 4-state algebraic coalescer (`PUT`/`ADD`/`DEL` mod 2^64, `CAS` per-key
 *        barrier, generation-counter O(1) reset, O(touched) flush, zero heap allocation).
 *      - Preserves exact `OP_IPC_PUSH` original stream index in `inst.c` for bit-exact `ipc_xor`.
 */

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
  #define GNO85_HD __host__ __device__ __forceinline__
  #define GNO85_DEV __device__ __forceinline__
  #define GNO85_GLOBAL __global__
#else
  #if defined(__SSE2__)
    #include <emmintrin.h>
  #endif
  #define GNO85_HD static inline
  #define GNO85_DEV static inline
  #define GNO85_GLOBAL static inline
#endif

static constexpr uint32_t GNO_V85_OP_PUT           = 0u;
static constexpr uint32_t GNO_V85_OP_GET           = 1u;
static constexpr uint32_t GNO_V85_OP_ADD           = 2u;
static constexpr uint32_t GNO_V85_OP_CAS           = 3u;
static constexpr uint32_t GNO_V85_OP_DEL           = 4u;
static constexpr uint32_t GNO_V85_OP_IPC_PUSH      = 5u;
static constexpr uint32_t GNO_V85_OP_TX_BEGIN      = 6u;
static constexpr uint32_t GNO_V85_OP_TX_COMMIT     = 7u;
static constexpr uint32_t GNO_V85_OP_TX_ABORT      = 8u;
static constexpr uint32_t GNO_V85_OP_SNAPSHOT      = 9u;
static constexpr uint32_t GNO_V85_OP_CRASH_RECOVER = 10u;
static constexpr uint32_t GNO_V85_OP_MAT_BASE      = 16u;
static constexpr uint32_t GNO_V85_OP_MAT_END       = 20u;
static constexpr uint32_t GNO_V85_OP_BRIDGE_H2R    = 21u;
static constexpr uint32_t GNO_V85_OP_BRIDGE_R2K    = 22u;

static constexpr uint8_t  GNO_V85_CTRL_EMPTY       = 0x00u;
static constexpr uint8_t  GNO_V85_CTRL_TOMB        = 0x01u;

static constexpr uint32_t GNO_V85_MAX_SHARDS       = 8u;
static constexpr uint32_t GNO_V85_MAX_REG_DIM      = 64u;

struct GnoV85Inst {
    uint8_t  op;
    uint8_t  a;
    uint16_t b;
    uint32_t c;           /* Carries original stream index for OP_IPC_PUSH */
    uint64_t key_or_coeff;
    uint64_t val_or_imm;
    uint64_t aux;
};

struct alignas(16) GnoV85KvPair {
    uint64_t key;
    uint64_t val;
};

struct GnoV85Undo {
    uint32_t slot;
    uint8_t  prev_ctrl;
    uint64_t prev_key;
    uint64_t prev_val;
};

struct GnoV85CoalEntry {
    uint64_t key;
    uint64_t val;
    uint32_t gen;
    uint8_t  state; /* 0=none, 1=PUT, 2=ADD, 3=DEL */
};

struct GnoV85CoalStats {
    uint32_t orig_len;
    uint32_t out_len;
    uint32_t orig_kv_ops;
    uint32_t out_kv_ops;
    uint32_t snapshots_elided;
    uint32_t any_needs_undo;
    uint32_t table_flushes;
};

struct alignas(64) GnoV85ShardState {
    uint8_t       *buf_ctrl[2];
    GnoV85KvPair  *buf_pairs[2];
    uint8_t        active_buf;
    uint32_t       cap;
    uint32_t       mask;
    uint32_t       max_cap;
    uint32_t       live_count;
    uint32_t       tomb_count;
    uint32_t       scrub_count;
    uint32_t       grow_count;
    uint64_t       total_probes;
    uint32_t       max_probe_steps;
    uint32_t       kv_ops_exec;
    uint32_t       dropped_inserts;
    GnoV85Undo    *undo;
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
};

struct alignas(64) GnoV85GlobalState {
    uint32_t         n_shards;
    uint32_t         reg_dim;
    GnoV85ShardState shards[GNO_V85_MAX_SHARDS];
    uint64_t         ipc_xor;
    uint64_t         snap_ipc_xor;
    uint64_t         tx_ipc_xor;
    uint8_t          in_tx;
    uint32_t         tx_commits;
    uint32_t         tx_aborts;
    uint64_t         regs[GNO_V85_MAX_REG_DIM];
    uint64_t         final_kv_hash;
    uint64_t         final_reg_hash;
    uint64_t         final_vm_digest;
    uint64_t         final_ipc_xor;
};

GNO85_HD uint64_t gno_v85_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

GNO85_HD uint64_t gno_v85_rotl64(uint64_t x, unsigned int r) {
    return (x << r) | (x >> (64u - r));
}

GNO85_HD uint64_t gno_v85_kv_term(uint64_t k, uint64_t v) {
    return gno_v85_splitmix64(k ^ gno_v85_rotl64(v, 17u));
}

GNO85_HD uint32_t gno_v85_shard_of_key(uint64_t k, uint32_t n_shards) {
    return static_cast<uint32_t>(gno_v85_splitmix64(k) & static_cast<uint64_t>(n_shards - 1u));
}

GNO85_HD uint8_t gno_v85_tag_of_hash(uint64_t h) {
    return static_cast<uint8_t>(0x80u | ((h >> 57) & 0x7Fu));
}

GNO85_HD void gno_v85_set_ctrl(uint8_t *ctrl, uint32_t cap, uint32_t idx, uint8_t c) {
    ctrl[idx] = c;
    if (idx < 16u) ctrl[cap + idx] = c;
}

/* ============================================================================
 * 1. Native C++17 / CUDA-Compatible Streaming Algebraic Coalescer
 * ============================================================================ */

GNO85_HD uint32_t gno_v85_coal_find_or_insert(
    GnoV85CoalEntry *tbl,
    uint32_t mask,
    uint32_t gen,
    uint64_t k,
    uint32_t *touched,
    uint32_t *touched_len
) {
    uint32_t idx = static_cast<uint32_t>(gno_v85_splitmix64(k) & static_cast<uint64_t>(mask));
    while (true) {
        GnoV85CoalEntry &e = tbl[idx];
        if (e.gen != gen) {
            e.key = k;
            e.val = 0ULL;
            e.gen = gen;
            e.state = 0u;
            touched[(*touched_len)++] = idx;
            return idx;
        }
        if (e.key == k) return idx;
        idx = (idx + 1u) & mask;
    }
}

GNO85_HD void gno_v85_coal_flush_all(
    GnoV85CoalEntry *tbl,
    const uint32_t *touched,
    uint32_t *touched_len,
    uint32_t *gen,
    GnoV85Inst *out,
    uint32_t *out_len,
    uint32_t *out_kv_ops
) {
    const uint32_t n = *touched_len;
    for (uint32_t i = 0u; i < n; i++) {
        const GnoV85CoalEntry &e = tbl[touched[i]];
        if (e.state == 0u) continue;
        GnoV85Inst ins{};
        ins.key_or_coeff = e.key;
        ins.val_or_imm = e.val;
        if (e.state == 1u) ins.op = static_cast<uint8_t>(GNO_V85_OP_PUT);
        else if (e.state == 2u) ins.op = static_cast<uint8_t>(GNO_V85_OP_ADD);
        else ins.op = static_cast<uint8_t>(GNO_V85_OP_DEL);
        out[(*out_len)++] = ins;
        (*out_kv_ops)++;
    }
    *touched_len = 0u;
    (*gen)++;
}

GNO85_HD GnoV85CoalStats gno_v85_native_coalesce_stream(
    const GnoV85Inst *in_insts,
    uint32_t n_in,
    GnoV85Inst *out_insts,
    GnoV85CoalEntry *coal_tbl,
    uint32_t *touched_buf,
    uint32_t coal_cap, /* power of 2 */
    bool enable_coalescing
) {
    GnoV85CoalStats st{};
    st.orig_len = n_in;

    /* Pass 0: O(1)-space backward scan for last CRASH_RECOVER + undo-liveness check */
    int64_t last_crash_idx = -1;
    for (uint32_t i = n_in; i > 0u; i--) {
        if (in_insts[i - 1u].op == GNO_V85_OP_CRASH_RECOVER) {
            last_crash_idx = static_cast<int64_t>(i - 1u);
            break;
        }
    }

    bool in_tx = false;
    bool needs_undo = (last_crash_idx >= 0);
    for (uint32_t i = 0u; i < n_in; i++) {
        uint8_t oc = in_insts[i].op;
        if (oc == GNO_V85_OP_PUT || oc == GNO_V85_OP_ADD || oc == GNO_V85_OP_CAS || oc == GNO_V85_OP_DEL) {
            st.orig_kv_ops++;
        }
        if (oc == GNO_V85_OP_TX_BEGIN) {
            in_tx = true;
        } else if (oc == GNO_V85_OP_TX_COMMIT) {
            in_tx = false;
        } else if (oc == GNO_V85_OP_TX_ABORT) {
            if (in_tx) needs_undo = true;
            in_tx = false;
        } else if (oc == GNO_V85_OP_SNAPSHOT) {
            if (in_tx) needs_undo = true;
            in_tx = false;
        } else if (oc == GNO_V85_OP_CRASH_RECOVER) {
            in_tx = false;
        }
    }
    st.any_needs_undo = needs_undo ? 1u : 0u;

    if (!enable_coalescing) {
        for (uint32_t i = 0u; i < n_in; i++) {
            GnoV85Inst ins = in_insts[i];
            if (ins.op == GNO_V85_OP_IPC_PUSH) ins.c = i;
            out_insts[i] = ins;
        }
        st.out_len = n_in;
        st.out_kv_ops = st.orig_kv_ops;
        return st;
    }

    const uint32_t mask = coal_cap - 1u;
    const uint32_t max_load = (coal_cap * 7u) / 10u;
    uint32_t gen = 1u;
    uint32_t touched_len = 0u;
    uint32_t out_len = 0u;
    uint32_t out_kv = 0u;
    in_tx = false;

    for (uint32_t i = 0u; i < n_in; i++) {
        const GnoV85Inst &ins = in_insts[i];
        const uint8_t oc = ins.op;

        if (oc == GNO_V85_OP_PUT) {
            if (touched_len >= max_load) {
                gno_v85_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
                st.table_flushes++;
            }
            uint32_t idx = gno_v85_coal_find_or_insert(coal_tbl, mask, gen, ins.key_or_coeff, touched_buf, &touched_len);
            coal_tbl[idx].state = 1u;
            coal_tbl[idx].val = ins.val_or_imm;
        } else if (oc == GNO_V85_OP_ADD) {
            if (touched_len >= max_load) {
                gno_v85_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
                st.table_flushes++;
            }
            uint32_t idx = gno_v85_coal_find_or_insert(coal_tbl, mask, gen, ins.key_or_coeff, touched_buf, &touched_len);
            uint8_t cur = coal_tbl[idx].state;
            if (cur == 0u) {
                coal_tbl[idx].state = 2u;
                coal_tbl[idx].val = ins.val_or_imm;
            } else if (cur == 1u) {
                coal_tbl[idx].val += ins.val_or_imm;
            } else if (cur == 2u) {
                coal_tbl[idx].val += ins.val_or_imm;
            } else { /* DEL then ADD(v) == PUT(v) */
                coal_tbl[idx].state = 1u;
                coal_tbl[idx].val = ins.val_or_imm;
            }
        } else if (oc == GNO_V85_OP_DEL) {
            if (touched_len >= max_load) {
                gno_v85_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
                st.table_flushes++;
            }
            uint32_t idx = gno_v85_coal_find_or_insert(coal_tbl, mask, gen, ins.key_or_coeff, touched_buf, &touched_len);
            coal_tbl[idx].state = 3u;
            coal_tbl[idx].val = 0ULL;
        } else if (oc == GNO_V85_OP_CAS) {
            /* Per-key barrier: flush only key k if pending, then emit CAS */
            uint32_t idx = static_cast<uint32_t>(gno_v85_splitmix64(ins.key_or_coeff) & static_cast<uint64_t>(mask));
            while (coal_tbl[idx].gen == gen) {
                if (coal_tbl[idx].key == ins.key_or_coeff) {
                    if (coal_tbl[idx].state != 0u) {
                        GnoV85Inst fl{};
                        fl.key_or_coeff = coal_tbl[idx].key;
                        fl.val_or_imm = coal_tbl[idx].val;
                        if (coal_tbl[idx].state == 1u) fl.op = static_cast<uint8_t>(GNO_V85_OP_PUT);
                        else if (coal_tbl[idx].state == 2u) fl.op = static_cast<uint8_t>(GNO_V85_OP_ADD);
                        else fl.op = static_cast<uint8_t>(GNO_V85_OP_DEL);
                        out_insts[out_len++] = fl;
                        out_kv++;
                        coal_tbl[idx].state = 0u;
                    }
                    break;
                }
                idx = (idx + 1u) & mask;
            }
            out_insts[out_len++] = ins;
            out_kv++;
        } else if (oc == GNO_V85_OP_GET) {
            /* Pure no-op in flat VM oracle; elided cleanly */
            continue;
        } else if (oc == GNO_V85_OP_IPC_PUSH) {
            GnoV85Inst copy = ins;
            copy.c = i; /* Preserve exact original stream index for ipc_xor */
            out_insts[out_len++] = copy;
        } else if (oc >= GNO_V85_OP_MAT_BASE && oc <= GNO_V85_OP_MAT_END) {
            /* Register-only affine op commutes with KV */
            out_insts[out_len++] = ins;
        } else if (oc == GNO_V85_OP_SNAPSHOT) {
            if (!in_tx && static_cast<int64_t>(i) > last_crash_idx) {
                st.snapshots_elided++;
                continue;
            }
            if (touched_len > 0u) {
                gno_v85_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
            }
            in_tx = false;
            out_insts[out_len++] = ins;
        } else {
            /* Barrier op: TX_BEGIN, TX_COMMIT, TX_ABORT, CRASH_RECOVER, BRIDGE_H2R, BRIDGE_R2K */
            if (touched_len > 0u) {
                gno_v85_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
            }
            if (oc == GNO_V85_OP_TX_BEGIN) in_tx = true;
            else if (oc == GNO_V85_OP_TX_COMMIT || oc == GNO_V85_OP_TX_ABORT || oc == GNO_V85_OP_CRASH_RECOVER) in_tx = false;
            out_insts[out_len++] = ins;
        }
    }

    if (touched_len > 0u) {
        gno_v85_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
    }
    st.out_len = out_len;
    st.out_kv_ops = out_kv;
    return st;
}

/* ============================================================================
 * 2. Zero-Allocation Ping-Pong Geometric Slab Arena + Pair-SoA SwissTable-16
 * ============================================================================ */

GNO85_DEV void gno_v85_push_undo(GnoV85ShardState *sh, uint32_t slot) {
    if (sh->undo && sh->undo_len < sh->undo_cap) {
        const uint8_t ab = sh->active_buf;
        GnoV85Undo &e = sh->undo[sh->undo_len++];
        e.slot = slot;
        e.prev_ctrl = sh->buf_ctrl[ab][slot];
        e.prev_key = sh->buf_pairs[ab][slot].key;
        e.prev_val = sh->buf_pairs[ab][slot].val;
    }
}

GNO85_DEV void gno_v85_rehash_slab(GnoV85ShardState *sh, uint32_t new_cap) {
    if (new_cap > sh->max_cap) new_cap = sh->max_cap;
    const uint8_t src_b = sh->active_buf;
    const uint8_t dst_b = src_b ^ 1u;
    const uint32_t old_cap = sh->cap;
    const uint32_t new_mask = new_cap - 1u;

    uint8_t *src_ctrl = sh->buf_ctrl[src_b];
    const GnoV85KvPair *src_pairs = sh->buf_pairs[src_b];
    uint8_t *dst_ctrl = sh->buf_ctrl[dst_b];
    GnoV85KvPair *dst_pairs = sh->buf_pairs[dst_b];

    memset(dst_ctrl, 0, new_cap + 16u);

    for (uint32_t i = 0u; i < old_cap; i++) {
        uint8_t c = src_ctrl[i];
        if (c >= 0x80u) {
            const GnoV85KvPair kv = src_pairs[i];
            uint64_t h = gno_v85_splitmix64(kv.key);
            uint32_t idx = static_cast<uint32_t>((h >> 8) & new_mask);
            while (dst_ctrl[idx] != GNO_V85_CTRL_EMPTY) {
                idx = (idx + 1u) & new_mask;
            }
            gno_v85_set_ctrl(dst_ctrl, new_cap, idx, c);
            dst_pairs[idx] = kv;
        }
    }

    sh->active_buf = dst_b;
    if (new_cap > old_cap) {
        sh->cap = new_cap;
        sh->mask = new_mask;
        sh->grow_count++;
    } else {
        sh->scrub_count++;
    }
    sh->tomb_count = 0u;
}

template <uint32_t REHASH_OCC_PCT>
GNO85_DEV void gno_v85_maybe_rehash(GnoV85ShardState *sh) {
    if constexpr (REHASH_OCC_PCT > 0u) {
        if (!sh->in_tx && sh->undo_len == 0u) {
            const uint64_t occ = static_cast<uint64_t>(sh->live_count + sh->tomb_count);
            if (occ * 100ULL >= static_cast<uint64_t>(sh->cap) * static_cast<uint64_t>(REHASH_OCC_PCT)) {
                uint32_t target_cap = (static_cast<uint64_t>(sh->live_count) * 100ULL >= static_cast<uint64_t>(sh->cap) * 60ULL)
                    ? (sh->cap << 1) : sh->cap;
                if (target_cap > sh->max_cap) target_cap = sh->max_cap;
                if (target_cap > sh->cap || sh->tomb_count > 0u) {
                    gno_v85_rehash_slab(sh, target_cap);
                }
            }
        }
    }
}

GNO85_DEV uint32_t gno_v85_find_slot(
    GnoV85ShardState *sh,
    uint64_t k,
    uint64_t h,
    uint32_t *first_tomb_out
) {
    const uint8_t ab = sh->active_buf;
    const uint8_t *ctrl = sh->buf_ctrl[ab];
    const GnoV85KvPair *pairs = sh->buf_pairs[ab];
    const uint8_t tag = gno_v85_tag_of_hash(h);
    uint32_t g = static_cast<uint32_t>((h >> 8) & sh->mask);
    uint32_t first_tomb = 0xFFFFFFFFu;
    const uint32_t n_groups = (sh->cap + 15u) >> 4;
    sh->kv_ops_exec++;

#if !defined(__CUDACC__) && defined(__SSE2__)
    const __m128i v_tag   = _mm_set1_epi8(static_cast<char>(tag));
    const __m128i v_empty = _mm_setzero_si128();
    const __m128i v_tomb  = _mm_set1_epi8(static_cast<char>(GNO_V85_CTRL_TOMB));

    for (uint32_t step = 0u; step < n_groups; step++) {
        __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ctrl + g));
        uint32_t mm = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_tag)));
        while (mm) {
            uint32_t b = static_cast<uint32_t>(__builtin_ctz(mm));
            uint32_t idx = (g + b) & sh->mask;
            if (pairs[idx].key == k) {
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
            uint8_t c = ctrl[g + b];
            if (c == tag) {
                uint32_t idx = (g + b) & sh->mask;
                if (pairs[idx].key == k) {
                    uint32_t ps = step + 1u;
                    sh->total_probes += ps;
                    if (ps > sh->max_probe_steps) sh->max_probe_steps = ps;
                    return idx;
                }
            } else if (c == GNO_V85_CTRL_TOMB) {
                if (first_tomb == 0xFFFFFFFFu) first_tomb = (g + b) & sh->mask;
            } else if (c == GNO_V85_CTRL_EMPTY) {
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
GNO85_DEV void gno_v85_put(GnoV85ShardState *sh, uint64_t k, uint64_t v) {
    gno_v85_maybe_rehash<REHASH_OCC_PCT>(sh);
    uint64_t h = gno_v85_splitmix64(k);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v85_find_slot(sh, k, h, &ins);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->buf_pairs[ab][found].val;
        if (old_v == v) return;
        if constexpr (NEEDS_UNDO) gno_v85_push_undo(sh, found);
        sh->kv_hash ^= gno_v85_kv_term(k, old_v) ^ gno_v85_kv_term(k, v);
        sh->buf_pairs[ab][found].val = v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v85_push_undo(sh, ins);
        if (sh->buf_ctrl[ab][ins] == GNO_V85_CTRL_TOMB) sh->tomb_count--;
        gno_v85_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins, gno_v85_tag_of_hash(h));
        sh->buf_pairs[ab][ins] = GnoV85KvPair{k, v};
        sh->live_count++;
        sh->kv_hash ^= gno_v85_kv_term(k, v);
    } else {
        sh->dropped_inserts++;
    }
}

template <uint32_t REHASH_OCC_PCT, bool NEEDS_UNDO>
GNO85_DEV void gno_v85_add(GnoV85ShardState *sh, uint64_t k, uint64_t delta) {
    gno_v85_maybe_rehash<REHASH_OCC_PCT>(sh);
    uint64_t h = gno_v85_splitmix64(k);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v85_find_slot(sh, k, h, &ins);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->buf_pairs[ab][found].val;
        uint64_t new_v = old_v + delta;
        if constexpr (NEEDS_UNDO) gno_v85_push_undo(sh, found);
        sh->kv_hash ^= gno_v85_kv_term(k, old_v) ^ gno_v85_kv_term(k, new_v);
        sh->buf_pairs[ab][found].val = new_v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v85_push_undo(sh, ins);
        if (sh->buf_ctrl[ab][ins] == GNO_V85_CTRL_TOMB) sh->tomb_count--;
        gno_v85_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins, gno_v85_tag_of_hash(h));
        sh->buf_pairs[ab][ins] = GnoV85KvPair{k, delta};
        sh->live_count++;
        sh->kv_hash ^= gno_v85_kv_term(k, delta);
    } else {
        sh->dropped_inserts++;
    }
}

template <bool NEEDS_UNDO>
GNO85_DEV void gno_v85_cas(GnoV85ShardState *sh, uint64_t k, uint64_t exp_v, uint64_t new_v) {
    uint64_t h = gno_v85_splitmix64(k);
    uint32_t found = gno_v85_find_slot(sh, k, h, nullptr);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu && sh->buf_pairs[ab][found].val == exp_v) {
        if constexpr (NEEDS_UNDO) gno_v85_push_undo(sh, found);
        sh->kv_hash ^= gno_v85_kv_term(k, exp_v) ^ gno_v85_kv_term(k, new_v);
        sh->buf_pairs[ab][found].val = new_v;
    }
}

template <uint32_t REHASH_OCC_PCT, bool NEEDS_UNDO>
GNO85_DEV void gno_v85_del(GnoV85ShardState *sh, uint64_t k) {
    uint64_t h = gno_v85_splitmix64(k);
    uint32_t found = gno_v85_find_slot(sh, k, h, nullptr);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->buf_pairs[ab][found].val;
        if constexpr (NEEDS_UNDO) gno_v85_push_undo(sh, found);
        sh->kv_hash ^= gno_v85_kv_term(k, old_v);
        gno_v85_set_ctrl(sh->buf_ctrl[ab], sh->cap, found, GNO_V85_CTRL_TOMB);
        sh->buf_pairs[ab][found] = GnoV85KvPair{0ULL, 0ULL};
        sh->live_count--;
        sh->tomb_count++;
        gno_v85_maybe_rehash<REHASH_OCC_PCT>(sh);
    }
}

GNO85_DEV void gno_v85_shard_barrier_op(GnoV85ShardState *sh, uint32_t op) {
    const uint8_t ab = sh->active_buf;
    if (op == GNO_V85_OP_TX_BEGIN) {
        if (!sh->in_tx) {
            sh->in_tx = 1u;
            sh->tx_undo_mark = sh->undo_len;
            sh->tx_kv_hash = sh->kv_hash;
            sh->tx_live_count = sh->live_count;
            sh->tx_tomb_count = sh->tomb_count;
        }
    } else if (op == GNO_V85_OP_TX_COMMIT) {
        sh->in_tx = 0u;
    } else if (op == GNO_V85_OP_TX_ABORT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                const GnoV85Undo &e = sh->undo[--sh->undo_len];
                gno_v85_set_ctrl(sh->buf_ctrl[ab], sh->cap, e.slot, e.prev_ctrl);
                sh->buf_pairs[ab][e.slot] = GnoV85KvPair{e.prev_key, e.prev_val};
            }
            sh->kv_hash = sh->tx_kv_hash;
            sh->live_count = sh->tx_live_count;
            sh->tomb_count = sh->tx_tomb_count;
            sh->in_tx = 0u;
        }
    } else if (op == GNO_V85_OP_SNAPSHOT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                const GnoV85Undo &e = sh->undo[--sh->undo_len];
                gno_v85_set_ctrl(sh->buf_ctrl[ab], sh->cap, e.slot, e.prev_ctrl);
                sh->buf_pairs[ab][e.slot] = GnoV85KvPair{e.prev_key, e.prev_val};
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
    } else if (op == GNO_V85_OP_CRASH_RECOVER) {
        sh->in_tx = 0u;
        for (uint32_t i = sh->undo_len; i > 0u; i--) {
            const GnoV85Undo &e = sh->undo[i - 1u];
            gno_v85_set_ctrl(sh->buf_ctrl[ab], sh->cap, e.slot, e.prev_ctrl);
            sh->buf_pairs[ab][e.slot] = GnoV85KvPair{e.prev_key, e.prev_val};
        }
        sh->undo_len = 0u;
        sh->kv_hash = sh->snap_kv_hash;
        sh->live_count = sh->snap_live_count;
        sh->tomb_count = sh->snap_tomb_count;
    }
}

GNO85_HD uint64_t gno_v85_reduce_kv_hash(const GnoV85GlobalState *st) {
    uint64_t h = 0ULL;
    for (uint32_t s = 0u; s < st->n_shards; s++) h ^= st->shards[s].kv_hash;
    return h;
}

template <uint32_t REHASH_OCC_PCT, bool NEEDS_UNDO, uint32_t PF_DIST>
GNO85_GLOBAL void gno_v85_execute_stream(
    const GnoV85Inst *ops,
    uint32_t n_ops,
    GnoV85GlobalState *st
) {
    const uint32_t S = st->n_shards;
    const uint32_t reg_dim = st->reg_dim;

#ifdef __CUDACC__
    const uint32_t sid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
#endif

    for (uint32_t j = 0u; j < n_ops; j++) {
#if !defined(__CUDACC__)
        if constexpr (PF_DIST > 0u) {
            if (j + PF_DIST < n_ops) {
                const GnoV85Inst &pf = ops[j + PF_DIST];
                if (pf.op <= GNO_V85_OP_DEL) {
                    uint64_t ph = gno_v85_splitmix64(pf.key_or_coeff);
                    uint32_t ps = static_cast<uint32_t>(ph & static_cast<uint64_t>(S - 1u));
                    const GnoV85ShardState &psh = st->shards[ps];
                    uint32_t pg = static_cast<uint32_t>((ph >> 8) & psh.mask);
                    const uint8_t ab = psh.active_buf;
                    __builtin_prefetch(psh.buf_ctrl[ab] + pg, 1, 3);
                    __builtin_prefetch(psh.buf_pairs[ab] + pg, 1, 3);
                }
            }
        }
#endif
        const GnoV85Inst &ins = ops[j];
        const uint32_t oc = ins.op;
        if (oc <= GNO_V85_OP_DEL) {
            uint32_t s = gno_v85_shard_of_key(ins.key_or_coeff, S);
#ifdef __CUDACC__
            if (sid == s && lane == 0u) {
#endif
                GnoV85ShardState *sh = &st->shards[s];
                switch (oc) {
                    case GNO_V85_OP_PUT: gno_v85_put<REHASH_OCC_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
                    case GNO_V85_OP_ADD: gno_v85_add<REHASH_OCC_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
                    case GNO_V85_OP_CAS: gno_v85_cas<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.aux, ins.val_or_imm); break;
                    case GNO_V85_OP_DEL: gno_v85_del<REHASH_OCC_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff); break;
                    default: break;
                }
#ifdef __CUDACC__
            }
#endif
        } else if (oc == GNO_V85_OP_IPC_PUSH) {
#ifdef __CUDACC__
            if (sid == 0u && lane == 0u) {
#endif
                uint64_t idx64 = static_cast<uint64_t>(ins.c);
                uint64_t mix = (idx64 << 16) | (static_cast<uint64_t>(ins.a) << 8) | static_cast<uint64_t>(ins.b & 0xFFu);
                st->ipc_xor ^= gno_v85_splitmix64(mix) ^ gno_v85_rotl64(ins.val_or_imm, 23u);
#ifdef __CUDACC__
            }
#endif
        } else if (oc >= GNO_V85_OP_TX_BEGIN && oc <= GNO_V85_OP_CRASH_RECOVER) {
#ifdef __CUDACC__
            __syncthreads();
            if (sid < S && lane == 0u) gno_v85_shard_barrier_op(&st->shards[sid], oc);
            if (sid == 0u && lane == 0u) {
#else
            for (uint32_t s = 0u; s < S; s++) gno_v85_shard_barrier_op(&st->shards[s], oc);
            {
#endif
                if (oc == GNO_V85_OP_TX_BEGIN && !st->in_tx) {
                    st->in_tx = 1u;
                    st->tx_ipc_xor = st->ipc_xor;
                } else if (oc == GNO_V85_OP_TX_COMMIT && st->in_tx) {
                    st->in_tx = 0u;
                    st->tx_commits++;
                } else if (oc == GNO_V85_OP_TX_ABORT && st->in_tx) {
                    st->ipc_xor = st->tx_ipc_xor;
                    st->in_tx = 0u;
                    st->tx_aborts++;
                } else if (oc == GNO_V85_OP_SNAPSHOT) {
                    if (st->in_tx) {
                        st->ipc_xor = st->tx_ipc_xor;
                        st->in_tx = 0u;
                        st->tx_aborts++;
                    }
                    st->snap_ipc_xor = st->ipc_xor;
                } else if (oc == GNO_V85_OP_CRASH_RECOVER) {
                    st->in_tx = 0u;
                    st->ipc_xor = st->snap_ipc_xor;
                }
            }
#ifdef __CUDACC__
            __syncthreads();
#endif
        } else if (oc >= GNO_V85_OP_MAT_BASE && oc <= GNO_V85_OP_MAT_END) {
#ifdef __CUDACC__
            if (sid == 0u && lane == 0u) {
#endif
                uint32_t moc = oc - GNO_V85_OP_MAT_BASE;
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
#ifdef __CUDACC__
            }
#endif
        } else if (oc == GNO_V85_OP_BRIDGE_H2R) {
#ifdef __CUDACC__
            __syncthreads();
            if (sid == 0u && lane < reg_dim) {
                uint64_t kh = gno_v85_reduce_kv_hash(st);
                st->regs[lane] = gno_v85_splitmix64(kh ^ (static_cast<uint64_t>(lane + 1u) * 0x9E3779B97F4A7C15ULL));
            }
            __syncthreads();
#else
            uint64_t kh = gno_v85_reduce_kv_hash(st);
            for (uint32_t r = 0u; r < reg_dim; r++) {
                st->regs[r] = gno_v85_splitmix64(kh ^ (static_cast<uint64_t>(r + 1u) * 0x9E3779B97F4A7C15ULL));
            }
#endif
        } else if (oc == GNO_V85_OP_BRIDGE_R2K) {
            uint64_t ptag = static_cast<uint64_t>(ins.a & 0xFFu);
#ifdef __CUDACC__
            __syncthreads();
            if (sid < S && lane == 0u) {
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                    if (gno_v85_shard_of_key(key, S) == sid) {
                        gno_v85_put<REHASH_OCC_PCT, NEEDS_UNDO>(&st->shards[sid], key, st->regs[r]);
                    }
                }
            }
            __syncthreads();
#else
            for (uint32_t r = 0u; r < reg_dim; r++) {
                uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                uint32_t s = gno_v85_shard_of_key(key, S);
                gno_v85_put<REHASH_OCC_PCT, NEEDS_UNDO>(&st->shards[s], key, st->regs[r]);
            }
#endif
        }
    }

#ifdef __CUDACC__
    __syncthreads();
    if (sid == 0u && lane == 0u) {
#endif
        uint64_t reg_h = 0x9E3779B97F4A7C15ULL;
        for (uint32_t i = 0u; i < reg_dim; i++) {
            reg_h ^= gno_v85_splitmix64((static_cast<uint64_t>(i) << 32) ^ gno_v85_rotl64(st->regs[i], (i & 31u) + 1u));
        }
        st->final_kv_hash = gno_v85_reduce_kv_hash(st);
        st->final_reg_hash = gno_v85_splitmix64(reg_h);
        st->final_vm_digest = gno_v85_splitmix64(st->final_kv_hash ^ gno_v85_rotl64(st->final_reg_hash, 23u));
        st->final_ipc_xor = st->ipc_xor;
#ifdef __CUDACC__
    }
#endif
}

#endif /* GNO_V85_NATIVE_SLAB_OS_CUH */
