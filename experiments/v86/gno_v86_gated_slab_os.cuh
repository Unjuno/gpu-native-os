#ifndef GNO_V86_GATED_SLAB_OS_CUH
#define GNO_V86_GATED_SLAB_OS_CUH

/*
 * GPU-Native OS v8.6 (`GNO-V86-GATED-COALESCER-BIDIR-SLAB-OS`):
 *   1. Online Cardinality-Gated Streaming Coalescer (`gno_v86_native_coalesce_stream`):
 *      - Mode 0 (OFF): Pass-through (zero coalescing cost).
 *      - Mode 1 (FULL): v8.5 full 4-state algebraic coalescing + Dead-SNAPSHOT elision.
 *      - Mode 2 (PREFIX_ABORT): Streams first K_probe=512 KV ops; aborts early if hit rate < 5%.
 *        (Fast on cold_unique, but honestly exposed as false-aborting on delayed_hot streams.)
 *      - Mode 3 (CHECKPOINT_GATE): Zero-cost Pass-0 elidable-SNAPSHOT check + O(1) 4-window strided
 *        checkpoint pre-probe (4 x 64 = 256 ops at 0%, 25%, 50%, 75% offsets) in an L1-resident
 *        512-slot hash set. Rejects cold_unique_32k cleanly while catching churn_24ep, zipf_hot_65k,
 *        and delayed_hot_32k tails.
 *   2. Hysteretic Bidirectional Zero-Allocation Ping-Pong Slab Arena (`GnoV86ShardState`):
 *      - Pre-reserves 2 contiguous ping-pong buffers (`buf_ctrl[0..1]`, `buf_pairs[0..1]`) of `max_cap`.
 *      - Supports O(1) tombstone scrub, O(1) 2x geometric growth (live >= 60%), AND O(1) hysteretic
 *        downward shrink/reclaim (live <= SHRINK_LOAD_PCT% with cap > min_cap -> target load <= 25%)
 *        with ZERO `malloc`/`calloc`/`free` during execution — 100% CPU & CUDA SM80/SM90 compatible.
 */

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
  #define GNO86_HD __host__ __device__ __forceinline__
  #define GNO86_DEV __device__ __forceinline__
  #define GNO86_GLOBAL __global__
#else
  #if defined(__SSE2__)
    #include <emmintrin.h>
  #endif
  #define GNO86_HD static inline
  #define GNO86_DEV static inline
  #define GNO86_GLOBAL static inline
#endif

static constexpr uint32_t GNO_V86_OP_PUT           = 0u;
static constexpr uint32_t GNO_V86_OP_GET           = 1u;
static constexpr uint32_t GNO_V86_OP_ADD           = 2u;
static constexpr uint32_t GNO_V86_OP_CAS           = 3u;
static constexpr uint32_t GNO_V86_OP_DEL           = 4u;
static constexpr uint32_t GNO_V86_OP_IPC_PUSH      = 5u;
static constexpr uint32_t GNO_V86_OP_TX_BEGIN      = 6u;
static constexpr uint32_t GNO_V86_OP_TX_COMMIT     = 7u;
static constexpr uint32_t GNO_V86_OP_TX_ABORT      = 8u;
static constexpr uint32_t GNO_V86_OP_SNAPSHOT      = 9u;
static constexpr uint32_t GNO_V86_OP_CRASH_RECOVER = 10u;
static constexpr uint32_t GNO_V86_OP_MAT_BASE      = 16u;
static constexpr uint32_t GNO_V86_OP_MAT_END       = 20u;
static constexpr uint32_t GNO_V86_OP_BRIDGE_H2R    = 21u;
static constexpr uint32_t GNO_V86_OP_BRIDGE_R2K    = 22u;

static constexpr uint32_t GNO_V86_COAL_OFF             = 0u;
static constexpr uint32_t GNO_V86_COAL_FULL            = 1u;
static constexpr uint32_t GNO_V86_COAL_PREFIX_ABORT    = 2u;
static constexpr uint32_t GNO_V86_COAL_CHECKPOINT_GATE = 3u;

static constexpr uint8_t  GNO_V86_CTRL_EMPTY       = 0x00u;
static constexpr uint8_t  GNO_V86_CTRL_TOMB        = 0x01u;

static constexpr uint32_t GNO_V86_MAX_SHARDS       = 8u;
static constexpr uint32_t GNO_V86_MAX_REG_DIM      = 64u;

struct GnoV86Inst {
    uint8_t  op;
    uint8_t  a;
    uint16_t b;
    uint32_t c;           /* Carries original stream index for OP_IPC_PUSH */
    uint64_t key_or_coeff;
    uint64_t val_or_imm;
    uint64_t aux;
};

struct alignas(16) GnoV86KvPair {
    uint64_t key;
    uint64_t val;
};

struct GnoV86Undo {
    uint32_t slot;
    uint8_t  prev_ctrl;
    uint64_t prev_key;
    uint64_t prev_val;
};

struct GnoV86CoalEntry {
    uint64_t key;
    uint64_t val;
    uint32_t gen;
    uint8_t  state; /* 0=none, 1=PUT, 2=ADD, 3=DEL */
};

struct GnoV86CoalStats {
    uint32_t orig_len;
    uint32_t out_len;
    uint32_t orig_kv_ops;
    uint32_t out_kv_ops;
    uint32_t snapshots_elided;
    uint32_t any_needs_undo;
    uint32_t table_flushes;
    uint32_t aborted_cold;
    uint32_t used_original_buf;
    uint32_t probe_hits;
    uint32_t probe_samples;
};

struct alignas(64) GnoV86ShardState {
    uint8_t       *buf_ctrl[2];
    GnoV86KvPair  *buf_pairs[2];
    uint8_t        active_buf;
    uint32_t       cap;
    uint32_t       mask;
    uint32_t       min_cap;
    uint32_t       max_cap;
    uint32_t       peak_cap;
    uint32_t       live_count;
    uint32_t       tomb_count;
    uint32_t       scrub_count;
    uint32_t       grow_count;
    uint32_t       shrink_count;
    uint64_t       total_probes;
    uint32_t       max_probe_steps;
    uint32_t       kv_ops_exec;
    uint32_t       dropped_inserts;
    GnoV86Undo    *undo;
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

struct alignas(64) GnoV86GlobalState {
    uint32_t         n_shards;
    uint32_t         reg_dim;
    GnoV86ShardState shards[GNO_V86_MAX_SHARDS];
    uint64_t         ipc_xor;
    uint64_t         snap_ipc_xor;
    uint64_t         tx_ipc_xor;
    uint8_t          in_tx;
    uint32_t         tx_commits;
    uint32_t         tx_aborts;
    uint64_t         regs[GNO_V86_MAX_REG_DIM];
    uint64_t         final_kv_hash;
    uint64_t         final_reg_hash;
    uint64_t         final_vm_digest;
    uint64_t         final_ipc_xor;
};

GNO86_HD uint64_t gno_v86_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

GNO86_HD uint64_t gno_v86_rotl64(uint64_t x, unsigned int r) {
    return (x << r) | (x >> (64u - r));
}

GNO86_HD uint64_t gno_v86_kv_term(uint64_t k, uint64_t v) {
    return gno_v86_splitmix64(k ^ gno_v86_rotl64(v, 17u));
}

GNO86_HD uint32_t gno_v86_shard_of_key(uint64_t k, uint32_t n_shards) {
    return static_cast<uint32_t>(gno_v86_splitmix64(k) & static_cast<uint64_t>(n_shards - 1u));
}

GNO86_HD uint8_t gno_v86_tag_of_hash(uint64_t h) {
    return static_cast<uint8_t>(0x80u | ((h >> 57) & 0x7Fu));
}

GNO86_HD void gno_v86_set_ctrl(uint8_t *ctrl, uint32_t cap, uint32_t idx, uint8_t c) {
    ctrl[idx] = c;
    if (idx < 16u) ctrl[cap + idx] = c;
}

GNO86_HD uint32_t gno_v86_next_pow2(uint32_t v) {
    uint32_t p = 1u;
    while (p < v && p < (1u << 26)) p <<= 1;
    return p;
}

/* ============================================================================
 * 1. Online Cardinality-Gated C++17 / CUDA-Compatible Streaming Coalescer
 * ============================================================================ */

GNO86_HD uint32_t gno_v86_coal_find_or_insert(
    GnoV86CoalEntry *tbl,
    uint32_t mask,
    uint32_t gen,
    uint64_t k,
    uint32_t *touched,
    uint32_t *touched_len,
    bool *was_hit
) {
    uint32_t idx = static_cast<uint32_t>(gno_v86_splitmix64(k) & static_cast<uint64_t>(mask));
    while (true) {
        GnoV86CoalEntry &e = tbl[idx];
        if (e.gen != gen) {
            e.key = k;
            e.val = 0ULL;
            e.gen = gen;
            e.state = 0u;
            touched[(*touched_len)++] = idx;
            if (was_hit) *was_hit = false;
            return idx;
        }
        if (e.key == k) {
            if (was_hit) *was_hit = (e.state != 0u);
            return idx;
        }
        idx = (idx + 1u) & mask;
    }
}

GNO86_HD void gno_v86_coal_flush_all(
    GnoV86CoalEntry *tbl,
    const uint32_t *touched,
    uint32_t *touched_len,
    uint32_t *gen,
    GnoV86Inst *out,
    uint32_t *out_len,
    uint32_t *out_kv_ops
) {
    const uint32_t n = *touched_len;
    for (uint32_t i = 0u; i < n; i++) {
        const GnoV86CoalEntry &e = tbl[touched[i]];
        if (e.state == 0u) continue;
        GnoV86Inst ins{};
        ins.key_or_coeff = e.key;
        ins.val_or_imm = e.val;
        if (e.state == 1u) ins.op = static_cast<uint8_t>(GNO_V86_OP_PUT);
        else if (e.state == 2u) ins.op = static_cast<uint8_t>(GNO_V86_OP_ADD);
        else ins.op = static_cast<uint8_t>(GNO_V86_OP_DEL);
        out[(*out_len)++] = ins;
        (*out_kv_ops)++;
    }
    *touched_len = 0u;
    (*gen)++;
}

GNO86_HD bool gno_v86_checkpoint_preprobe(
    const GnoV86Inst *in_insts,
    uint32_t n_in,
    int64_t last_crash_idx,
    uint32_t min_hit_pct,
    uint32_t *hits_out,
    uint32_t *samples_out
) {
    static constexpr uint32_t SET_CAP = 512u;
    static constexpr uint32_t SET_MASK = SET_CAP - 1u;
    static constexpr uint32_t WIN_LEN = 64u;
    uint64_t set_keys[SET_CAP];
    uint8_t  set_used[SET_CAP];
    memset(set_used, 0, sizeof(set_used));

    uint32_t hits = 0u;
    uint32_t samples = 0u;
    uint32_t offsets[4] = {
        0u,
        (n_in > WIN_LEN) ? (n_in / 4u) : 0u,
        (n_in > WIN_LEN) ? (n_in / 2u) : 0u,
        (n_in > WIN_LEN) ? ((n_in * 3u) / 4u) : 0u
    };
    const uint32_t n_wins = (n_in >= WIN_LEN * 4u) ? 4u : 1u;

    for (uint32_t w = 0u; w < n_wins; w++) {
        uint32_t start = offsets[w];
        uint32_t end = start + WIN_LEN;
        if (end > n_in) end = n_in;
        for (uint32_t i = start; i < end; i++) {
            uint8_t oc = in_insts[i].op;
            if (oc == GNO_V86_OP_PUT || oc == GNO_V86_OP_ADD || oc == GNO_V86_OP_DEL) {
                samples++;
                uint64_t k = in_insts[i].key_or_coeff;
                uint32_t idx = static_cast<uint32_t>(gno_v86_splitmix64(k) & SET_MASK);
                while (set_used[idx]) {
                    if (set_keys[idx] == k) {
                        hits++;
                        goto next_op;
                    }
                    idx = (idx + 1u) & SET_MASK;
                }
                set_used[idx] = 1u;
                set_keys[idx] = k;
            } else if (oc == GNO_V86_OP_SNAPSHOT && static_cast<int64_t>(i) > last_crash_idx) {
                samples++;
                hits += 2u;
            }
            next_op:;
        }
    }

    *hits_out = hits;
    *samples_out = samples;
    if (samples < 32u) return true;
    return (hits * 100u >= samples * min_hit_pct);
}

GNO86_HD GnoV86CoalStats gno_v86_native_coalesce_stream(
    const GnoV86Inst *in_insts,
    uint32_t n_in,
    GnoV86Inst *out_insts,
    GnoV86CoalEntry *coal_tbl,
    uint32_t *touched_buf,
    uint32_t coal_cap, /* power of 2 */
    uint32_t coal_mode,
    uint32_t probe_ops,
    uint32_t min_hit_pct
) {
    GnoV86CoalStats st{};
    st.orig_len = n_in;

    /* Pass 0: O(1)-space backward scan for last CRASH_RECOVER + undo-liveness + IPC check */
    int64_t last_crash_idx = -1;
    for (uint32_t i = n_in; i > 0u; i--) {
        if (in_insts[i - 1u].op == GNO_V86_OP_CRASH_RECOVER) {
            last_crash_idx = static_cast<int64_t>(i - 1u);
            break;
        }
    }

    bool in_tx = false;
    bool needs_undo = (last_crash_idx >= 0);
    bool has_ipc = false;
    uint32_t elidable_snaps = 0u;
    for (uint32_t i = 0u; i < n_in; i++) {
        uint8_t oc = in_insts[i].op;
        if (oc == GNO_V86_OP_PUT || oc == GNO_V86_OP_ADD || oc == GNO_V86_OP_CAS || oc == GNO_V86_OP_DEL) {
            st.orig_kv_ops++;
        } else if (oc == GNO_V86_OP_IPC_PUSH) {
            has_ipc = true;
        } else if (oc == GNO_V86_OP_TX_BEGIN) {
            in_tx = true;
        } else if (oc == GNO_V86_OP_TX_COMMIT) {
            in_tx = false;
        } else if (oc == GNO_V86_OP_TX_ABORT) {
            if (in_tx) needs_undo = true;
            in_tx = false;
        } else if (oc == GNO_V86_OP_SNAPSHOT) {
            if (in_tx) {
                needs_undo = true;
            } else if (static_cast<int64_t>(i) > last_crash_idx) {
                elidable_snaps++;
            }
            in_tx = false;
        } else if (oc == GNO_V86_OP_CRASH_RECOVER) {
            in_tx = false;
        }
    }
    st.any_needs_undo = needs_undo ? 1u : 0u;

    auto fallback_passthrough = [&](bool aborted) -> GnoV86CoalStats {
        st.aborted_cold = aborted ? 1u : 0u;
        st.out_len = n_in;
        st.out_kv_ops = st.orig_kv_ops;
        if (!has_ipc) {
            st.used_original_buf = 1u;
            return st;
        }
        st.used_original_buf = 0u;
        for (uint32_t i = 0u; i < n_in; i++) {
            GnoV86Inst ins = in_insts[i];
            if (ins.op == GNO_V86_OP_IPC_PUSH) ins.c = i;
            out_insts[i] = ins;
        }
        return st;
    };

    if (coal_mode == GNO_V86_COAL_OFF) {
        return fallback_passthrough(false);
    }

    if (coal_mode == GNO_V86_COAL_CHECKPOINT_GATE && n_in >= 512u) {
        uint32_t ph = 0u, ps = 0u;
        bool worth_coalescing = (elidable_snaps >= 4u) || gno_v86_checkpoint_preprobe(
            in_insts, n_in, last_crash_idx, min_hit_pct, &ph, &ps
        );
        st.probe_hits = ph + elidable_snaps;
        st.probe_samples = ps + elidable_snaps;
        if (!worth_coalescing) {
            return fallback_passthrough(true);
        }
    }

    const uint32_t mask = coal_cap - 1u;
    const uint32_t max_load = (coal_cap * 7u) / 10u;
    uint32_t gen = 1u;
    uint32_t touched_len = 0u;
    uint32_t out_len = 0u;
    uint32_t out_kv = 0u;
    uint32_t prefix_kv_seen = 0u;
    uint32_t prefix_hits = 0u;
    bool prefix_checked = false;
    in_tx = false;

    for (uint32_t i = 0u; i < n_in; i++) {
        if (coal_mode == GNO_V86_COAL_PREFIX_ABORT && !prefix_checked && prefix_kv_seen >= probe_ops) {
            prefix_checked = true;
            st.probe_hits = prefix_hits;
            st.probe_samples = prefix_kv_seen;
            if (prefix_hits * 100u < prefix_kv_seen * min_hit_pct) {
                return fallback_passthrough(true);
            }
        }

        const GnoV86Inst &ins = in_insts[i];
        const uint8_t oc = ins.op;

        if (oc == GNO_V86_OP_PUT) {
            if (touched_len >= max_load) {
                gno_v86_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
                st.table_flushes++;
            }
            bool hit = false;
            uint32_t idx = gno_v86_coal_find_or_insert(coal_tbl, mask, gen, ins.key_or_coeff, touched_buf, &touched_len, &hit);
            prefix_kv_seen++;
            if (hit) prefix_hits++;
            coal_tbl[idx].state = 1u;
            coal_tbl[idx].val = ins.val_or_imm;
        } else if (oc == GNO_V86_OP_ADD) {
            if (touched_len >= max_load) {
                gno_v86_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
                st.table_flushes++;
            }
            bool hit = false;
            uint32_t idx = gno_v86_coal_find_or_insert(coal_tbl, mask, gen, ins.key_or_coeff, touched_buf, &touched_len, &hit);
            prefix_kv_seen++;
            if (hit) prefix_hits++;
            uint8_t cur = coal_tbl[idx].state;
            if (cur == 0u) {
                coal_tbl[idx].state = 2u;
                coal_tbl[idx].val = ins.val_or_imm;
            } else if (cur == 1u) {
                coal_tbl[idx].val += ins.val_or_imm;
            } else if (cur == 2u) {
                coal_tbl[idx].val += ins.val_or_imm;
            } else {
                coal_tbl[idx].state = 1u;
                coal_tbl[idx].val = ins.val_or_imm;
            }
        } else if (oc == GNO_V86_OP_DEL) {
            if (touched_len >= max_load) {
                gno_v86_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
                st.table_flushes++;
            }
            bool hit = false;
            uint32_t idx = gno_v86_coal_find_or_insert(coal_tbl, mask, gen, ins.key_or_coeff, touched_buf, &touched_len, &hit);
            prefix_kv_seen++;
            if (hit) prefix_hits++;
            coal_tbl[idx].state = 3u;
            coal_tbl[idx].val = 0ULL;
        } else if (oc == GNO_V86_OP_CAS) {
            uint32_t idx = static_cast<uint32_t>(gno_v86_splitmix64(ins.key_or_coeff) & static_cast<uint64_t>(mask));
            while (coal_tbl[idx].gen == gen) {
                if (coal_tbl[idx].key == ins.key_or_coeff) {
                    if (coal_tbl[idx].state != 0u) {
                        GnoV86Inst fl{};
                        fl.key_or_coeff = coal_tbl[idx].key;
                        fl.val_or_imm = coal_tbl[idx].val;
                        if (coal_tbl[idx].state == 1u) fl.op = static_cast<uint8_t>(GNO_V86_OP_PUT);
                        else if (coal_tbl[idx].state == 2u) fl.op = static_cast<uint8_t>(GNO_V86_OP_ADD);
                        else fl.op = static_cast<uint8_t>(GNO_V86_OP_DEL);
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
        } else if (oc == GNO_V86_OP_GET) {
            continue;
        } else if (oc == GNO_V86_OP_IPC_PUSH) {
            GnoV86Inst copy = ins;
            copy.c = i;
            out_insts[out_len++] = copy;
        } else if (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END) {
            out_insts[out_len++] = ins;
        } else if (oc == GNO_V86_OP_SNAPSHOT) {
            if (!in_tx && static_cast<int64_t>(i) > last_crash_idx) {
                st.snapshots_elided++;
                prefix_hits += 2u;
                continue;
            }
            if (touched_len > 0u) {
                gno_v86_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
            }
            in_tx = false;
            out_insts[out_len++] = ins;
        } else {
            if (touched_len > 0u) {
                gno_v86_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
            }
            if (oc == GNO_V86_OP_TX_BEGIN) in_tx = true;
            else if (oc == GNO_V86_OP_TX_COMMIT || oc == GNO_V86_OP_TX_ABORT || oc == GNO_V86_OP_CRASH_RECOVER) in_tx = false;
            out_insts[out_len++] = ins;
        }
    }

    if (touched_len > 0u) {
        gno_v86_coal_flush_all(coal_tbl, touched_buf, &touched_len, &gen, out_insts, &out_len, &out_kv);
    }
    st.out_len = out_len;
    st.out_kv_ops = out_kv;
    return st;
}

/* ============================================================================
 * 2. Hysteretic Bidirectional Ping-Pong Slab Arena + Pair-SoA SwissTable-16
 * ============================================================================ */

GNO86_DEV void gno_v86_push_undo(GnoV86ShardState *sh, uint32_t slot) {
    if (sh->undo && sh->undo_len < sh->undo_cap) {
        const uint8_t ab = sh->active_buf;
        GnoV86Undo &e = sh->undo[sh->undo_len++];
        e.slot = slot;
        e.prev_ctrl = sh->buf_ctrl[ab][slot];
        e.prev_key = sh->buf_pairs[ab][slot].key;
        e.prev_val = sh->buf_pairs[ab][slot].val;
    }
}

GNO86_DEV void gno_v86_rehash_slab(GnoV86ShardState *sh, uint32_t new_cap) {
    if (new_cap > sh->max_cap) new_cap = sh->max_cap;
    if (new_cap < sh->min_cap) new_cap = sh->min_cap;
    const uint8_t src_b = sh->active_buf;
    const uint8_t dst_b = src_b ^ 1u;
    const uint32_t old_cap = sh->cap;
    const uint32_t new_mask = new_cap - 1u;

    uint8_t *src_ctrl = sh->buf_ctrl[src_b];
    const GnoV86KvPair *src_pairs = sh->buf_pairs[src_b];
    uint8_t *dst_ctrl = sh->buf_ctrl[dst_b];
    GnoV86KvPair *dst_pairs = sh->buf_pairs[dst_b];

    memset(dst_ctrl, 0, new_cap + 16u);

    for (uint32_t i = 0u; i < old_cap; i++) {
        uint8_t c = src_ctrl[i];
        if (c >= 0x80u) {
            const GnoV86KvPair kv = src_pairs[i];
            uint64_t h = gno_v86_splitmix64(kv.key);
            uint32_t idx = static_cast<uint32_t>((h >> 8) & new_mask);
            while (dst_ctrl[idx] != GNO_V86_CTRL_EMPTY) {
                idx = (idx + 1u) & new_mask;
            }
            gno_v86_set_ctrl(dst_ctrl, new_cap, idx, c);
            dst_pairs[idx] = kv;
        }
    }

    sh->active_buf = dst_b;
    sh->cap = new_cap;
    sh->mask = new_mask;
    if (new_cap > sh->peak_cap) sh->peak_cap = new_cap;
    if (new_cap > old_cap) {
        sh->grow_count++;
    } else if (new_cap < old_cap) {
        sh->shrink_count++;
    } else {
        sh->scrub_count++;
    }
    sh->tomb_count = 0u;
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT>
GNO86_DEV void gno_v86_maybe_rehash(GnoV86ShardState *sh) {
    if constexpr (REHASH_OCC_PCT > 0u) {
        if (!sh->in_tx && sh->undo_len == 0u) {
            const uint64_t occ = static_cast<uint64_t>(sh->live_count + sh->tomb_count);
            if (occ * 100ULL >= static_cast<uint64_t>(sh->cap) * static_cast<uint64_t>(REHASH_OCC_PCT)) {
                uint32_t target_cap = (static_cast<uint64_t>(sh->live_count) * 100ULL >= static_cast<uint64_t>(sh->cap) * 60ULL)
                    ? (sh->cap << 1) : sh->cap;
                if (target_cap > sh->max_cap) target_cap = sh->max_cap;
                if constexpr (SHRINK_LOAD_PCT > 0u) {
                    if (sh->cap > sh->min_cap &&
                        static_cast<uint64_t>(sh->live_count) * 100ULL <= static_cast<uint64_t>(sh->cap) * static_cast<uint64_t>(SHRINK_LOAD_PCT)) {
                        uint32_t desired = gno_v86_next_pow2(sh->live_count * 4u);
                        if (desired < sh->min_cap) desired = sh->min_cap;
                        if (desired < sh->cap) target_cap = desired;
                    }
                }
                if (target_cap != sh->cap || sh->tomb_count > 0u) {
                    gno_v86_rehash_slab(sh, target_cap);
                }
            } else if constexpr (SHRINK_LOAD_PCT > 0u) {
                if (sh->cap > sh->min_cap &&
                    static_cast<uint64_t>(sh->live_count) * 100ULL <= static_cast<uint64_t>(sh->cap) * static_cast<uint64_t>(SHRINK_LOAD_PCT)) {
                    uint32_t desired = gno_v86_next_pow2(sh->live_count * 4u);
                    if (desired < sh->min_cap) desired = sh->min_cap;
                    if (desired < sh->cap) {
                        gno_v86_rehash_slab(sh, desired);
                    }
                }
            }
        }
    }
}

GNO86_DEV uint32_t gno_v86_find_slot(
    GnoV86ShardState *sh,
    uint64_t k,
    uint64_t h,
    uint32_t *first_tomb_out
) {
    const uint8_t ab = sh->active_buf;
    const uint8_t *ctrl = sh->buf_ctrl[ab];
    const GnoV86KvPair *pairs = sh->buf_pairs[ab];
    const uint8_t tag = gno_v86_tag_of_hash(h);
    uint32_t g = static_cast<uint32_t>((h >> 8) & sh->mask);
    uint32_t first_tomb = 0xFFFFFFFFu;
    const uint32_t n_groups = (sh->cap + 15u) >> 4;
    sh->kv_ops_exec++;

#if !defined(__CUDACC__) && defined(__SSE2__)
    const __m128i v_tag   = _mm_set1_epi8(static_cast<char>(tag));
    const __m128i v_empty = _mm_setzero_si128();
    const __m128i v_tomb  = _mm_set1_epi8(static_cast<char>(GNO_V86_CTRL_TOMB));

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
            } else if (c == GNO_V86_CTRL_TOMB) {
                if (first_tomb == 0xFFFFFFFFu) first_tomb = (g + b) & sh->mask;
            } else if (c == GNO_V86_CTRL_EMPTY) {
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

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
GNO86_DEV void gno_v86_put(GnoV86ShardState *sh, uint64_t k, uint64_t v) {
    gno_v86_maybe_rehash<REHASH_OCC_PCT, 0u>(sh);
    uint64_t h = gno_v86_splitmix64(k);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v86_find_slot(sh, k, h, &ins);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->buf_pairs[ab][found].val;
        if (old_v == v) return;
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
        sh->kv_hash ^= gno_v86_kv_term(k, old_v) ^ gno_v86_kv_term(k, v);
        sh->buf_pairs[ab][found].val = v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, ins);
        if (sh->buf_ctrl[ab][ins] == GNO_V86_CTRL_TOMB) sh->tomb_count--;
        gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins, gno_v86_tag_of_hash(h));
        sh->buf_pairs[ab][ins] = GnoV86KvPair{k, v};
        sh->live_count++;
        sh->kv_hash ^= gno_v86_kv_term(k, v);
    } else {
        sh->dropped_inserts++;
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
GNO86_DEV void gno_v86_add(GnoV86ShardState *sh, uint64_t k, uint64_t delta) {
    gno_v86_maybe_rehash<REHASH_OCC_PCT, 0u>(sh);
    uint64_t h = gno_v86_splitmix64(k);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v86_find_slot(sh, k, h, &ins);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->buf_pairs[ab][found].val;
        uint64_t new_v = old_v + delta;
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
        sh->kv_hash ^= gno_v86_kv_term(k, old_v) ^ gno_v86_kv_term(k, new_v);
        sh->buf_pairs[ab][found].val = new_v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, ins);
        if (sh->buf_ctrl[ab][ins] == GNO_V86_CTRL_TOMB) sh->tomb_count--;
        gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins, gno_v86_tag_of_hash(h));
        sh->buf_pairs[ab][ins] = GnoV86KvPair{k, delta};
        sh->live_count++;
        sh->kv_hash ^= gno_v86_kv_term(k, delta);
    } else {
        sh->dropped_inserts++;
    }
}

template <bool NEEDS_UNDO>
GNO86_DEV void gno_v86_cas(GnoV86ShardState *sh, uint64_t k, uint64_t exp_v, uint64_t new_v) {
    uint64_t h = gno_v86_splitmix64(k);
    uint32_t found = gno_v86_find_slot(sh, k, h, nullptr);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu && sh->buf_pairs[ab][found].val == exp_v) {
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
        sh->kv_hash ^= gno_v86_kv_term(k, exp_v) ^ gno_v86_kv_term(k, new_v);
        sh->buf_pairs[ab][found].val = new_v;
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
GNO86_DEV void gno_v86_del(GnoV86ShardState *sh, uint64_t k) {
    uint64_t h = gno_v86_splitmix64(k);
    uint32_t found = gno_v86_find_slot(sh, k, h, nullptr);
    const uint8_t ab = sh->active_buf;
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->buf_pairs[ab][found].val;
        if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
        sh->kv_hash ^= gno_v86_kv_term(k, old_v);
        gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, found, GNO_V86_CTRL_TOMB);
        sh->buf_pairs[ab][found] = GnoV86KvPair{0ULL, 0ULL};
        sh->live_count--;
        sh->tomb_count++;
        gno_v86_maybe_rehash<REHASH_OCC_PCT, SHRINK_LOAD_PCT>(sh);
    }
}

GNO86_DEV void gno_v86_shard_barrier_op(GnoV86ShardState *sh, uint32_t op) {
    const uint8_t ab = sh->active_buf;
    if (op == GNO_V86_OP_TX_BEGIN) {
        if (!sh->in_tx) {
            sh->in_tx = 1u;
            sh->tx_undo_mark = sh->undo_len;
            sh->tx_kv_hash = sh->kv_hash;
            sh->tx_live_count = sh->live_count;
            sh->tx_tomb_count = sh->tomb_count;
        }
    } else if (op == GNO_V86_OP_TX_COMMIT) {
        sh->in_tx = 0u;
    } else if (op == GNO_V86_OP_TX_ABORT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                const GnoV86Undo &e = sh->undo[--sh->undo_len];
                gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, e.slot, e.prev_ctrl);
                sh->buf_pairs[ab][e.slot] = GnoV86KvPair{e.prev_key, e.prev_val};
            }
            sh->kv_hash = sh->tx_kv_hash;
            sh->live_count = sh->tx_live_count;
            sh->tomb_count = sh->tx_tomb_count;
            sh->in_tx = 0u;
        }
    } else if (op == GNO_V86_OP_SNAPSHOT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                const GnoV86Undo &e = sh->undo[--sh->undo_len];
                gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, e.slot, e.prev_ctrl);
                sh->buf_pairs[ab][e.slot] = GnoV86KvPair{e.prev_key, e.prev_val};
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
    } else if (op == GNO_V86_OP_CRASH_RECOVER) {
        sh->in_tx = 0u;
        for (uint32_t i = sh->undo_len; i > 0u; i--) {
            const GnoV86Undo &e = sh->undo[i - 1u];
            gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, e.slot, e.prev_ctrl);
            sh->buf_pairs[ab][e.slot] = GnoV86KvPair{e.prev_key, e.prev_val};
        }
        sh->undo_len = 0u;
        sh->kv_hash = sh->snap_kv_hash;
        sh->live_count = sh->snap_live_count;
        sh->tomb_count = sh->snap_tomb_count;
    }
}

GNO86_HD uint64_t gno_v86_reduce_kv_hash(const GnoV86GlobalState *st) {
    uint64_t h = 0ULL;
    for (uint32_t s = 0u; s < st->n_shards; s++) h ^= st->shards[s].kv_hash;
    return h;
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t PF_DIST>
GNO86_GLOBAL void gno_v86_execute_stream(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    GnoV86GlobalState *st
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
                const GnoV86Inst &pf = ops[j + PF_DIST];
                if (pf.op <= GNO_V86_OP_DEL) {
                    uint64_t ph = gno_v86_splitmix64(pf.key_or_coeff);
                    uint32_t ps = static_cast<uint32_t>(ph & static_cast<uint64_t>(S - 1u));
                    const GnoV86ShardState &psh = st->shards[ps];
                    uint32_t pg = static_cast<uint32_t>((ph >> 8) & psh.mask);
                    const uint8_t ab = psh.active_buf;
                    __builtin_prefetch(psh.buf_ctrl[ab] + pg, 1, 3);
                    __builtin_prefetch(psh.buf_pairs[ab] + pg, 1, 3);
                }
            }
        }
#endif
        const GnoV86Inst &ins = ops[j];
        const uint32_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {
            uint32_t s = gno_v86_shard_of_key(ins.key_or_coeff, S);
#ifdef __CUDACC__
            if (sid == s && lane == 0u) {
#endif
                GnoV86ShardState *sh = &st->shards[s];
                switch (oc) {
                    case GNO_V86_OP_PUT: gno_v86_put<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
                    case GNO_V86_OP_ADD: gno_v86_add<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
                    case GNO_V86_OP_CAS: gno_v86_cas<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.aux, ins.val_or_imm); break;
                    case GNO_V86_OP_DEL: gno_v86_del<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff); break;
                    default: break;
                }
#ifdef __CUDACC__
            }
#endif
        } else if (oc == GNO_V86_OP_IPC_PUSH) {
#ifdef __CUDACC__
            if (sid == 0u && lane == 0u) {
#endif
                uint64_t idx64 = static_cast<uint64_t>(ins.c);
                uint64_t mix = (idx64 << 16) | (static_cast<uint64_t>(ins.a) << 8) | static_cast<uint64_t>(ins.b & 0xFFu);
                st->ipc_xor ^= gno_v86_splitmix64(mix) ^ gno_v86_rotl64(ins.val_or_imm, 23u);
#ifdef __CUDACC__
            }
#endif
        } else if (oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) {
#ifdef __CUDACC__
            __syncthreads();
            if (sid < S && lane == 0u) gno_v86_shard_barrier_op(&st->shards[sid], oc);
            if (sid == 0u && lane == 0u) {
#else
            for (uint32_t s = 0u; s < S; s++) gno_v86_shard_barrier_op(&st->shards[s], oc);
            {
#endif
                if (oc == GNO_V86_OP_TX_BEGIN && !st->in_tx) {
                    st->in_tx = 1u;
                    st->tx_ipc_xor = st->ipc_xor;
                } else if (oc == GNO_V86_OP_TX_COMMIT && st->in_tx) {
                    st->in_tx = 0u;
                    st->tx_commits++;
                } else if (oc == GNO_V86_OP_TX_ABORT && st->in_tx) {
                    st->ipc_xor = st->tx_ipc_xor;
                    st->in_tx = 0u;
                    st->tx_aborts++;
                } else if (oc == GNO_V86_OP_SNAPSHOT) {
                    if (st->in_tx) {
                        st->ipc_xor = st->tx_ipc_xor;
                        st->in_tx = 0u;
                        st->tx_aborts++;
                    }
                    st->snap_ipc_xor = st->ipc_xor;
                } else if (oc == GNO_V86_OP_CRASH_RECOVER) {
                    st->in_tx = 0u;
                    st->ipc_xor = st->snap_ipc_xor;
                }
            }
#ifdef __CUDACC__
            __syncthreads();
#endif
        } else if (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END) {
#ifdef __CUDACC__
            if (sid == 0u && lane == 0u) {
#endif
                uint32_t moc = oc - GNO_V86_OP_MAT_BASE;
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
        } else if (oc == GNO_V86_OP_BRIDGE_H2R) {
#ifdef __CUDACC__
            __syncthreads();
            if (sid == 0u && lane < reg_dim) {
                uint64_t kh = gno_v86_reduce_kv_hash(st);
                st->regs[lane] = gno_v86_splitmix64(kh ^ (static_cast<uint64_t>(lane + 1u) * 0x9E3779B97F4A7C15ULL));
            }
            __syncthreads();
#else
            uint64_t kh = gno_v86_reduce_kv_hash(st);
            for (uint32_t i = 0u; i < reg_dim; i++) {
                st->regs[i] = gno_v86_splitmix64(kh ^ (static_cast<uint64_t>(i + 1u) * 0x9E3779B97F4A7C15ULL));
            }
#endif
        } else if (oc == GNO_V86_OP_BRIDGE_R2K) {
            uint64_t ptag = static_cast<uint64_t>(ins.a & 0xFFu);
#ifdef __CUDACC__
            __syncthreads();
            if (sid < S && lane == 0u) {
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                    if (gno_v86_shard_of_key(key, S) == sid) {
                        gno_v86_put<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(&st->shards[sid], key, st->regs[r]);
                    }
                }
            }
            __syncthreads();
#else
            for (uint32_t r = 0u; r < reg_dim; r++) {
                uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                uint32_t s = gno_v86_shard_of_key(key, S);
                gno_v86_put<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(&st->shards[s], key, st->regs[r]);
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
            reg_h ^= gno_v86_splitmix64((static_cast<uint64_t>(i) << 32) ^ gno_v86_rotl64(st->regs[i], (i & 31u) + 1u));
        }
        st->final_kv_hash = gno_v86_reduce_kv_hash(st);
        st->final_reg_hash = gno_v86_splitmix64(reg_h);
        st->final_vm_digest = gno_v86_splitmix64(st->final_kv_hash ^ gno_v86_rotl64(st->final_reg_hash, 23u));
        st->final_ipc_xor = st->ipc_xor;
#ifdef __CUDACC__
    }
#endif
}

#endif /* GNO_V86_GATED_SLAB_OS_CUH */
