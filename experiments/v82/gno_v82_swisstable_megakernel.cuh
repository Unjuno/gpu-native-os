#ifndef GNO_V82_SWISSTABLE_MEGAKERNEL_CUH
#define GNO_V82_SWISSTABLE_MEGAKERNEL_CUH

/*
 * GPU-Native OS v8.2 (`GNO-V82-SWISSTABLE-SOA-PREFETCH-OS`):
 *   1. Structure-of-Arrays (SoA) SwissTable-16 KV Engine:
 *      - Splits 24B/slot padded AoS into `ctrl[cap + 16]` (1B/slot) + `keys[cap]` (8B) + `vals[cap]` (8B)
 *        = 17 bytes/slot (29.2% KV memory reduction vs v8.1's 24B/slot AoS).
 *      - 7-bit fingerprint tag (`0x80 | ((h >> 57) & 0x7F)`), `0x00 = EMPTY`, `0x01 = TOMB`.
 *      - 16-byte mirrored tail (`ctrl[cap .. cap+15] = ctrl[0 .. 15]`) for branchless 16-way probing:
 *          * x86-64 SSE2 (`__SSE2__`): `_mm_cmpeq_epi8` + `_mm_movemask_epi8` (16 slots / 2 insns).
 *          * CUDA (`__CUDACC__`): 16-way coalesced group probe in device memory.
 *   2. Compile-Time Configurable Software Lookahead Prefetching (`template <bool NEEDS_UNDO, uint32_t PF_DIST>`):
 *      - Prefetches `ctrl[idx]` and `keys[idx]` `PF_DIST` ops ahead to hide L2/DRAM miss latency.
 *   3. Backward Rollback-Liveness Static Undo-Log Elision (`NEEDS_UNDO = false` -> 0 B undo memory)
 *      + S-way cache-partitioned sharding with O(S) commutative XOR `kv_hash` reduction.
 */

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
  #define GNO82_HD __host__ __device__ __forceinline__
  #define GNO82_DEV __device__ __forceinline__
  #define GNO82_GLOBAL __global__
#else
  #if defined(__SSE2__)
    #include <emmintrin.h>
  #endif
  #define GNO82_HD static inline
  #define GNO82_DEV static inline
  #define GNO82_GLOBAL static inline
#endif

static constexpr uint32_t GNO_V82_OP_PUT           = 0u;
static constexpr uint32_t GNO_V82_OP_GET           = 1u;
static constexpr uint32_t GNO_V82_OP_ADD           = 2u;
static constexpr uint32_t GNO_V82_OP_CAS           = 3u;
static constexpr uint32_t GNO_V82_OP_DEL           = 4u;
static constexpr uint32_t GNO_V82_OP_IPC_PUSH      = 5u;
static constexpr uint32_t GNO_V82_OP_TX_BEGIN      = 6u;
static constexpr uint32_t GNO_V82_OP_TX_COMMIT     = 7u;
static constexpr uint32_t GNO_V82_OP_TX_ABORT      = 8u;
static constexpr uint32_t GNO_V82_OP_SNAPSHOT      = 9u;
static constexpr uint32_t GNO_V82_OP_CRASH_RECOVER = 10u;
static constexpr uint32_t GNO_V82_OP_MAT_BASE      = 16u;
static constexpr uint32_t GNO_V82_OP_BRIDGE_H2R    = 21u;
static constexpr uint32_t GNO_V82_OP_BRIDGE_R2K    = 22u;

static constexpr uint32_t GNO_V82_NODE_OS_SHARDED  = 0u;
static constexpr uint32_t GNO_V82_NODE_OS_BARRIER  = 1u;
static constexpr uint32_t GNO_V82_NODE_AFF_SPARSE  = 2u;
static constexpr uint32_t GNO_V82_NODE_SUPER_MAT   = 3u;
static constexpr uint32_t GNO_V82_NODE_BRIDGE      = 4u;

static constexpr uint8_t  GNO_V82_CTRL_EMPTY       = 0x00u;
static constexpr uint8_t  GNO_V82_CTRL_TOMB        = 0x01u;

static constexpr uint32_t GNO_V82_MAX_SHARDS       = 8u;
static constexpr uint32_t GNO_V82_MAX_REG_DIM      = 64u;

struct GnoV82Inst {
    uint8_t  op;
    uint8_t  a;
    uint16_t b;
    uint32_t c;
    uint64_t key_or_coeff;
    uint64_t val_or_imm;
    uint64_t aux;
};

struct GnoV82DagNode {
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

struct GnoV82ShardSpan {
    uint32_t off;
    uint32_t len;
};

struct GnoV82Undo {
    uint32_t slot;
    uint8_t  prev_ctrl;
    uint64_t prev_key;
    uint64_t prev_val;
};

struct alignas(64) GnoV82ShardState {
    uint8_t    *ctrl;      /* cap + 16 bytes (16-byte wrap mirror) */
    uint64_t   *keys;      /* cap * 8 bytes */
    uint64_t   *vals;      /* cap * 8 bytes */
    uint32_t    cap;
    uint32_t    mask;
    GnoV82Undo *undo;
    uint32_t    undo_len;
    uint32_t    undo_cap;
    uint64_t    kv_hash;
    uint64_t    snap_kv_hash;
    uint32_t    tx_undo_mark;
    uint64_t    tx_kv_hash;
    uint8_t     in_tx;
};

struct alignas(64) GnoV82GlobalState {
    uint32_t          n_shards;
    uint32_t          reg_dim;
    GnoV82ShardState  shards[GNO_V82_MAX_SHARDS];
    uint64_t          ipc_xor;
    uint64_t          snap_ipc_xor;
    uint64_t          tx_ipc_xor;
    uint8_t           in_tx;
    uint32_t          tx_commits;
    uint32_t          tx_aborts;
    uint64_t          regs[GNO_V82_MAX_REG_DIM];
    uint64_t          final_kv_hash;
    uint64_t          final_reg_hash;
    uint64_t          final_vm_digest;
    uint64_t          final_ipc_xor;
#ifdef __CUDACC__
    uint32_t          grid_barrier_count;
    uint32_t          grid_barrier_sense;
#endif
};

GNO82_HD uint64_t gno_v82_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

GNO82_HD uint64_t gno_v82_rotl64(uint64_t x, unsigned int r) {
    return (x << r) | (x >> (64u - r));
}

GNO82_HD uint64_t gno_v82_kv_term(uint64_t k, uint64_t v) {
    return gno_v82_splitmix64(k ^ gno_v82_rotl64(v, 17u));
}

GNO82_HD uint32_t gno_v82_shard_of_key(uint64_t k, uint32_t n_shards) {
    return static_cast<uint32_t>(gno_v82_splitmix64(k) & static_cast<uint64_t>(n_shards - 1u));
}

GNO82_HD uint8_t gno_v82_tag_of_hash(uint64_t h) {
    return static_cast<uint8_t>(0x80u | ((h >> 57) & 0x7Fu));
}

GNO82_DEV void gno_v82_set_ctrl(GnoV82ShardState *sh, uint32_t idx, uint8_t c) {
    sh->ctrl[idx] = c;
    if (idx < 16u) sh->ctrl[sh->cap + idx] = c;
}

GNO82_DEV void gno_v82_push_undo(GnoV82ShardState *sh, uint32_t slot) {
    if (sh->undo && sh->undo_len < sh->undo_cap) {
        GnoV82Undo &e = sh->undo[sh->undo_len++];
        e.slot = slot;
        e.prev_ctrl = sh->ctrl[slot];
        e.prev_key = sh->keys[slot];
        e.prev_val = sh->vals[slot];
    }
}

GNO82_DEV uint32_t gno_v82_find_slot(
    const GnoV82ShardState *sh,
    uint64_t k,
    uint64_t h,
    uint32_t *first_tomb_out
) {
    const uint8_t tag = gno_v82_tag_of_hash(h);
    uint32_t g = static_cast<uint32_t>((h >> 8) & sh->mask);
    uint32_t first_tomb = 0xFFFFFFFFu;
    const uint32_t n_groups = (sh->cap + 15u) >> 4;

#if !defined(__CUDACC__) && defined(__SSE2__)
    const __m128i v_tag   = _mm_set1_epi8(static_cast<char>(tag));
    const __m128i v_empty = _mm_setzero_si128();
    const __m128i v_tomb  = _mm_set1_epi8(static_cast<char>(GNO_V82_CTRL_TOMB));

    for (uint32_t step = 0u; step < n_groups; step++) {
        __m128i grp = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sh->ctrl + g));
        uint32_t mm = static_cast<uint32_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(grp, v_tag)));
        while (mm) {
            uint32_t b = static_cast<uint32_t>(__builtin_ctz(mm));
            uint32_t idx = (g + b) & sh->mask;
            if (sh->keys[idx] == k) return idx;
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
                if (sh->keys[idx] == k) return idx;
            } else if (c == GNO_V82_CTRL_TOMB) {
                if (first_tomb == 0xFFFFFFFFu) first_tomb = (g + b) & sh->mask;
            } else if (c == GNO_V82_CTRL_EMPTY) {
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

template <bool NEEDS_UNDO>
GNO82_DEV void gno_v82_put(GnoV82ShardState *sh, uint64_t k, uint64_t v) {
    uint64_t h = gno_v82_splitmix64(k);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v82_find_slot(sh, k, h, &ins);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->vals[found];
        if (old_v == v) return;
        if constexpr (NEEDS_UNDO) gno_v82_push_undo(sh, found);
        sh->kv_hash ^= gno_v82_kv_term(k, old_v) ^ gno_v82_kv_term(k, v);
        sh->vals[found] = v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v82_push_undo(sh, ins);
        gno_v82_set_ctrl(sh, ins, gno_v82_tag_of_hash(h));
        sh->keys[ins] = k;
        sh->vals[ins] = v;
        sh->kv_hash ^= gno_v82_kv_term(k, v);
    }
}

template <bool NEEDS_UNDO>
GNO82_DEV void gno_v82_add(GnoV82ShardState *sh, uint64_t k, uint64_t delta) {
    uint64_t h = gno_v82_splitmix64(k);
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v82_find_slot(sh, k, h, &ins);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->vals[found];
        uint64_t new_v = old_v + delta;
        if constexpr (NEEDS_UNDO) gno_v82_push_undo(sh, found);
        sh->kv_hash ^= gno_v82_kv_term(k, old_v) ^ gno_v82_kv_term(k, new_v);
        sh->vals[found] = new_v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v82_push_undo(sh, ins);
        gno_v82_set_ctrl(sh, ins, gno_v82_tag_of_hash(h));
        sh->keys[ins] = k;
        sh->vals[ins] = delta;
        sh->kv_hash ^= gno_v82_kv_term(k, delta);
    }
}

template <bool NEEDS_UNDO>
GNO82_DEV void gno_v82_cas(GnoV82ShardState *sh, uint64_t k, uint64_t exp_v, uint64_t new_v) {
    uint64_t h = gno_v82_splitmix64(k);
    uint32_t found = gno_v82_find_slot(sh, k, h, nullptr);
    if (found != 0xFFFFFFFFu && sh->vals[found] == exp_v) {
        if constexpr (NEEDS_UNDO) gno_v82_push_undo(sh, found);
        sh->kv_hash ^= gno_v82_kv_term(k, exp_v) ^ gno_v82_kv_term(k, new_v);
        sh->vals[found] = new_v;
    }
}

template <bool NEEDS_UNDO>
GNO82_DEV void gno_v82_del(GnoV82ShardState *sh, uint64_t k) {
    uint64_t h = gno_v82_splitmix64(k);
    uint32_t found = gno_v82_find_slot(sh, k, h, nullptr);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->vals[found];
        if constexpr (NEEDS_UNDO) gno_v82_push_undo(sh, found);
        sh->kv_hash ^= gno_v82_kv_term(k, old_v);
        gno_v82_set_ctrl(sh, found, GNO_V82_CTRL_TOMB);
        sh->keys[found] = 0ULL;
        sh->vals[found] = 0ULL;
    }
}

template <bool NEEDS_UNDO, uint32_t PF_DIST>
GNO82_DEV void gno_v82_exec_shard_span(
    GnoV82ShardState *sh,
    const GnoV82Inst *ops,
    uint32_t off,
    uint32_t len
) {
    const uint32_t end = off + len;
    for (uint32_t j = off; j < end; j++) {
#if !defined(__CUDACC__)
        if constexpr (PF_DIST > 0u) {
            if (j + PF_DIST < end) {
                uint64_t ph = gno_v82_splitmix64(ops[j + PF_DIST].key_or_coeff);
                uint32_t pg = static_cast<uint32_t>((ph >> 8) & sh->mask);
                __builtin_prefetch(sh->ctrl + pg, 1, 3);
                __builtin_prefetch(sh->keys + pg, 1, 3);
                __builtin_prefetch(sh->vals + pg, 1, 3);
            }
        }
#endif
        const GnoV82Inst &ins = ops[j];
        switch (ins.op) {
            case GNO_V82_OP_PUT: gno_v82_put<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
            case GNO_V82_OP_ADD: gno_v82_add<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
            case GNO_V82_OP_CAS: gno_v82_cas<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.aux, ins.val_or_imm); break;
            case GNO_V82_OP_DEL: gno_v82_del<NEEDS_UNDO>(sh, ins.key_or_coeff); break;
            default: break;
        }
    }
}

GNO82_DEV void gno_v82_shard_barrier_op(GnoV82ShardState *sh, uint32_t op) {
    if (op == GNO_V82_OP_TX_BEGIN) {
        if (!sh->in_tx) {
            sh->in_tx = 1u;
            sh->tx_undo_mark = sh->undo_len;
            sh->tx_kv_hash = sh->kv_hash;
        }
    } else if (op == GNO_V82_OP_TX_COMMIT) {
        sh->in_tx = 0u;
    } else if (op == GNO_V82_OP_TX_ABORT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                const GnoV82Undo &e = sh->undo[--sh->undo_len];
                gno_v82_set_ctrl(sh, e.slot, e.prev_ctrl);
                sh->keys[e.slot] = e.prev_key;
                sh->vals[e.slot] = e.prev_val;
            }
            sh->kv_hash = sh->tx_kv_hash;
            sh->in_tx = 0u;
        }
    } else if (op == GNO_V82_OP_SNAPSHOT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                const GnoV82Undo &e = sh->undo[--sh->undo_len];
                gno_v82_set_ctrl(sh, e.slot, e.prev_ctrl);
                sh->keys[e.slot] = e.prev_key;
                sh->vals[e.slot] = e.prev_val;
            }
            sh->kv_hash = sh->tx_kv_hash;
            sh->in_tx = 0u;
        }
        sh->undo_len = 0u;
        sh->snap_kv_hash = sh->kv_hash;
    } else if (op == GNO_V82_OP_CRASH_RECOVER) {
        sh->in_tx = 0u;
        for (uint32_t i = sh->undo_len; i > 0u; i--) {
            const GnoV82Undo &e = sh->undo[i - 1u];
            gno_v82_set_ctrl(sh, e.slot, e.prev_ctrl);
            sh->keys[e.slot] = e.prev_key;
            sh->vals[e.slot] = e.prev_val;
        }
        sh->undo_len = 0u;
        sh->kv_hash = sh->snap_kv_hash;
    }
}

GNO82_HD uint64_t gno_v82_reduce_kv_hash(const GnoV82GlobalState *st) {
    uint64_t h = 0ULL;
    for (uint32_t s = 0u; s < st->n_shards; s++) h ^= st->shards[s].kv_hash;
    return h;
}

template <uint32_t PF_DIST>
GNO82_GLOBAL void gno_v82_execute_dag(
    const GnoV82DagNode *nodes,
    uint32_t n_nodes,
    const GnoV82ShardSpan *spans,
    const GnoV82Inst *sharded_os_buf,
    const GnoV82Inst *raw_affine_buf,
    const uint64_t *super_mats,
    GnoV82GlobalState *st
) {
    const uint32_t S = st->n_shards;
    const uint32_t reg_dim = st->reg_dim;
    const uint32_t N = reg_dim + 1u;
    const uint32_t mat_stride = N * N;

#ifdef __CUDACC__
    const uint32_t sid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    __shared__ uint64_t sh_out[GNO_V82_MAX_REG_DIM];
#endif

    for (uint32_t ni = 0u; ni < n_nodes; ni++) {
        const GnoV82DagNode &nd = nodes[ni];
        if (nd.kind == GNO_V82_NODE_OS_SHARDED) {
#ifdef __CUDACC__
            if (sid < S && lane == 0u) {
                const GnoV82ShardSpan sp = spans[nd.off + sid];
                if (nd.needs_undo) gno_v82_exec_shard_span<true, 0u>(&st->shards[sid], sharded_os_buf, sp.off, sp.len);
                else gno_v82_exec_shard_span<false, 0u>(&st->shards[sid], sharded_os_buf, sp.off, sp.len);
                if (sid == 0u) {
                    st->ipc_xor ^= nd.ipc_xor_delta;
                    st->tx_commits += nd.tx_commits_delta;
                    st->tx_aborts += nd.tx_aborts_delta;
                }
            }
            __syncthreads();
#else
            for (uint32_t s = 0u; s < S; s++) {
                const GnoV82ShardSpan sp = spans[nd.off + s];
                if (nd.needs_undo) gno_v82_exec_shard_span<true, PF_DIST>(&st->shards[s], sharded_os_buf, sp.off, sp.len);
                else gno_v82_exec_shard_span<false, PF_DIST>(&st->shards[s], sharded_os_buf, sp.off, sp.len);
            }
            st->ipc_xor ^= nd.ipc_xor_delta;
            st->tx_commits += nd.tx_commits_delta;
            st->tx_aborts += nd.tx_aborts_delta;
#endif
        } else if (nd.kind == GNO_V82_NODE_OS_BARRIER) {
#ifdef __CUDACC__
            if (sid < S && lane == 0u) {
                gno_v82_shard_barrier_op(&st->shards[sid], nd.aux_id);
            }
            if (sid == 0u && lane == 0u) {
#else
            for (uint32_t s = 0u; s < S; s++) {
                gno_v82_shard_barrier_op(&st->shards[s], nd.aux_id);
            }
            {
#endif
                if (nd.aux_id == GNO_V82_OP_TX_BEGIN && !st->in_tx) {
                    st->in_tx = 1u;
                    st->tx_ipc_xor = st->ipc_xor;
                } else if (nd.aux_id == GNO_V82_OP_TX_COMMIT && st->in_tx) {
                    st->in_tx = 0u;
                    st->tx_commits++;
                } else if (nd.aux_id == GNO_V82_OP_TX_ABORT && st->in_tx) {
                    st->ipc_xor = st->tx_ipc_xor;
                    st->in_tx = 0u;
                    st->tx_aborts++;
                } else if (nd.aux_id == GNO_V82_OP_SNAPSHOT) {
                    if (st->in_tx) {
                        st->ipc_xor = st->tx_ipc_xor;
                        st->in_tx = 0u;
                        st->tx_aborts++;
                    }
                    st->snap_ipc_xor = st->ipc_xor;
                } else if (nd.aux_id == GNO_V82_OP_CRASH_RECOVER) {
                    st->in_tx = 0u;
                    st->ipc_xor = st->snap_ipc_xor;
                }
            }
#ifdef __CUDACC__
            __syncthreads();
#endif
        } else if (nd.kind == GNO_V82_NODE_SUPER_MAT) {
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
            uint64_t out_r[GNO_V82_MAX_REG_DIM];
            for (uint32_t r = 0u; r < reg_dim; r++) {
                const uint64_t *row = &M[r * N];
                uint64_t acc = row[reg_dim];
                for (uint32_t j = 0u; j < reg_dim; j++) acc += row[j] * st->regs[j];
                out_r[r] = acc;
            }
            for (uint32_t r = 0u; r < reg_dim; r++) st->regs[r] = out_r[r];
#endif
        } else if (nd.kind == GNO_V82_NODE_AFF_SPARSE) {
#ifdef __CUDACC__
            if (sid == 0u && lane == 0u) {
#endif
                for (uint32_t j = nd.off; j < nd.off + nd.len; j++) {
                    const GnoV82Inst &ins = raw_affine_buf[j];
                    uint32_t moc = static_cast<uint32_t>(ins.op) - GNO_V82_OP_MAT_BASE;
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
        } else if (nd.kind == GNO_V82_NODE_BRIDGE) {
            if (nd.aux_id == GNO_V82_OP_BRIDGE_H2R) {
#ifdef __CUDACC__
                if (sid == 0u && lane < reg_dim) {
                    uint64_t kh = gno_v82_reduce_kv_hash(st);
                    st->regs[lane] = gno_v82_splitmix64(
                        kh ^ (static_cast<uint64_t>(lane + 1u) * 0x9E3779B97F4A7C15ULL)
                    );
                }
                __syncthreads();
#else
                uint64_t kh = gno_v82_reduce_kv_hash(st);
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    st->regs[r] = gno_v82_splitmix64(
                        kh ^ (static_cast<uint64_t>(r + 1u) * 0x9E3779B97F4A7C15ULL)
                    );
                }
#endif
            } else if (nd.aux_id == GNO_V82_OP_BRIDGE_R2K) {
                uint64_t ptag = static_cast<uint64_t>(nd.bridge_arg & 0xFFu);
#ifdef __CUDACC__
                if (sid < S && lane == 0u) {
                    for (uint32_t r = 0u; r < reg_dim; r++) {
                        uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                        if (gno_v82_shard_of_key(key, S) == sid) {
                            if (nd.needs_undo) gno_v82_put<true>(&st->shards[sid], key, st->regs[r]);
                            else gno_v82_put<false>(&st->shards[sid], key, st->regs[r]);
                        }
                    }
                }
                __syncthreads();
#else
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                    uint32_t s = gno_v82_shard_of_key(key, S);
                    if (nd.needs_undo) gno_v82_put<true>(&st->shards[s], key, st->regs[r]);
                    else gno_v82_put<false>(&st->shards[s], key, st->regs[r]);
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
            reg_h ^= gno_v82_splitmix64((static_cast<uint64_t>(i) << 32) ^ gno_v82_rotl64(st->regs[i], (i & 31u) + 1u));
        }
        st->final_kv_hash = gno_v82_reduce_kv_hash(st);
        st->final_reg_hash = gno_v82_splitmix64(reg_h);
        st->final_vm_digest = gno_v82_splitmix64(st->final_kv_hash ^ gno_v82_rotl64(st->final_reg_hash, 23u));
        st->final_ipc_xor = st->ipc_xor;
#ifdef __CUDACC__
    }
#endif
}

#endif /* GNO_V82_SWISSTABLE_MEGAKERNEL_CUH */
