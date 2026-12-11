#ifndef GNO_V81_MULTISM_MEGAKERNEL_CUH
#define GNO_V81_MULTISM_MEGAKERNEL_CUH

/*
 * GPU-Native OS v8.1 (`GNO-V81-MULTISM-SPATIAL-MEGAKERNEL`):
 * Multi-SM / Multi-Shard Spatial Persistent Megakernel with:
 *   1. Compile-time S-way key-space spatial partitioning (`shard = splitmix64(key) & (S - 1)`),
 *      eliminating all locks and cross-SM traffic during normal KV/CAS epochs.
 *   2. 64-byte cache-line aligned `GnoV81ShardState` (zero MESI false sharing on CPU / L2 sector
 *      isolation on GPU).
 *   3. Backward rollback-liveness Static Undo-Log Elision (`template <bool NEEDS_UNDO>`),
 *      eliminating dead undo-log writes and undo buffer allocations on rollback-free epochs.
 *   4. O(S) exact commutative XOR `kv_hash` reduction across shards at causal barriers
 *      (`BRIDGE_H2R`, `BRIDGE_R2K`, end-of-program digest).
 *
 * Dual-Target Compilation:
 *   - Under `nvcc -arch=sm_80` / `-arch=sm_90` (__CUDACC__): launches `<<<n_shards, 64>>>`
 *     with grid-wide sense-reversing atomic barrier between causal DAG phases.
 *   - Under `g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror`: executes the exact same
 *     shard-parallel kernel logic across `n_workers` persistent host threads for bit-exact
 *     0/N verification against `eval_v76_flat_vm_oracle`.
 */

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
  #define GNO81_HD __host__ __device__ __forceinline__
  #define GNO81_DEV __device__ __forceinline__
  #define GNO81_GLOBAL __global__
#else
  #include <atomic>
  #include <thread>
  #include <vector>
  #define GNO81_HD static inline
  #define GNO81_DEV static inline
  #define GNO81_GLOBAL static inline
#endif

static constexpr uint32_t GNO_V81_OP_PUT           = 0u;
static constexpr uint32_t GNO_V81_OP_GET           = 1u;
static constexpr uint32_t GNO_V81_OP_ADD           = 2u;
static constexpr uint32_t GNO_V81_OP_CAS           = 3u;
static constexpr uint32_t GNO_V81_OP_DEL           = 4u;
static constexpr uint32_t GNO_V81_OP_IPC_PUSH      = 5u;
static constexpr uint32_t GNO_V81_OP_TX_BEGIN      = 6u;
static constexpr uint32_t GNO_V81_OP_TX_COMMIT     = 7u;
static constexpr uint32_t GNO_V81_OP_TX_ABORT      = 8u;
static constexpr uint32_t GNO_V81_OP_SNAPSHOT      = 9u;
static constexpr uint32_t GNO_V81_OP_CRASH_RECOVER = 10u;
static constexpr uint32_t GNO_V81_OP_IPC_XOR_CONST = 11u;
static constexpr uint32_t GNO_V81_OP_MAT_BASE      = 16u;
static constexpr uint32_t GNO_V81_OP_BRIDGE_H2R    = 21u;
static constexpr uint32_t GNO_V81_OP_BRIDGE_R2K    = 22u;

static constexpr uint32_t GNO_V81_NODE_OS_SHARDED  = 0u; /* S-way lock-free shard-parallel KV epoch */
static constexpr uint32_t GNO_V81_NODE_OS_BARRIER  = 1u; /* Global SNAPSHOT / CRASH_RECOVER / TX_BEGIN */
static constexpr uint32_t GNO_V81_NODE_AFF_SPARSE  = 2u;
static constexpr uint32_t GNO_V81_NODE_SUPER_MAT   = 3u;
static constexpr uint32_t GNO_V81_NODE_BRIDGE      = 4u;

static constexpr uint32_t GNO_V81_MAX_SHARDS       = 8u;
static constexpr uint32_t GNO_V81_MAX_REG_DIM      = 64u;

struct GnoV81Inst {
    uint8_t  op;
    uint8_t  a;
    uint16_t b;
    uint32_t c;
    uint64_t key_or_coeff;
    uint64_t val_or_imm;
    uint64_t aux;
};

struct GnoV81DagNode {
    uint32_t kind;
    uint32_t off;              /* For OS_SHARDED: base index into shard_spans[off .. off + n_shards - 1] */
    uint32_t len;              /* For AFF_SPARSE / OS_BARRIER */
    uint32_t aux_id;           /* Super-matrix index, bridge opcode, or barrier opcode */
    uint32_t bridge_arg;
    uint32_t needs_undo;       /* 0 = static undo-log elision, 1 = record undo */
    uint32_t tx_commits_delta;
    uint32_t tx_aborts_delta;
    uint64_t ipc_xor_delta;    /* Compile-time folded IPC XOR for this node */
};

struct GnoV81ShardSpan {
    uint32_t off;
    uint32_t len;
};

struct GnoV81KvSlot {
    uint64_t key;
    uint64_t val;
    uint8_t  state; /* 0 = EMPTY, 1 = LIVE, 2 = TOMB */
};

struct GnoV81Undo {
    uint32_t slot;
    uint8_t  prev_state;
    uint64_t prev_key;
    uint64_t prev_val;
};

struct alignas(64) GnoV81ShardState {
    GnoV81KvSlot *slots;
    uint32_t      cap;
    uint32_t      mask;
    GnoV81Undo   *undo;
    uint32_t      undo_len;
    uint32_t      undo_cap;
    uint64_t      kv_hash;
    uint64_t      snap_kv_hash;
    uint32_t      tx_undo_mark;
    uint64_t      tx_kv_hash;
    uint8_t       in_tx;
};

struct alignas(64) GnoV81GlobalState {
    uint32_t          n_shards;
    uint32_t          reg_dim;
    GnoV81ShardState  shards[GNO_V81_MAX_SHARDS];
    uint64_t          ipc_xor;
    uint64_t          snap_ipc_xor;
    uint64_t          tx_ipc_xor;
    uint8_t           in_tx;
    uint32_t          tx_commits;
    uint32_t          tx_aborts;
    uint64_t          regs[GNO_V81_MAX_REG_DIM];
    uint64_t          final_kv_hash;
    uint64_t          final_reg_hash;
    uint64_t          final_vm_digest;
    uint64_t          final_ipc_xor;
#ifdef __CUDACC__
    uint32_t          grid_barrier_count;
    uint32_t          grid_barrier_sense;
#endif
};

GNO81_HD uint64_t gno_v81_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

GNO81_HD uint64_t gno_v81_rotl64(uint64_t x, unsigned int r) {
    return (x << r) | (x >> (64u - r));
}

GNO81_HD uint64_t gno_v81_kv_term(uint64_t k, uint64_t v) {
    return gno_v81_splitmix64(k ^ gno_v81_rotl64(v, 17u));
}

GNO81_HD uint32_t gno_v81_shard_of_key(uint64_t k, uint32_t n_shards) {
    return static_cast<uint32_t>(gno_v81_splitmix64(k) & static_cast<uint64_t>(n_shards - 1u));
}

GNO81_DEV void gno_v81_push_undo(GnoV81ShardState *sh, uint32_t slot) {
    if (sh->undo && sh->undo_len < sh->undo_cap) {
        GnoV81Undo &e = sh->undo[sh->undo_len++];
        e.slot = slot;
        e.prev_state = sh->slots[slot].state;
        e.prev_key = sh->slots[slot].key;
        e.prev_val = sh->slots[slot].val;
    }
}

GNO81_DEV uint32_t gno_v81_find_slot(const GnoV81ShardState *sh, uint64_t k, uint32_t *first_tomb_out) {
    /* Use upper bits of splitmix64(k) for table index so shard bits (low bits) don't collide */
    uint64_t h = gno_v81_splitmix64(k);
    uint32_t idx = static_cast<uint32_t>((h >> 8) & sh->mask);
    uint32_t first_tomb = 0xFFFFFFFFu;
    for (uint32_t p = 0u; p < sh->cap; p++) {
        uint8_t s = sh->slots[idx].state;
        if (s == 0u) {
            if (first_tomb_out) *first_tomb_out = (first_tomb != 0xFFFFFFFFu) ? first_tomb : idx;
            return 0xFFFFFFFFu;
        }
        if (s == 1u) {
            if (sh->slots[idx].key == k) return idx;
        } else if (first_tomb == 0xFFFFFFFFu) {
            first_tomb = idx;
        }
        idx = (idx + 1u) & sh->mask;
    }
    if (first_tomb_out) *first_tomb_out = first_tomb;
    return 0xFFFFFFFFu;
}

template <bool NEEDS_UNDO>
GNO81_DEV void gno_v81_put(GnoV81ShardState *sh, uint64_t k, uint64_t v) {
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v81_find_slot(sh, k, &ins);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->slots[found].val;
        if (old_v == v) return;
        if constexpr (NEEDS_UNDO) gno_v81_push_undo(sh, found);
        sh->kv_hash ^= gno_v81_kv_term(k, old_v) ^ gno_v81_kv_term(k, v);
        sh->slots[found].val = v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v81_push_undo(sh, ins);
        sh->slots[ins].state = 1u;
        sh->slots[ins].key = k;
        sh->slots[ins].val = v;
        sh->kv_hash ^= gno_v81_kv_term(k, v);
    }
}

template <bool NEEDS_UNDO>
GNO81_DEV void gno_v81_add(GnoV81ShardState *sh, uint64_t k, uint64_t delta) {
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v81_find_slot(sh, k, &ins);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->slots[found].val;
        uint64_t new_v = old_v + delta;
        if constexpr (NEEDS_UNDO) gno_v81_push_undo(sh, found);
        sh->kv_hash ^= gno_v81_kv_term(k, old_v) ^ gno_v81_kv_term(k, new_v);
        sh->slots[found].val = new_v;
    } else if (ins != 0xFFFFFFFFu) {
        if constexpr (NEEDS_UNDO) gno_v81_push_undo(sh, ins);
        sh->slots[ins].state = 1u;
        sh->slots[ins].key = k;
        sh->slots[ins].val = delta;
        sh->kv_hash ^= gno_v81_kv_term(k, delta);
    }
}

template <bool NEEDS_UNDO>
GNO81_DEV void gno_v81_cas(GnoV81ShardState *sh, uint64_t k, uint64_t exp_v, uint64_t new_v) {
    uint32_t found = gno_v81_find_slot(sh, k, nullptr);
    if (found != 0xFFFFFFFFu && sh->slots[found].val == exp_v) {
        if constexpr (NEEDS_UNDO) gno_v81_push_undo(sh, found);
        sh->kv_hash ^= gno_v81_kv_term(k, exp_v) ^ gno_v81_kv_term(k, new_v);
        sh->slots[found].val = new_v;
    }
}

template <bool NEEDS_UNDO>
GNO81_DEV void gno_v81_del(GnoV81ShardState *sh, uint64_t k) {
    uint32_t found = gno_v81_find_slot(sh, k, nullptr);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = sh->slots[found].val;
        if constexpr (NEEDS_UNDO) gno_v81_push_undo(sh, found);
        sh->kv_hash ^= gno_v81_kv_term(k, old_v);
        sh->slots[found].state = 2u;
        sh->slots[found].key = 0ULL;
        sh->slots[found].val = 0ULL;
    }
}

template <bool NEEDS_UNDO>
GNO81_DEV void gno_v81_exec_shard_span(
    GnoV81ShardState *sh,
    const GnoV81Inst *ops,
    uint32_t off,
    uint32_t len
) {
    for (uint32_t j = off; j < off + len; j++) {
        const GnoV81Inst &ins = ops[j];
        switch (ins.op) {
            case GNO_V81_OP_PUT: gno_v81_put<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
            case GNO_V81_OP_ADD: gno_v81_add<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
            case GNO_V81_OP_CAS: gno_v81_cas<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.aux, ins.val_or_imm); break;
            case GNO_V81_OP_DEL: gno_v81_del<NEEDS_UNDO>(sh, ins.key_or_coeff); break;
            default: break;
        }
    }
}

GNO81_DEV void gno_v81_shard_barrier_op(GnoV81ShardState *sh, uint32_t op) {
    if (op == GNO_V81_OP_TX_BEGIN) {
        if (!sh->in_tx) {
            sh->in_tx = 1u;
            sh->tx_undo_mark = sh->undo_len;
            sh->tx_kv_hash = sh->kv_hash;
        }
    } else if (op == GNO_V81_OP_TX_COMMIT) {
        sh->in_tx = 0u;
    } else if (op == GNO_V81_OP_TX_ABORT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                const GnoV81Undo &e = sh->undo[--sh->undo_len];
                sh->slots[e.slot].state = e.prev_state;
                sh->slots[e.slot].key = e.prev_key;
                sh->slots[e.slot].val = e.prev_val;
            }
            sh->kv_hash = sh->tx_kv_hash;
            sh->in_tx = 0u;
        }
    } else if (op == GNO_V81_OP_SNAPSHOT) {
        if (sh->in_tx) {
            while (sh->undo_len > sh->tx_undo_mark) {
                const GnoV81Undo &e = sh->undo[--sh->undo_len];
                sh->slots[e.slot].state = e.prev_state;
                sh->slots[e.slot].key = e.prev_key;
                sh->slots[e.slot].val = e.prev_val;
            }
            sh->kv_hash = sh->tx_kv_hash;
            sh->in_tx = 0u;
        }
        sh->undo_len = 0u;
        sh->snap_kv_hash = sh->kv_hash;
    } else if (op == GNO_V81_OP_CRASH_RECOVER) {
        sh->in_tx = 0u;
        for (uint32_t i = sh->undo_len; i > 0u; i--) {
            const GnoV81Undo &e = sh->undo[i - 1u];
            sh->slots[e.slot].state = e.prev_state;
            sh->slots[e.slot].key = e.prev_key;
            sh->slots[e.slot].val = e.prev_val;
        }
        sh->undo_len = 0u;
        sh->kv_hash = sh->snap_kv_hash;
    }
}

GNO81_HD uint64_t gno_v81_reduce_kv_hash(const GnoV81GlobalState *st) {
    uint64_t h = 0ULL;
    for (uint32_t s = 0u; s < st->n_shards; s++) h ^= st->shards[s].kv_hash;
    return h;
}

#ifdef __CUDACC__
GNO81_DEV void gno_v81_grid_sync(GnoV81GlobalState *st, uint32_t n_blocks) {
    __syncthreads();
    if (n_blocks <= 1u) return;
    if (threadIdx.x == 0u) {
        __threadfence();
        uint32_t sense = st->grid_barrier_sense;
        uint32_t arrived = atomicAdd(&st->grid_barrier_count, 1u) + 1u;
        if (arrived == n_blocks) {
            st->grid_barrier_count = 0u;
            __threadfence();
            atomicExch(&st->grid_barrier_sense, sense ^ 1u);
        } else {
            while (atomicAdd(&st->grid_barrier_sense, 0u) == sense) {}
        }
    }
    __syncthreads();
}

GNO81_GLOBAL void gno_v81_multism_megakernel(
    const GnoV81DagNode *nodes,
    uint32_t n_nodes,
    const GnoV81ShardSpan *spans,
    const GnoV81Inst *sharded_os_buf,
    const GnoV81Inst *raw_affine_buf,
    const uint64_t *super_mats,
    GnoV81GlobalState *st
) {
    const uint32_t sid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t S = st->n_shards;
    const uint32_t reg_dim = st->reg_dim;
    const uint32_t N = reg_dim + 1u;
    const uint32_t mat_stride = N * N;
    __shared__ uint64_t sh_out[GNO_V81_MAX_REG_DIM];

    for (uint32_t ni = 0u; ni < n_nodes; ni++) {
        const GnoV81DagNode nd = nodes[ni];
        if (nd.kind == GNO_V81_NODE_OS_SHARDED) {
            if (sid < S && lane == 0u) {
                const GnoV81ShardSpan sp = spans[nd.off + sid];
                if (nd.needs_undo) {
                    gno_v81_exec_shard_span<true>(&st->shards[sid], sharded_os_buf, sp.off, sp.len);
                } else {
                    gno_v81_exec_shard_span<false>(&st->shards[sid], sharded_os_buf, sp.off, sp.len);
                }
                if (sid == 0u) {
                    st->ipc_xor ^= nd.ipc_xor_delta;
                    st->tx_commits += nd.tx_commits_delta;
                    st->tx_aborts += nd.tx_aborts_delta;
                }
            }
            gno_v81_grid_sync(st, S);
        } else if (nd.kind == GNO_V81_NODE_OS_BARRIER) {
            if (sid < S && lane == 0u) {
                gno_v81_shard_barrier_op(&st->shards[sid], nd.aux_id);
                if (sid == 0u) {
                    if (nd.aux_id == GNO_V81_OP_TX_BEGIN && !st->in_tx) {
                        st->in_tx = 1u;
                        st->tx_ipc_xor = st->ipc_xor;
                    } else if (nd.aux_id == GNO_V81_OP_TX_COMMIT && st->in_tx) {
                        st->in_tx = 0u;
                        st->tx_commits++;
                    } else if (nd.aux_id == GNO_V81_OP_TX_ABORT && st->in_tx) {
                        st->ipc_xor = st->tx_ipc_xor;
                        st->in_tx = 0u;
                        st->tx_aborts++;
                    } else if (nd.aux_id == GNO_V81_OP_SNAPSHOT) {
                        if (st->in_tx) {
                            st->ipc_xor = st->tx_ipc_xor;
                            st->in_tx = 0u;
                            st->tx_aborts++;
                        }
                        st->snap_ipc_xor = st->ipc_xor;
                    } else if (nd.aux_id == GNO_V81_OP_CRASH_RECOVER) {
                        st->in_tx = 0u;
                        st->ipc_xor = st->snap_ipc_xor;
                    }
                }
            }
            gno_v81_grid_sync(st, S);
        } else if (nd.kind == GNO_V81_NODE_SUPER_MAT) {
            if (sid == 0u) {
                const uint64_t *M = &super_mats[nd.aux_id * mat_stride];
                if (lane < reg_dim) {
                    const uint64_t *row = &M[lane * N];
                    uint64_t acc = row[reg_dim];
                    for (uint32_t j = 0u; j < reg_dim; j++) acc += row[j] * st->regs[j];
                    sh_out[lane] = acc;
                }
                __syncthreads();
                if (lane < reg_dim) st->regs[lane] = sh_out[lane];
            }
            gno_v81_grid_sync(st, S);
        } else if (nd.kind == GNO_V81_NODE_AFF_SPARSE) {
            if (sid == 0u && lane == 0u) {
                for (uint32_t j = nd.off; j < nd.off + nd.len; j++) {
                    const GnoV81Inst &ins = raw_affine_buf[j];
                    uint32_t moc = static_cast<uint32_t>(ins.op) - GNO_V81_OP_MAT_BASE;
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
            }
            gno_v81_grid_sync(st, S);
        } else if (nd.kind == GNO_V81_NODE_BRIDGE) {
            if (nd.aux_id == GNO_V81_OP_BRIDGE_H2R) {
                if (sid == 0u && lane < reg_dim) {
                    uint64_t kh = gno_v81_reduce_kv_hash(st);
                    st->regs[lane] = gno_v81_splitmix64(
                        kh ^ (static_cast<uint64_t>(lane + 1u) * 0x9E3779B97F4A7C15ULL)
                    );
                }
            } else if (nd.aux_id == GNO_V81_OP_BRIDGE_R2K) {
                if (sid < S && lane == 0u) {
                    uint64_t ptag = static_cast<uint64_t>(nd.bridge_arg & 0xFFu);
                    for (uint32_t r = 0u; r < reg_dim; r++) {
                        uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                        if (gno_v81_shard_of_key(key, S) == sid) {
                            if (nd.needs_undo) gno_v81_put<true>(&st->shards[sid], key, st->regs[r]);
                            else gno_v81_put<false>(&st->shards[sid], key, st->regs[r]);
                        }
                    }
                }
            }
            gno_v81_grid_sync(st, S);
        }
    }

    if (sid == 0u && lane == 0u) {
        uint64_t reg_h = 0x9E3779B97F4A7C15ULL;
        for (uint32_t i = 0u; i < reg_dim; i++) {
            reg_h ^= gno_v81_splitmix64((static_cast<uint64_t>(i) << 32) ^ gno_v81_rotl64(st->regs[i], (i & 31u) + 1u));
        }
        st->final_kv_hash = gno_v81_reduce_kv_hash(st);
        st->final_reg_hash = gno_v81_splitmix64(reg_h);
        st->final_vm_digest = gno_v81_splitmix64(st->final_kv_hash ^ gno_v81_rotl64(st->final_reg_hash, 23u));
        st->final_ipc_xor = st->ipc_xor;
    }
}
#else

/*
 * Host-side C++17 lockstep persistent multi-worker executor (exact mirror of CUDA Multi-SM grid).
 * Uses a persistent spin-barrier thread pool when `n_workers > 1` so thread-creation overhead is zero
 * during warm trials, and falls back to zero-overhead direct execution when `n_workers == 1`.
 */
struct GnoV81HostPool {
    uint32_t n_workers = 1u;
    std::vector<std::thread> threads;
    std::atomic<uint64_t> epoch{0ULL};
    std::atomic<uint32_t> done_cnt{0u};
    std::atomic<bool> stop{false};

    /* Current dispatch payload */
    const GnoV81DagNode *cur_nd = nullptr;
    const GnoV81ShardSpan *cur_spans = nullptr;
    const GnoV81Inst *cur_os_buf = nullptr;
    GnoV81GlobalState *cur_st = nullptr;

    explicit GnoV81HostPool(uint32_t w) : n_workers(w < 1u ? 1u : w) {
        if (n_workers > 1u) {
            for (uint32_t tid = 1u; tid < n_workers; tid++) {
                threads.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }

    ~GnoV81HostPool() {
        if (n_workers > 1u) {
            stop.store(true, std::memory_order_release);
            epoch.fetch_add(1ULL, std::memory_order_acq_rel);
            for (auto &t : threads) {
                if (t.joinable()) t.join();
            }
        }
    }

    void run_slice(uint32_t tid) {
        const GnoV81DagNode &nd = *cur_nd;
        GnoV81GlobalState *st = cur_st;
        const uint32_t S = st->n_shards;
        for (uint32_t sid = tid; sid < S; sid += n_workers) {
            if (nd.kind == GNO_V81_NODE_OS_SHARDED) {
                const GnoV81ShardSpan sp = cur_spans[nd.off + sid];
                if (nd.needs_undo) {
                    gno_v81_exec_shard_span<true>(&st->shards[sid], cur_os_buf, sp.off, sp.len);
                } else {
                    gno_v81_exec_shard_span<false>(&st->shards[sid], cur_os_buf, sp.off, sp.len);
                }
            } else if (nd.kind == GNO_V81_NODE_OS_BARRIER) {
                gno_v81_shard_barrier_op(&st->shards[sid], nd.aux_id);
            } else if (nd.kind == GNO_V81_NODE_BRIDGE && nd.aux_id == GNO_V81_OP_BRIDGE_R2K) {
                uint64_t ptag = static_cast<uint64_t>(nd.bridge_arg & 0xFFu);
                for (uint32_t r = 0u; r < st->reg_dim; r++) {
                    uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                    if (gno_v81_shard_of_key(key, S) == sid) {
                        if (nd.needs_undo) gno_v81_put<true>(&st->shards[sid], key, st->regs[r]);
                        else gno_v81_put<false>(&st->shards[sid], key, st->regs[r]);
                    }
                }
            }
        }
    }

    static inline void cpu_relax_yield(uint32_t &spins) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
        if (++spins >= 128u) {
            std::this_thread::yield();
            spins = 0u;
        }
    }

    void worker_loop(uint32_t tid) {
        uint64_t seen = 0ULL;
        while (true) {
            uint32_t spins = 0u;
            while (epoch.load(std::memory_order_acquire) == seen) {
                if (stop.load(std::memory_order_acquire)) return;
                cpu_relax_yield(spins);
            }
            if (stop.load(std::memory_order_acquire)) return;
            seen = epoch.load(std::memory_order_acquire);
            run_slice(tid);
            done_cnt.fetch_add(1u, std::memory_order_release);
        }
    }

    void dispatch_shards(
        const GnoV81DagNode *nd,
        const GnoV81ShardSpan *spans,
        const GnoV81Inst *os_buf,
        GnoV81GlobalState *st
    ) {
        cur_nd = nd;
        cur_spans = spans;
        cur_os_buf = os_buf;
        cur_st = st;
        if (n_workers == 1u || st->n_shards == 1u) {
            run_slice(0u);
            return;
        }
        done_cnt.store(0u, std::memory_order_relaxed);
        epoch.fetch_add(1ULL, std::memory_order_release);
        run_slice(0u);
        uint32_t spins = 0u;
        while (done_cnt.load(std::memory_order_acquire) < (n_workers - 1u)) {
            cpu_relax_yield(spins);
        }
    }
};

static inline void gno_v81_host_execute_dag(
    GnoV81HostPool &pool,
    const GnoV81DagNode *nodes,
    uint32_t n_nodes,
    const GnoV81ShardSpan *spans,
    const GnoV81Inst *sharded_os_buf,
    const GnoV81Inst *raw_affine_buf,
    const uint64_t *super_mats,
    GnoV81GlobalState *st
) {
    const uint32_t reg_dim = st->reg_dim;
    const uint32_t N = reg_dim + 1u;
    const uint32_t mat_stride = N * N;

    for (uint32_t ni = 0u; ni < n_nodes; ni++) {
        const GnoV81DagNode &nd = nodes[ni];
        if (nd.kind == GNO_V81_NODE_OS_SHARDED) {
            pool.dispatch_shards(&nd, spans, sharded_os_buf, st);
            st->ipc_xor ^= nd.ipc_xor_delta;
            st->tx_commits += nd.tx_commits_delta;
            st->tx_aborts += nd.tx_aborts_delta;
        } else if (nd.kind == GNO_V81_NODE_OS_BARRIER) {
            pool.dispatch_shards(&nd, spans, sharded_os_buf, st);
            if (nd.aux_id == GNO_V81_OP_TX_BEGIN && !st->in_tx) {
                st->in_tx = 1u;
                st->tx_ipc_xor = st->ipc_xor;
            } else if (nd.aux_id == GNO_V81_OP_TX_COMMIT && st->in_tx) {
                st->in_tx = 0u;
                st->tx_commits++;
            } else if (nd.aux_id == GNO_V81_OP_TX_ABORT && st->in_tx) {
                st->ipc_xor = st->tx_ipc_xor;
                st->in_tx = 0u;
                st->tx_aborts++;
            } else if (nd.aux_id == GNO_V81_OP_SNAPSHOT) {
                if (st->in_tx) {
                    st->ipc_xor = st->tx_ipc_xor;
                    st->in_tx = 0u;
                    st->tx_aborts++;
                }
                st->snap_ipc_xor = st->ipc_xor;
            } else if (nd.aux_id == GNO_V81_OP_CRASH_RECOVER) {
                st->in_tx = 0u;
                st->ipc_xor = st->snap_ipc_xor;
            }
        } else if (nd.kind == GNO_V81_NODE_SUPER_MAT) {
            const uint64_t *M = &super_mats[nd.aux_id * mat_stride];
            uint64_t out_r[GNO_V81_MAX_REG_DIM];
            for (uint32_t r = 0u; r < reg_dim; r++) {
                const uint64_t *row = &M[r * N];
                uint64_t acc = row[reg_dim];
                for (uint32_t j = 0u; j < reg_dim; j++) acc += row[j] * st->regs[j];
                out_r[r] = acc;
            }
            for (uint32_t r = 0u; r < reg_dim; r++) st->regs[r] = out_r[r];
        } else if (nd.kind == GNO_V81_NODE_AFF_SPARSE) {
            for (uint32_t j = nd.off; j < nd.off + nd.len; j++) {
                const GnoV81Inst &ins = raw_affine_buf[j];
                uint32_t moc = static_cast<uint32_t>(ins.op) - GNO_V81_OP_MAT_BASE;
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
        } else if (nd.kind == GNO_V81_NODE_BRIDGE) {
            if (nd.aux_id == GNO_V81_OP_BRIDGE_H2R) {
                uint64_t kh = gno_v81_reduce_kv_hash(st);
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    st->regs[r] = gno_v81_splitmix64(
                        kh ^ (static_cast<uint64_t>(r + 1u) * 0x9E3779B97F4A7C15ULL)
                    );
                }
            } else if (nd.aux_id == GNO_V81_OP_BRIDGE_R2K) {
                pool.dispatch_shards(&nd, spans, sharded_os_buf, st);
            }
        }
    }

    uint64_t reg_h = 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0u; i < reg_dim; i++) {
        reg_h ^= gno_v81_splitmix64((static_cast<uint64_t>(i) << 32) ^ gno_v81_rotl64(st->regs[i], (i & 31u) + 1u));
    }
    st->final_kv_hash = gno_v81_reduce_kv_hash(st);
    st->final_reg_hash = gno_v81_splitmix64(reg_h);
    st->final_vm_digest = gno_v81_splitmix64(st->final_kv_hash ^ gno_v81_rotl64(st->final_reg_hash, 23u));
    st->final_ipc_xor = st->ipc_xor;
}
#endif

#endif /* GNO_V81_MULTISM_MEGAKERNEL_CUH */
