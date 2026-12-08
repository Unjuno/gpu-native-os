#ifndef GNO_V80_SM90_MEGAKERNEL_CUH
#define GNO_V80_SM90_MEGAKERNEL_CUH

/*
 * GPU-Native OS v8.0 (`GNO-V80-AUTONOMOUS-GPU-MEGAKERNEL`):
 * Single-Launch Autonomous Persistent Megakernel executing compiled v7.8 Algebraic OS IR
 * + Exact uint64 (mod 2^64) Super-Matrix Warp-Parallel GEMV + Zero-PCIe Device Bridges.
 *
 * Dual-Target Compilation:
 *   - Under `nvcc -arch=sm_80` / `-arch=sm_90` (__CUDACC__): compiles directly to GPU PTX/SASS
 *     using warp-parallel super-matrix GEMV (__shfl_down_sync) and zero host round-trips.
 *   - Under `g++ -O3 -std=c++17 -Wall -Wextra -Werror` (host CPU verification): executes the
 *     exact same device kernel logic in lockstep for bit-exact 0/N verification against the
 *     independent 18-opcode Pure-Python Flat VM Oracle (`eval_v76_flat_vm_oracle`).
 */

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
  #define GNO_HD __host__ __device__ __forceinline__
  #define GNO_DEV __device__ __forceinline__
  #define GNO_GLOBAL __global__
#else
  #define GNO_HD static inline
  #define GNO_DEV static inline
  #define GNO_GLOBAL static inline
#endif

static constexpr uint32_t GNO_V80_OP_PUT           = 0u;
static constexpr uint32_t GNO_V80_OP_GET           = 1u;
static constexpr uint32_t GNO_V80_OP_ADD           = 2u;
static constexpr uint32_t GNO_V80_OP_CAS           = 3u;
static constexpr uint32_t GNO_V80_OP_DEL           = 4u;
static constexpr uint32_t GNO_V80_OP_IPC_PUSH      = 5u;
static constexpr uint32_t GNO_V80_OP_TX_BEGIN      = 6u;
static constexpr uint32_t GNO_V80_OP_TX_COMMIT     = 7u;
static constexpr uint32_t GNO_V80_OP_TX_ABORT      = 8u;
static constexpr uint32_t GNO_V80_OP_SNAPSHOT      = 9u;
static constexpr uint32_t GNO_V80_OP_CRASH_RECOVER = 10u;
static constexpr uint32_t GNO_V80_OP_IPC_XOR_CONST = 11u;
static constexpr uint32_t GNO_V80_OP_MAT_BASE      = 16u;
static constexpr uint32_t GNO_V80_OP_BRIDGE_H2R    = 21u;
static constexpr uint32_t GNO_V80_OP_BRIDGE_R2K    = 22u;

static constexpr uint32_t GNO_V80_NODE_OS_OPT      = 0u;
static constexpr uint32_t GNO_V80_NODE_AFF_SPARSE  = 1u;
static constexpr uint32_t GNO_V80_NODE_SUPER_MAT   = 2u;
static constexpr uint32_t GNO_V80_NODE_BRIDGE      = 3u;

static constexpr uint32_t GNO_V80_MAX_REG_DIM      = 64u;

struct GnoV80Inst {
    uint8_t  op;
    uint8_t  a;
    uint16_t b;
    uint32_t c;
    uint64_t key_or_coeff;
    uint64_t val_or_imm;
    uint64_t aux;
};

struct GnoV80DagNode {
    uint32_t kind;
    uint32_t off;
    uint32_t len;
    uint32_t aux_id; /* super-matrix index or bridge opcode */
    uint32_t bridge_arg;
    uint32_t tx_commits_delta;
    uint32_t tx_aborts_delta;
};

struct GnoV80KvSlot {
    uint64_t key;
    uint64_t val;
    uint8_t  state; /* 0 = EMPTY, 1 = LIVE, 2 = TOMB */
};

struct GnoV80Undo {
    uint32_t slot;
    uint8_t  prev_state;
    uint64_t prev_key;
    uint64_t prev_val;
};

struct GnoV80DeviceState {
    GnoV80KvSlot *slots;
    uint32_t      cap;
    uint32_t      mask;
    GnoV80Undo   *undo;
    uint32_t      undo_len;
    uint32_t      undo_cap;
    uint64_t      kv_hash;
    uint64_t      snap_kv_hash;
    uint64_t      ipc_xor;
    uint64_t      snap_ipc_xor;
    uint8_t       in_tx;
    uint32_t      tx_undo_mark;
    uint64_t      tx_kv_hash;
    uint64_t      tx_ipc_xor;
    uint32_t      tx_commits;
    uint32_t      tx_aborts;
    uint64_t      regs[GNO_V80_MAX_REG_DIM];
    uint64_t      final_kv_hash;
    uint64_t      final_reg_hash;
    uint64_t      final_vm_digest;
    uint64_t      final_ipc_xor;
};

GNO_HD uint64_t gno_v80_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

GNO_HD uint64_t gno_v80_rotl64(uint64_t x, unsigned int r) {
    return (x << r) | (x >> (64u - r));
}

GNO_HD uint64_t gno_v80_kv_term(uint64_t k, uint64_t v) {
    return gno_v80_splitmix64(k ^ gno_v80_rotl64(v, 17u));
}

GNO_DEV void gno_v80_push_undo(GnoV80DeviceState *st, uint32_t slot) {
    if (st->undo_len < st->undo_cap) {
        GnoV80Undo &e = st->undo[st->undo_len++];
        e.slot = slot;
        e.prev_state = st->slots[slot].state;
        e.prev_key = st->slots[slot].key;
        e.prev_val = st->slots[slot].val;
    }
}

GNO_DEV uint32_t gno_v80_find_slot(const GnoV80DeviceState *st, uint64_t k, uint32_t *first_tomb_out) {
    uint32_t idx = static_cast<uint32_t>(gno_v80_splitmix64(k) & st->mask);
    uint32_t first_tomb = 0xFFFFFFFFu;
    for (uint32_t p = 0u; p < st->cap; p++) {
        uint8_t s = st->slots[idx].state;
        if (s == 0u) {
            if (first_tomb_out) *first_tomb_out = (first_tomb != 0xFFFFFFFFu) ? first_tomb : idx;
            return 0xFFFFFFFFu;
        }
        if (s == 1u) {
            if (st->slots[idx].key == k) return idx;
        } else if (first_tomb == 0xFFFFFFFFu) {
            first_tomb = idx;
        }
        idx = (idx + 1u) & st->mask;
    }
    if (first_tomb_out) *first_tomb_out = first_tomb;
    return 0xFFFFFFFFu;
}

GNO_DEV void gno_v80_put(GnoV80DeviceState *st, uint64_t k, uint64_t v) {
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v80_find_slot(st, k, &ins);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = st->slots[found].val;
        if (old_v == v) return;
        gno_v80_push_undo(st, found);
        st->kv_hash ^= gno_v80_kv_term(k, old_v) ^ gno_v80_kv_term(k, v);
        st->slots[found].val = v;
    } else if (ins != 0xFFFFFFFFu) {
        gno_v80_push_undo(st, ins);
        st->slots[ins].state = 1u;
        st->slots[ins].key = k;
        st->slots[ins].val = v;
        st->kv_hash ^= gno_v80_kv_term(k, v);
    }
}

GNO_DEV void gno_v80_add(GnoV80DeviceState *st, uint64_t k, uint64_t delta) {
    uint32_t ins = 0xFFFFFFFFu;
    uint32_t found = gno_v80_find_slot(st, k, &ins);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = st->slots[found].val;
        uint64_t new_v = old_v + delta;
        gno_v80_push_undo(st, found);
        st->kv_hash ^= gno_v80_kv_term(k, old_v) ^ gno_v80_kv_term(k, new_v);
        st->slots[found].val = new_v;
    } else if (ins != 0xFFFFFFFFu) {
        gno_v80_push_undo(st, ins);
        st->slots[ins].state = 1u;
        st->slots[ins].key = k;
        st->slots[ins].val = delta;
        st->kv_hash ^= gno_v80_kv_term(k, delta);
    }
}

GNO_DEV void gno_v80_cas(GnoV80DeviceState *st, uint64_t k, uint64_t exp_v, uint64_t new_v) {
    uint32_t found = gno_v80_find_slot(st, k, nullptr);
    if (found != 0xFFFFFFFFu && st->slots[found].val == exp_v) {
        gno_v80_push_undo(st, found);
        st->kv_hash ^= gno_v80_kv_term(k, exp_v) ^ gno_v80_kv_term(k, new_v);
        st->slots[found].val = new_v;
    }
}

GNO_DEV void gno_v80_del(GnoV80DeviceState *st, uint64_t k) {
    uint32_t found = gno_v80_find_slot(st, k, nullptr);
    if (found != 0xFFFFFFFFu) {
        uint64_t old_v = st->slots[found].val;
        gno_v80_push_undo(st, found);
        st->kv_hash ^= gno_v80_kv_term(k, old_v);
        st->slots[found].state = 2u;
        st->slots[found].key = 0ULL;
        st->slots[found].val = 0ULL;
    }
}

GNO_DEV void gno_v80_exec_os_op(GnoV80DeviceState *st, const GnoV80Inst &ins, uint32_t gidx) {
    switch (ins.op) {
        case GNO_V80_OP_PUT: gno_v80_put(st, ins.key_or_coeff, ins.val_or_imm); break;
        case GNO_V80_OP_GET: (void)gno_v80_find_slot(st, ins.key_or_coeff, nullptr); break;
        case GNO_V80_OP_ADD: gno_v80_add(st, ins.key_or_coeff, ins.val_or_imm); break;
        case GNO_V80_OP_CAS: gno_v80_cas(st, ins.key_or_coeff, ins.aux, ins.val_or_imm); break;
        case GNO_V80_OP_DEL: gno_v80_del(st, ins.key_or_coeff); break;
        case GNO_V80_OP_IPC_PUSH: {
            uint64_t hdr = (static_cast<uint64_t>(gidx) << 16)
                         | (static_cast<uint64_t>(ins.a & 0xFFu) << 8)
                         | static_cast<uint64_t>(ins.b & 0xFFu);
            st->ipc_xor ^= gno_v80_splitmix64(hdr) ^ gno_v80_rotl64(ins.val_or_imm, 23u);
            break;
        }
        case GNO_V80_OP_IPC_XOR_CONST:
            st->ipc_xor ^= ins.val_or_imm;
            break;
        case GNO_V80_OP_TX_BEGIN:
            if (!st->in_tx) {
                st->in_tx = 1u;
                st->tx_undo_mark = st->undo_len;
                st->tx_kv_hash = st->kv_hash;
                st->tx_ipc_xor = st->ipc_xor;
            }
            break;
        case GNO_V80_OP_TX_COMMIT:
            if (st->in_tx) {
                st->in_tx = 0u;
                st->tx_commits++;
            }
            break;
        case GNO_V80_OP_TX_ABORT:
            if (st->in_tx) {
                while (st->undo_len > st->tx_undo_mark) {
                    const GnoV80Undo &e = st->undo[--st->undo_len];
                    st->slots[e.slot].state = e.prev_state;
                    st->slots[e.slot].key = e.prev_key;
                    st->slots[e.slot].val = e.prev_val;
                }
                st->kv_hash = st->tx_kv_hash;
                st->ipc_xor = st->tx_ipc_xor;
                st->in_tx = 0u;
                st->tx_aborts++;
            }
            break;
        case GNO_V80_OP_SNAPSHOT:
            if (st->in_tx) {
                while (st->undo_len > st->tx_undo_mark) {
                    const GnoV80Undo &e = st->undo[--st->undo_len];
                    st->slots[e.slot].state = e.prev_state;
                    st->slots[e.slot].key = e.prev_key;
                    st->slots[e.slot].val = e.prev_val;
                }
                st->kv_hash = st->tx_kv_hash;
                st->ipc_xor = st->tx_ipc_xor;
                st->in_tx = 0u;
                st->tx_aborts++;
            }
            st->undo_len = 0u;
            st->snap_kv_hash = st->kv_hash;
            st->snap_ipc_xor = st->ipc_xor;
            break;
        case GNO_V80_OP_CRASH_RECOVER:
            st->in_tx = 0u;
            for (uint32_t i = st->undo_len; i > 0u; i--) {
                const GnoV80Undo &e = st->undo[i - 1u];
                st->slots[e.slot].state = e.prev_state;
                st->slots[e.slot].key = e.prev_key;
                st->slots[e.slot].val = e.prev_val;
            }
            st->undo_len = 0u;
            st->kv_hash = st->snap_kv_hash;
            st->ipc_xor = st->snap_ipc_xor;
            break;
        default:
            break;
    }
}

/*
 * Autonomous Single-Launch Persistent Megakernel:
 * Executes the entire compiled causal DAG (OS_OPT_BLOCK + SUPER_MATRIX + AFF_SPARSE + BRIDGE)
 * strictly inside device memory with ZERO host CPU intervention between phases.
 */
GNO_GLOBAL void gno_v80_autonomous_megakernel(
    const GnoV80DagNode *nodes,
    uint32_t n_nodes,
    const GnoV80Inst *opt_os_buf,
    const GnoV80Inst *raw_insts,
    const uint64_t *super_mats,
    uint32_t reg_dim,
    GnoV80DeviceState *st
) {
#ifdef __CUDACC__
    const uint32_t lane = threadIdx.x;
    __shared__ uint64_t sh_out[GNO_V80_MAX_REG_DIM];
#endif
    const uint32_t N = reg_dim + 1u;
    const uint32_t mat_stride = N * N;

    for (uint32_t ni = 0u; ni < n_nodes; ni++) {
        const GnoV80DagNode nd = nodes[ni];
        if (nd.kind == GNO_V80_NODE_OS_OPT) {
#ifdef __CUDACC__
            if (lane == 0u) {
#endif
                for (uint32_t j = nd.off; j < nd.off + nd.len; j++) {
                    gno_v80_exec_os_op(st, opt_os_buf[j], j);
                }
                st->tx_commits += nd.tx_commits_delta;
                st->tx_aborts += nd.tx_aborts_delta;
#ifdef __CUDACC__
            }
            __syncthreads();
#endif
        } else if (nd.kind == GNO_V80_NODE_SUPER_MAT) {
            const uint64_t *M = &super_mats[nd.aux_id * mat_stride];
#ifdef __CUDACC__
            /* Warp-parallel exact uint64 (mod 2^64) Super-Matrix GEMV: 1 thread per output register! */
            if (lane < reg_dim) {
                const uint64_t *row = &M[lane * N];
                uint64_t acc = row[reg_dim];
                for (uint32_t j = 0u; j < reg_dim; j++) acc += row[j] * st->regs[j];
                sh_out[lane] = acc;
            }
            __syncthreads();
            if (lane < reg_dim) st->regs[lane] = sh_out[lane];
            __syncthreads();
#else
            uint64_t out_r[GNO_V80_MAX_REG_DIM];
            for (uint32_t r = 0u; r < reg_dim; r++) {
                const uint64_t *row = &M[r * N];
                uint64_t acc = row[reg_dim];
                for (uint32_t j = 0u; j < reg_dim; j++) acc += row[j] * st->regs[j];
                out_r[r] = acc;
            }
            for (uint32_t r = 0u; r < reg_dim; r++) st->regs[r] = out_r[r];
#endif
        } else if (nd.kind == GNO_V80_NODE_AFF_SPARSE) {
#ifdef __CUDACC__
            if (lane == 0u) {
#endif
                for (uint32_t j = nd.off; j < nd.off + nd.len; j++) {
                    const GnoV80Inst &ins = raw_insts[j];
                    uint32_t moc = static_cast<uint32_t>(ins.op) - GNO_V80_OP_MAT_BASE;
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
        } else if (nd.kind == GNO_V80_NODE_BRIDGE) {
            if (nd.aux_id == GNO_V80_OP_BRIDGE_H2R) {
#ifdef __CUDACC__
                if (lane < reg_dim) {
                    st->regs[lane] = gno_v80_splitmix64(
                        st->kv_hash ^ (static_cast<uint64_t>(lane + 1u) * 0x9E3779B97F4A7C15ULL)
                    );
                }
                __syncthreads();
#else
                for (uint32_t r = 0u; r < reg_dim; r++) {
                    st->regs[r] = gno_v80_splitmix64(
                        st->kv_hash ^ (static_cast<uint64_t>(r + 1u) * 0x9E3779B97F4A7C15ULL)
                    );
                }
#endif
            } else if (nd.aux_id == GNO_V80_OP_BRIDGE_R2K) {
#ifdef __CUDACC__
                if (lane == 0u) {
#endif
                    uint64_t ptag = static_cast<uint64_t>(nd.bridge_arg & 0xFFu);
                    for (uint32_t r = 0u; r < reg_dim; r++) {
                        uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
                        gno_v80_put(st, key, st->regs[r]);
                    }
#ifdef __CUDACC__
                }
                __syncthreads();
#endif
            }
        }
    }

#ifdef __CUDACC__
    if (lane == 0u) {
#endif
        uint64_t reg_h = 0x9E3779B97F4A7C15ULL;
        for (uint32_t i = 0u; i < reg_dim; i++) {
            reg_h ^= gno_v80_splitmix64((static_cast<uint64_t>(i) << 32) ^ gno_v80_rotl64(st->regs[i], (i & 31u) + 1u));
        }
        st->final_kv_hash = st->kv_hash;
        st->final_reg_hash = gno_v80_splitmix64(reg_h);
        st->final_vm_digest = gno_v80_splitmix64(st->final_kv_hash ^ gno_v80_rotl64(st->final_reg_hash, 23u));
        st->final_ipc_xor = st->ipc_xor;
#ifdef __CUDACC__
    }
#endif
}

#endif /* GNO_V80_SM90_MEGAKERNEL_CUH */
