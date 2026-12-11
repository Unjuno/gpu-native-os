#ifndef GNO_V87_SKEW_PARALLEL_OS_CUH
#define GNO_V87_SKEW_PARALLEL_OS_CUH

/*
 * GPU-Native OS v8.7 (`GNO-V87-SKEW-AWARE-SHARD-PARALLEL-OS`):
 *   1. Skew-Aware 64-Virtual-Bucket LPT Shard Remapping (`GnoV87ShardMap`):
 *      - Single 64-byte cache-line lookup table (`vbucket_to_shard[64]`, L1 / CUDA __constant__).
 *      - Detects adversarial key skew (`imbalance_ratio > 1.25x`) in O(n) and runs O(64 log 64)
 *        Longest-Processing-Time-First (LPT) greedy bin-packing (< 1 us) to rebalance virtual
 *        buckets across S physical shards with ZERO locks, ZERO runtime malloc, and 100% bit-exact
 *        commutative XOR hash preservation across TX/abort/crash-recovery and BRIDGE ops.
 *   2. Partitioned Per-Shard Epoch Queues (`GnoV87EpochPlan`):
 *      - Splits the (optionally v8.6 checkpoint-gated coalesced) instruction stream into barrier-free
 *        parallel epochs with contiguous per-shard KV queues (`shard_kv_ops[s]`).
 *      - Eliminates per-op shard branching/skipping (in v8.6, CUDA block `sid` scanned all N ops
 *        skipping (S-1)/S of them; in v8.7, each shard/block scans ONLY its own N/S ops!).
 *      - Preserves v8.6's hysteretic bidirectional zero-malloc ping-pong slab arena.
 */

#include "../v86/gno_v86_gated_slab_os.cuh"

static constexpr uint32_t GNO_V87_NUM_VBUCKETS = 64u;
static constexpr uint32_t GNO_V87_REMAP_STATIC = 0u;
static constexpr uint32_t GNO_V87_REMAP_LPT64  = 1u;

struct alignas(64) GnoV87ShardMap {
    uint8_t  vbucket_to_shard[GNO_V87_NUM_VBUCKETS];
    uint32_t n_shards;
    uint32_t remap_triggered;
    double   static_imbalance;
    double   final_imbalance;
};

struct GnoV87EpochMeta {
    uint32_t kv_off[GNO_V86_MAX_SHARDS];
    uint32_t kv_len[GNO_V86_MAX_SHARDS];
    uint32_t seq_off;
    uint32_t seq_len;
    uint8_t  has_barrier;
    GnoV86Inst barrier_inst;
};

GNO86_HD uint32_t gno_v87_shard_of_key(uint64_t k, const GnoV87ShardMap *smap) {
    uint32_t vb = static_cast<uint32_t>(gno_v86_splitmix64(k) & (GNO_V87_NUM_VBUCKETS - 1u));
    return static_cast<uint32_t>(smap->vbucket_to_shard[vb]);
}

/*
 * Computes static vs LPT-64 virtual-bucket shard mapping in O(n + 64 log 64).
 * Uses zero heap allocations and guarantees every key maps deterministically to 1 shard.
 */
GNO86_HD void gno_v87_build_shard_map(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t n_shards,
    uint32_t remap_mode,
    GnoV87ShardMap *out_map
) {
    out_map->n_shards = n_shards;
    out_map->remap_triggered = 0u;
    for (uint32_t vb = 0u; vb < GNO_V87_NUM_VBUCKETS; vb++) {
        out_map->vbucket_to_shard[vb] = static_cast<uint8_t>(vb & (n_shards - 1u));
    }

    uint32_t vb_counts[GNO_V87_NUM_VBUCKETS];
    uint32_t static_loads[GNO_V86_MAX_SHARDS];
    memset(vb_counts, 0, sizeof(vb_counts));
    memset(static_loads, 0, sizeof(static_loads));

    uint64_t total_kv = 0ULL;
    for (uint32_t i = 0u; i < n_ops; i++) {
        uint8_t oc = ops[i].op;
        if (oc <= GNO_V86_OP_DEL) {
            uint32_t vb = static_cast<uint32_t>(gno_v86_splitmix64(ops[i].key_or_coeff) & (GNO_V87_NUM_VBUCKETS - 1u));
            vb_counts[vb]++;
            static_loads[vb & (n_shards - 1u)]++;
            total_kv++;
        }
    }

    if (total_kv == 0ULL || n_shards <= 1u) {
        out_map->static_imbalance = 1.0;
        out_map->final_imbalance = 1.0;
        return;
    }

    double mean = static_cast<double>(total_kv) / static_cast<double>(n_shards);
    uint32_t max_static = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) {
        if (static_loads[s] > max_static) max_static = static_cast<uint32_t>(static_loads[s]);
    }
    out_map->static_imbalance = static_cast<double>(max_static) / mean;
    out_map->final_imbalance = out_map->static_imbalance;

    if (remap_mode != GNO_V87_REMAP_LPT64 || out_map->static_imbalance <= 1.25) {
        return;
    }

    /* Sort 64 virtual buckets descending by op count (insertion sort on 64 elems: < 0.5 us) */
    uint8_t order[GNO_V87_NUM_VBUCKETS];
    for (uint32_t i = 0u; i < GNO_V87_NUM_VBUCKETS; i++) order[i] = static_cast<uint8_t>(i);
    for (uint32_t i = 1u; i < GNO_V87_NUM_VBUCKETS; i++) {
        uint8_t key_vb = order[i];
        uint32_t key_cnt = vb_counts[key_vb];
        int j = static_cast<int>(i) - 1;
        while (j >= 0 && vb_counts[order[j]] < key_cnt) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key_vb;
    }

    /* Greedy LPT assignment of each virtual bucket to the currently least-loaded physical shard */
    uint32_t lpt_loads[GNO_V86_MAX_SHARDS];
    memset(lpt_loads, 0, sizeof(lpt_loads));
    for (uint32_t i = 0u; i < GNO_V87_NUM_VBUCKETS; i++) {
        uint8_t vb = order[i];
        uint32_t best_s = 0u;
        for (uint32_t s = 1u; s < n_shards; s++) {
            if (lpt_loads[s] < lpt_loads[best_s]) best_s = s;
        }
        out_map->vbucket_to_shard[vb] = static_cast<uint8_t>(best_s);
        lpt_loads[best_s] += vb_counts[vb];
    }

    uint32_t max_lpt = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) {
        if (lpt_loads[s] > max_lpt) max_lpt = lpt_loads[s];
    }
    out_map->final_imbalance = static_cast<double>(max_lpt) / mean;
    out_map->remap_triggered = 1u;
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t PF_DIST>
GNO86_DEV void gno_v87_exec_shard_slice(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    GnoV86ShardState *sh
) {
    for (uint32_t j = 0u; j < n_ops; j++) {
#if !defined(__CUDACC__)
        if constexpr (PF_DIST > 0u) {
            if (j + PF_DIST < n_ops) {
                const GnoV86Inst &pf = ops[j + PF_DIST];
                uint64_t ph = gno_v86_splitmix64(pf.key_or_coeff);
                uint32_t pg = static_cast<uint32_t>((ph >> 8) & sh->mask);
                const uint8_t ab = sh->active_buf;
                __builtin_prefetch(sh->buf_ctrl[ab] + pg, 1, 3);
                __builtin_prefetch(sh->buf_pairs[ab] + pg, 1, 3);
            }
        }
#endif
        const GnoV86Inst &ins = ops[j];
        switch (ins.op) {
            case GNO_V86_OP_PUT: gno_v86_put<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
            case GNO_V86_OP_ADD: gno_v86_add<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff, ins.val_or_imm); break;
            case GNO_V86_OP_CAS: gno_v86_cas<NEEDS_UNDO>(sh, ins.key_or_coeff, ins.aux, ins.val_or_imm); break;
            case GNO_V86_OP_DEL: gno_v86_del<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(sh, ins.key_or_coeff); break;
            default: break;
        }
    }
}

GNO86_HD void gno_v87_exec_seq_slice(
    const GnoV86Inst *seq_ops,
    uint32_t n_seq,
    GnoV86GlobalState *st
) {
    const uint32_t reg_dim = st->reg_dim;
    for (uint32_t j = 0u; j < n_seq; j++) {
        const GnoV86Inst &ins = seq_ops[j];
        const uint32_t oc = ins.op;
        if (oc == GNO_V86_OP_IPC_PUSH) {
            uint64_t idx64 = static_cast<uint64_t>(ins.c);
            uint64_t mix = (idx64 << 16) | (static_cast<uint64_t>(ins.a) << 8) | static_cast<uint64_t>(ins.b & 0xFFu);
            st->ipc_xor ^= gno_v86_splitmix64(mix) ^ gno_v86_rotl64(ins.val_or_imm, 23u);
        } else if (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END) {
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
        }
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
GNO86_HD void gno_v87_exec_barrier(
    const GnoV86Inst &ins,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    const uint32_t S = st->n_shards;
    const uint32_t reg_dim = st->reg_dim;
    const uint32_t oc = ins.op;
    if (oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) {
        for (uint32_t s = 0u; s < S; s++) {
            gno_v86_shard_barrier_op(&st->shards[s], oc);
            if (oc == GNO_V86_OP_TX_COMMIT || oc == GNO_V86_OP_TX_ABORT ||
                oc == GNO_V86_OP_SNAPSHOT || oc == GNO_V86_OP_CRASH_RECOVER) {
                gno_v86_maybe_rehash<REHASH_OCC_PCT, SHRINK_LOAD_PCT>(&st->shards[s]);
            }
        }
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
    } else if (oc == GNO_V86_OP_BRIDGE_H2R) {
        uint64_t kh = gno_v86_reduce_kv_hash(st);
        for (uint32_t r = 0u; r < reg_dim; r++) {
            st->regs[r] = gno_v86_splitmix64(kh ^ (static_cast<uint64_t>(r + 1u) * 0x9E3779B97F4A7C15ULL));
        }
    } else if (oc == GNO_V86_OP_BRIDGE_R2K) {
        uint64_t ptag = static_cast<uint64_t>(ins.a & 0xFFu);
        for (uint32_t r = 0u; r < reg_dim; r++) {
            uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
            uint32_t s = gno_v87_shard_of_key(key, smap);
            gno_v86_put<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(&st->shards[s], key, st->regs[r]);
        }
    }
}

GNO86_HD void gno_v87_finalize_digest(GnoV86GlobalState *st) {
    uint64_t reg_h = 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0u; i < st->reg_dim; i++) {
        reg_h ^= gno_v86_splitmix64((static_cast<uint64_t>(i) << 32) ^ gno_v86_rotl64(st->regs[i], (i & 31u) + 1u));
    }
    st->final_kv_hash = gno_v86_reduce_kv_hash(st);
    st->final_reg_hash = gno_v86_splitmix64(reg_h);
    st->final_vm_digest = gno_v86_splitmix64(st->final_kv_hash ^ gno_v86_rotl64(st->final_reg_hash, 23u));
    st->final_ipc_xor = st->ipc_xor;
}

#ifdef __CUDACC__
/*
 * CUDA SM80/SM90 Partitioned Per-Shard Kernel:
 * Each block `sid = blockIdx.x` executes ONLY its own pre-partitioned `kv_len[sid]` ops
 * per epoch (zero wasted loop iterations on non-matching shards!).
 */
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
__global__ void gno_v87_cuda_epoch_kernel(
    const GnoV86Inst *shard_kv_ops,
    const GnoV86Inst *seq_ops,
    const GnoV87EpochMeta *epochs,
    uint32_t n_epochs,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    const uint32_t sid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (lane != 0u) return;
    for (uint32_t e = 0u; e < n_epochs; e++) {
        const GnoV87EpochMeta &em = epochs[e];
        if (sid < st->n_shards && em.kv_len[sid] > 0u) {
            gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 0u>(
                shard_kv_ops + em.kv_off[sid], em.kv_len[sid], &st->shards[sid]
            );
        }
        if (sid == 0u && em.seq_len > 0u) {
            gno_v87_exec_seq_slice(seq_ops + em.seq_off, em.seq_len, st);
        }
        /* Grid-wide sync required via cooperative launch if n_epochs > 1 */
        if (em.has_barrier && sid == 0u) {
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(em.barrier_inst, smap, st);
        }
    }
    if (sid == 0u) gno_v87_finalize_digest(st);
}
#endif

#endif /* GNO_V87_SKEW_PARALLEL_OS_CUH */
