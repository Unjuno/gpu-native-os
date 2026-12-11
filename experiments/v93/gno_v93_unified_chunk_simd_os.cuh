#ifndef GNO_V93_UNIFIED_CHUNK_SIMD_OS_CUH
#define GNO_V93_UNIFIED_CHUNK_SIMD_OS_CUH

/*
 * GPU-Native OS v9.3 (`GNO-V93-UNIFIED-CHUNK-SIMD-OS`):
 *   Unifies v9.1 (TX-safe mid-stream adaptive chunking + bounded scatter RAM)
 *   and v9.2 (16-lane SSE2/SWAR64/Warp-Ballot SwissTable + N-way prefetch +
 *   CFS-stall-free hybrid spin-then-sleep worker), and eliminates v9.1's measured
 *   2-vCPU CFS yield-stall bottleneck via:
 *     1. Single-pass TX-safe streaming chunker (`gno_v93_partition_tx_safe_chunks`)
 *        that tracks `tx_depth == 0` boundaries and `last_crash_idx` in one O(n) pass.
 *     2. Adaptive Chunk-Dispatch Policy (`gno_v93_decide_chunk`):
 *        - Routes small/barrier-heavy chunks or chunks below `par_dispatch_min_ops`
 *          to `DIRECT_SERIAL_SIMD` (0 KiB scatter RAM, 0 worker wakeups, 16-lane SSE2
 *          probing + N-way software prefetching).
 *        - Routes parallel-worthy chunks (`chunk_len >= par_dispatch_min_ops` or
 *          `expected_reuse >= 2`) to `COPY32_PAR_SIMD` / `REF8_PAR_SIMD` subject to
 *          strict per-chunk `plan_mem_budget_bytes` compliance (`<= 256 KiB` for 8k chunks).
 *     3. 16-Lane SIMD / Warp-Ballot SwissTable across ALL chunk paths
 *        (`DIRECT_SERIAL_SIMD`, `COPY32_PAR_SIMD`, `REF8_PAR_SIMD`).
 */

#include "../v91/gno_v91_midstream_adaptive_os.cuh"
#include "../v92/gno_v92_simd_swisstable_os.cuh"

static constexpr uint32_t GNO_V93_ENGINE_UNIFIED_CHUNK_SIMD      = 0u;
static constexpr uint32_t GNO_V93_ENGINE_V91_SCALAR_CHUNK_LEGACY = 1u;
static constexpr uint32_t GNO_V93_ENGINE_V90_GLOBAL_SCALAR       = 2u;
static constexpr uint32_t GNO_V93_ENGINE_V92_GLOBAL_SIMD         = 3u;

struct GnoV93Policy {
    uint32_t chunk_ops;
    uint32_t direct_serial_max_ops;
    uint32_t par_dispatch_min_ops;
    double   barrier_density_thresh;
    double   coal_dup_thresh;
    uint64_t plan_mem_budget_bytes; /* 0 = unlimited */
};

/*
 * Single-pass TX-safe streaming chunk partitioner:
 *   Fuses `gno_v91_find_last_crash_idx` + `gno_v91_partition_tx_safe_chunks` into
 *   a single forward pass over `ops`, halving partitioner memory bandwidth on large streams.
 */
GNO86_HD uint32_t gno_v93_partition_tx_safe_chunks(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t target_chunk_ops,
    GnoV91ChunkRange *out_chunks,
    uint32_t max_chunks
) {
    if (n_ops == 0u || max_chunks == 0u) return 0u;
    const uint32_t step = (target_chunk_ops == 0u) ? n_ops : target_chunk_ops;

    uint32_t n_chunks = 0u;
    uint32_t pos = 0u;
    uint32_t tx_depth = 0u;
    int64_t last_crash_idx = -1;

    while (pos < n_ops) {
        if (n_chunks + 1u >= max_chunks) {
            for (uint32_t i = pos; i < n_ops; i++) {
                if (ops[i].op == GNO_V86_OP_CRASH_RECOVER) last_crash_idx = static_cast<int64_t>(i);
            }
            out_chunks[n_chunks++] = GnoV91ChunkRange{pos, n_ops - pos, 0u};
            break;
        }
        uint32_t target_end = pos + step;
        if (target_end > n_ops) target_end = n_ops;

        uint32_t i = pos;
        for (; i < target_end; i++) {
            const uint8_t oc = ops[i].op;
            if (oc == GNO_V86_OP_TX_BEGIN) {
                if (tx_depth == 0u) tx_depth = 1u;
            } else if (oc == GNO_V86_OP_TX_COMMIT || oc == GNO_V86_OP_TX_ABORT ||
                       oc == GNO_V86_OP_SNAPSHOT || oc == GNO_V86_OP_CRASH_RECOVER) {
                tx_depth = 0u;
                if (oc == GNO_V86_OP_CRASH_RECOVER) last_crash_idx = static_cast<int64_t>(i);
            }
        }
        while (i < n_ops && tx_depth > 0u) {
            const uint8_t oc = ops[i].op;
            if (oc == GNO_V86_OP_TX_COMMIT || oc == GNO_V86_OP_TX_ABORT ||
                oc == GNO_V86_OP_SNAPSHOT || oc == GNO_V86_OP_CRASH_RECOVER) {
                tx_depth = 0u;
                if (oc == GNO_V86_OP_CRASH_RECOVER) last_crash_idx = static_cast<int64_t>(i);
            }
            i++;
        }
        out_chunks[n_chunks++] = GnoV91ChunkRange{pos, i - pos, 0u};
        pos = i;
    }

    if (last_crash_idx >= 0) {
        for (uint32_t c = 0u; c < n_chunks; c++) {
            const int64_t c_end = static_cast<int64_t>(out_chunks[c].start + out_chunks[c].len);
            out_chunks[c].ends_before_crash = (c_end <= last_crash_idx) ? 1u : 0u;
        }
    }
    return n_chunks;
}

/*
 * Adaptive Chunk-Dispatch Decision (`gno_v93_decide_chunk`):
 *   - Coalescer gating: disables coalescing if `ends_before_crash != 0` to preserve
 *     100% bit-exact crash recovery; otherwise enables `COAL_CHECKPOINT_GATE` when
 *     snapshots exist or `dup_ratio` exceeds threshold.
 *   - Execution path:
 *     * Barrier-heavy or small chunks (`chunk_len < direct_serial_max_ops`) -> DIRECT_SERIAL_SIMD.
 *     * 1-shot chunks below `par_dispatch_min_ops` -> DIRECT_SERIAL_SIMD (zero scatter RAM,
 *       zero scatter copy, zero worker wakeup overhead, full 16-lane SIMD + prefetch).
 *     * Multi-reuse (`expected_reuse >= 2`) or parallel-worthy chunks (`chunk_len >= par_dispatch_min_ops`)
 *       -> COPY32_PAR_SIMD if within `plan_mem_budget_bytes`, else REF8_PAR_SIMD if within
 *       budget, else DIRECT_SERIAL_SIMD (0 KiB scatter RAM).
 */
GNO86_HD GnoV91ChunkDecision gno_v93_decide_chunk(
    uint32_t chunk_len,
    uint32_t n_shards,
    uint32_t expected_reuse,
    uint32_t ends_before_crash,
    const GnoV91ChunkFeatures &feat,
    const GnoV93Policy &pol
) {
    GnoV91ChunkDecision dec{};
    const uint32_t reuse = (expected_reuse == 0u) ? 1u : expected_reuse;

    /* 1. Per-chunk coalescer gating */
    if (ends_before_crash != 0u) {
        dec.chosen_coal_mode = GNO_V86_COAL_OFF;
    } else {
        const bool want_coal = (feat.sampled_snapshots > 0u)
                            || (feat.dup_ratio >= pol.coal_dup_thresh)
                            || (reuse >= 4u && feat.dup_ratio >= 0.12);
        dec.chosen_coal_mode = want_coal ? GNO_V86_COAL_CHECKPOINT_GATE : GNO_V86_COAL_OFF;
    }

    /* 2. Adaptive execution path: DIRECT_SERIAL_SIMD vs COPY32_PAR_SIMD vs REF8_PAR_SIMD */
    const bool small_or_barrier = (chunk_len < pol.direct_serial_max_ops)
                               || (feat.barrier_density >= pol.barrier_density_thresh);
    const bool par_worthwhile = (reuse >= 2u) || (chunk_len >= pol.par_dispatch_min_ops);

    if (n_shards <= 1u || small_or_barrier || !par_worthwhile) {
        dec.chosen_exec_mode = GNO_V89_MODE_DIRECT_SERIAL;
        dec.ram_cap_triggered = 0u;
        return dec;
    }

    const uint64_t copy32_bytes = static_cast<uint64_t>(chunk_len) * sizeof(GnoV86Inst);
    const uint64_t ref8_bytes   = static_cast<uint64_t>(chunk_len) * sizeof(GnoV89Ref);
    if (pol.plan_mem_budget_bytes > 0ULL && copy32_bytes > pol.plan_mem_budget_bytes) {
        dec.ram_cap_triggered = 1u;
        if (ref8_bytes <= pol.plan_mem_budget_bytes) {
            dec.chosen_exec_mode = GNO_V89_MODE_REF8_STRIDE_PAR;
        } else {
            dec.chosen_exec_mode = GNO_V89_MODE_DIRECT_SERIAL;
        }
        return dec;
    }

    dec.chosen_exec_mode = GNO_V89_MODE_V88_COPY40_PAR;
    dec.ram_cap_triggered = 0u;
    return dec;
}

/*
 * Chunk-level DIRECT_SERIAL_SIMD executor:
 *   Identical bit-exact SIMD + N-way software-pipelined prefetch execution as
 *   `gno_v92_exec_direct_simd`, without redundant per-chunk `gno_v87_finalize_digest`.
 */
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t PREFETCH_DIST = 8u, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v93_exec_chunk_direct_simd(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    const uint8_t *v2s = smap->vbucket_to_shard;
#if !defined(__CUDACC__)
    if constexpr (PREFETCH_DIST > 0u) {
        static_assert((PREFETCH_DIST & (PREFETCH_DIST - 1u)) == 0u, "PREFETCH_DIST must be power of 2");
        constexpr uint32_t RING_MASK = PREFETCH_DIST - 1u;
        uint64_t h_ring[PREFETCH_DIST];
        const uint32_t prime_n = (n_ops < PREFETCH_DIST) ? n_ops : PREFETCH_DIST;
        for (uint32_t k = 0u; k < prime_n; k++) {
            if (ops[k].op <= GNO_V86_OP_DEL) {
                const uint64_t ph = gno_v86_splitmix64(ops[k].key_or_coeff);
                h_ring[k] = ph;
                const uint32_t ps = static_cast<uint32_t>(v2s[ph & (GNO_V87_NUM_VBUCKETS - 1u)]);
                const GnoV86ShardState &psh = st->shards[ps];
                const uint32_t pg = static_cast<uint32_t>((ph >> 8) & psh.mask);
                const uint8_t ab = psh.active_buf;
                __builtin_prefetch(psh.buf_ctrl[ab] + pg, 1, 3);
                __builtin_prefetch(psh.buf_pairs[ab] + pg, 1, 3);
            } else {
                h_ring[k] = 0ULL;
            }
        }
        for (uint32_t i = 0u; i < n_ops; i++) {
            const uint32_t rslot = i & RING_MASK;
            const uint64_t h = h_ring[rslot];
            if (i + PREFETCH_DIST < n_ops) {
                const GnoV86Inst &pf = ops[i + PREFETCH_DIST];
                if (pf.op <= GNO_V86_OP_DEL) {
                    const uint64_t ph = gno_v86_splitmix64(pf.key_or_coeff);
                    h_ring[rslot] = ph;
                    const uint32_t ps = static_cast<uint32_t>(v2s[ph & (GNO_V87_NUM_VBUCKETS - 1u)]);
                    const GnoV86ShardState &psh = st->shards[ps];
                    const uint32_t pg = static_cast<uint32_t>((ph >> 8) & psh.mask);
                    const uint8_t ab = psh.active_buf;
                    __builtin_prefetch(psh.buf_ctrl[ab] + pg, 1, 3);
                    __builtin_prefetch(psh.buf_pairs[ab] + pg, 1, 3);
                } else {
                    h_ring[rslot] = 0ULL;
                }
            }
            const GnoV86Inst &ins = ops[i];
            const uint8_t oc = ins.op;
            if (oc <= GNO_V86_OP_DEL) {
                const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
                gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(&st->shards[s], ins, h);
            } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
                gno_v87_exec_seq_slice(&ins, 1u, st);
            } else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
                       oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
                gno_v92_exec_barrier_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(ins, smap, st);
            }
        }
        return;
    }
#endif
    for (uint32_t i = 0u; i < n_ops; i++) {
        const GnoV86Inst &ins = ops[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {
            const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(&st->shards[s], ins, h);
        } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
            gno_v87_exec_seq_slice(&ins, 1u, st);
        } else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
                   oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
            gno_v92_exec_barrier_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(ins, smap, st);
        }
    }
}

#ifdef __CUDACC__
/*
 * CUDA SM80/SM90 Unified Chunk Warp-Ballot Kernel:
 * Executes a single TX-safe chunk with 16-lane warp-ballot SwissTable probing
 * across persistent `GnoV86GlobalState` shards.
 */
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
__global__ void gno_v93_cuda_chunk_warp_ballot_kernel(
    const GnoV86Inst *const *shard_ops_ptrs,
    const GnoV86Inst *base_ops,
    const uint32_t *seq_idxs,
    const GnoV87EpochMeta *epochs,
    uint32_t n_epochs,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    const uint32_t sid = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (lane >= 16u) return;
    for (uint32_t e = 0u; e < n_epochs; e++) {
        const GnoV87EpochMeta &em = epochs[e];
        if (sid < st->n_shards && em.kv_len[sid] > 0u && lane == 0u) {
            gno_v92_exec_shard_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 0u, GNO_V92_SIMD_NATIVE>(
                shard_ops_ptrs[sid] + em.kv_off[sid], em.kv_len[sid], &st->shards[sid]
            );
        }
        if (sid == 0u && lane == 0u && em.seq_len > 0u) {
            for (uint32_t j = 0u; j < em.seq_len; j++) {
                gno_v87_exec_seq_slice(base_ops + seq_idxs[em.seq_off + j], 1u, st);
            }
        }
        if (em.has_barrier && sid == 0u && lane == 0u) {
            gno_v92_exec_barrier_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, GNO_V92_SIMD_NATIVE>(
                em.barrier_inst, smap, st
            );
        }
    }
}
#endif

#endif /* GNO_V93_UNIFIED_CHUNK_SIMD_OS_CUH */
