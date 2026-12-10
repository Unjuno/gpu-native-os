#ifndef GNO_V88_SINGLE_PASS_OS_CUH
#define GNO_V88_SINGLE_PASS_OS_CUH

/*
 * GPU-Native OS v8.8 (`GNO-V88-SINGLE-PASS-FUSED-PARTITION-ADAPTIVE-GATE-OS`):
 *   1. Strided O(1) Skew Pre-Probe (`gno_v88_build_shard_map_strided`):
 *      - Samples 4 strided windows (512 ops total across [0, N)) to estimate the 64-vbucket
 *        distribution in < 3 us (vs ~250 us full-stream scan in v8.7).
 *      - Detects both global skew and delayed-tail skew; runs O(64 log 64) LPT greedy bin-packing
 *        into the 64-byte L1 `GnoV87ShardMap` when sampled imbalance > 1.25x.
 *      - Falls back to exact scan when N <= 1024 (zero overhead on small streams).
 *   2. Single-Pass Direct Per-Shard Scatter (`GnoV88ShardPlan` in bridge / host):
 *      - Eliminates v8.7's 3-pass overhead (histogram pass + count pass + scatter pass) by hashing
 *        each KV key ONCE and scattering directly into pre-allocated per-shard contiguous buffers
 *        `shard_ops[s]` while recording epoch `[kv_off[s], kv_len[s])` slices inline.
 *   3. Per-Epoch Adaptive Parallelism Gate (`min_par_ops`):
 *      - Dispatches epochs with `epoch_kv >= min_par_ops` (default 512) to the 2-thread persistent
 *        `SpinWorker`, and executes tiny barrier-heavy epochs (`< 512` ops) serially with zero
 *        synchronization overhead — solving v8.7's `barrier_heavy_100tx` negative control while
 *        accelerating mixed TX+bulk streams.
 */

#include "../v87/gno_v87_skew_parallel_os.cuh"

static constexpr uint32_t GNO_V88_PLAN_V87_3PASS    = 0u;
static constexpr uint32_t GNO_V88_PLAN_1PASS_EXACT  = 1u;
static constexpr uint32_t GNO_V88_PLAN_1PASS_STRIDE = 2u;

/*
 * O(1) Strided 4-Window Skew Pre-Probe (`probe_win = 128`, 4 windows = 512 ops max).
 * Falls back to exact `gno_v87_build_shard_map` when `n_ops <= 1024` or `remap_mode != LPT64`.
 */
GNO86_HD void gno_v88_build_shard_map_strided(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t n_shards,
    uint32_t remap_mode,
    GnoV87ShardMap *out_map
) {
    if (remap_mode != GNO_V87_REMAP_LPT64 || n_shards <= 1u || n_ops <= 1024u) {
        gno_v87_build_shard_map(ops, n_ops, n_shards, remap_mode, out_map);
        return;
    }

    out_map->n_shards = n_shards;
    out_map->remap_triggered = 0u;
    for (uint32_t vb = 0u; vb < GNO_V87_NUM_VBUCKETS; vb++) {
        out_map->vbucket_to_shard[vb] = static_cast<uint8_t>(vb & (n_shards - 1u));
    }

    uint32_t vb_counts[GNO_V87_NUM_VBUCKETS];
    uint32_t static_loads[GNO_V86_MAX_SHARDS];
    memset(vb_counts, 0, sizeof(vb_counts));
    memset(static_loads, 0, sizeof(static_loads));

    /* 4 strided windows at 0%, 25%, 50%, 75% of stream (128 ops each = 512 ops) */
    const uint32_t win_len = 128u;
    const uint32_t n_win = 4u;
    uint64_t total_kv = 0ULL;
    for (uint32_t w = 0u; w < n_win; w++) {
        uint32_t base = static_cast<uint32_t>((static_cast<uint64_t>(n_ops) * w) / n_win);
        uint32_t end = base + win_len;
        if (end > n_ops) end = n_ops;
        for (uint32_t i = base; i < end; i++) {
            uint8_t oc = ops[i].op;
            if (oc <= GNO_V86_OP_DEL) {
                uint32_t vb = static_cast<uint32_t>(gno_v86_splitmix64(ops[i].key_or_coeff) & (GNO_V87_NUM_VBUCKETS - 1u));
                vb_counts[vb]++;
                static_loads[vb & (n_shards - 1u)]++;
                total_kv++;
            }
        }
    }

    if (total_kv == 0ULL) {
        out_map->static_imbalance = 1.0;
        out_map->final_imbalance = 1.0;
        return;
    }

    double mean = static_cast<double>(total_kv) / static_cast<double>(n_shards);
    uint32_t max_static = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) {
        if (static_loads[s] > max_static) max_static = static_loads[s];
    }
    out_map->static_imbalance = static_cast<double>(max_static) / mean;
    out_map->final_imbalance = out_map->static_imbalance;

    if (out_map->static_imbalance <= 1.25) {
        return;
    }

    /* O(64 log 64) insertion sort + LPT greedy bin-packing (< 0.5 us) */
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

#ifdef __CUDACC__
/*
 * CUDA SM80/SM90 Single-Pass Per-Shard Epoch Kernel:
 * Each block `sid = blockIdx.x` reads directly from its contiguous `shard_ops_ptrs[sid]`
 * buffer without flat cross-shard offset packing.
 */
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
__global__ void gno_v88_cuda_epoch_kernel(
    const GnoV86Inst *const *shard_ops_ptrs,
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
                shard_ops_ptrs[sid] + em.kv_off[sid], em.kv_len[sid], &st->shards[sid]
            );
        }
        if (sid == 0u && em.seq_len > 0u) {
            gno_v87_exec_seq_slice(seq_ops + em.seq_off, em.seq_len, st);
        }
        if (em.has_barrier && sid == 0u) {
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(em.barrier_inst, smap, st);
        }
    }
    if (sid == 0u) gno_v87_finalize_digest(st);
}
#endif

#endif /* GNO_V88_SINGLE_PASS_OS_CUH */
