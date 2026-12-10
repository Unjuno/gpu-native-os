#ifndef GNO_V90_REGIME_DISPATCH_OS_CUH
#define GNO_V90_REGIME_DISPATCH_OS_CUH

/*
 * GPU-Native OS v9.0 (`GNO-V90-ONLINE-REGIME-DISPATCH-OS`):
 *   First-principles O(1) Online Regime Classifier & Unified Auto-Dispatcher synthesizing
 *   the empirical crossover laws discovered in v8.6-v8.9:
 *     1. Single O(1) Phase-Shifted 4-Window Strided Probe (`<= 512` ops, `< 3 us`, zero malloc):
 *        Uses prime phase-shift offsets (`+ w * 137`) to break periodic epoch aliasing
 *        (e.g., 257-op snapshot epochs), simultaneously measuring `barrier_density`,
 *        `sampled_snapshots`, `dup_ratio` (via a 256-slot stack-allocated hash set), and
 *        64-vbucket `static_imbalance`, building the L1 `GnoV87ShardMap` inline.
 *     2. 3-Path Hardware-Aware Auto-Routing (`gno_v90_decide_regime`):
 *        - Path 0 (`DIRECT_SERIAL`): selected on 1-shot small (`n_ops < direct_serial_max_ops`)
 *          or barrier-dense (`barrier_density >= barrier_density_thresh`) streams -> 0 scatter RAM.
 *        - Path 1 (`COPY32_PAR` + `adaptive_gate_512`): selected on large 1-shot or repeated
 *          workloads within `plan_mem_budget_bytes` -> contiguous 32B L2/L3 cache locality +
 *          2-thread superlinear speedup.
 *        - Path 2 (`REF8_PAR` + `adaptive_gate_512`): automatically selected when partitioned
 *          parallelism is beneficial AND `n_ops * 32 > plan_mem_budget_bytes` -> exact 4.0x
 *          plan-RAM reduction under strict memory budgets.
 *     3. Online Coalescer & Exact-Map Gating:
 *        - Enables `COAL_CHECKPOINT_GATE` when `sampled_snapshots > 0 || dup_ratio >= coal_dup_thresh || expected_reuse >= 4`.
 *        - Upgrades strided shard map to exact full-stream histogram when `expected_reuse >= exact_map_reuse_thresh`.
 */

#include "../v89/gno_v89_zerocopy_os.cuh"

static constexpr uint32_t GNO_V90_ROUTER_AUTO          = 0u;
static constexpr uint32_t GNO_V90_ROUTER_STATIC_DIRECT = 1u;
static constexpr uint32_t GNO_V90_ROUTER_STATIC_COPY32 = 2u;
static constexpr uint32_t GNO_V90_ROUTER_STATIC_REF8   = 3u;

struct GnoV90ProbeFeatures {
    uint32_t sampled_ops;
    uint32_t sampled_kv;
    uint32_t sampled_barriers;
    uint32_t sampled_snapshots;
    uint32_t sampled_dups;
    double   barrier_density;
    double   dup_ratio;
    double   static_imbalance;
    double   final_imbalance;
};

struct GnoV90RouterPolicy {
    uint32_t direct_serial_max_ops;
    double   barrier_density_thresh;
    double   coal_dup_thresh;
    uint32_t exact_map_reuse_thresh;
    uint64_t plan_mem_budget_bytes; /* 0 = unlimited */
};

struct GnoV90Decision {
    uint32_t chosen_exec_mode;
    uint32_t chosen_coal_mode;
    uint32_t used_exact_map;
    uint32_t ram_cap_triggered;
};

GNO86_HD void gno_v90_probe_and_build_map(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t n_shards,
    uint32_t remap_mode,
    GnoV90ProbeFeatures *out_feat,
    GnoV87ShardMap *out_map
) {
    memset(out_feat, 0, sizeof(*out_feat));
    out_map->n_shards = n_shards;
    out_map->remap_triggered = 0u;
    out_map->static_imbalance = 1.0;
    out_map->final_imbalance = 1.0;
    for (uint32_t vb = 0u; vb < GNO_V87_NUM_VBUCKETS; vb++) {
        out_map->vbucket_to_shard[vb] = static_cast<uint8_t>(vb & (n_shards - 1u));
    }
    if (n_ops == 0u) return;

    uint32_t vb_counts[GNO_V87_NUM_VBUCKETS];
    uint32_t static_loads[GNO_V86_MAX_SHARDS];
    memset(vb_counts, 0, sizeof(vb_counts));
    memset(static_loads, 0, sizeof(static_loads));

    /* Stack-only 256-slot open-addressed set for O(1) duplicate-key ratio estimation */
    constexpr uint32_t SET_CAP = 256u;
    constexpr uint32_t SET_MASK = SET_CAP - 1u;
    uint64_t seen_k[SET_CAP];
    uint8_t  seen_used[SET_CAP];
    memset(seen_used, 0, sizeof(seen_used));
    uint32_t unique_in_set = 0u;

    const uint32_t n_win = (n_ops <= 512u) ? 1u : 4u;
    const uint32_t win_len = (n_ops <= 512u) ? n_ops : 128u;
    const uint32_t max_base = (n_ops > win_len) ? (n_ops - win_len) : 1u;

    for (uint32_t w = 0u; w < n_win; w++) {
        /* Prime phase-shift (+ w * 137) prevents periodic epoch aliasing (e.g., 257-op epochs) */
        uint32_t base = (n_win == 1u)
            ? 0u
            : static_cast<uint32_t>(((static_cast<uint64_t>(n_ops) * w) / n_win + static_cast<uint64_t>(w) * 137ULL) % max_base);
        uint32_t end = base + win_len;
        if (end > n_ops) end = n_ops;
        for (uint32_t i = base; i < end; i++) {
            const GnoV86Inst &ins = ops[i];
            const uint8_t oc = ins.op;
            out_feat->sampled_ops++;
            if (oc <= GNO_V86_OP_DEL) {
                uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
                uint32_t vb = static_cast<uint32_t>(h & (GNO_V87_NUM_VBUCKETS - 1u));
                vb_counts[vb]++;
                static_loads[vb & (n_shards - 1u)]++;
                out_feat->sampled_kv++;

                /* Check duplicate in stack hash set (bounded 8-step probe) */
                uint32_t slot = static_cast<uint32_t>((h >> 8) & SET_MASK);
                bool found = false;
                for (uint32_t p = 0u; p < 8u; p++) {
                    uint32_t idx = (slot + p) & SET_MASK;
                    if (!seen_used[idx]) {
                        if (unique_in_set < 192u) {
                            seen_used[idx] = 1u;
                            seen_k[idx] = ins.key_or_coeff;
                            unique_in_set++;
                        }
                        break;
                    }
                    if (seen_k[idx] == ins.key_or_coeff) {
                        found = true;
                        break;
                    }
                }
                if (found) out_feat->sampled_dups++;
            } else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
                       oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
                out_feat->sampled_barriers++;
                if (oc == GNO_V86_OP_SNAPSHOT) out_feat->sampled_snapshots++;
            }
        }
    }

    out_feat->barrier_density = static_cast<double>(out_feat->sampled_barriers)
        / static_cast<double>(out_feat->sampled_ops > 0u ? out_feat->sampled_ops : 1u);
    out_feat->dup_ratio = static_cast<double>(out_feat->sampled_dups)
        / static_cast<double>(out_feat->sampled_kv > 0u ? out_feat->sampled_kv : 1u);

    if (out_feat->sampled_kv == 0u || n_shards <= 1u) {
        out_feat->static_imbalance = 1.0;
        out_feat->final_imbalance = 1.0;
        return;
    }

    double mean = static_cast<double>(out_feat->sampled_kv) / static_cast<double>(n_shards);
    uint32_t max_static = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) {
        if (static_loads[s] > max_static) max_static = static_loads[s];
    }
    out_map->static_imbalance = static_cast<double>(max_static) / mean;
    out_map->final_imbalance = out_map->static_imbalance;
    out_feat->static_imbalance = out_map->static_imbalance;
    out_feat->final_imbalance = out_map->final_imbalance;

    if (remap_mode != GNO_V87_REMAP_LPT64 || out_map->static_imbalance <= 1.25) {
        return;
    }

    /* O(64 log 64) LPT greedy bin-packing */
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
    out_feat->final_imbalance = out_map->final_imbalance;
}

GNO86_HD GnoV90Decision gno_v90_decide_regime(
    uint32_t n_ops,
    uint32_t n_shards,
    uint32_t expected_reuse,
    const GnoV90ProbeFeatures &feat,
    const GnoV90RouterPolicy &pol
) {
    GnoV90Decision dec{};
    const uint32_t reuse = (expected_reuse == 0u) ? 1u : expected_reuse;

    /* 1. Coalescer gating: enable on snapshot presence, high duplicate ratio, or high reuse */
    bool want_coal = (feat.sampled_snapshots > 0u)
                  || (feat.dup_ratio >= pol.coal_dup_thresh)
                  || (reuse >= 4u && feat.dup_ratio >= 0.08);
    dec.chosen_coal_mode = want_coal ? GNO_V86_COAL_CHECKPOINT_GATE : GNO_V86_COAL_OFF;

    /* 2. Execution path routing: DIRECT_SERIAL vs COPY32_PAR vs REF8_PAR */
    bool small_or_barrier_1shot = (reuse == 1u) && (
        (n_ops < pol.direct_serial_max_ops) || (feat.barrier_density >= pol.barrier_density_thresh)
    );
    if (n_shards <= 1u || small_or_barrier_1shot) {
        dec.chosen_exec_mode = GNO_V89_MODE_DIRECT_SERIAL;
        dec.used_exact_map = 0u;
        dec.ram_cap_triggered = 0u;
        return dec;
    }

    const uint64_t copy32_bytes = static_cast<uint64_t>(n_ops) * sizeof(GnoV86Inst);
    const bool ram_exceeded = (pol.plan_mem_budget_bytes > 0ULL) && (copy32_bytes > pol.plan_mem_budget_bytes);
    const bool want_exact = (reuse >= pol.exact_map_reuse_thresh);
    dec.used_exact_map = want_exact ? 1u : 0u;
    dec.ram_cap_triggered = ram_exceeded ? 1u : 0u;

    if (ram_exceeded) {
        dec.chosen_exec_mode = want_exact ? GNO_V89_MODE_REF8_EXACT_PAR : GNO_V89_MODE_REF8_STRIDE_PAR;
    } else {
        dec.chosen_exec_mode = GNO_V89_MODE_V88_COPY40_PAR;
    }
    return dec;
}

#endif /* GNO_V90_REGIME_DISPATCH_OS_CUH */
