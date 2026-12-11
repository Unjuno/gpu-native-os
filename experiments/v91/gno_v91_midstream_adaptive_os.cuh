#ifndef GNO_V91_MIDSTREAM_ADAPTIVE_OS_CUH
#define GNO_V91_MIDSTREAM_ADAPTIVE_OS_CUH

/*
 * GPU-Native OS v9.1 (`GNO-V91-MIDSTREAM-ADAPTIVE-OS`):
 *   First-principles TX-Safe Chunked Mid-Stream Adaptive Regime & Coalescing OS.
 *   Resolves v9.0's two structural limits:
 *     1. Stream-wide blind spot (`hidden_burst_negctrl_x1`) and non-stationary multi-phase
 *        streams (`phase_shift_4regime`): partitions the stream into TX-safe chunks
 *        (never splitting while `tx_depth > 0`) and classifies *each chunk* with a
 *        zero-malloc, prime-phase-shifted micro-probe (`gno_v91_classify_chunk`),
 *        switching per-chunk between `DIRECT_SERIAL`, `COPY32_PAR`, and `REF8_PAR`,
 *        and toggling `COAL_CHECKPOINT_GATE` vs `COAL_OFF` mid-stream.
 *     2. Strict plan-RAM ceiling on large streams (`large_uniform_262k_ram1mb_x1`):
 *        streaming 1 chunk at a time bounds peak scatter RAM to a single chunk
 *        (`<= chunk_ops * 32 B`, e.g. 256 KiB for 8k chunks — 32x below monolithic
 *        COPY32 and 8x below monolithic REF8), while keeping `GnoV86GlobalState` and
 *        the shared `GnoV87ShardMap` persistent across chunks for 100% bit-exactness.
 */

#include "../v90/gno_v90_regime_dispatch_os.cuh"

static constexpr uint32_t GNO_V91_MODE_CHUNK_ADAPTIVE  = 0u;
static constexpr uint32_t GNO_V91_MODE_V90_GLOBAL_AUTO = 1u;
static constexpr uint32_t GNO_V91_MODE_STATIC_DIRECT   = 2u;
static constexpr uint32_t GNO_V91_MODE_STATIC_COPY32   = 3u;

struct GnoV91ChunkRange {
    uint32_t start;
    uint32_t len;
    uint32_t ends_before_crash; /* 1 if a CRASH_RECOVER exists at or after start + len */
};

struct GnoV91ChunkFeatures {
    uint32_t sampled_ops;
    uint32_t sampled_kv;
    uint32_t sampled_barriers;
    uint32_t sampled_snapshots;
    uint32_t sampled_dups;
    double   barrier_density;
    double   dup_ratio;
};

struct GnoV91Policy {
    uint32_t chunk_ops;
    uint32_t direct_serial_max_ops;
    double   barrier_density_thresh;
    double   coal_dup_thresh;
    uint64_t plan_mem_budget_bytes; /* 0 = unlimited */
};

struct GnoV91ChunkDecision {
    uint32_t chosen_exec_mode;
    uint32_t chosen_coal_mode;
    uint32_t ram_cap_triggered;
};

GNO86_HD int64_t gno_v91_find_last_crash_idx(const GnoV86Inst *ops, uint32_t n_ops) {
    for (uint32_t i = n_ops; i > 0u; i--) {
        if (ops[i - 1u].op == GNO_V86_OP_CRASH_RECOVER) {
            return static_cast<int64_t>(i - 1u);
        }
    }
    return -1;
}

/*
 * TX-safe streaming chunk partitioner (zero malloc, O(n_ops) single-byte opcode scan).
 * Extends any chunk boundary that lands inside an active transaction (`tx_depth > 0`)
 * until `tx_depth == 0`, preserving 100% bit-exact TX/abort/snapshot/crash semantics.
 */
GNO86_HD uint32_t gno_v91_partition_tx_safe_chunks(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t target_chunk_ops,
    int64_t global_last_crash_idx,
    GnoV91ChunkRange *out_chunks,
    uint32_t max_chunks
) {
    if (n_ops == 0u || max_chunks == 0u) return 0u;
    const uint32_t step = (target_chunk_ops == 0u) ? n_ops : target_chunk_ops;

    uint32_t n_chunks = 0u;
    uint32_t pos = 0u;
    uint32_t tx_depth = 0u;

    while (pos < n_ops) {
        if (n_chunks + 1u >= max_chunks) {
            out_chunks[n_chunks++] = GnoV91ChunkRange{
                pos,
                n_ops - pos,
                (global_last_crash_idx >= 0 && static_cast<int64_t>(n_ops) <= global_last_crash_idx) ? 1u : 0u
            };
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
            }
        }
        /* Never split mid-transaction: extend chunk boundary until tx_depth == 0 */
        while (i < n_ops && tx_depth > 0u) {
            const uint8_t oc = ops[i].op;
            if (oc == GNO_V86_OP_TX_COMMIT || oc == GNO_V86_OP_TX_ABORT ||
                oc == GNO_V86_OP_SNAPSHOT || oc == GNO_V86_OP_CRASH_RECOVER) {
                tx_depth = 0u;
            }
            i++;
        }

        const uint32_t c_end = i;
        out_chunks[n_chunks++] = GnoV91ChunkRange{
            pos,
            c_end - pos,
            (global_last_crash_idx >= 0 && static_cast<int64_t>(c_end) <= global_last_crash_idx) ? 1u : 0u
        };
        pos = c_end;
    }
    return n_chunks;
}

/*
 * Zero-malloc, boundary-aware O(1) per-chunk classifier (<= 256 sampled ops/chunk).
 * Probes 4 prime-phase-shifted micro-windows covering head, interior, and tail of the chunk
 * using a stack-only 256-slot open-addressed duplicate set.
 */
GNO86_HD void gno_v91_classify_chunk(
    const GnoV86Inst *chunk_ops,
    uint32_t chunk_len,
    GnoV91ChunkFeatures *out_feat
) {
    memset(out_feat, 0, sizeof(*out_feat));
    if (chunk_len == 0u) return;

    constexpr uint32_t SET_CAP = 256u;
    constexpr uint32_t SET_MASK = SET_CAP - 1u;
    uint64_t seen_k[SET_CAP];
    uint8_t  seen_used[SET_CAP];
    memset(seen_used, 0, sizeof(seen_used));
    uint32_t unique_in_set = 0u;

    const uint32_t n_win = (chunk_len <= 512u) ? 1u : 4u;
    const uint32_t win_len = (chunk_len <= 512u) ? chunk_len : 128u;
    const uint32_t max_base = (chunk_len > win_len) ? (chunk_len - win_len) : 1u;

    for (uint32_t w = 0u; w < n_win; w++) {
        uint32_t base = 0u;
        if (n_win > 1u) {
            if (w == 0u) {
                base = 0u;
            } else if (w == n_win - 1u) {
                /* Boundary-aware tail probe catches bursts entering near chunk end */
                base = chunk_len - win_len;
            } else {
                base = static_cast<uint32_t>(
                    ((static_cast<uint64_t>(chunk_len) * w) / n_win + static_cast<uint64_t>(w) * 73ULL) % max_base
                );
            }
        }
        uint32_t end = base + win_len;
        if (end > chunk_len) end = chunk_len;
        for (uint32_t i = base; i < end; i++) {
            const GnoV86Inst &ins = chunk_ops[i];
            const uint8_t oc = ins.op;
            out_feat->sampled_ops++;
            if (oc <= GNO_V86_OP_DEL) {
                out_feat->sampled_kv++;
                uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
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
}

/*
 * Per-chunk regime & coalescing decision respecting `plan_mem_budget_bytes` per chunk.
 * If a CRASH_RECOVER occurs in a *later* chunk (`ends_before_crash == 1`), snapshot elision
 * is disabled for this chunk (`COAL_OFF`) to guarantee 100% bit-exact crash recovery.
 */
GNO86_HD GnoV91ChunkDecision gno_v91_decide_chunk(
    uint32_t chunk_len,
    uint32_t n_shards,
    uint32_t expected_reuse,
    uint32_t ends_before_crash,
    const GnoV91ChunkFeatures &feat,
    const GnoV91Policy &pol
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

    /* 2. Per-chunk execution path: DIRECT_SERIAL vs COPY32_PAR vs REF8_PAR */
    const bool small_or_barrier = (chunk_len < pol.direct_serial_max_ops)
                               || (feat.barrier_density >= pol.barrier_density_thresh);
    if (n_shards <= 1u || small_or_barrier) {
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
            /* Ultra-tight RAM budget (< 8 B * chunk_len): zero-scatter DIRECT_SERIAL */
            dec.chosen_exec_mode = GNO_V89_MODE_DIRECT_SERIAL;
        }
        return dec;
    }

    dec.chosen_exec_mode = GNO_V89_MODE_V88_COPY40_PAR;
    dec.ram_cap_triggered = 0u;
    return dec;
}

/*
 * Helper: fix up global stream index for OP_IPC_PUSH when coalescing a non-zero-offset chunk.
 * In `gno_v86_native_coalesce_stream`, whenever any OP_IPC_PUSH exists, `used_original_buf == 0`
 * and `out_insts[j].c` holds the local chunk index. Adding `chunk_start` restores the exact
 * global instruction index required by `ipc_xor`.
 */
GNO86_HD void gno_v91_fixup_chunk_ipc_indices(
    GnoV86Inst *out_insts,
    uint32_t out_len,
    uint32_t chunk_start,
    uint32_t used_original_buf
) {
    if (chunk_start == 0u || used_original_buf != 0u) return;
    for (uint32_t i = 0u; i < out_len; i++) {
        if (out_insts[i].op == GNO_V86_OP_IPC_PUSH) {
            out_insts[i].c += chunk_start;
        }
    }
}

#endif /* GNO_V91_MIDSTREAM_ADAPTIVE_OS_CUH */
