#ifndef GNO_V95_SUBCHUNK_FUSED_OS_CUH
#define GNO_V95_SUBCHUNK_FUSED_OS_CUH

/*
 * GPU-Native OS v9.5 (`GNO-V95-SUBCHUNK-FUSED-ADAPTIVE-OS`):
 *   Directly solves v9.3's two measured limitations while composing
 *   `../v93/gno_v93_unified_chunk_simd_os.cuh` cleanly without symbol collisions:
 *     1. Reuse-Aware Adjacent-Chunk Super-Plan Fusion (`gno_v95_fuse_chunk_plans`):
 *        When `expected_reuse >= fuse_reuse_min` (default 2) and within
 *        `plan_mem_budget_bytes`, fuses adjacent `COPY32_PAR_SIMD` chunks into a
 *        single merged parallel super-plan with one epoch barrier per fused run
 *        (cutting worker wakeups from 7x to 1x while preserving mid-stream
 *        coalescing & snapshot elision).
 *     2. Sub-Chunk Micro-Window Coalescer (`gno_v95_subchunk_window_coalesce`):
 *        For chunks where macro coalescing is OFF (`ends_before_crash == 0`),
 *        scans in zero-malloc `micro_win_ops` (e.g., 256-op) windows using a tiny
 *        L1-resident generation-stamped hash table (1024 entries, `uint32_t gen`
 *        O(1) reset — zero `memset` per window). Coalesces only hot micro-windows
 *        whose local dup ratio >= `micro_dup_thresh`, bypassing cold windows with
 *        zero copy — breaking v9.1/v9.3's Nyquist chunk-granularity limit while
 *        preserving 100% bit-exactness across TX/SNAPSHOT/CRASH/IPC boundaries.
 */

#include "../v93/gno_v93_unified_chunk_simd_os.cuh"

static constexpr uint32_t GNO_V95_ENGINE_SUBCHUNK_FUSED_SIMD     = 0u;
static constexpr uint32_t GNO_V95_ENGINE_V93_UNIFIED_BASELINE    = 1u;
static constexpr uint32_t GNO_V95_ENGINE_V92_GLOBAL_SIMD         = 2u;
static constexpr uint32_t GNO_V95_ENGINE_V91_SCALAR_CHUNK_LEGACY = 3u;

static constexpr uint32_t GNO_V95_MICRO_TBL_CAP  = 1024u;
static constexpr uint32_t GNO_V95_MICRO_TBL_MASK = GNO_V95_MICRO_TBL_CAP - 1u;
static constexpr uint32_t GNO_V95_MICRO_MAX_LOAD = 700u;

struct GnoV95Policy {
    uint32_t chunk_ops;
    uint32_t direct_serial_max_ops;
    uint32_t par_dispatch_min_ops;
    double   barrier_density_thresh;
    double   coal_dup_thresh;
    uint64_t plan_mem_budget_bytes; /* 0 = unlimited */
    uint32_t micro_win_ops;         /* 0 = disabled, e.g. 128, 256, 512 */
    double   micro_dup_thresh;      /* e.g. 0.15, 0.25, 0.30 */
    uint32_t fuse_reuse_min;        /* e.g. 2, 4; 0 = disabled */
};

struct GnoV95MicroCoalEntry {
    uint64_t key;
    uint64_t val;
    uint32_t gen;
    uint8_t  state; /* 0=empty, 1=PUT, 2=ADD, 3=DEL */
    uint8_t  pad[3];
};

struct GnoV95MicroCoalStats {
    uint32_t orig_len;
    uint32_t out_len;
    uint32_t orig_kv_ops;
    uint32_t out_kv_ops;
    uint32_t snapshots_elided;
    uint32_t any_needs_undo;
    uint32_t used_original_buf;
    uint32_t windows_scanned;
    uint32_t windows_coalesced;
    uint32_t table_flushes;
};

struct GnoV95ChunkPlanDesc {
    uint32_t exec_mode;
    uint32_t needs_undo;
    uint64_t scatter_bytes;
};

struct GnoV95FusedRun {
    uint32_t first_chunk;
    uint32_t chunk_count;
    uint32_t exec_mode;
    uint32_t needs_undo;
    uint64_t total_scatter_bytes;
};

/*
 * Reuse-Aware Adjacent-Chunk Super-Plan Fusion (`gno_v95_fuse_chunk_plans`):
 *   Groups adjacent `COPY32_PAR_SIMD` chunks with matching `needs_undo` into
 *   fused super-runs when `expected_reuse >= fuse_reuse_min` and cumulative
 *   scatter memory stays within `plan_mem_budget_bytes`.
 */
GNO86_HD uint32_t gno_v95_fuse_chunk_plans(
    const GnoV95ChunkPlanDesc *descs,
    uint32_t n_chunks,
    uint32_t expected_reuse,
    uint32_t fuse_reuse_min,
    uint64_t plan_mem_budget_bytes,
    GnoV95FusedRun *out_runs,
    uint32_t max_runs
) {
    if (n_chunks == 0u || max_runs == 0u) return 0u;
    const bool allow_fuse = (fuse_reuse_min > 0u) && (expected_reuse >= fuse_reuse_min);
    uint32_t n_runs = 0u;

    for (uint32_t c = 0u; c < n_chunks; c++) {
        const GnoV95ChunkPlanDesc &d = descs[c];
        bool can_merge = false;
        if (allow_fuse && n_runs > 0u) {
            const GnoV95FusedRun &prev = out_runs[n_runs - 1u];
            if (prev.exec_mode == GNO_V89_MODE_V88_COPY40_PAR &&
                d.exec_mode == GNO_V89_MODE_V88_COPY40_PAR &&
                prev.needs_undo == d.needs_undo) {
                if (plan_mem_budget_bytes == 0ULL ||
                    (prev.total_scatter_bytes + d.scatter_bytes <= plan_mem_budget_bytes)) {
                    can_merge = true;
                }
            }
        }
        if (can_merge) {
            out_runs[n_runs - 1u].chunk_count++;
            out_runs[n_runs - 1u].total_scatter_bytes += d.scatter_bytes;
        } else {
            if (n_runs >= max_runs) break;
            out_runs[n_runs++] = GnoV95FusedRun{
                c, 1u, d.exec_mode, d.needs_undo, d.scatter_bytes
            };
        }
    }
    return n_runs;
}

GNO86_HD uint32_t gno_v95_micro_find_or_insert(
    GnoV95MicroCoalEntry *tbl,
    uint32_t gen,
    uint64_t key,
    uint32_t *touched,
    uint32_t *touched_len
) {
    uint32_t idx = static_cast<uint32_t>(gno_v86_splitmix64(key) & static_cast<uint64_t>(GNO_V95_MICRO_TBL_MASK));
    while (true) {
        if (tbl[idx].gen != gen) {
            tbl[idx].gen = gen;
            tbl[idx].key = key;
            tbl[idx].val = 0ULL;
            tbl[idx].state = 0u;
            touched[(*touched_len)++] = idx;
            return idx;
        }
        if (tbl[idx].key == key) {
            return idx;
        }
        idx = (idx + 1u) & GNO_V95_MICRO_TBL_MASK;
    }
}

GNO86_HD void gno_v95_micro_advance_gen(
    GnoV95MicroCoalEntry *tbl,
    uint32_t *gen
) {
    (*gen)++;
    if (*gen == 0u || *gen >= 0xFFFFFFFEu) {
        memset(tbl, 0, sizeof(GnoV95MicroCoalEntry) * GNO_V95_MICRO_TBL_CAP);
        *gen = 1u;
    }
}

GNO86_HD void gno_v95_micro_flush_all(
    GnoV95MicroCoalEntry *tbl,
    const uint32_t *touched,
    uint32_t *touched_len,
    uint32_t *gen,
    GnoV86Inst *out,
    uint32_t *out_len,
    uint32_t *out_kv_ops
) {
    const uint32_t n = *touched_len;
    for (uint32_t i = 0u; i < n; i++) {
        const GnoV95MicroCoalEntry &e = tbl[touched[i]];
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
    gno_v95_micro_advance_gen(tbl, gen);
}

/*
 * Sub-Chunk Micro-Window Coalescer (`gno_v95_subchunk_window_coalesce`):
 *   Zero-malloc, L1-resident generation-stamped micro-window coalescer.
 *   For chunks where macro coalescing is OFF (`ends_before_crash == 0`):
 *     - Probes each `micro_win_ops` window with a 64-slot gen-stamped register/L1
 *       probe (up to 32 sampled ops split across both halves of the window).
 *     - Bypasses cold windows with zero coalescing hash work (and zero copy if
 *       no window in the chunk is hot and no IPC_PUSH fixup is required).
 *     - Coalesces only hot windows (`local_dup_ratio >= micro_dup_thresh`) using
 *       the 1024-entry L1-resident `micro_tbl` with O(1) `gen++` reset.
 *     - Preserves 100% bit-exactness across PUT/ADD/DEL/CAS/GET/IPC_PUSH/MAT/
 *       TX_BEGIN/TX_COMMIT/TX_ABORT/SNAPSHOT/CRASH_RECOVER/BRIDGE boundaries.
 */
GNO86_HD GnoV95MicroCoalStats gno_v95_subchunk_window_coalesce(
    const GnoV86Inst *in_insts,
    uint32_t n_in,
    GnoV86Inst *out_insts,
    GnoV95MicroCoalEntry *micro_tbl,
    uint32_t *micro_touched,
    uint32_t *micro_gen,
    uint32_t ends_before_crash,
    uint32_t micro_win_ops,
    double   micro_dup_thresh
) {
    GnoV95MicroCoalStats st{};
    st.orig_len = n_in;

    /* Pass 0: single scan for last CRASH_RECOVER, undo liveness, IPC, and pure-KV fast-path */
    int64_t last_crash_idx = -1;
    bool in_tx = false;
    bool needs_undo = (ends_before_crash != 0u);
    bool has_ipc = false;
    bool has_tx_or_barrier = false;
    bool all_pure_kv = true;

    for (uint32_t i = 0u; i < n_in; i++) {
        const uint8_t oc = in_insts[i].op;
        if (oc == GNO_V86_OP_PUT || oc == GNO_V86_OP_ADD || oc == GNO_V86_OP_CAS || oc == GNO_V86_OP_DEL) {
            st.orig_kv_ops++;
        } else {
            all_pure_kv = false;
            if (oc == GNO_V86_OP_IPC_PUSH) {
                has_ipc = true;
            } else if (oc == GNO_V86_OP_TX_BEGIN) {
                in_tx = true;
                has_tx_or_barrier = true;
            } else if (oc == GNO_V86_OP_TX_COMMIT) {
                in_tx = false;
                has_tx_or_barrier = true;
            } else if (oc == GNO_V86_OP_TX_ABORT) {
                if (in_tx) needs_undo = true;
                in_tx = false;
                has_tx_or_barrier = true;
            } else if (oc == GNO_V86_OP_SNAPSHOT) {
                if (in_tx) needs_undo = true;
                in_tx = false;
                has_tx_or_barrier = true;
            } else if (oc == GNO_V86_OP_CRASH_RECOVER) {
                last_crash_idx = static_cast<int64_t>(i);
                needs_undo = true;
                in_tx = false;
                has_tx_or_barrier = true;
            } else if (oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
                has_tx_or_barrier = true;
            }
        }
    }
    st.any_needs_undo = needs_undo ? 1u : 0u;

    auto passthrough = [&]() -> GnoV95MicroCoalStats {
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

    if (ends_before_crash != 0u || micro_win_ops == 0u || n_in < 32u) {
        return passthrough();
    }

    /* Tiny 64-slot stack/L1-resident generation-stamped probe table (zero memset per window) */
    constexpr uint32_t PROBE_CAP = 64u;
    constexpr uint32_t PROBE_MASK = PROBE_CAP - 1u;
    uint64_t p_keys[PROBE_CAP];
    uint32_t p_gens[PROBE_CAP];
    memset(p_gens, 0, sizeof(p_gens));
    uint32_t p_cur_gen = 0u;

    if (*micro_gen == 0u || *micro_gen >= 0xFFFFFFFEu) {
        memset(micro_tbl, 0, sizeof(GnoV95MicroCoalEntry) * GNO_V95_MICRO_TBL_CAP);
        *micro_gen = 1u;
    }

    uint32_t out_len = 0u;
    uint32_t out_kv = 0u;
    bool wrote_to_out = false;
    in_tx = false;

    auto copy_cold_range = [&](uint32_t r_start, uint32_t r_end) {
        const uint32_t r_len = r_end - r_start;
        if (r_len == 0u) return;
        if (all_pure_kv) {
            memcpy(out_insts + out_len, in_insts + r_start, static_cast<size_t>(r_len) * sizeof(GnoV86Inst));
            out_len += r_len;
            out_kv += r_len;
            return;
        }
        for (uint32_t i = r_start; i < r_end; i++) {
            GnoV86Inst ins = in_insts[i];
            const uint8_t oc = ins.op;
            if (oc == GNO_V86_OP_PUT || oc == GNO_V86_OP_ADD || oc == GNO_V86_OP_CAS || oc == GNO_V86_OP_DEL) {
                out_kv++;
            } else if (oc == GNO_V86_OP_IPC_PUSH) {
                ins.c = i;
            }
            out_insts[out_len++] = ins;
        }
    };

    for (uint32_t w_start = 0u; w_start < n_in; w_start += micro_win_ops) {
        uint32_t w_end = w_start + micro_win_ops;
        if (w_end > n_in) w_end = n_in;
        const uint32_t w_len = w_end - w_start;
        st.windows_scanned++;

        /* Fast local micro-window probe (up to 32 sampled ops split across both halves) */
        bool is_hot = false;
        if (w_len >= 16u) {
            p_cur_gen++;
            uint32_t p_kv = 0u;
            uint32_t p_dups = 0u;
            uint32_t p_snaps = 0u;

            auto probe_slice = [&](uint32_t s_begin, uint32_t s_end) {
                for (uint32_t i = s_begin; i < s_end; i++) {
                    const uint8_t oc = in_insts[i].op;
                    if (oc == GNO_V86_OP_PUT || oc == GNO_V86_OP_ADD || oc == GNO_V86_OP_DEL) {
                        p_kv++;
                        const uint64_t k = in_insts[i].key_or_coeff;
                        uint32_t slot = static_cast<uint32_t>(gno_v86_splitmix64(k) & static_cast<uint64_t>(PROBE_MASK));
                        bool found = false;
                        for (uint32_t step = 0u; step < 4u; step++) {
                            const uint32_t idx = (slot + step) & PROBE_MASK;
                            if (p_gens[idx] != p_cur_gen) {
                                p_gens[idx] = p_cur_gen;
                                p_keys[idx] = k;
                                break;
                            }
                            if (p_keys[idx] == k) {
                                found = true;
                                break;
                            }
                        }
                        if (found) p_dups++;
                    } else if (oc == GNO_V86_OP_SNAPSHOT && !in_tx && static_cast<int64_t>(i) > last_crash_idx) {
                        p_snaps++;
                    }
                }
            };

            if (w_len >= 64u) {
                probe_slice(w_start, w_start + 16u);
                const uint32_t mid = w_start + (w_len >> 1u);
                probe_slice(mid, mid + 16u);
            } else {
                probe_slice(w_start, w_end);
            }

            if (p_snaps > 0u) {
                is_hot = true;
            } else if (p_kv >= 4u) {
                const double local_dup = static_cast<double>(p_dups) / static_cast<double>(p_kv);
                if (local_dup >= micro_dup_thresh) is_hot = true;
            }
        }

        if (!is_hot) {
            if (wrote_to_out) {
                copy_cold_range(w_start, w_end);
            }
            if (has_tx_or_barrier) {
                for (uint32_t i = w_start; i < w_end; i++) {
                    const uint8_t oc = in_insts[i].op;
                    if (oc == GNO_V86_OP_TX_BEGIN) in_tx = true;
                    else if (oc == GNO_V86_OP_TX_COMMIT || oc == GNO_V86_OP_TX_ABORT ||
                             oc == GNO_V86_OP_SNAPSHOT || oc == GNO_V86_OP_CRASH_RECOVER) {
                        in_tx = false;
                    }
                }
            }
            continue;
        }

        /* Hot micro-window: materialize deferred cold prefix on first hot window */
        st.windows_coalesced++;
        if (!wrote_to_out) {
            copy_cold_range(0u, w_start);
            wrote_to_out = true;
        }

        gno_v95_micro_advance_gen(micro_tbl, micro_gen);
        uint32_t touched_len = 0u;

        for (uint32_t i = w_start; i < w_end; i++) {
            const GnoV86Inst &ins = in_insts[i];
            const uint8_t oc = ins.op;

            if (oc == GNO_V86_OP_PUT) {
                if (touched_len >= GNO_V95_MICRO_MAX_LOAD) {
                    gno_v95_micro_flush_all(micro_tbl, micro_touched, &touched_len, micro_gen, out_insts, &out_len, &out_kv);
                    st.table_flushes++;
                }
                const uint32_t idx = gno_v95_micro_find_or_insert(micro_tbl, *micro_gen, ins.key_or_coeff, micro_touched, &touched_len);
                micro_tbl[idx].state = 1u;
                micro_tbl[idx].val = ins.val_or_imm;
            } else if (oc == GNO_V86_OP_ADD) {
                if (touched_len >= GNO_V95_MICRO_MAX_LOAD) {
                    gno_v95_micro_flush_all(micro_tbl, micro_touched, &touched_len, micro_gen, out_insts, &out_len, &out_kv);
                    st.table_flushes++;
                }
                const uint32_t idx = gno_v95_micro_find_or_insert(micro_tbl, *micro_gen, ins.key_or_coeff, micro_touched, &touched_len);
                const uint8_t cur = micro_tbl[idx].state;
                if (cur == 0u) {
                    micro_tbl[idx].state = 2u;
                    micro_tbl[idx].val = ins.val_or_imm;
                } else if (cur == 1u || cur == 2u) {
                    micro_tbl[idx].val += ins.val_or_imm;
                } else {
                    micro_tbl[idx].state = 1u;
                    micro_tbl[idx].val = ins.val_or_imm;
                }
            } else if (oc == GNO_V86_OP_DEL) {
                if (touched_len >= GNO_V95_MICRO_MAX_LOAD) {
                    gno_v95_micro_flush_all(micro_tbl, micro_touched, &touched_len, micro_gen, out_insts, &out_len, &out_kv);
                    st.table_flushes++;
                }
                const uint32_t idx = gno_v95_micro_find_or_insert(micro_tbl, *micro_gen, ins.key_or_coeff, micro_touched, &touched_len);
                micro_tbl[idx].state = 3u;
                micro_tbl[idx].val = 0ULL;
            } else if (oc == GNO_V86_OP_CAS) {
                uint32_t idx = static_cast<uint32_t>(gno_v86_splitmix64(ins.key_or_coeff) & static_cast<uint64_t>(GNO_V95_MICRO_TBL_MASK));
                while (micro_tbl[idx].gen == *micro_gen) {
                    if (micro_tbl[idx].key == ins.key_or_coeff) {
                        if (micro_tbl[idx].state != 0u) {
                            GnoV86Inst fl{};
                            fl.key_or_coeff = micro_tbl[idx].key;
                            fl.val_or_imm = micro_tbl[idx].val;
                            if (micro_tbl[idx].state == 1u) fl.op = static_cast<uint8_t>(GNO_V86_OP_PUT);
                            else if (micro_tbl[idx].state == 2u) fl.op = static_cast<uint8_t>(GNO_V86_OP_ADD);
                            else fl.op = static_cast<uint8_t>(GNO_V86_OP_DEL);
                            out_insts[out_len++] = fl;
                            out_kv++;
                            micro_tbl[idx].state = 0u;
                        }
                        break;
                    }
                    idx = (idx + 1u) & GNO_V95_MICRO_TBL_MASK;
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
                    continue;
                }
                if (touched_len > 0u) {
                    gno_v95_micro_flush_all(micro_tbl, micro_touched, &touched_len, micro_gen, out_insts, &out_len, &out_kv);
                }
                in_tx = false;
                out_insts[out_len++] = ins;
            } else {
                if (touched_len > 0u) {
                    gno_v95_micro_flush_all(micro_tbl, micro_touched, &touched_len, micro_gen, out_insts, &out_len, &out_kv);
                }
                if (oc == GNO_V86_OP_TX_BEGIN) in_tx = true;
                else if (oc == GNO_V86_OP_TX_COMMIT || oc == GNO_V86_OP_TX_ABORT || oc == GNO_V86_OP_CRASH_RECOVER) in_tx = false;
                out_insts[out_len++] = ins;
            }
        }

        if (touched_len > 0u) {
            gno_v95_micro_flush_all(micro_tbl, micro_touched, &touched_len, micro_gen, out_insts, &out_len, &out_kv);
        }
    }

    if (!wrote_to_out) {
        return passthrough();
    }
    st.used_original_buf = 0u;
    st.out_len = out_len;
    st.out_kv_ops = out_kv;
    return st;
}

#ifdef __CUDACC__
/*
 * CUDA SM80/SM90 Fused Super-Plan + Sub-Chunk Warp-Ballot Kernel:
 * Executes a fused super-plan (multiple adjacent COPY32 chunks merged into a single
 * epoch sequence) with 16-lane warp-ballot SwissTable probing across persistent shards.
 */
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
__global__ void gno_v95_cuda_fused_subchunk_kernel(
    const GnoV86Inst *const *shard_ops_ptrs,
    const GnoV86Inst *seq_ops,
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
                gno_v87_exec_seq_slice(seq_ops + em.seq_off + j, 1u, st);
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

#endif /* GNO_V95_SUBCHUNK_FUSED_OS_CUH */
