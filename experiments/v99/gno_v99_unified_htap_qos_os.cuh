#ifndef GNO_V99_UNIFIED_HTAP_QOS_MVCC_OS_CUH
#define GNO_V99_UNIFIED_HTAP_QOS_MVCC_OS_CUH

/*
 * GPU-Native OS v9.9 (`GNO-V99-UNIFIED-HTAP-QOS-MVCC-OS`):
 *   Unified Zero-Malloc 16-Lane Hardware SIMD SwissTable HTAP + QoS + MVCC Engine
 *   directly solving real bottlenecks exposed in v9.7 and v9.8:
 *     1. Hybrid Interrupt-Peek + AIMD QoS Preemption:
 *        - Retains v9.7's AIMD dynamic quantum (`q_min..q_max`) for high pure-LO
 *          bulk throughput, PLUS an ultra-cheap `peek_stride` (e.g. 128/256 ops)
 *          interrupt check inside LO quanta that yields immediately to arriving HI
 *          interactive OLTP transactions at TX-safe boundaries, eliminating v9.7's
 *          101.70 us step-burst wake-up spike.
 *     2. Working-Set-Adaptive Incremental EBR GC (`GnoV99UnifiedEbrCtrl`):
 *        - Dynamically scales the EBR GC trigger interval with `used_heads`:
 *            `adaptive_gc_interval = clamp(gc_scale_factor * used_heads, gc_min, gc_max)`
 *          so O(used_heads) scan overhead amortizes to O(1) per write across both
 *          256-key hot tables and 64k-key tables (eliminating v9.8's 190% Train->OOD
 *          scale-shift regret on fixed `gc_interval_ops`).
 *        - Bounds every EBR GC tick by a cursor-based incremental `ebr_head_budget`
 *          sweep across `active_heads[]`, preventing GC pauses from spiking HI P99.
 *     3. Full Unified HTAP Concurrency:
 *        - HI interactive OLTP TXs + LO bulk writes + O(1) zero-copy MVCC snapshots
 *          with full TX/Abort/Crash isolation, zero dirty reads, fast-path no-reader
 *          bypass, and dual-target CUDA SM80/SM90 + Host C++17 (`-Wall -Wextra -Werror`).
 */

#include "../v97/gno_v97_adaptive_qos_fused_os.cuh"
#include "../v98/gno_v98_epoch_mvcc_os.cuh"

static constexpr uint32_t V99_MODE_FIFO_STW_BASELINE          = 0u;
static constexpr uint32_t V99_MODE_V97_AIMD_FIXED_EBR         = 1u;
static constexpr uint32_t V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR  = 2u;

/* ============================================================================
 * 1. Working-Set-Adaptive Incremental EBR Controller (`GnoV99UnifiedEbrCtrl`)
 * ============================================================================ */

struct GnoV99UnifiedEbrCtrl {
    /* Policy parameters */
    uint32_t adaptive_ebr;     /* 0 = fixed gc_interval_ops (v9.8), 1 = working-set adaptive */
    uint32_t gc_scale_factor;  /* multiplier on used_heads (e.g. 1, 2, 4) */
    uint32_t gc_min;           /* lower clamp for adaptive_gc_interval */
    uint32_t gc_max;           /* upper clamp for adaptive_gc_interval */
    uint32_t ebr_head_budget;  /* max active_heads scanned per GC tick (0 = unlimited) */
    uint32_t pad0;

    /* Incremental sweep cursor state */
    uint32_t ebr_cursor;
    uint32_t ebr_sweep_active;
    uint64_t ebr_sweep_epoch;

    /* Telemetry */
    uint64_t ebr_incremental_ticks;
    uint64_t ebr_full_sweeps_completed;
    uint64_t ebr_heads_scanned_total;
    uint32_t ebr_max_heads_per_tick;
    uint32_t last_effective_gc_interval;
};

struct GnoV99UnifiedSchedCtrl {
    uint32_t peek_stride;            /* 0 = disabled (v9.7 AIMD), >0 = check hi_ring every N LO ops */
    uint32_t pad0;
    uint64_t peek_checks;
    uint64_t interrupt_preemptions;
    uint64_t tx_deferred_interrupts;
};

GNO86_HD void gno_v99_ebr_ctrl_init(
    GnoV99UnifiedEbrCtrl *ec,
    uint32_t adaptive_ebr,
    uint32_t gc_scale_factor,
    uint32_t gc_min,
    uint32_t gc_max,
    uint32_t ebr_head_budget
) {
    ec->adaptive_ebr = adaptive_ebr ? 1u : 0u;
    ec->gc_scale_factor = (gc_scale_factor == 0u) ? 2u : gc_scale_factor;
    ec->gc_min = (gc_min == 0u) ? 256u : gc_min;
    ec->gc_max = (gc_max < ec->gc_min) ? ec->gc_min : gc_max;
    ec->ebr_head_budget = ebr_head_budget;
    ec->pad0 = 0u;

    ec->ebr_cursor = 0u;
    ec->ebr_sweep_active = 0u;
    ec->ebr_sweep_epoch = 0ULL;

    ec->ebr_incremental_ticks = 0ULL;
    ec->ebr_full_sweeps_completed = 0ULL;
    ec->ebr_heads_scanned_total = 0ULL;
    ec->ebr_max_heads_per_tick = 0u;
    ec->last_effective_gc_interval = ec->gc_min;
}

GNO86_HD void gno_v99_sched_ctrl_init(GnoV99UnifiedSchedCtrl *sc, uint32_t peek_stride) {
    sc->peek_stride = peek_stride;
    sc->pad0 = 0u;
    sc->peek_checks = 0ULL;
    sc->interrupt_preemptions = 0ULL;
    sc->tx_deferred_interrupts = 0ULL;
}

GNO86_HD uint32_t gno_v99_compute_gc_interval(
    const GnoV98MvccSlab *sl,
    const GnoV99UnifiedEbrCtrl *ec
) {
    if (!ec->adaptive_ebr) {
        return sl->gc_interval_ops;
    }
    /* When an incremental sweep is already mid-flight, pace subsequent chunks by
       `gc_scale_factor * ebr_head_budget` so each chunk amortizes O(1) per write. */
    const uint64_t basis = (ec->ebr_sweep_active && ec->ebr_head_budget > 0u)
        ? static_cast<uint64_t>(ec->ebr_head_budget)
        : static_cast<uint64_t>(sl->used_heads);
    uint64_t scaled = static_cast<uint64_t>(ec->gc_scale_factor) * basis;
    if (scaled < static_cast<uint64_t>(ec->gc_min)) scaled = static_cast<uint64_t>(ec->gc_min);
    if (scaled > static_cast<uint64_t>(ec->gc_max)) scaled = static_cast<uint64_t>(ec->gc_max);
    return static_cast<uint32_t>(scaled);
}

/* Safely unlink a single KeyHead from its open-chained bucket list */
GNO86_HD void gno_v99_unlink_head_from_bucket(GnoV98MvccSlab *sl, uint32_t h_idx) {
    const uint32_t b = sl->heads[h_idx].bucket_idx;
    uint32_t cur = sl->head_buckets[b];
    uint32_t prev = GNO_V98_NONE;
    while (cur != GNO_V98_NONE) {
        if (cur == h_idx) {
            if (prev == GNO_V98_NONE) {
                sl->head_buckets[b] = sl->heads[cur].next_in_bucket;
            } else {
                sl->heads[prev].next_in_bucket = sl->heads[cur].next_in_bucket;
            }
            sl->heads[cur].next_in_bucket = GNO_V98_NONE;
            return;
        }
        prev = cur;
        cur = sl->heads[cur].next_in_bucket;
    }
}

/* ============================================================================
 * 2. Cursor-Based Bounded Incremental EBR Reclamation (`gno_v99_ebr_reclaim`)
 * ============================================================================ */

GNO86_HD uint64_t gno_v99_ebr_reclaim(
    GnoV98MvccSlab *sl,
    GnoV99UnifiedEbrCtrl *ec,
    uint8_t in_tx,
    bool force_full_drain
) {
    if (sl->used_heads == 0u) {
        ec->ebr_cursor = 0u;
        ec->ebr_sweep_active = 0u;
        return 0ULL;
    }

    const uint32_t budget = (force_full_drain || ec->ebr_head_budget == 0u)
        ? sl->used_heads
        : ec->ebr_head_budget;

    /* Fast incremental (or full) drain when no readers are active and no TX is open */
    if (sl->active_readers == 0u) {
        if (in_tx) return 0ULL;
        sl->ebr_runs++;
        ec->ebr_incremental_ticks++;
        uint64_t reclaimed = 0ULL;
        uint32_t scanned = 0u;

        while (sl->used_heads > 0u && scanned < budget) {
            const uint32_t h_idx = sl->active_heads[--sl->used_heads];
            GnoV98KeyHead &kh = sl->heads[h_idx];
            uint32_t cur = kh.head_node;
            while (cur != GNO_V98_NONE) {
                const uint32_t prev = sl->nodes[cur].prev_idx;
                gno_v98_free_node(sl, cur);
                reclaimed++;
                cur = prev;
            }
            gno_v99_unlink_head_from_bucket(sl, h_idx);
            kh.head_node = GNO_V98_NONE;
            gno_v98_free_head(sl, h_idx);
            scanned++;
        }

        ec->ebr_heads_scanned_total += scanned;
        if (scanned > ec->ebr_max_heads_per_tick) ec->ebr_max_heads_per_tick = scanned;

        if (sl->used_heads == 0u) {
            sl->last_reclaimed_min_epoch = sl->current_epoch;
            ec->ebr_cursor = 0u;
            ec->ebr_sweep_active = 0u;
            ec->ebr_full_sweeps_completed++;
        } else if (ec->ebr_cursor >= sl->used_heads) {
            ec->ebr_cursor = 0u;
            ec->ebr_sweep_active = 0u;
        }
        return reclaimed;
    }

    /* Active readers present: start or resume bounded incremental sweep */
    if (!ec->ebr_sweep_active) {
        uint64_t min_active_epoch = 0xFFFFFFFFFFFFFFFFULL;
        for (uint32_t s = 0u; s < GNO_V98_MAX_SNAPSHOTS; s++) {
            if (sl->reader_active[s] && sl->reader_epochs[s] < min_active_epoch) {
                min_active_epoch = sl->reader_epochs[s];
            }
        }
        /* O(1) Epoch-Advance Gate: skip scan completely if oldest reader hasn't advanced */
        if (min_active_epoch <= sl->last_reclaimed_min_epoch) {
            return 0ULL;
        }
        ec->ebr_sweep_epoch = min_active_epoch;
        ec->ebr_cursor = 0u;
        ec->ebr_sweep_active = 1u;
    }

    sl->ebr_runs++;
    ec->ebr_incremental_ticks++;

    const uint64_t sweep_ep = ec->ebr_sweep_epoch;
    uint64_t reclaimed = 0ULL;
    uint32_t scanned = 0u;
    uint32_t i = ec->ebr_cursor;

    while (i < sl->used_heads && scanned < budget) {
        const uint32_t h_idx = sl->active_heads[i];
        uint32_t cur = sl->heads[h_idx].head_node;
        if (cur != GNO_V98_NONE && sl->nodes[cur].prev_idx != GNO_V98_NONE) {
            while (cur != GNO_V98_NONE) {
                GnoV98VersionNode &nd = sl->nodes[cur];
                if (!nd.tx_tentative && nd.write_epoch <= sweep_ep) {
                    uint32_t old = nd.prev_idx;
                    nd.prev_idx = GNO_V98_NONE;
                    while (old != GNO_V98_NONE) {
                        const uint32_t prev = sl->nodes[old].prev_idx;
                        gno_v98_free_node(sl, old);
                        reclaimed++;
                        old = prev;
                    }
                    break;
                }
                cur = nd.prev_idx;
            }
        }
        i++;
        scanned++;
    }

    ec->ebr_cursor = i;
    ec->ebr_heads_scanned_total += scanned;
    if (scanned > ec->ebr_max_heads_per_tick) ec->ebr_max_heads_per_tick = scanned;

    if (ec->ebr_cursor >= sl->used_heads) {
        sl->last_reclaimed_min_epoch = sweep_ep;
        ec->ebr_cursor = 0u;
        ec->ebr_sweep_active = 0u;
        ec->ebr_full_sweeps_completed++;
    }
    return reclaimed;
}

GNO86_HD void gno_v99_mvcc_snap_end(
    GnoV98MvccSlab *sl,
    GnoV99UnifiedEbrCtrl *ec,
    uint32_t snap_id,
    uint8_t in_tx,
    bool hi_waiting
) {
    if (snap_id >= GNO_V98_MAX_SNAPSHOTS) return;
    if (sl->reader_active[snap_id]) {
        sl->reader_active[snap_id] = 0u;
        sl->reader_epochs[snap_id] = 0ULL;
        if (sl->active_readers > 0u) sl->active_readers--;
    }
    if (sl->ebr_enabled && sl->active_readers == 0u && !in_tx && sl->used_heads > 0u) {
        /* If a HI task is waiting, respect ebr_head_budget to protect HI tail latency;
           otherwise perform a bounded or full drain cleanly. */
        gno_v99_ebr_reclaim(sl, ec, 0u, !hi_waiting && ec->ebr_head_budget == 0u);
    }
}

/* ============================================================================
 * 3. Unified MVCC + Adaptive Incremental EBR Shard Op & Barrier Executor
 * ============================================================================ */

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v99_shard_op_unified(
    GnoV86ShardState *sh,
    GnoV98MvccSlab *sl,
    GnoV99UnifiedEbrCtrl *ec,
    const GnoV86Inst &ins,
    uint64_t h,
    uint8_t in_tx
) {
    const uint8_t oc = ins.op;
    if (oc == GNO_V86_OP_GET) {
        (void)gno_v92_find_slot_simd<SIMD_MODE>(sh, ins.key_or_coeff, h, nullptr);
        return;
    }

    const bool bypass = (sl->mvcc_mode == GNO_V98_MODE_STW_FULL_COPY) ||
                        (sl->fastpath_bypass && sl->active_readers == 0u && sl->used_heads == 0u && !in_tx);
    if (bypass) {
        if (sl->track_crash_keys && sl->since_snap_len < sl->since_snap_cap) {
            sl->since_snap_keys[sl->since_snap_len++] = ins.key_or_coeff;
        }
        gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(sh, ins, h);
        sl->fastpath_writes++;
        return;
    }

    const uint64_t k = ins.key_or_coeff;
    if (sl->track_crash_keys && sl->since_snap_len < sl->since_snap_cap) {
        sl->since_snap_keys[sl->since_snap_len++] = k;
    }

    if (oc == GNO_V86_OP_PUT) {
        gno_v86_maybe_rehash<REHASH_OCC_PCT, 0u>(sh);
        uint32_t ins_slot = 0xFFFFFFFFu;
        const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, &ins_slot);
        const uint8_t ab = sh->active_buf;
        const uint64_t v = ins.val_or_imm;
        if (found != 0xFFFFFFFFu) {
            const uint64_t old_v = sh->buf_pairs[ab][found].val;
            if (old_v == v) return;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, old_v) ^ gno_v86_kv_term(k, v);
            sh->buf_pairs[ab][found].val = v;
            gno_v98_record_version_write(sl, k, h, 1u, old_v, 1u, v, in_tx);
        } else if (ins_slot != 0xFFFFFFFFu) {
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, ins_slot);
            if (sh->buf_ctrl[ab][ins_slot] == GNO_V86_CTRL_TOMB) sh->tomb_count--;
            gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins_slot, gno_v86_tag_of_hash(h));
            sh->buf_pairs[ab][ins_slot] = GnoV86KvPair{k, v};
            sh->live_count++;
            sh->kv_hash ^= gno_v86_kv_term(k, v);
            gno_v98_record_version_write(sl, k, h, 0u, 0ULL, 1u, v, in_tx);
        } else {
            sh->dropped_inserts++;
            return;
        }
    } else if (oc == GNO_V86_OP_ADD) {
        gno_v86_maybe_rehash<REHASH_OCC_PCT, 0u>(sh);
        uint32_t ins_slot = 0xFFFFFFFFu;
        const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, &ins_slot);
        const uint8_t ab = sh->active_buf;
        const uint64_t delta = ins.val_or_imm;
        if (found != 0xFFFFFFFFu) {
            const uint64_t old_v = sh->buf_pairs[ab][found].val;
            const uint64_t new_v = old_v + delta;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, old_v) ^ gno_v86_kv_term(k, new_v);
            sh->buf_pairs[ab][found].val = new_v;
            gno_v98_record_version_write(sl, k, h, 1u, old_v, 1u, new_v, in_tx);
        } else if (ins_slot != 0xFFFFFFFFu) {
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, ins_slot);
            if (sh->buf_ctrl[ab][ins_slot] == GNO_V86_CTRL_TOMB) sh->tomb_count--;
            gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, ins_slot, gno_v86_tag_of_hash(h));
            sh->buf_pairs[ab][ins_slot] = GnoV86KvPair{k, delta};
            sh->live_count++;
            sh->kv_hash ^= gno_v86_kv_term(k, delta);
            gno_v98_record_version_write(sl, k, h, 0u, 0ULL, 1u, delta, in_tx);
        } else {
            sh->dropped_inserts++;
            return;
        }
    } else if (oc == GNO_V86_OP_CAS) {
        const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, nullptr);
        const uint8_t ab = sh->active_buf;
        if (found != 0xFFFFFFFFu && sh->buf_pairs[ab][found].val == ins.aux) {
            if (ins.aux == ins.val_or_imm) return;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, ins.aux) ^ gno_v86_kv_term(k, ins.val_or_imm);
            sh->buf_pairs[ab][found].val = ins.val_or_imm;
            gno_v98_record_version_write(sl, k, h, 1u, ins.aux, 1u, ins.val_or_imm, in_tx);
        } else {
            return;
        }
    } else if (oc == GNO_V86_OP_DEL) {
        const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(sh, k, h, nullptr);
        const uint8_t ab = sh->active_buf;
        if (found != 0xFFFFFFFFu) {
            const uint64_t old_v = sh->buf_pairs[ab][found].val;
            if constexpr (NEEDS_UNDO) gno_v86_push_undo(sh, found);
            sh->kv_hash ^= gno_v86_kv_term(k, old_v);
            gno_v86_set_ctrl(sh->buf_ctrl[ab], sh->cap, found, GNO_V86_CTRL_TOMB);
            sh->buf_pairs[ab][found] = GnoV86KvPair{0ULL, 0ULL};
            sh->live_count--;
            sh->tomb_count++;
            gno_v86_maybe_rehash<REHASH_OCC_PCT, SHRINK_LOAD_PCT>(sh);
            gno_v98_record_version_write(sl, k, h, 1u, old_v, 0u, 0ULL, in_tx);
        } else {
            return;
        }
    }

    if (sl->ebr_enabled) {
        const uint32_t eff_interval = gno_v99_compute_gc_interval(sl, ec);
        if (eff_interval > 0u) {
            sl->writes_since_gc++;
            if (sl->writes_since_gc >= static_cast<uint64_t>(eff_interval)) {
                sl->writes_since_gc = 0ULL;
                ec->last_effective_gc_interval = eff_interval;
                gno_v99_ebr_reclaim(sl, ec, in_tx, false);
            }
        }
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v99_exec_barrier_unified(
    const GnoV86Inst &ins,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    GnoV98MvccSlab *sl,
    GnoV99UnifiedEbrCtrl *ec
) {
    const uint8_t oc = ins.op;
    if (oc == GNO_V86_OP_BRIDGE_R2K) {
        const uint64_t ptag = static_cast<uint64_t>(ins.a & 0xFFu);
        for (uint32_t r = 0u; r < st->reg_dim; r++) {
            const uint64_t key = (1ULL << 48) | ((ptag + 1ULL) << 16) | static_cast<uint64_t>(r);
            const uint64_t h = gno_v86_splitmix64(key);
            const uint32_t s = static_cast<uint32_t>(smap->vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            GnoV86Inst pinst{};
            pinst.op = static_cast<uint8_t>(GNO_V86_OP_PUT);
            pinst.key_or_coeff = key;
            pinst.val_or_imm = st->regs[r];
            gno_v99_shard_op_unified<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                &st->shards[s], sl, ec, pinst, h, st->in_tx
            );
        }
        return;
    }

    if (oc == GNO_V86_OP_TX_COMMIT && st->in_tx) {
        const uint64_t commit_ep = sl->current_epoch;
        for (uint32_t i = 0u; i < sl->tx_undo_len; i++) {
            const uint32_t n_idx = sl->tx_undo[i].node_idx;
            sl->nodes[n_idx].tx_tentative = 0u;
            sl->nodes[n_idx].write_epoch = commit_ep;
        }
        sl->tx_undo_len = 0u;
        if (sl->ebr_enabled && sl->active_readers == 0u && sl->used_heads > 0u) {
            gno_v99_ebr_reclaim(sl, ec, 0u, false);
        }
    } else if (oc == GNO_V86_OP_TX_ABORT && st->in_tx) {
        while (sl->tx_undo_len > 0u) {
            const GnoV98TxUndoRec &rec = sl->tx_undo[--sl->tx_undo_len];
            sl->heads[rec.head_idx].head_node = rec.prev_head_node;
            gno_v98_free_node(sl, rec.node_idx);
        }
        if (sl->ebr_enabled && sl->active_readers == 0u && sl->used_heads > 0u) {
            gno_v99_ebr_reclaim(sl, ec, 0u, false);
        }
    } else if (oc == GNO_V86_OP_SNAPSHOT) {
        if (st->in_tx) {
            while (sl->tx_undo_len > 0u) {
                const GnoV98TxUndoRec &rec = sl->tx_undo[--sl->tx_undo_len];
                sl->heads[rec.head_idx].head_node = rec.prev_head_node;
                gno_v98_free_node(sl, rec.node_idx);
            }
        }
        sl->since_snap_len = 0u;
    } else if (oc == GNO_V86_OP_CRASH_RECOVER) {
        gno_v98_exec_barrier_mvcc<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
            ins, smap, st, sl
        );
        return;
    }

    gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(ins, smap, st);
}

/* Execute a single instruction at global sequence index `seq` and record it in trace */
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v99_exec_single_op_unified(
    const GnoV86Inst &ins,
    uint64_t seq,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    GnoV98MvccSlab *sl,
    GnoV99UnifiedEbrCtrl *ec,
    GnoV86Inst *out_committed_trace
) {
    if (out_committed_trace != nullptr) {
        out_committed_trace[seq] = ins;
    }
    const uint8_t oc = ins.op;
    if (oc <= GNO_V86_OP_DEL) {
        const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
        const uint32_t s = static_cast<uint32_t>(smap->vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
        gno_v99_shard_op_unified<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
            &st->shards[s], sl, ec, ins, h, st->in_tx
        );
    } else if (oc == GNO_V86_OP_IPC_PUSH) {
        GnoV86Inst ipc_ins = ins;
        ipc_ins.c = static_cast<uint32_t>(seq);
        gno_v87_exec_seq_slice(&ipc_ins, 1u, st);
    } else if (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END) {
        gno_v87_exec_seq_slice(&ins, 1u, st);
    } else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
               oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
        gno_v99_exec_barrier_unified<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
            ins, smap, st, sl, ec
        );
    }
}

/* ============================================================================
 * 4. Dual-Target CUDA SM80/SM90 Unified HTAP + QoS + MVCC Persistent Kernel
 * ============================================================================ */

#ifdef __CUDACC__
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
__global__ void gno_v99_cuda_unified_htap_os_kernel(
    const GnoV86Inst *all_ops,
    const GnoV96TaskSpec *tasks,
    uint32_t n_tasks,
    const GnoV98MvccEvent *events,
    uint32_t n_events,
    uint32_t v99_mode,
    uint32_t q_min,
    uint32_t q_max,
    uint32_t idle_cooldown,
    uint32_t aging_limit,
    uint32_t peek_stride,
    uint32_t gc_scale_factor,
    uint32_t gc_min,
    uint32_t gc_max,
    uint32_t ebr_head_budget,
    const GnoV87ShardMap *smap,
    GnoV96WorkQueue *q,
    GnoV97AdaptiveCtrl *actrl,
    GnoV99UnifiedSchedCtrl *sctrl,
    GnoV98MvccSlab *sl,
    GnoV99UnifiedEbrCtrl *ectrl,
    GnoV86GlobalState *st,
    GnoV86Inst *out_committed_trace,
    GnoV98ReadOut *read_outs
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    gno_v96_workqueue_init(q);
    gno_v97_ctrl_init(actrl, q_min, q_max, idle_cooldown, 0u);
    const uint32_t eff_peek = (v99_mode == V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR) ? peek_stride : 0u;
    gno_v99_sched_ctrl_init(sctrl, eff_peek);
    gno_v99_ebr_ctrl_init(
        ectrl,
        (v99_mode == V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR) ? 1u : 0u,
        gc_scale_factor,
        gc_min,
        gc_max,
        (v99_mode == V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR) ? ebr_head_budget : 0u
    );

    const uint32_t sched_pol = (v99_mode == V99_MODE_FIFO_STW_BASELINE)
        ? V97_SCHED_FIFO_NONPREEMPT
        : V97_SCHED_ADAPTIVE_QOS_FUSED;

    uint32_t next_arrival = 0u;
    uint32_t ev_i = 0u;

    auto feed_arrivals = [&](uint64_t cur_seq) {
        while (next_arrival < n_tasks && tasks[next_arrival].arrival_op_tick <= cur_seq) {
            const GnoV96TaskSpec &sp = tasks[next_arrival++];
            GnoV96WorkItem item{};
            item.task_id = sp.task_id;
            item.tenant_id = sp.tenant_id;
            item.priority = sp.priority;
            item.op_offset = sp.op_offset;
            item.op_len = sp.op_len;
            item.cursor = 0u;
            item.arrival_ns = static_cast<uint64_t>(clock64());
            gno_v96_workqueue_enqueue(q, item);
        }
    };

    auto fire_mvcc_events = [&](uint64_t cur_seq) {
        while (ev_i < n_events && static_cast<uint64_t>(events[ev_i].at_op) <= cur_seq) {
            const GnoV98MvccEvent &ev = events[ev_i++];
            if (ev.ev_type == GNO_V98_EV_SNAP_BEGIN) {
                gno_v98_mvcc_snap_begin(sl, ev.snap_id);
            } else if (ev.ev_type == GNO_V98_EV_SNAP_END) {
                gno_v99_mvcc_snap_end(sl, ectrl, ev.snap_id, st->in_tx, !gno_v96_ring_empty(&q->hi_ring));
            } else if (ev.ev_type == GNO_V98_EV_SNAP_READ) {
                uint32_t pres = 0u, steps = 0u;
                uint64_t val = 0ULL;
                const uint64_t sep = sl->reader_epochs[ev.snap_id];
                gno_v98_mvcc_read_at_epoch<SIMD_MODE>(sl, smap, st, sep, ev.key, &pres, &val, &steps);
                if (read_outs) read_outs[ev.read_idx] = GnoV98ReadOut{val, pres, steps};
                sl->snapshot_reads++;
                sl->total_chain_steps += steps;
                if (steps > sl->max_chain_steps) sl->max_chain_steps = steps;
            }
        }
    };

    feed_arrivals(0ULL);
    fire_mvcc_events(0ULL);

    while (true) {
        if (gno_v96_ring_empty(&q->hi_ring) && gno_v96_ring_empty(&q->lo_ring)) {
            if (next_arrival >= n_tasks) break;
            feed_arrivals(tasks[next_arrival].arrival_op_tick);
        }

        GnoV96DispatchDecision dec{};
        if (!gno_v97_schedule_next_quantum(q, actrl, all_ops, sched_pol, aging_limit, &dec)) {
            break;
        }

        GnoV96WorkItem &item = dec.item;
        if (!item.started) {
            item.started = 1u;
            item.first_exec_ns = static_cast<uint64_t>(clock64());
            item.commit_seq_first = q->next_commit_seq;
        }

        const bool allow_peek = (item.priority == GNO_V96_PRIO_LO) &&
                                (sctrl->peek_stride > 0u) &&
                                (!dec.forced_by_aging);
        uint32_t pos = dec.slice_start;
        uint32_t ops_since_peek = 0u;
        bool deferred_hi = false;

        while (pos < dec.slice_end) {
            const uint64_t seq = q->next_commit_seq;
            gno_v99_exec_single_op_unified<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                all_ops[item.op_offset + pos], seq, smap, st, sl, ectrl, out_committed_trace
            );
            q->next_commit_seq = seq + 1ULL;
            pos++;
            ops_since_peek++;

            if (next_arrival < n_tasks && tasks[next_arrival].arrival_op_tick <= q->next_commit_seq) {
                feed_arrivals(q->next_commit_seq);
            }
            if (ev_i < n_events && static_cast<uint64_t>(events[ev_i].at_op) <= q->next_commit_seq) {
                fire_mvcc_events(q->next_commit_seq);
            }

            if (allow_peek && pos < dec.slice_end) {
                if (ops_since_peek >= sctrl->peek_stride || (deferred_hi && !st->in_tx)) {
                    ops_since_peek = 0u;
                    sctrl->peek_checks++;
                    if (!gno_v96_ring_empty(&q->hi_ring)) {
                        if (!st->in_tx) {
                            if (actrl->cur_quantum > actrl->q_min) actrl->quantum_snaps++;
                            actrl->cur_quantum = actrl->q_min;
                            actrl->hi_idle_lo_quanta = 0u;
                            sctrl->interrupt_preemptions++;
                            break;
                        } else {
                            deferred_hi = true;
                            sctrl->tx_deferred_interrupts++;
                        }
                    }
                }
            }
        }

        item.cursor = pos;
        if (item.cursor < item.op_len) {
            if (!dec.is_preempted) q->preemptions++;
            gno_v96_workqueue_enqueue(q, item);
        } else {
            item.completed = 1u;
            item.finish_ns = static_cast<uint64_t>(clock64());
            item.commit_seq_last = (q->next_commit_seq > 0ULL) ? (q->next_commit_seq - 1ULL) : 0ULL;
        }
    }

    fire_mvcc_events(q->next_commit_seq);
    gno_v87_finalize_digest(st);
}
#endif

#endif /* GNO_V99_UNIFIED_HTAP_QOS_MVCC_OS_CUH */
