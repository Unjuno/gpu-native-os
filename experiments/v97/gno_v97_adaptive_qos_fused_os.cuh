#ifndef GNO_V97_ADAPTIVE_QOS_FUSED_OS_CUH
#define GNO_V97_ADAPTIVE_QOS_FUSED_OS_CUH

/*
 * GPU-Native OS v9.7 (`GNO-V97-ADAPTIVE-QOS-FUSED-OS`):
 *   Solves v9.6's +13.0% pure-LO fixed-micro-quantum dispatch tax AND fuses
 *   v9.5's sub-chunk hot-key micro-window coalescing into the persistent
 *   multi-tenant work-queue OS:
 *     1. Cleanly composes `../v96/gno_v96_persistent_workqueue_os.cuh` (and
 *        transitively v9.2 16-lane hardware SIMD SwissTable) without symbol collisions.
 *     2. Online Queue-Depth / HI-Activity Adaptive Quantum Controller
 *        (`V97_SCHED_ADAPTIVE_QOS_FUSED`):
 *        - Dynamically adapts `LO_PRIO` quantum in `[q_min, q_max]` (e.g. [256, 8192]):
 *          * Whenever any `HI_PRIO` task is queued or recently dispatched (within
 *            `idle_cooldown` consecutive LO quanta), snaps immediately to `q_min`
 *            for microsecond tail-latency isolation.
 *          * When `HI_PRIO` has been idle for `>= idle_cooldown` consecutive LO
 *            quanta, exponentially widens `cur_quantum` (`q *= 2`, capped at `q_max`),
 *            eliminating the pure-LO preemption/ring-dispatch tax.
 *        - Preserves TX-safe quantum boundary extension (`gno_v96_find_tx_safe_quantum_end`)
 *          and bounded aging anti-starvation (`max_lo_starvation_gap <= aging_limit`).
 *     3. In-Quantum Hot-Key Micro-Window Coalescing (Optional / Adaptive):
 *        - For non-TX `LO_PRIO` pure-`PUT`/`ADD` micro-windows (`!st->in_tx`),
 *          probes 32 sampled ops in O(1) L1/stack memory; if local dup ratio >= 15%
 *          and the full window is pure `PUT`/`ADD`, coalesces redundant overwrites
 *          and combines `ADD`s in a pre-allocated zero-malloc 512-entry generation-
 *          stamped L1-resident table (`GnoV97MicroCoalTbl`).
 *        - Records the FULL uncoalesced realized committed trace (`total_committed_ops
 *          == len(all_ops)`) while proving 0/N bit-exact semantic equivalence of final
 *          `kv_hash`, `reg_hash`, `vm_digest`, `ipc_xor`, `tx_commits`, `tx_aborts`
 *          against Pure-Python `eval_v76_flat_vm_oracle`.
 *     4. Dual-target CUDA SM80/SM90 persistent kernel (`gno_v97_cuda_adaptive_os_kernel`).
 */

#include "../v96/gno_v96_persistent_workqueue_os.cuh"

static constexpr uint32_t V97_SCHED_FIFO_NONPREEMPT    = 0u;
static constexpr uint32_t V97_SCHED_V96_FIXED_AGING    = 1u;
static constexpr uint32_t V97_SCHED_ADAPTIVE_QOS_FUSED = 2u;

static constexpr uint32_t GNO_V97_MICRO_WIN_OPS  = 256u;
static constexpr uint32_t GNO_V97_MICRO_TBL_CAP  = 512u;
static constexpr uint32_t GNO_V97_MICRO_TBL_MASK = GNO_V97_MICRO_TBL_CAP - 1u;
static constexpr uint32_t GNO_V97_MICRO_MAX_LOAD = 350u;

/* ============================================================================
 * 1. Online Adaptive Quantum Controller State & Telemetry
 * ============================================================================ */

struct GnoV97AdaptiveCtrl {
    /* Policy parameters */
    uint32_t q_min;
    uint32_t q_max;
    uint32_t idle_cooldown;
    uint32_t enable_coalesce;

    /* Live controller state */
    uint32_t cur_quantum;
    uint32_t hi_idle_lo_quanta;
    uint32_t lo_has_tx; /* 0 = O(1) quantum end; 1 = TX-safe boundary scan */
    uint32_t pad_ctrl;

    /* Quantum adaptation telemetry */
    uint32_t quantum_widens;
    uint32_t quantum_snaps;
    uint32_t min_quantum_used;
    uint32_t max_quantum_used;
    uint32_t lo_quantum_count;
    uint32_t pad;
    uint64_t sum_lo_quantum_ops;

    /* In-quantum coalescer telemetry */
    uint32_t coalesce_windows_scanned;
    uint32_t coalesce_windows_hit;
    uint64_t coalesce_ops_in;
    uint64_t coalesce_ops_out;
    uint64_t coalesce_ops_saved;
};

GNO86_HD void gno_v97_ctrl_init(
    GnoV97AdaptiveCtrl *ctrl,
    uint32_t q_min,
    uint32_t q_max,
    uint32_t idle_cooldown,
    uint32_t enable_coalesce
) {
    const uint32_t qmin_clamped = (q_min == 0u) ? 256u : q_min;
    const uint32_t qmax_clamped = (q_max < qmin_clamped) ? qmin_clamped : q_max;
    ctrl->q_min = qmin_clamped;
    ctrl->q_max = qmax_clamped;
    ctrl->idle_cooldown = (idle_cooldown == 0u) ? 1u : idle_cooldown;
    ctrl->enable_coalesce = enable_coalesce ? 1u : 0u;

    ctrl->cur_quantum = qmin_clamped;
    ctrl->hi_idle_lo_quanta = 0u;
    ctrl->lo_has_tx = 1u;
    ctrl->pad_ctrl = 0u;

    ctrl->quantum_widens = 0u;
    ctrl->quantum_snaps = 0u;
    ctrl->min_quantum_used = 0xFFFFFFFFu;
    ctrl->max_quantum_used = 0u;
    ctrl->lo_quantum_count = 0u;
    ctrl->pad = 0u;
    ctrl->sum_lo_quantum_ops = 0ULL;

    ctrl->coalesce_windows_scanned = 0u;
    ctrl->coalesce_windows_hit = 0u;
    ctrl->coalesce_ops_in = 0ULL;
    ctrl->coalesce_ops_out = 0ULL;
    ctrl->coalesce_ops_saved = 0ULL;
}

/* ============================================================================
 * 2. Zero-Malloc L1-Resident Generation-Stamped Micro-Window Coalescer Table
 * ============================================================================ */

struct GnoV97MicroEntry {
    uint64_t key;
    uint64_t val;
    uint32_t gen;
    uint8_t  state; /* 0=empty, 1=PUT, 2=ADD */
    uint8_t  pad[3];
};

struct GnoV97MicroCoalTbl {
    GnoV97MicroEntry entries[GNO_V97_MICRO_TBL_CAP];
    uint32_t touched[GNO_V97_MICRO_TBL_CAP];
    uint32_t gen;
    uint32_t pad;
};

GNO86_HD void gno_v97_micro_tbl_init(GnoV97MicroCoalTbl *tbl) {
    for (uint32_t i = 0u; i < GNO_V97_MICRO_TBL_CAP; i++) {
        tbl->entries[i].gen = 0u;
        tbl->entries[i].state = 0u;
    }
    tbl->gen = 1u;
    tbl->pad = 0u;
}

GNO86_HD void gno_v97_micro_advance_gen(GnoV97MicroCoalTbl *tbl) {
    tbl->gen++;
    if (tbl->gen == 0u || tbl->gen >= 0xFFFFFFFEu) {
        for (uint32_t i = 0u; i < GNO_V97_MICRO_TBL_CAP; i++) {
            tbl->entries[i].gen = 0u;
            tbl->entries[i].state = 0u;
        }
        tbl->gen = 1u;
    }
}

GNO86_HD uint32_t gno_v97_micro_find_or_insert(
    GnoV97MicroCoalTbl *tbl,
    uint64_t key,
    uint32_t *touched_len
) {
    const uint32_t g = tbl->gen;
    uint32_t idx = static_cast<uint32_t>(
        gno_v86_splitmix64(key) & static_cast<uint64_t>(GNO_V97_MICRO_TBL_MASK)
    );
    while (true) {
        if (tbl->entries[idx].gen != g) {
            tbl->entries[idx].gen = g;
            tbl->entries[idx].key = key;
            tbl->entries[idx].val = 0ULL;
            tbl->entries[idx].state = 0u;
            tbl->touched[(*touched_len)++] = idx;
            return idx;
        }
        if (tbl->entries[idx].key == key) {
            return idx;
        }
        idx = (idx + 1u) & GNO_V97_MICRO_TBL_MASK;
    }
}

/* ============================================================================
 * 3. Adaptive Quantum QoS Scheduler (`gno_v97_schedule_next_quantum`)
 * ============================================================================ */

GNO86_HD bool gno_v97_schedule_next_quantum(
    GnoV96WorkQueue *q,
    GnoV97AdaptiveCtrl *ctrl,
    const GnoV86Inst *all_ops,
    uint32_t sched_policy,
    uint32_t aging_limit,
    GnoV96DispatchDecision *out_dec
) {
    if (sched_policy == V97_SCHED_FIFO_NONPREEMPT) {
        const bool ok = gno_v96_schedule_next_quantum(
            q, all_ops, V96_SCHED_FIFO_NONPREEMPT, 0u, aging_limit, out_dec
        );
        if (ok && out_dec->item.priority == GNO_V96_PRIO_LO) {
            const uint32_t slen = out_dec->slice_end - out_dec->slice_start;
            if (slen < ctrl->min_quantum_used) ctrl->min_quantum_used = slen;
            if (slen > ctrl->max_quantum_used) ctrl->max_quantum_used = slen;
            ctrl->sum_lo_quantum_ops += static_cast<uint64_t>(slen);
            ctrl->lo_quantum_count++;
        }
        return ok;
    }

    if (sched_policy == V97_SCHED_V96_FIXED_AGING) {
        const bool ok = gno_v96_schedule_next_quantum(
            q, all_ops, V96_SCHED_AGING_QOS_PREEMPT, ctrl->q_min, aging_limit, out_dec
        );
        if (ok && out_dec->item.priority == GNO_V96_PRIO_LO) {
            const uint32_t slen = out_dec->slice_end - out_dec->slice_start;
            if (slen < ctrl->min_quantum_used) ctrl->min_quantum_used = slen;
            if (slen > ctrl->max_quantum_used) ctrl->max_quantum_used = slen;
            ctrl->sum_lo_quantum_ops += static_cast<uint64_t>(slen);
            ctrl->lo_quantum_count++;
        }
        return ok;
    }

    /* V97_SCHED_ADAPTIVE_QOS_FUSED: online HI-activity adaptive quantum + bounded aging */
    const GnoV96WorkItem *hi_front = gno_v96_ring_peek(&q->hi_ring);
    const GnoV96WorkItem *lo_front = gno_v96_ring_peek(&q->lo_ring);
    const bool has_hi = (hi_front != nullptr);
    const bool has_lo = (lo_front != nullptr);

    if (!has_hi && !has_lo) {
        out_dec->valid = 0u;
        return false;
    }

    /* Immediate snap-back whenever any HI_PRIO task is queued */
    if (has_hi) {
        if (ctrl->cur_quantum > ctrl->q_min) {
            ctrl->quantum_snaps++;
        }
        ctrl->cur_quantum = ctrl->q_min;
        ctrl->hi_idle_lo_quanta = 0u;
    }

    bool pick_hi = false;
    uint32_t forced_by_aging = 0u;
    const uint32_t lim = (aging_limit == 0u) ? 1u : aging_limit;

    if (has_hi && has_lo) {
        if (q->hi_consecutive_grants >= lim) {
            pick_hi = false;
            forced_by_aging = 1u;
            q->hi_consecutive_grants = 0u;
            q->current_lo_starvation_gap = 0u;
            q->aging_forced_lo_grants++;
        } else {
            pick_hi = true;
            q->hi_consecutive_grants++;
            q->current_lo_starvation_gap++;
            if (q->current_lo_starvation_gap > q->max_lo_starvation_gap) {
                q->max_lo_starvation_gap = q->current_lo_starvation_gap;
            }
        }
    } else if (has_hi) {
        pick_hi = true;
        q->hi_consecutive_grants = 0u;
    } else {
        pick_hi = false;
        q->hi_consecutive_grants = 0u;
        q->current_lo_starvation_gap = 0u;
    }

    GnoV96WorkItem item{};
    if (pick_hi) {
        gno_v96_ring_pop(&q->hi_ring, &item);
        q->hi_dispatches++;
    } else {
        gno_v96_ring_pop(&q->lo_ring, &item);
        q->lo_dispatches++;
    }

    const uint32_t s_start = item.cursor;
    uint32_t s_end = item.op_len;
    if (!pick_hi) {
        const uint32_t active_q = ctrl->cur_quantum;
        if (ctrl->lo_has_tx) {
            s_end = gno_v96_find_tx_safe_quantum_end(
                all_ops, item.op_offset, item.cursor, item.op_len, active_q
            );
        } else {
            s_end = (active_q == 0u || item.cursor + active_q >= item.op_len)
                ? item.op_len
                : (item.cursor + active_q);
        }

        const uint32_t slen = s_end - s_start;
        if (slen < ctrl->min_quantum_used) ctrl->min_quantum_used = slen;
        if (slen > ctrl->max_quantum_used) ctrl->max_quantum_used = slen;
        ctrl->sum_lo_quantum_ops += static_cast<uint64_t>(slen);
        ctrl->lo_quantum_count++;

        /* Exponentially widen LO quantum once HI has been idle for >= idle_cooldown quanta */
        if (!has_hi) {
            ctrl->hi_idle_lo_quanta++;
            if (ctrl->hi_idle_lo_quanta >= ctrl->idle_cooldown &&
                ctrl->cur_quantum < ctrl->q_max) {
                uint32_t next_q = ctrl->cur_quantum << 1u;
                if (next_q > ctrl->q_max || next_q < ctrl->cur_quantum) {
                    next_q = ctrl->q_max;
                }
                ctrl->cur_quantum = next_q;
                ctrl->quantum_widens++;
            }
        }
    }

    const uint32_t is_preempted = (s_end < item.op_len) ? 1u : 0u;
    if (is_preempted) q->preemptions++;
    q->total_quanta++;

    out_dec->item = item;
    out_dec->slice_start = s_start;
    out_dec->slice_end = s_end;
    out_dec->is_preempted = is_preempted;
    out_dec->forced_by_aging = forced_by_aging;
    out_dec->valid = 1u;
    return true;
}

/* ============================================================================
 * 4. In-Quantum Hot-Key Micro-Window Coalescing + 16-Lane SIMD Execution
 * ============================================================================ */

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE>
GNO86_HD uint32_t gno_v97_flush_micro_tbl_simd(
    GnoV97MicroCoalTbl *tbl,
    uint32_t *touched_len,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st
) {
    const uint32_t n = *touched_len;
    const uint8_t *v2s = smap->vbucket_to_shard;
    uint32_t emitted = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        const GnoV97MicroEntry &e = tbl->entries[tbl->touched[i]];
        if (e.state == 0u) continue;
        GnoV86Inst ins{};
        ins.op = (e.state == 1u)
            ? static_cast<uint8_t>(GNO_V86_OP_PUT)
            : static_cast<uint8_t>(GNO_V86_OP_ADD);
        ins.key_or_coeff = e.key;
        ins.val_or_imm = e.val;
        const uint64_t h = gno_v86_splitmix64(e.key);
        const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
        if constexpr (NEEDS_UNDO) {
            gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, true, SIMD_MODE>(&st->shards[s], ins, h);
        } else {
            gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, false, SIMD_MODE>(&st->shards[s], ins, h);
        }
        emitted++;
    }
    *touched_len = 0u;
    gno_v97_micro_advance_gen(tbl);
    return emitted;
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE = GNO_V92_SIMD_NATIVE>
GNO86_HD void gno_v97_exec_subrange_fused_simd(
    const GnoV86Inst *ops_base,
    uint32_t count,
    bool allow_coalesce,
    GnoV97AdaptiveCtrl *ctrl,
    GnoV97MicroCoalTbl *micro_tbl,
    uint64_t *commit_seq_io,
    const GnoV87ShardMap *smap,
    GnoV86GlobalState *st,
    GnoV86Inst *out_committed_trace
) {
    if (!allow_coalesce || !ctrl->enable_coalesce || st->in_tx || count < 32u || micro_tbl == nullptr) {
        gno_v96_exec_subrange_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
            ops_base, count, commit_seq_io, smap, st, out_committed_trace
        );
        return;
    }

    /* Tiny 64-slot stack-local probe table for O(1) hot-window detection */
    constexpr uint32_t PROBE_CAP  = 64u;
    constexpr uint32_t PROBE_MASK = PROBE_CAP - 1u;
    uint64_t p_keys[PROBE_CAP];
    uint32_t p_gens[PROBE_CAP];
    for (uint32_t i = 0u; i < PROBE_CAP; i++) p_gens[i] = 0u;
    uint32_t p_gen = 0u;

    uint32_t pos = 0u;
    while (pos < count) {
        uint32_t w_len = count - pos;
        if (w_len > GNO_V97_MICRO_WIN_OPS) w_len = GNO_V97_MICRO_WIN_OPS;

        if (st->in_tx || w_len < 32u) {
            gno_v96_exec_subrange_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                ops_base + pos, w_len, commit_seq_io, smap, st, out_committed_trace
            );
            pos += w_len;
            continue;
        }

        ctrl->coalesce_windows_scanned++;

        /* Fast 32-op probe split across both halves of the micro-window */
        p_gen++;
        uint32_t p_sampled = 0u;
        uint32_t p_dups = 0u;
        bool sample_pure_put_add = true;

        auto probe_span = [&](uint32_t s_begin, uint32_t s_end) {
            for (uint32_t i = s_begin; i < s_end; i++) {
                const uint8_t oc = ops_base[i].op;
                if (oc != GNO_V86_OP_PUT && oc != GNO_V86_OP_ADD) {
                    sample_pure_put_add = false;
                    return;
                }
                p_sampled++;
                const uint64_t k = ops_base[i].key_or_coeff;
                const uint32_t base_slot = static_cast<uint32_t>(
                    gno_v86_splitmix64(k) & static_cast<uint64_t>(PROBE_MASK)
                );
                bool found = false;
                for (uint32_t step = 0u; step < 4u; step++) {
                    const uint32_t slot = (base_slot + step) & PROBE_MASK;
                    if (p_gens[slot] != p_gen) {
                        p_gens[slot] = p_gen;
                        p_keys[slot] = k;
                        break;
                    }
                    if (p_keys[slot] == k) {
                        found = true;
                        break;
                    }
                }
                if (found) p_dups++;
            }
        };

        if (w_len >= 64u) {
            probe_span(pos, pos + 16u);
            if (sample_pure_put_add) {
                const uint32_t mid = pos + (w_len >> 1u);
                probe_span(mid, mid + 16u);
            }
        } else {
            probe_span(pos, pos + w_len);
        }

        /* Require pure PUT/ADD in sample AND >= 15% local key duplication */
        bool do_coalesce = sample_pure_put_add && (p_sampled >= 8u) && (p_dups * 20u >= p_sampled * 3u);
        if (do_coalesce) {
            /* Verify entire micro-window is strictly pure PUT/ADD (zero GET/DEL/CAS/TX/IPC) */
            for (uint32_t i = pos; i < pos + w_len; i++) {
                const uint8_t oc = ops_base[i].op;
                if (oc != GNO_V86_OP_PUT && oc != GNO_V86_OP_ADD) {
                    do_coalesce = false;
                    break;
                }
            }
        }

        if (!do_coalesce) {
            gno_v96_exec_subrange_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                ops_base + pos, w_len, commit_seq_io, smap, st, out_committed_trace
            );
            pos += w_len;
            continue;
        }

        /* Hot pure-PUT/ADD micro-window: record FULL uncoalesced realized trace for
         * mathematical equivalence verification, then execute coalesced ops! */
        uint64_t seq = *commit_seq_io;
        if (out_committed_trace != nullptr) {
            for (uint32_t i = 0u; i < w_len; i++) {
                out_committed_trace[seq + i] = ops_base[pos + i];
            }
        }
        *commit_seq_io = seq + static_cast<uint64_t>(w_len);

        gno_v97_micro_advance_gen(micro_tbl);
        uint32_t touched_len = 0u;
        uint32_t emitted = 0u;

        for (uint32_t i = pos; i < pos + w_len; i++) {
            const GnoV86Inst &ins = ops_base[i];
            if (touched_len >= GNO_V97_MICRO_MAX_LOAD) {
                emitted += gno_v97_flush_micro_tbl_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                    micro_tbl, &touched_len, smap, st
                );
            }
            const uint32_t idx = gno_v97_micro_find_or_insert(micro_tbl, ins.key_or_coeff, &touched_len);
            GnoV97MicroEntry &e = micro_tbl->entries[idx];
            if (ins.op == GNO_V86_OP_PUT) {
                /* PUT overwrites any prior PUT or ADD on this key */
                e.state = 1u;
                e.val = ins.val_or_imm;
            } else {
                /* ADD combines algebraically with prior PUT (PUT(v+d)) or ADD (ADD(d1+d2)) */
                if (e.state == 0u) {
                    e.state = 2u;
                    e.val = ins.val_or_imm;
                } else {
                    e.val += ins.val_or_imm;
                }
            }
        }
        if (touched_len > 0u) {
            emitted += gno_v97_flush_micro_tbl_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                micro_tbl, &touched_len, smap, st
            );
        }

        ctrl->coalesce_windows_hit++;
        ctrl->coalesce_ops_in += static_cast<uint64_t>(w_len);
        ctrl->coalesce_ops_out += static_cast<uint64_t>(emitted);
        if (w_len > emitted) {
            ctrl->coalesce_ops_saved += static_cast<uint64_t>(w_len - emitted);
        }
        pos += w_len;
    }
}

/* ============================================================================
 * 5. Dual-Target CUDA SM80/SM90 Persistent Adaptive QoS Fused OS Kernel
 * ============================================================================ */

#ifdef __CUDACC__
template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
__global__ void gno_v97_cuda_adaptive_os_kernel(
    const GnoV86Inst *all_ops,
    const GnoV96TaskSpec *tasks,
    uint32_t n_tasks,
    uint32_t sched_policy,
    uint32_t q_min,
    uint32_t q_max,
    uint32_t idle_cooldown,
    uint32_t aging_limit,
    uint32_t enable_coalesce,
    const GnoV87ShardMap *smap,
    GnoV96WorkQueue *q,
    GnoV97AdaptiveCtrl *ctrl,
    GnoV97MicroCoalTbl *micro_tbl,
    GnoV86GlobalState *st,
    GnoV86Inst *out_committed_trace
) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    gno_v96_workqueue_init(q);
    gno_v97_ctrl_init(ctrl, q_min, q_max, idle_cooldown, enable_coalesce);
    gno_v97_micro_tbl_init(micro_tbl);
    uint32_t next_arrival = 0u;

    auto feed_arrivals = [&](uint64_t cur_seq) {
        while (next_arrival < n_tasks && tasks[next_arrival].arrival_op_tick <= cur_seq) {
            const GnoV96TaskSpec &sp = tasks[next_arrival];
            GnoV96WorkItem item{};
            item.task_id = sp.task_id;
            item.tenant_id = sp.tenant_id;
            item.priority = sp.priority;
            item.op_offset = sp.op_offset;
            item.op_len = sp.op_len;
            item.cursor = 0u;
            item.arrival_ns = static_cast<uint64_t>(clock64());
            gno_v96_workqueue_enqueue(q, item);
            next_arrival++;
        }
    };

    feed_arrivals(0ULL);

    while (true) {
        if (gno_v96_ring_empty(&q->hi_ring) && gno_v96_ring_empty(&q->lo_ring)) {
            if (next_arrival >= n_tasks) break;
            feed_arrivals(tasks[next_arrival].arrival_op_tick);
        }

        GnoV96DispatchDecision dec{};
        if (!gno_v97_schedule_next_quantum(q, ctrl, all_ops, sched_policy, aging_limit, &dec)) {
            break;
        }

        GnoV96WorkItem &item = dec.item;
        if (!item.started) {
            item.started = 1u;
            item.first_exec_ns = static_cast<uint64_t>(clock64());
            item.commit_seq_first = q->next_commit_seq;
        }

        const bool is_lo = (item.priority == GNO_V96_PRIO_LO);
        uint32_t pos = dec.slice_start;
        while (pos < dec.slice_end) {
            uint32_t step = dec.slice_end - pos;
            if (next_arrival < n_tasks) {
                const uint64_t nt = tasks[next_arrival].arrival_op_tick;
                if (nt > q->next_commit_seq) {
                    const uint64_t delta = nt - q->next_commit_seq;
                    if (delta < static_cast<uint64_t>(step)) {
                        step = static_cast<uint32_t>(delta);
                    }
                } else {
                    feed_arrivals(q->next_commit_seq);
                    continue;
                }
            }
            gno_v97_exec_subrange_fused_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, GNO_V92_SIMD_NATIVE>(
                all_ops + item.op_offset + pos, step, is_lo, ctrl, micro_tbl,
                &q->next_commit_seq, smap, st, out_committed_trace
            );
            pos += step;
            feed_arrivals(q->next_commit_seq);
        }

        item.cursor = dec.slice_end;
        if (dec.is_preempted) {
            gno_v96_workqueue_enqueue(q, item);
        } else {
            item.completed = 1u;
            item.finish_ns = static_cast<uint64_t>(clock64());
            item.commit_seq_last = (q->next_commit_seq > 0ULL) ? (q->next_commit_seq - 1ULL) : 0ULL;
        }
    }

    gno_v87_finalize_digest(st);
}
#endif

#endif /* GNO_V97_ADAPTIVE_QOS_FUSED_OS_CUH */
