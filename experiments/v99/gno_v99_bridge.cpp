/*
 * GPU-Native OS v9.9 (`GNO-V99-UNIFIED-HTAP-QOS-MVCC-OS`):
 * C ABI Bridge for ctypes Runtime:
 *   - Unified HTAP + QoS + MVCC executor comparing:
 *       0 = fifo_stw_baseline (FIFO non-preemptive + O(N) STW full-table-copy snapshots)
 *       1 = v97_aimd_fixed_ebr (v9.7 AIMD dynamic quantum + v9.8 fixed-interval EBR GC)
 *       2 = v99_unified_peek_adaptive_ebr (Hybrid Interrupt-Peek + AIMD + Working-Set-Adaptive Incremental EBR GC)
 *   - Jitter-free `CLOCK_THREAD_CPUTIME_ID` timing + `mallinfo2()` zero-malloc proof.
 *   - `gno_v99_test_unified_primitives` self-test.
 */

#include "gno_v99_unified_htap_qos_os.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#if defined(__linux__)
#include <time.h>
#define GNO_V99_HAS_THREAD_CPUTIME 1
#else
#define GNO_V99_HAS_THREAD_CPUTIME 0
#endif

#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && \
    (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>
#define GNO_V99_HAS_MALLINFO2 1
#else
#define GNO_V99_HAS_MALLINFO2 0
#endif

struct GnoV99RunResultC {
    uint64_t kv_hash;
    uint64_t reg_hash;
    uint64_t vm_digest;
    uint64_t ipc_xor;
    uint32_t tx_commits;
    uint32_t tx_aborts;

    uint32_t v99_mode;
    uint32_t q_min;
    uint32_t q_max;
    uint32_t peek_stride;
    uint32_t gc_scale_factor;
    uint32_t ebr_head_budget;
    uint32_t simd_mode_used;
    uint32_t heap_allocs_during_exec;

    uint32_t hi_tasks_completed;
    uint32_t lo_tasks_completed;
    uint32_t hi_dispatches;
    uint32_t lo_dispatches;
    uint32_t total_quanta;
    uint32_t preemptions;
    uint32_t aging_forced_lo_grants;
    uint32_t max_lo_starvation_gap;
    uint32_t ring_overflows;
    uint32_t quantum_widens;
    uint32_t quantum_snaps;
    uint32_t dropped_inserts;
    uint32_t grow_count;
    uint32_t shrink_count;
    uint32_t max_probe_steps;
    uint32_t max_chain_steps;
    uint32_t peak_active_readers;
    uint32_t ebr_max_heads_per_tick;
    uint32_t last_effective_gc_interval;
    uint32_t pad0;

    uint64_t total_probes;
    uint64_t kv_ops_exec;
    uint64_t total_committed_ops;
    uint64_t peek_checks;
    uint64_t interrupt_preemptions;
    uint64_t tx_deferred_interrupts;
    uint64_t live_version_nodes_end;
    uint64_t peak_version_nodes;
    uint64_t total_nodes_allocated;
    uint64_t total_nodes_reclaimed;
    uint64_t ebr_runs;
    uint64_t ebr_incremental_ticks;
    uint64_t ebr_full_sweeps_completed;
    uint64_t ebr_heads_scanned_total;
    uint64_t fastpath_writes;
    uint64_t mvcc_logged_writes;
    uint64_t slab_overflows;
    uint64_t snapshots_taken;
    uint64_t snapshot_reads;
    uint64_t total_chain_steps;

    double   hi_first_wakeup_us;
    double   hi_p50_us;
    double   hi_p95_us;
    double   hi_p99_us;
    double   hi_max_us;
    double   lo_p50_us;
    double   lo_p99_us;
    double   lo_max_us;
    double   total_exec_p50_us;
    double   total_exec_p95_us;
    double   total_exec_p99_us;
    double   snap_begin_us;
    double   snap_read_us;
    double   throughput_mops;
    char     simd_backend_name[16];
};

static uint32_t next_pow2_u32(uint32_t v) {
    uint32_t p = 1u;
    while (p < v && p < (1u << 30)) p <<= 1u;
    return p;
}

static double percentile_sorted(const double *vals, uint32_t n, double q) {
    if (n == 0u) return 0.0;
    if (n == 1u) return vals[0];
    const double idx = q * static_cast<double>(n - 1u);
    const uint32_t lo = static_cast<uint32_t>(idx);
    const uint32_t hi = (lo + 1u < n) ? (lo + 1u) : lo;
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

static inline uint64_t now_thread_ns() {
#if GNO_V99_HAS_THREAD_CPUTIME
    struct timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
#else
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()
        ).count()
    );
#endif
}

struct StwSnapArenaV99 {
    uint32_t n_snaps = 0u;
    uint32_t n_shards = 0u;
    uint32_t max_sc = 0u;
    size_t   ctrl_stride = 0u;
    std::vector<uint8_t> ctrl;
    std::vector<GnoV86KvPair> pairs;
    std::vector<uint32_t> caps;

    void init(uint32_t max_snap_slots, uint32_t n_sh, uint32_t msc) {
        n_snaps = max_snap_slots;
        n_shards = n_sh;
        max_sc = msc;
        ctrl_stride = static_cast<size_t>(msc) + 16u;
        ctrl.assign(static_cast<size_t>(n_snaps) * n_shards * ctrl_stride, 0u);
        pairs.assign(static_cast<size_t>(n_snaps) * n_shards * max_sc, GnoV86KvPair{0ULL, 0ULL});
        caps.assign(static_cast<size_t>(n_snaps) * n_shards, 0u);
    }

    uint8_t *ctrl_ptr(uint32_t sid, uint32_t sh) {
        return ctrl.data() + (static_cast<size_t>(sid) * n_shards + sh) * ctrl_stride;
    }
    GnoV86KvPair *pairs_ptr(uint32_t sid, uint32_t sh) {
        return pairs.data() + (static_cast<size_t>(sid) * n_shards + sh) * max_sc;
    }
    uint32_t &cap_ref(uint32_t sid, uint32_t sh) {
        return caps[static_cast<size_t>(sid) * n_shards + sh];
    }
};

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE>
static void run_unified_trial_host(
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
    uint32_t lo_has_tx,
    const GnoV87ShardMap *smap,
    GnoV96WorkQueue *q,
    GnoV97AdaptiveCtrl *actrl,
    GnoV99UnifiedSchedCtrl *sctrl,
    GnoV98MvccSlab *sl,
    GnoV99UnifiedEbrCtrl *ectrl,
    StwSnapArenaV99 *stw,
    GnoV86GlobalState *st,
    GnoV86Inst *out_committed_trace,
    GnoV98ReadOut *read_outs,
    double *hi_lat_buf,
    uint32_t *hi_lat_cnt,
    double *lo_lat_buf,
    uint32_t *lo_lat_cnt,
    double *hi_first_wakeup_us_out,
    double *snap_begin_us_out,
    double *snap_read_us_out,
    double *total_exec_us_out
) {
    gno_v96_workqueue_init(q);
    gno_v97_ctrl_init(actrl, q_min, q_max, idle_cooldown, 0u);
    actrl->lo_has_tx = lo_has_tx;

    const bool is_stw = (v99_mode == V99_MODE_FIFO_STW_BASELINE);
    const bool is_v99 = (v99_mode == V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR);
    const uint32_t sched_pol = is_stw ? V97_SCHED_FIFO_NONPREEMPT : V97_SCHED_ADAPTIVE_QOS_FUSED;
    gno_v99_sched_ctrl_init(sctrl, is_v99 ? peek_stride : 0u);
    gno_v99_ebr_ctrl_init(
        ectrl,
        is_v99 ? 1u : 0u,
        gc_scale_factor,
        gc_min,
        gc_max,
        is_v99 ? ebr_head_budget : 0u
    );

    const uint8_t *v2s = smap->vbucket_to_shard;
    uint32_t next_arrival = 0u;
    uint32_t ev_i = 0u;
    uint32_t n_hi_done = 0u;
    uint32_t n_lo_done = 0u;
    double first_hi_lat = 0.0;
    uint64_t snap_begin_ns = 0ULL;
    uint64_t snap_read_ns = 0ULL;

    const uint64_t t0_ns = now_thread_ns();
    auto elapsed_ns = [t0_ns]() -> uint64_t {
        const uint64_t now = now_thread_ns();
        return (now >= t0_ns) ? (now - t0_ns) : 0ULL;
    };

    auto feed_arrivals = [&](uint64_t cur_seq, uint64_t now_ns) {
        while (next_arrival < n_tasks && tasks[next_arrival].arrival_op_tick <= cur_seq) {
            const GnoV96TaskSpec &sp = tasks[next_arrival++];
            GnoV96WorkItem item{};
            item.task_id = sp.task_id;
            item.tenant_id = sp.tenant_id;
            item.priority = sp.priority;
            item.op_offset = sp.op_offset;
            item.op_len = sp.op_len;
            item.cursor = 0u;
            item.arrival_ns = now_ns;
            gno_v96_workqueue_enqueue(q, item);
        }
    };

    auto fire_mvcc_events = [&](uint64_t cur_seq) {
        while (ev_i < n_events && static_cast<uint64_t>(events[ev_i].at_op) <= cur_seq) {
            const GnoV98MvccEvent &ev = events[ev_i++];
            if (ev.ev_type == GNO_V98_EV_SNAP_BEGIN) {
                const uint64_t s0 = now_thread_ns();
                if (is_stw) {
                    const uint32_t sid = ev.snap_id;
                    for (uint32_t s = 0u; s < st->n_shards; s++) {
                        const GnoV86ShardState &sh = st->shards[s];
                        const uint8_t ab = sh.active_buf;
                        const uint32_t cap = sh.cap;
                        uint8_t *dst_ctrl = stw->ctrl_ptr(sid, s);
                        GnoV86KvPair *dst_pairs = stw->pairs_ptr(sid, s);
                        memcpy(dst_ctrl, sh.buf_ctrl[ab], static_cast<size_t>(cap) + 16u);
                        memcpy(dst_pairs, sh.buf_pairs[ab], static_cast<size_t>(cap) * sizeof(GnoV86KvPair));
                        if (sh.in_tx) {
                            for (uint32_t u = sh.undo_len; u > sh.tx_undo_mark; u--) {
                                const GnoV86Undo &e = sh.undo[u - 1u];
                                gno_v86_set_ctrl(dst_ctrl, cap, e.slot, e.prev_ctrl);
                                dst_pairs[e.slot] = GnoV86KvPair{e.prev_key, e.prev_val};
                            }
                        }
                        stw->cap_ref(sid, s) = cap;
                    }
                    sl->snapshots_taken++;
                    if (!sl->reader_active[sid]) {
                        sl->reader_active[sid] = 1u;
                        sl->active_readers++;
                        if (sl->active_readers > sl->peak_active_readers) {
                            sl->peak_active_readers = sl->active_readers;
                        }
                    }
                } else {
                    gno_v98_mvcc_snap_begin(sl, ev.snap_id);
                }
                const uint64_t s1 = now_thread_ns();
                if (s1 >= s0) snap_begin_ns += (s1 - s0);
            } else if (ev.ev_type == GNO_V98_EV_SNAP_END) {
                if (is_stw) {
                    const uint32_t sid = ev.snap_id;
                    if (sid < GNO_V98_MAX_SNAPSHOTS && sl->reader_active[sid]) {
                        sl->reader_active[sid] = 0u;
                        if (sl->active_readers > 0u) sl->active_readers--;
                    }
                } else {
                    gno_v99_mvcc_snap_end(sl, ectrl, ev.snap_id, st->in_tx, !gno_v96_ring_empty(&q->hi_ring));
                }
            } else if (ev.ev_type == GNO_V98_EV_SNAP_READ) {
                const uint64_t r0 = now_thread_ns();
                uint32_t pres = 0u, steps = 0u;
                uint64_t val = 0ULL;
                if (is_stw) {
                    const uint64_t h = gno_v86_splitmix64(ev.key);
                    const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
                    GnoV86ShardState tmp{};
                    const uint32_t cap = stw->cap_ref(ev.snap_id, s);
                    tmp.buf_ctrl[0] = stw->ctrl_ptr(ev.snap_id, s);
                    tmp.buf_pairs[0] = stw->pairs_ptr(ev.snap_id, s);
                    tmp.cap = cap;
                    tmp.mask = cap - 1u;
                    tmp.active_buf = 0u;
                    const uint32_t found = gno_v92_find_slot_simd<SIMD_MODE>(&tmp, ev.key, h, nullptr);
                    if (found != 0xFFFFFFFFu) {
                        pres = 1u;
                        val = tmp.buf_pairs[0][found].val;
                    }
                } else {
                    const uint64_t sep = sl->reader_epochs[ev.snap_id];
                    gno_v98_mvcc_read_at_epoch<SIMD_MODE>(sl, smap, st, sep, ev.key, &pres, &val, &steps);
                }
                if (read_outs) {
                    read_outs[ev.read_idx] = GnoV98ReadOut{val, pres, steps};
                }
                sl->snapshot_reads++;
                sl->total_chain_steps += steps;
                if (steps > sl->max_chain_steps) sl->max_chain_steps = steps;
                const uint64_t r1 = now_thread_ns();
                if (r1 >= r0) snap_read_ns += (r1 - r0);
            }
        }
    };

    feed_arrivals(0ULL, 0ULL);
    fire_mvcc_events(0ULL);

    while (true) {
        if (gno_v96_ring_empty(&q->hi_ring) && gno_v96_ring_empty(&q->lo_ring)) {
            if (next_arrival >= n_tasks) break;
            feed_arrivals(tasks[next_arrival].arrival_op_tick, elapsed_ns());
        }

        GnoV96DispatchDecision dec{};
        if (!gno_v97_schedule_next_quantum(q, actrl, all_ops, sched_pol, aging_limit, &dec)) {
            break;
        }

        GnoV96WorkItem &item = dec.item;
        if (!item.started) {
            item.started = 1u;
            item.first_exec_ns = elapsed_ns();
            item.commit_seq_first = q->next_commit_seq;
        }

        const bool allow_peek = (item.priority == GNO_V96_PRIO_LO) &&
                                (sctrl->peek_stride > 0u) &&
                                (!dec.forced_by_aging);
        uint32_t pos = dec.slice_start;
        uint32_t ops_since_peek = 0u;
        bool deferred_hi = false;

        while (pos < dec.slice_end) {
            uint32_t step = dec.slice_end - pos;

            if (next_arrival < n_tasks) {
                const uint64_t nt = tasks[next_arrival].arrival_op_tick;
                if (nt <= q->next_commit_seq) {
                    feed_arrivals(q->next_commit_seq, elapsed_ns());
                    continue;
                }
                const uint64_t delta = nt - q->next_commit_seq;
                if (delta < static_cast<uint64_t>(step)) step = static_cast<uint32_t>(delta);
            }

            if (ev_i < n_events) {
                const uint64_t et = static_cast<uint64_t>(events[ev_i].at_op);
                if (et <= q->next_commit_seq) {
                    fire_mvcc_events(q->next_commit_seq);
                    continue;
                }
                const uint64_t delta = et - q->next_commit_seq;
                if (delta < static_cast<uint64_t>(step)) step = static_cast<uint32_t>(delta);
            }

            if (allow_peek) {
                if (deferred_hi) {
                    step = 1u;
                } else {
                    const uint32_t rem_peek = (ops_since_peek < sctrl->peek_stride)
                        ? (sctrl->peek_stride - ops_since_peek)
                        : 1u;
                    if (rem_peek < step) step = rem_peek;
                }
            }

            const GnoV86Inst *base = all_ops + item.op_offset + pos;
            uint64_t seq = q->next_commit_seq;
            for (uint32_t j = 0u; j < step; j++) {
                gno_v99_exec_single_op_unified<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                    base[j], seq + j, smap, st, sl, ectrl, out_committed_trace
                );
            }
            q->next_commit_seq = seq + static_cast<uint64_t>(step);
            pos += step;
            ops_since_peek += step;

            if (next_arrival < n_tasks && tasks[next_arrival].arrival_op_tick <= q->next_commit_seq) {
                feed_arrivals(q->next_commit_seq, elapsed_ns());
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
            const uint64_t fin_ns = elapsed_ns();
            item.completed = 1u;
            item.finish_ns = fin_ns;
            item.commit_seq_last = (q->next_commit_seq > 0ULL) ? (q->next_commit_seq - 1ULL) : 0ULL;
            const double lat_us = (fin_ns >= item.arrival_ns)
                ? static_cast<double>(fin_ns - item.arrival_ns) * 1e-3
                : 0.0;
            if (item.priority == GNO_V96_PRIO_HI) {
                if (n_hi_done == 0u) first_hi_lat = lat_us;
                hi_lat_buf[n_hi_done++] = lat_us;
            } else {
                lo_lat_buf[n_lo_done++] = lat_us;
            }
        }
    }

    fire_mvcc_events(q->next_commit_seq);
    gno_v87_finalize_digest(st);
    const uint64_t total_ns = elapsed_ns();

    *hi_lat_cnt = n_hi_done;
    *lo_lat_cnt = n_lo_done;
    *hi_first_wakeup_us_out = first_hi_lat;
    *snap_begin_us_out = static_cast<double>(snap_begin_ns) * 1e-3;
    *snap_read_us_out = static_cast<double>(snap_read_ns) * 1e-3;
    *total_exec_us_out = static_cast<double>(total_ns) * 1e-3;
}

template <uint32_t SIMD_MODE>
static void dispatch_v99_undo(
    bool needs_undo,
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
    uint32_t lo_has_tx,
    const GnoV87ShardMap *smap,
    GnoV96WorkQueue *q,
    GnoV97AdaptiveCtrl *actrl,
    GnoV99UnifiedSchedCtrl *sctrl,
    GnoV98MvccSlab *sl,
    GnoV99UnifiedEbrCtrl *ectrl,
    StwSnapArenaV99 *stw,
    GnoV86GlobalState *st,
    GnoV86Inst *out_committed_trace,
    GnoV98ReadOut *read_outs,
    double *hi_lat_buf,
    uint32_t *hi_lat_cnt,
    double *lo_lat_buf,
    uint32_t *lo_lat_cnt,
    double *hi_first_wakeup_us_out,
    double *snap_begin_us_out,
    double *snap_read_us_out,
    double *total_exec_us_out
) {
    if (needs_undo) {
        run_unified_trial_host<80u, 12u, true, SIMD_MODE>(
            all_ops, tasks, n_tasks, events, n_events, v99_mode, q_min, q_max, idle_cooldown,
            aging_limit, peek_stride, gc_scale_factor, gc_min, gc_max, ebr_head_budget, lo_has_tx,
            smap, q, actrl, sctrl, sl, ectrl, stw, st, out_committed_trace, read_outs,
            hi_lat_buf, hi_lat_cnt, lo_lat_buf, lo_lat_cnt, hi_first_wakeup_us_out,
            snap_begin_us_out, snap_read_us_out, total_exec_us_out
        );
    } else {
        run_unified_trial_host<80u, 12u, false, SIMD_MODE>(
            all_ops, tasks, n_tasks, events, n_events, v99_mode, q_min, q_max, idle_cooldown,
            aging_limit, peek_stride, gc_scale_factor, gc_min, gc_max, ebr_head_budget, lo_has_tx,
            smap, q, actrl, sctrl, sl, ectrl, stw, st, out_committed_trace, read_outs,
            hi_lat_buf, hi_lat_cnt, lo_lat_buf, lo_lat_cnt, hi_first_wakeup_us_out,
            snap_begin_us_out, snap_read_us_out, total_exec_us_out
        );
    }
}

extern "C" {

uint32_t gno_v99_test_unified_primitives(uint32_t *passed_out) {
    if (!passed_out) return 1u;
    *passed_out = 0u;

    /* 1. Test Working-Set-Adaptive GC interval scaling & clamping */
    GnoV98MvccSlab sl{};
    GnoV99UnifiedEbrCtrl ec{};
    gno_v99_ebr_ctrl_init(&ec, 1u, 2u, 256u, 32768u, 64u);
    sl.used_heads = 64u;
    if (gno_v99_compute_gc_interval(&sl, &ec) != 256u) return 2u;   /* lower clamp */
    sl.used_heads = 256u;
    if (gno_v99_compute_gc_interval(&sl, &ec) != 512u) return 3u;   /* 2 * 256 */
    sl.used_heads = 10000u;
    if (gno_v99_compute_gc_interval(&sl, &ec) != 20000u) return 4u; /* 2 * 10000 */
    sl.used_heads = 30000u;
    if (gno_v99_compute_gc_interval(&sl, &ec) != 32768u) return 5u; /* upper clamp */

    /* 2. Test Incremental Cursor-Based EBR GC (budget=64 across 256 active heads) */
    const uint32_t node_cap = 2048u;
    const uint32_t head_cap = 512u;
    std::vector<GnoV98VersionNode> nodes(node_cap);
    std::vector<uint32_t> nfree(node_cap, 0u);
    std::vector<uint32_t> buckets(head_cap, GNO_V98_NONE);
    std::vector<GnoV98KeyHead> heads(head_cap);
    std::vector<uint32_t> hfree(head_cap, 0u);
    std::vector<uint32_t> act_heads(head_cap, 0u);
    std::vector<GnoV98TxUndoRec> tx_undo(128u);

    sl.nodes = nodes.data();
    sl.node_cap = node_cap;
    sl.node_free_ring = GnoV98FreeRing{nfree.data(), node_cap, node_cap - 1u, 0u, 0u};
    sl.head_buckets = buckets.data();
    sl.bucket_cap = head_cap;
    sl.bucket_mask = head_cap - 1u;
    sl.heads = heads.data();
    sl.head_cap = head_cap;
    sl.head_free_ring = GnoV98FreeRing{hfree.data(), head_cap, head_cap - 1u, 0u, 0u};
    sl.active_heads = act_heads.data();
    sl.tx_undo = tx_undo.data();
    sl.tx_undo_cap = 128u;
    sl.used_heads = 0u;
    gno_v98_slab_reset(&sl, GNO_V98_MODE_MVCC_EBR_GC_FASTPATH, 0u, 1u, 0u);
    gno_v99_ebr_ctrl_init(&ec, 1u, 2u, 256u, 32768u, 64u);

    /* Write 256 keys at epochs 1, 2, 3 (768 nodes total), pin reader at epoch 3 */
    for (uint32_t ep = 1u; ep <= 3u; ep++) {
        for (uint32_t k = 1u; k <= 256u; k++) {
            const uint64_t h = gno_v86_splitmix64(k);
            gno_v98_record_version_write(&sl, k, h, (ep > 1u) ? 1u : 0u, (ep - 1u) * 100ULL + k, 1u, ep * 100ULL + k, 0u);
        }
        if (ep < 3u) sl.current_epoch++;
    }
    const uint64_t snap_ep3 = gno_v98_mvcc_snap_begin(&sl, 0u);
    if (sl.used_heads != 256u || sl.live_version_nodes != 768ULL) return 6u;

    /* 4 incremental ticks of budget=64 must reclaim 512 superseded nodes (2 per key) */
    uint64_t tot_rec = 0ULL;
    for (uint32_t tick = 0u; tick < 4u; tick++) {
        tot_rec += gno_v99_ebr_reclaim(&sl, &ec, 0u, false);
    }
    if (ec.ebr_max_heads_per_tick != 64u) return 7u;
    if (ec.ebr_full_sweeps_completed != 1u) return 8u;
    if (tot_rec != 512ULL || sl.live_version_nodes != 256ULL) return 9u;

    /* Verify snapshot at epoch 3 still reads exact values */
    std::vector<uint8_t> ctrl(512u + 16u, 0u);
    std::vector<GnoV86KvPair> pairs(512u);
    GnoV86GlobalState st{};
    st.n_shards = 1u;
    st.reg_dim = 8u;
    st.shards[0].buf_ctrl[0] = ctrl.data();
    st.shards[0].buf_pairs[0] = pairs.data();
    st.shards[0].cap = 512u;
    st.shards[0].mask = 511u;
    st.shards[0].min_cap = 512u;
    st.shards[0].max_cap = 512u;
    GnoV87ShardMap smap{};
    for (uint32_t i = 0u; i < GNO_V87_NUM_VBUCKETS; i++) smap.vbucket_to_shard[i] = 0u;

    for (uint32_t k = 1u; k <= 256u; k += 17u) {
        uint32_t pres = 0u, steps = 0u;
        uint64_t val = 0ULL;
        gno_v98_mvcc_read_at_epoch<GNO_V92_SIMD_NATIVE>(&sl, &smap, &st, snap_ep3, k, &pres, &val, &steps);
        if (pres != 1u || val != 300ULL + k) return 10u;
    }

    /* 3. Incremental drain when reader closes (budget=64 -> 4 ticks to drain 256 heads) */
    gno_v99_mvcc_snap_end(&sl, &ec, 0u, 0u, true); /* hi_waiting=true -> 1 bounded tick (64 heads) */
    if (sl.used_heads != 192u) return 11u;
    /* Verify remaining heads in bucket chains are still findable after unlinking */
    const uint64_t k1_h = gno_v86_splitmix64(1ULL);
    if (gno_v98_find_head(&sl, 1ULL, k1_h) == GNO_V98_NONE) return 12u;
    for (uint32_t tick = 0u; tick < 3u; tick++) {
        gno_v99_ebr_reclaim(&sl, &ec, 0u, false);
    }
    if (sl.used_heads != 0u || sl.live_version_nodes != 0ULL) return 13u;

    /* 4. Test Hybrid Interrupt-Peek preemption & TX-safe deferred interrupt */
    std::vector<GnoV86Inst> ops;
    /* LO task: 2048 PUTs + 1 TX of 64 ops + 2048 PUTs */
    for (uint32_t i = 0u; i < 2048u; i++) {
        ops.push_back(GnoV86Inst{static_cast<uint8_t>(GNO_V86_OP_PUT), 0u, 0u, 0u, 1u + (i & 63u), i + 1u, 0ULL});
    }
    ops.push_back(GnoV86Inst{static_cast<uint8_t>(GNO_V86_OP_TX_BEGIN), 0u, 0u, 0u, 0ULL, 0ULL, 0ULL});
    for (uint32_t i = 0u; i < 64u; i++) {
        ops.push_back(GnoV86Inst{static_cast<uint8_t>(GNO_V86_OP_PUT), 0u, 0u, 0u, 1u + (i & 63u), 9000u + i, 0ULL});
    }
    ops.push_back(GnoV86Inst{static_cast<uint8_t>(GNO_V86_OP_TX_COMMIT), 0u, 0u, 0u, 0ULL, 0ULL, 0ULL});
    for (uint32_t i = 0u; i < 2048u; i++) {
        ops.push_back(GnoV86Inst{static_cast<uint8_t>(GNO_V86_OP_PUT), 0u, 0u, 0u, 1u + (i & 63u), 20000u + i, 0ULL});
    }
    const uint32_t lo_len = static_cast<uint32_t>(ops.size());
    /* HI task 1 (arrives mid-TX at tick 2060) & HI task 2 (arrives in widened LO at tick 3200) */
    const uint32_t hi1_off = static_cast<uint32_t>(ops.size());
    for (uint32_t i = 0u; i < 8u; i++) {
        ops.push_back(GnoV86Inst{static_cast<uint8_t>(GNO_V86_OP_PUT), 0u, 0u, 0u, 500u + i, 42u + i, 0ULL});
    }
    const uint32_t hi2_off = static_cast<uint32_t>(ops.size());
    for (uint32_t i = 0u; i < 8u; i++) {
        ops.push_back(GnoV86Inst{static_cast<uint8_t>(GNO_V86_OP_PUT), 0u, 0u, 0u, 600u + i, 77u + i, 0ULL});
    }

    GnoV96TaskSpec tasks[3] = {
        {0u, 0u, GNO_V96_PRIO_LO, 0u, lo_len, 0u, 0ULL},
        {1u, 1u, GNO_V96_PRIO_HI, hi1_off, 8u, 0u, 2060ULL},
        {2u, 1u, GNO_V96_PRIO_HI, hi2_off, 8u, 0u, 3200ULL},
    };

    std::vector<GnoV96WorkQueue> q_storage(1u);
    GnoV97AdaptiveCtrl actrl{};
    GnoV99UnifiedSchedCtrl sctrl{};
    StwSnapArenaV99 stw_dummy;
    std::vector<GnoV86Inst> trace(ops.size());
    std::vector<GnoV86Undo> undo(ops.size() + 64u);
    std::vector<uint8_t> c0(1024u + 16u, 0u), c1(1024u + 16u, 0u);
    std::vector<GnoV86KvPair> p0(1024u), p1(1024u);

    GnoV86GlobalState st2{};
    st2.n_shards = 1u;
    st2.reg_dim = 8u;
    st2.shards[0].buf_ctrl[0] = c0.data();
    st2.shards[0].buf_ctrl[1] = c1.data();
    st2.shards[0].buf_pairs[0] = p0.data();
    st2.shards[0].buf_pairs[1] = p1.data();
    st2.shards[0].cap = 1024u;
    st2.shards[0].mask = 1023u;
    st2.shards[0].min_cap = 1024u;
    st2.shards[0].max_cap = 1024u;
    st2.shards[0].peak_cap = 1024u;
    st2.shards[0].undo = undo.data();
    st2.shards[0].undo_cap = static_cast<uint32_t>(undo.size());

    gno_v98_slab_reset(&sl, GNO_V98_MODE_MVCC_EBR_GC_FASTPATH, 0u, 1u, 0u);
    double hi_lat[4], lo_lat[4], hi_fw = 0.0, sb = 0.0, sr = 0.0, tot = 0.0;
    uint32_t hi_cnt = 0u, lo_cnt = 0u;
    run_unified_trial_host<80u, 12u, true, GNO_V92_SIMD_NATIVE>(
        ops.data(), tasks, 3u, nullptr, 0u,
        V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR, 256u, 4096u, 2u, 4u, 64u, 2u, 256u, 32768u, 128u, 1u,
        &smap, &q_storage[0], &actrl, &sctrl, &sl, &ec, &stw_dummy, &st2,
        trace.data(), nullptr, hi_lat, &hi_cnt, lo_lat, &lo_cnt, &hi_fw, &sb, &sr, &tot
    );
    if (hi_cnt != 2u || lo_cnt != 1u) return 14u;
    if (sctrl.interrupt_preemptions < 1ULL) return 15u;
    if (st2.tx_commits != 1u || st2.tx_aborts != 0u) return 16u;

    *passed_out = 1u;
    return 0u;
}

int gno_v99_run_benchmark(
    const GnoV86Inst *all_ops,
    uint32_t n_ops,
    const GnoV96TaskSpec *tasks,
    uint32_t n_tasks,
    const GnoV98MvccEvent *events,
    uint32_t n_events,
    uint32_t n_reads,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t init_total_cap,
    uint32_t max_total_cap,
    uint32_t v99_mode,
    uint32_t q_min,
    uint32_t q_max,
    uint32_t idle_cooldown,
    uint32_t aging_limit,
    uint32_t peek_stride,
    uint32_t fixed_gc_interval_ops,
    uint32_t gc_scale_factor,
    uint32_t gc_min,
    uint32_t gc_max,
    uint32_t ebr_head_budget,
    uint32_t fastpath_bypass,
    uint32_t simd_mode,
    uint32_t n_exec_trials,
    GnoV86Inst *out_committed_trace,
    GnoV98ReadOut *read_outs_out,
    GnoV99RunResultC *res_out
) {
    if (!all_ops || !tasks || !res_out || n_shards == 0u || n_shards > GNO_V86_MAX_SHARDS) return -1;
    if (n_exec_trials == 0u) n_exec_trials = 1u;

    bool has_tx = false;
    bool has_crash = false;
    uint32_t lo_has_tx = 0u;
    for (uint32_t i = 0u; i < n_ops; i++) {
        const uint8_t oc = all_ops[i].op;
        if (oc == GNO_V86_OP_TX_BEGIN || oc == GNO_V86_OP_TX_ABORT) has_tx = true;
        if (oc == GNO_V86_OP_CRASH_RECOVER) has_crash = true;
    }
    for (uint32_t t = 0u; t < n_tasks; t++) {
        if (tasks[t].priority == GNO_V96_PRIO_LO) {
            for (uint32_t j = 0u; j < tasks[t].op_len; j++) {
                const uint8_t oc = all_ops[tasks[t].op_offset + j].op;
                if (oc == GNO_V86_OP_TX_BEGIN || oc == GNO_V86_OP_TX_ABORT) {
                    lo_has_tx = 1u;
                    break;
                }
            }
            if (lo_has_tx) break;
        }
    }
    const bool needs_undo = has_tx || has_crash;

    uint32_t max_snap_id = 0u;
    for (uint32_t i = 0u; i < n_events; i++) {
        if (events[i].snap_id + 1u > max_snap_id) max_snap_id = events[i].snap_id + 1u;
    }
    if (max_snap_id > GNO_V98_MAX_SNAPSHOTS) return -2;

    uint32_t init_sc = init_total_cap / n_shards;
    if (init_sc < 256u) init_sc = 256u;
    init_sc = next_pow2_u32(init_sc);
    uint32_t max_sc = max_total_cap / n_shards;
    if (max_sc < init_sc) max_sc = init_sc;
    max_sc = next_pow2_u32(max_sc);

    GnoV90ProbeFeatures feat{};
    GnoV87ShardMap smap{};
    gno_v90_probe_and_build_map(all_ops, n_ops, n_shards, GNO_V87_REMAP_LPT64, &feat, &smap);

    /* Pre-allocate ALL buffers ONCE before timing trials -> zero malloc during execution */
    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = needs_undo ? (n_ops + reg_dim + 256u) : 16u;
    std::vector<uint8_t> ctrl_buf(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs_buf(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo_buf(static_cast<size_t>(n_shards) * undo_cap);

    const uint32_t mvcc_mode = (v99_mode == V99_MODE_FIFO_STW_BASELINE)
        ? GNO_V98_MODE_STW_FULL_COPY
        : (fastpath_bypass ? GNO_V98_MODE_MVCC_EBR_GC_FASTPATH : GNO_V98_MODE_MVCC_EBR_GC);

    const uint32_t node_cap = next_pow2_u32(std::max<uint32_t>(4096u, n_ops * 2u + reg_dim * 4u + 512u));
    const uint32_t head_cap = next_pow2_u32(std::max<uint32_t>(2048u, n_ops + reg_dim * 4u + 512u));
    const uint32_t bucket_cap = head_cap;

    std::vector<GnoV98VersionNode> nodes_buf;
    std::vector<uint32_t> node_free_buf;
    std::vector<uint32_t> head_buckets_buf;
    std::vector<GnoV98KeyHead> heads_buf;
    std::vector<uint32_t> head_free_buf;
    std::vector<uint32_t> active_heads_buf;
    std::vector<GnoV98TxUndoRec> tx_undo_buf;
    std::vector<uint64_t> since_snap_buf;

    if (mvcc_mode != GNO_V98_MODE_STW_FULL_COPY) {
        nodes_buf.resize(node_cap);
        node_free_buf.assign(node_cap, 0u);
        head_buckets_buf.assign(bucket_cap, GNO_V98_NONE);
        heads_buf.resize(head_cap);
        head_free_buf.assign(head_cap, 0u);
        active_heads_buf.assign(head_cap, 0u);
        tx_undo_buf.resize(has_tx ? (n_ops + 256u) : 16u);
        since_snap_buf.resize(has_crash ? (n_ops + reg_dim + 256u) : 16u);
    }

    StwSnapArenaV99 stw_arena;
    if (mvcc_mode == GNO_V98_MODE_STW_FULL_COPY && max_snap_id > 0u) {
        stw_arena.init(max_snap_id, n_shards, max_sc);
    }

    std::vector<GnoV96WorkQueue> q_storage(1u);
    std::vector<GnoV98ReadOut> trial_reads(std::max<uint32_t>(1u, n_reads));
    std::vector<double> hi_lat_buf(std::max<uint32_t>(1u, n_tasks));
    std::vector<double> lo_lat_buf(std::max<uint32_t>(1u, n_tasks));

    std::vector<double> all_hi_p50, all_hi_p95, all_hi_p99, all_hi_max, all_hi_fw;
    std::vector<double> all_lo_p50, all_lo_p99, all_lo_max;
    std::vector<double> trial_exec_us, trial_snap_begin_us, trial_snap_read_us;
    all_hi_p50.reserve(n_exec_trials);
    all_hi_p95.reserve(n_exec_trials);
    all_hi_p99.reserve(n_exec_trials);
    all_hi_max.reserve(n_exec_trials);
    all_hi_fw.reserve(n_exec_trials);
    all_lo_p50.reserve(n_exec_trials);
    all_lo_p99.reserve(n_exec_trials);
    all_lo_max.reserve(n_exec_trials);
    trial_exec_us.reserve(n_exec_trials);
    trial_snap_begin_us.reserve(n_exec_trials);
    trial_snap_read_us.reserve(n_exec_trials);

    GnoV98MvccSlab sl{};
    if (mvcc_mode != GNO_V98_MODE_STW_FULL_COPY) {
        sl.nodes = nodes_buf.data();
        sl.node_cap = node_cap;
        sl.node_free_ring = GnoV98FreeRing{node_free_buf.data(), node_cap, node_cap - 1u, 0u, 0u};
        sl.head_buckets = head_buckets_buf.data();
        sl.bucket_cap = bucket_cap;
        sl.bucket_mask = bucket_cap - 1u;
        sl.heads = heads_buf.data();
        sl.head_cap = head_cap;
        sl.head_free_ring = GnoV98FreeRing{head_free_buf.data(), head_cap, head_cap - 1u, 0u, 0u};
        sl.active_heads = active_heads_buf.data();
        sl.tx_undo = tx_undo_buf.data();
        sl.tx_undo_cap = static_cast<uint32_t>(tx_undo_buf.size());
        sl.since_snap_keys = since_snap_buf.data();
        sl.since_snap_cap = static_cast<uint32_t>(since_snap_buf.size());
    }

    uint32_t heap_allocs_total = 0u;
    GnoV86GlobalState last_st{};
    GnoV98MvccSlab last_sl{};
    GnoV97AdaptiveCtrl last_actrl{};
    GnoV99UnifiedSchedCtrl last_sctrl{};
    GnoV99UnifiedEbrCtrl last_ectrl{};
    uint32_t last_hi_cnt = 0u, last_lo_cnt = 0u;
    uint32_t last_hi_disp = 0u, last_lo_disp = 0u, last_quanta = 0u, last_preempt = 0u;
    uint32_t last_aging = 0u, last_starv = 0u, last_rover = 0u;
    uint64_t last_commit_seq = 0ULL;

    const uint32_t warmup = (n_exec_trials >= 3u) ? 1u : 0u;
    for (uint32_t t = 0u; t < n_exec_trials + warmup; t++) {
        for (uint32_t s = 0u; s < n_shards; s++) {
            uint8_t *c0 = ctrl_buf.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
            uint8_t *c1 = ctrl_buf.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
            memset(c0, 0, static_cast<size_t>(init_sc) + 16u);
            memset(c1, 0, static_cast<size_t>(init_sc) + 16u);
        }

        GnoV86GlobalState st{};
        st.n_shards = n_shards;
        st.reg_dim = reg_dim;
        for (uint32_t s = 0u; s < n_shards; s++) {
            st.shards[s].buf_ctrl[0] = ctrl_buf.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
            st.shards[s].buf_ctrl[1] = ctrl_buf.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
            st.shards[s].buf_pairs[0] = pairs_buf.data() + static_cast<size_t>(s * 2u) * max_sc;
            st.shards[s].buf_pairs[1] = pairs_buf.data() + static_cast<size_t>(s * 2u + 1u) * max_sc;
            st.shards[s].cap = init_sc;
            st.shards[s].mask = init_sc - 1u;
            st.shards[s].min_cap = init_sc;
            st.shards[s].max_cap = max_sc;
            st.shards[s].peak_cap = init_sc;
            st.shards[s].undo = undo_buf.data() + static_cast<size_t>(s) * undo_cap;
            st.shards[s].undo_cap = undo_cap;
        }

        gno_v98_slab_reset(
            &sl,
            mvcc_mode,
            fixed_gc_interval_ops,
            static_cast<uint8_t>(fastpath_bypass ? 1u : 0u),
            static_cast<uint8_t>(has_crash ? 1u : 0u)
        );

        GnoV97AdaptiveCtrl actrl{};
        GnoV99UnifiedSchedCtrl sctrl{};
        GnoV99UnifiedEbrCtrl ectrl{};
        GnoV86Inst *trace_ptr = (t == 0u) ? out_committed_trace : nullptr;
        GnoV98ReadOut *rptr = (t == 0u && n_reads > 0u) ? trial_reads.data() : nullptr;

        uint32_t hi_cnt = 0u, lo_cnt = 0u;
        double hi_fw = 0.0, sb_us = 0.0, sr_us = 0.0, exec_us = 0.0;

#if GNO_V99_HAS_MALLINFO2
        const struct mallinfo2 mi_before = mallinfo2();
#endif
        if (simd_mode == GNO_V92_SIMD_SCALAR) {
            dispatch_v99_undo<GNO_V92_SIMD_SCALAR>(
                needs_undo, all_ops, tasks, n_tasks, events, n_events, v99_mode,
                q_min, q_max, idle_cooldown, aging_limit, peek_stride,
                gc_scale_factor, gc_min, gc_max, ebr_head_budget, lo_has_tx,
                &smap, &q_storage[0], &actrl, &sctrl, &sl, &ectrl, &stw_arena, &st,
                trace_ptr, rptr, hi_lat_buf.data(), &hi_cnt, lo_lat_buf.data(), &lo_cnt,
                &hi_fw, &sb_us, &sr_us, &exec_us
            );
        } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
            dispatch_v99_undo<GNO_V92_SIMD_SWAR64>(
                needs_undo, all_ops, tasks, n_tasks, events, n_events, v99_mode,
                q_min, q_max, idle_cooldown, aging_limit, peek_stride,
                gc_scale_factor, gc_min, gc_max, ebr_head_budget, lo_has_tx,
                &smap, &q_storage[0], &actrl, &sctrl, &sl, &ectrl, &stw_arena, &st,
                trace_ptr, rptr, hi_lat_buf.data(), &hi_cnt, lo_lat_buf.data(), &lo_cnt,
                &hi_fw, &sb_us, &sr_us, &exec_us
            );
        } else {
            dispatch_v99_undo<GNO_V92_SIMD_NATIVE>(
                needs_undo, all_ops, tasks, n_tasks, events, n_events, v99_mode,
                q_min, q_max, idle_cooldown, aging_limit, peek_stride,
                gc_scale_factor, gc_min, gc_max, ebr_head_budget, lo_has_tx,
                &smap, &q_storage[0], &actrl, &sctrl, &sl, &ectrl, &stw_arena, &st,
                trace_ptr, rptr, hi_lat_buf.data(), &hi_cnt, lo_lat_buf.data(), &lo_cnt,
                &hi_fw, &sb_us, &sr_us, &exec_us
            );
        }
#if GNO_V99_HAS_MALLINFO2
        const struct mallinfo2 mi_after = mallinfo2();
        if (mi_after.uordblks > mi_before.uordblks) {
            heap_allocs_total += static_cast<uint32_t>(mi_after.uordblks - mi_before.uordblks);
        }
#endif

        if (t >= warmup) {
            if (hi_cnt > 0u) {
                std::sort(hi_lat_buf.begin(), hi_lat_buf.begin() + hi_cnt);
                all_hi_p50.push_back(percentile_sorted(hi_lat_buf.data(), hi_cnt, 0.50));
                all_hi_p95.push_back(percentile_sorted(hi_lat_buf.data(), hi_cnt, 0.95));
                all_hi_p99.push_back(percentile_sorted(hi_lat_buf.data(), hi_cnt, 0.99));
                all_hi_max.push_back(hi_lat_buf[hi_cnt - 1u]);
                all_hi_fw.push_back(hi_fw);
            }
            if (lo_cnt > 0u) {
                std::sort(lo_lat_buf.begin(), lo_lat_buf.begin() + lo_cnt);
                all_lo_p50.push_back(percentile_sorted(lo_lat_buf.data(), lo_cnt, 0.50));
                all_lo_p99.push_back(percentile_sorted(lo_lat_buf.data(), lo_cnt, 0.99));
                all_lo_max.push_back(lo_lat_buf[lo_cnt - 1u]);
            }
            trial_exec_us.push_back(exec_us);
            trial_snap_begin_us.push_back(sb_us);
            trial_snap_read_us.push_back(sr_us);
        }

        if (t == 0u && read_outs_out && n_reads > 0u) {
            memcpy(read_outs_out, trial_reads.data(), static_cast<size_t>(n_reads) * sizeof(GnoV98ReadOut));
        }

        last_st = st;
        last_sl = sl;
        last_actrl = actrl;
        last_sctrl = sctrl;
        last_ectrl = ectrl;
        last_hi_cnt = hi_cnt;
        last_lo_cnt = lo_cnt;
        last_hi_disp = q_storage[0].hi_dispatches;
        last_lo_disp = q_storage[0].lo_dispatches;
        last_quanta = q_storage[0].total_quanta;
        last_preempt = q_storage[0].preemptions;
        last_aging = q_storage[0].aging_forced_lo_grants;
        last_starv = q_storage[0].max_lo_starvation_gap;
        last_rover = q_storage[0].ring_overflows;
        last_commit_seq = q_storage[0].next_commit_seq;
    }

    gno_v98_slab_reset(&sl, mvcc_mode, fixed_gc_interval_ops, 0u, 0u);

    auto med_vec = [](std::vector<double> &v) -> double {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return percentile_sorted(v.data(), static_cast<uint32_t>(v.size()), 0.50);
    };

    std::sort(trial_exec_us.begin(), trial_exec_us.end());
    const double exec_p50 = percentile_sorted(trial_exec_us.data(), static_cast<uint32_t>(trial_exec_us.size()), 0.50);
    const double exec_p95 = percentile_sorted(trial_exec_us.data(), static_cast<uint32_t>(trial_exec_us.size()), 0.95);
    const double exec_p99 = percentile_sorted(trial_exec_us.data(), static_cast<uint32_t>(trial_exec_us.size()), 0.99);

    uint32_t dropped = 0u, grows = 0u, shrinks = 0u, max_probes = 0u;
    uint64_t tot_probes = 0ULL, kv_ops = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        dropped += last_st.shards[s].dropped_inserts;
        grows += last_st.shards[s].grow_count;
        shrinks += last_st.shards[s].shrink_count;
        if (last_st.shards[s].max_probe_steps > max_probes) max_probes = last_st.shards[s].max_probe_steps;
        tot_probes += last_st.shards[s].total_probes;
        kv_ops += last_st.shards[s].kv_ops_exec;
    }

    const double total_work = static_cast<double>(n_ops) + static_cast<double>(n_reads);

    memset(res_out, 0, sizeof(GnoV99RunResultC));
    res_out->kv_hash = last_st.final_kv_hash;
    res_out->reg_hash = last_st.final_reg_hash;
    res_out->vm_digest = last_st.final_vm_digest;
    res_out->ipc_xor = last_st.final_ipc_xor;
    res_out->tx_commits = last_st.tx_commits;
    res_out->tx_aborts = last_st.tx_aborts;

    res_out->v99_mode = v99_mode;
    res_out->q_min = q_min;
    res_out->q_max = q_max;
    res_out->peek_stride = peek_stride;
    res_out->gc_scale_factor = gc_scale_factor;
    res_out->ebr_head_budget = ebr_head_budget;
    res_out->simd_mode_used = simd_mode;
    res_out->heap_allocs_during_exec = heap_allocs_total;

    res_out->hi_tasks_completed = last_hi_cnt;
    res_out->lo_tasks_completed = last_lo_cnt;
    res_out->hi_dispatches = last_hi_disp;
    res_out->lo_dispatches = last_lo_disp;
    res_out->total_quanta = last_quanta;
    res_out->preemptions = last_preempt;
    res_out->aging_forced_lo_grants = last_aging;
    res_out->max_lo_starvation_gap = last_starv;
    res_out->ring_overflows = last_rover;
    res_out->quantum_widens = last_actrl.quantum_widens;
    res_out->quantum_snaps = last_actrl.quantum_snaps;
    res_out->dropped_inserts = dropped;
    res_out->grow_count = grows;
    res_out->shrink_count = shrinks;
    res_out->max_probe_steps = max_probes;
    res_out->max_chain_steps = last_sl.max_chain_steps;
    res_out->peak_active_readers = last_sl.peak_active_readers;
    res_out->ebr_max_heads_per_tick = last_ectrl.ebr_max_heads_per_tick;
    res_out->last_effective_gc_interval = last_ectrl.last_effective_gc_interval;

    res_out->total_probes = tot_probes;
    res_out->kv_ops_exec = kv_ops;
    res_out->total_committed_ops = last_commit_seq;
    res_out->peek_checks = last_sctrl.peek_checks;
    res_out->interrupt_preemptions = last_sctrl.interrupt_preemptions;
    res_out->tx_deferred_interrupts = last_sctrl.tx_deferred_interrupts;
    res_out->live_version_nodes_end = last_sl.live_version_nodes;
    res_out->peak_version_nodes = last_sl.peak_version_nodes;
    res_out->total_nodes_allocated = last_sl.total_nodes_allocated;
    res_out->total_nodes_reclaimed = last_sl.total_nodes_reclaimed;
    res_out->ebr_runs = last_sl.ebr_runs;
    res_out->ebr_incremental_ticks = last_ectrl.ebr_incremental_ticks;
    res_out->ebr_full_sweeps_completed = last_ectrl.ebr_full_sweeps_completed;
    res_out->ebr_heads_scanned_total = last_ectrl.ebr_heads_scanned_total;
    res_out->fastpath_writes = last_sl.fastpath_writes;
    res_out->mvcc_logged_writes = last_sl.mvcc_logged_writes;
    res_out->slab_overflows = last_sl.slab_overflows;
    res_out->snapshots_taken = last_sl.snapshots_taken;
    res_out->snapshot_reads = last_sl.snapshot_reads;
    res_out->total_chain_steps = last_sl.total_chain_steps;

    res_out->hi_first_wakeup_us = med_vec(all_hi_fw);
    res_out->hi_p50_us = med_vec(all_hi_p50);
    res_out->hi_p95_us = med_vec(all_hi_p95);
    res_out->hi_p99_us = med_vec(all_hi_p99);
    res_out->hi_max_us = med_vec(all_hi_max);
    res_out->lo_p50_us = med_vec(all_lo_p50);
    res_out->lo_p99_us = med_vec(all_lo_p99);
    res_out->lo_max_us = med_vec(all_lo_max);
    res_out->total_exec_p50_us = exec_p50;
    res_out->total_exec_p95_us = exec_p95;
    res_out->total_exec_p99_us = exec_p99;
    res_out->snap_begin_us = med_vec(trial_snap_begin_us);
    res_out->snap_read_us = med_vec(trial_snap_read_us);
    res_out->throughput_mops = (exec_p50 > 0.0) ? (total_work / exec_p50) : 0.0;

    const char *bname = "SCALAR";
    if (simd_mode == GNO_V92_SIMD_SWAR64) {
        bname = "SWAR64";
    } else if (simd_mode != GNO_V92_SIMD_SCALAR) {
#if defined(__SSE2__)
        bname = "SSE2_128";
#else
        bname = "SWAR64";
#endif
    }
    snprintf(res_out->simd_backend_name, sizeof(res_out->simd_backend_name), "%s", bname);
    return 0;
}

} /* extern "C" */
