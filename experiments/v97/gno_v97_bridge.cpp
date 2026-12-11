/* C ABI Bridge for GPU-Native OS v9.7 (`GNO-V97-ADAPTIVE-QOS-FUSED-OS`) */
#include "gno_v97_adaptive_qos_fused_os.cuh"

#include <algorithm>
#include <chrono>
#if defined(__linux__)
#include <time.h>
#define GNO_V97_HAS_THREAD_CPUTIME 1
#else
#define GNO_V97_HAS_THREAD_CPUTIME 0
#endif
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && \
    (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>
#define GNO_V97_HAS_MALLINFO2 1
#else
#define GNO_V97_HAS_MALLINFO2 0
#endif

struct GnoV97RunResult {
    uint64_t kv_hash;
    uint64_t reg_hash;
    uint64_t vm_digest;
    uint64_t ipc_xor;
    uint32_t tx_commits;
    uint32_t tx_aborts;
    uint32_t sched_policy;
    uint32_t q_min;
    uint32_t q_max;
    uint32_t idle_cooldown;
    uint32_t aging_limit;
    uint32_t enable_coalesce;
    uint32_t simd_mode_used;
    uint32_t hi_tasks_completed;
    uint32_t lo_tasks_completed;
    uint32_t hi_dispatches;
    uint32_t lo_dispatches;
    uint32_t total_quanta;
    uint32_t preemptions;
    uint32_t aging_forced_lo_grants;
    uint32_t max_lo_starvation_gap;
    uint32_t ring_overflows;
    uint32_t heap_allocs_during_exec;
    uint32_t quantum_widens;
    uint32_t quantum_snaps;
    uint32_t min_quantum_used;
    uint32_t max_quantum_used;
    uint32_t coalesce_windows_scanned;
    uint32_t coalesce_windows_hit;
    uint32_t dropped_inserts;
    uint32_t grow_count;
    uint32_t shrink_count;
    uint32_t max_probe_steps;
    uint32_t pad0;
    uint64_t total_probes;
    uint64_t kv_ops_exec;
    uint64_t total_committed_ops;
    uint64_t coalesce_ops_in;
    uint64_t coalesce_ops_out;
    uint64_t coalesce_ops_saved;
    double   avg_lo_quantum_ops;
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
    double   throughput_mops;
    char     simd_backend_name[16];
};

static double gno_v97_percentile_sorted(const double *vals, uint32_t n, double q) {
    if (n == 0u) return 0.0;
    if (n == 1u) return vals[0];
    const double idx = q * static_cast<double>(n - 1u);
    const uint32_t lo = static_cast<uint32_t>(idx);
    const uint32_t hi = (lo + 1u < n) ? (lo + 1u) : lo;
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE>
static void gno_v97_exec_persistent_host(
    const GnoV86Inst *all_ops,
    const GnoV96TaskSpec *tasks,
    uint32_t n_tasks,
    uint32_t sched_policy,
    uint32_t q_min,
    uint32_t q_max,
    uint32_t idle_cooldown,
    uint32_t aging_limit,
    uint32_t enable_coalesce,
    uint32_t lo_has_tx,
    const GnoV87ShardMap *smap,
    GnoV96WorkQueue *q,
    GnoV97AdaptiveCtrl *ctrl,
    GnoV97MicroCoalTbl *micro_tbl,
    GnoV86GlobalState *st,
    GnoV86Inst *out_committed_trace,
    double *hi_lat_buf,
    uint32_t *hi_lat_cnt,
    double *lo_lat_buf,
    uint32_t *lo_lat_cnt,
    double *hi_first_wakeup_us_out,
    double *total_exec_us_out
) {
#if !GNO_V97_HAS_THREAD_CPUTIME
    using Clock = std::chrono::steady_clock;
#endif

    gno_v96_workqueue_init(q);
    gno_v97_ctrl_init(ctrl, q_min, q_max, idle_cooldown, enable_coalesce);
    ctrl->lo_has_tx = lo_has_tx;
    gno_v97_micro_tbl_init(micro_tbl);

    uint32_t next_arrival = 0u;
    uint32_t n_hi_done = 0u;
    uint32_t n_lo_done = 0u;
    double first_hi_lat = 0.0;

#if GNO_V97_HAS_THREAD_CPUTIME
    struct timespec ts0{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts0);
    const uint64_t t0_ns = static_cast<uint64_t>(ts0.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts0.tv_nsec);
    auto elapsed_ns = [t0_ns]() -> uint64_t {
        struct timespec ts{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
        const uint64_t now = static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
        return (now >= t0_ns) ? (now - t0_ns) : 0ULL;
    };
#else
    const auto t0 = Clock::now();
    auto elapsed_ns = [&t0]() -> uint64_t {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()
        );
    };
#endif

    auto feed_arrivals = [&](uint64_t cur_seq, uint64_t now_ns) {
        while (next_arrival < n_tasks && tasks[next_arrival].arrival_op_tick <= cur_seq) {
            const GnoV96TaskSpec &sp = tasks[next_arrival];
            GnoV96WorkItem item{};
            item.task_id = sp.task_id;
            item.tenant_id = sp.tenant_id;
            item.priority = sp.priority;
            item.op_offset = sp.op_offset;
            item.op_len = sp.op_len;
            item.cursor = 0u;
            item.arrival_ns = now_ns;
            gno_v96_workqueue_enqueue(q, item);
            next_arrival++;
        }
    };

    feed_arrivals(0ULL, 0ULL);

    while (true) {
        if (gno_v96_ring_empty(&q->hi_ring) && gno_v96_ring_empty(&q->lo_ring)) {
            if (next_arrival >= n_tasks) break;
            feed_arrivals(tasks[next_arrival].arrival_op_tick, elapsed_ns());
        }

        GnoV96DispatchDecision dec{};
        if (!gno_v97_schedule_next_quantum(q, ctrl, all_ops, sched_policy, aging_limit, &dec)) {
            break;
        }

        GnoV96WorkItem &item = dec.item;
        if (!item.started) {
            item.started = 1u;
            item.first_exec_ns = elapsed_ns();
            item.commit_seq_first = q->next_commit_seq;
        }

        const bool is_lo = (item.priority == GNO_V96_PRIO_LO);
        uint32_t pos = dec.slice_start;
        while (pos < dec.slice_end) {
            const uint32_t rem = dec.slice_end - pos;
            uint32_t step = rem;
            if (next_arrival < n_tasks) {
                const uint64_t nt = tasks[next_arrival].arrival_op_tick;
                if (nt > q->next_commit_seq) {
                    const uint64_t delta = nt - q->next_commit_seq;
                    if (delta < static_cast<uint64_t>(step)) {
                        step = static_cast<uint32_t>(delta);
                    }
                } else {
                    feed_arrivals(q->next_commit_seq, elapsed_ns());
                    continue;
                }
            }
            gno_v97_exec_subrange_fused_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                all_ops + item.op_offset + pos, step, is_lo, ctrl, micro_tbl,
                &q->next_commit_seq, smap, st, out_committed_trace
            );
            pos += step;
            if (next_arrival < n_tasks && tasks[next_arrival].arrival_op_tick <= q->next_commit_seq) {
                feed_arrivals(q->next_commit_seq, elapsed_ns());
            }
        }

        item.cursor = dec.slice_end;
        if (dec.is_preempted) {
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
                if (n_hi_done == 0u) {
                    first_hi_lat = lat_us;
                }
                hi_lat_buf[n_hi_done++] = lat_us;
            } else {
                lo_lat_buf[n_lo_done++] = lat_us;
            }
        }
    }

    gno_v87_finalize_digest(st);
    const uint64_t total_ns = elapsed_ns();

    *hi_lat_cnt = n_hi_done;
    *lo_lat_cnt = n_lo_done;
    *hi_first_wakeup_us_out = first_hi_lat;
    *total_exec_us_out = static_cast<double>(total_ns) * 1e-3;
}

static void gno_v97_dispatch_simd(
    const GnoV86Inst *all_ops,
    const GnoV96TaskSpec *tasks,
    uint32_t n_tasks,
    uint32_t sched_policy,
    uint32_t q_min,
    uint32_t q_max,
    uint32_t idle_cooldown,
    uint32_t aging_limit,
    uint32_t enable_coalesce,
    uint32_t lo_has_tx,
    uint32_t simd_mode,
    bool needs_undo,
    const GnoV87ShardMap *smap,
    GnoV96WorkQueue *q,
    GnoV97AdaptiveCtrl *ctrl,
    GnoV97MicroCoalTbl *micro_tbl,
    GnoV86GlobalState *st,
    GnoV86Inst *out_committed_trace,
    double *hi_lat_buf,
    uint32_t *hi_lat_cnt,
    double *lo_lat_buf,
    uint32_t *lo_lat_cnt,
    double *hi_first_wakeup_us_out,
    double *total_exec_us_out
) {
    if (needs_undo) {
        if (simd_mode == GNO_V92_SIMD_SCALAR) {
            gno_v97_exec_persistent_host<80u, 12u, true, GNO_V92_SIMD_SCALAR>(
                all_ops, tasks, n_tasks, sched_policy, q_min, q_max, idle_cooldown, aging_limit,
                enable_coalesce, lo_has_tx, smap, q, ctrl, micro_tbl, st, out_committed_trace,
                hi_lat_buf, hi_lat_cnt, lo_lat_buf, lo_lat_cnt, hi_first_wakeup_us_out, total_exec_us_out);
        } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
            gno_v97_exec_persistent_host<80u, 12u, true, GNO_V92_SIMD_SWAR64>(
                all_ops, tasks, n_tasks, sched_policy, q_min, q_max, idle_cooldown, aging_limit,
                enable_coalesce, lo_has_tx, smap, q, ctrl, micro_tbl, st, out_committed_trace,
                hi_lat_buf, hi_lat_cnt, lo_lat_buf, lo_lat_cnt, hi_first_wakeup_us_out, total_exec_us_out);
        } else {
            gno_v97_exec_persistent_host<80u, 12u, true, GNO_V92_SIMD_NATIVE>(
                all_ops, tasks, n_tasks, sched_policy, q_min, q_max, idle_cooldown, aging_limit,
                enable_coalesce, lo_has_tx, smap, q, ctrl, micro_tbl, st, out_committed_trace,
                hi_lat_buf, hi_lat_cnt, lo_lat_buf, lo_lat_cnt, hi_first_wakeup_us_out, total_exec_us_out);
        }
    } else {
        if (simd_mode == GNO_V92_SIMD_SCALAR) {
            gno_v97_exec_persistent_host<80u, 12u, false, GNO_V92_SIMD_SCALAR>(
                all_ops, tasks, n_tasks, sched_policy, q_min, q_max, idle_cooldown, aging_limit,
                enable_coalesce, lo_has_tx, smap, q, ctrl, micro_tbl, st, out_committed_trace,
                hi_lat_buf, hi_lat_cnt, lo_lat_buf, lo_lat_cnt, hi_first_wakeup_us_out, total_exec_us_out);
        } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
            gno_v97_exec_persistent_host<80u, 12u, false, GNO_V92_SIMD_SWAR64>(
                all_ops, tasks, n_tasks, sched_policy, q_min, q_max, idle_cooldown, aging_limit,
                enable_coalesce, lo_has_tx, smap, q, ctrl, micro_tbl, st, out_committed_trace,
                hi_lat_buf, hi_lat_cnt, lo_lat_buf, lo_lat_cnt, hi_first_wakeup_us_out, total_exec_us_out);
        } else {
            gno_v97_exec_persistent_host<80u, 12u, false, GNO_V92_SIMD_NATIVE>(
                all_ops, tasks, n_tasks, sched_policy, q_min, q_max, idle_cooldown, aging_limit,
                enable_coalesce, lo_has_tx, smap, q, ctrl, micro_tbl, st, out_committed_trace,
                hi_lat_buf, hi_lat_cnt, lo_lat_buf, lo_lat_cnt, hi_first_wakeup_us_out, total_exec_us_out);
        }
    }
}

extern "C" uint32_t gno_v97_test_adaptive_primitives(uint32_t *pass_out) {
    if (!pass_out) return 1u;
    *pass_out = 0u;

    std::vector<GnoV96WorkQueue> q_storage(1u);
    GnoV96WorkQueue *q = &q_storage[0];
    GnoV97AdaptiveCtrl ctrl{};

    /* 1. Exponential widening test: q_min=256, q_max=4096, idle_cooldown=3 */
    const uint32_t lo_len = 16384u;
    std::vector<GnoV86Inst> lo_ops(lo_len);
    for (uint32_t i = 0u; i < lo_len; i++) {
        lo_ops[i] = GnoV86Inst{static_cast<uint8_t>(GNO_V86_OP_PUT), 0u, 0u, 0u, 100u + (i & 31u), i + 1u, 0ULL};
    }

    gno_v96_workqueue_init(q);
    gno_v97_ctrl_init(&ctrl, 256u, 4096u, 3u, 1u);

    GnoV96WorkItem lo_it{};
    lo_it.task_id = 0u;
    lo_it.priority = GNO_V96_PRIO_LO;
    lo_it.op_offset = 0u;
    lo_it.op_len = lo_len;
    gno_v96_workqueue_enqueue(q, lo_it);

    const uint32_t expected_q[8] = {256u, 256u, 256u, 512u, 1024u, 2048u, 4096u, 4096u};
    for (uint32_t step = 0u; step < 8u; step++) {
        GnoV96DispatchDecision dec{};
        if (!gno_v97_schedule_next_quantum(q, &ctrl, lo_ops.data(), V97_SCHED_ADAPTIVE_QOS_FUSED, 4u, &dec)) {
            return 2u;
        }
        const uint32_t slen = dec.slice_end - dec.slice_start;
        if (slen != expected_q[step]) return 3u;
        if (dec.is_preempted) {
            dec.item.cursor = dec.slice_end;
            gno_v96_workqueue_enqueue(q, dec.item);
        }
    }
    if (ctrl.quantum_widens != 4u) return 4u;
    if (ctrl.cur_quantum != 4096u) return 5u;

    /* 2. Immediate snap-back test when HI_PRIO arrives */
    GnoV96WorkItem hi_it{};
    hi_it.task_id = 1u;
    hi_it.priority = GNO_V96_PRIO_HI;
    hi_it.op_offset = 0u;
    hi_it.op_len = 8u;
    gno_v96_workqueue_enqueue(q, hi_it);

    GnoV96DispatchDecision dec_hi{};
    if (!gno_v97_schedule_next_quantum(q, &ctrl, lo_ops.data(), V97_SCHED_ADAPTIVE_QOS_FUSED, 4u, &dec_hi)) {
        return 6u;
    }
    if (dec_hi.item.priority != GNO_V96_PRIO_HI) return 7u;
    if (ctrl.cur_quantum != 256u) return 8u;
    if (ctrl.quantum_snaps != 1u) return 9u;
    if (ctrl.hi_idle_lo_quanta != 0u) return 10u;

    /* Next LO quantum must be q_min = 256 */
    GnoV96DispatchDecision dec_lo{};
    if (!gno_v97_schedule_next_quantum(q, &ctrl, lo_ops.data(), V97_SCHED_ADAPTIVE_QOS_FUSED, 4u, &dec_lo)) {
        return 11u;
    }
    if (dec_lo.item.priority != GNO_V96_PRIO_LO) return 12u;
    if ((dec_lo.slice_end - dec_lo.slice_start) != 256u) return 13u;

    /* 3. Bounded aging anti-starvation test under V97_SCHED_ADAPTIVE_QOS_FUSED */
    gno_v96_workqueue_init(q);
    gno_v97_ctrl_init(&ctrl, 256u, 8192u, 4u, 1u);
    lo_it.cursor = 0u;
    gno_v96_workqueue_enqueue(q, lo_it);
    for (uint32_t i = 1u; i <= 10u; i++) {
        GnoV96WorkItem hi2{};
        hi2.task_id = i;
        hi2.priority = GNO_V96_PRIO_HI;
        hi2.op_offset = 0u;
        hi2.op_len = 4u;
        gno_v96_workqueue_enqueue(q, hi2);
    }
    for (uint32_t step = 0u; step < 5u; step++) {
        GnoV96DispatchDecision d{};
        if (!gno_v97_schedule_next_quantum(q, &ctrl, lo_ops.data(), V97_SCHED_ADAPTIVE_QOS_FUSED, 3u, &d)) {
            return 14u;
        }
        if (step < 3u && d.item.priority != GNO_V96_PRIO_HI) return 15u;
        if (step == 3u) {
            if (d.item.priority != GNO_V96_PRIO_LO || d.forced_by_aging != 1u) return 16u;
            if (d.is_preempted) {
                d.item.cursor = d.slice_end;
                gno_v96_workqueue_enqueue(q, d.item);
            }
        }
    }
    if (q->max_lo_starvation_gap != 3u) return 17u;

    /* 4. In-quantum hot-key coalescing bit-exact equivalence test */
    const uint32_t n_hot = 512u;
    std::vector<GnoV86Inst> hot_ops(n_hot);
    for (uint32_t i = 0u; i < n_hot; i++) {
        const uint64_t k = 500u + (i % 16u);
        if ((i & 1u) == 0u) {
            hot_ops[i] = GnoV86Inst{static_cast<uint8_t>(GNO_V86_OP_PUT), 0u, 0u, 0u, k, i * 17ULL + 3ULL, 0ULL};
        } else {
            hot_ops[i] = GnoV86Inst{static_cast<uint8_t>(GNO_V86_OP_ADD), 0u, 0u, 0u, k, i * 5ULL + 1ULL, 0ULL};
        }
    }
    GnoV90ProbeFeatures feat{};
    GnoV87ShardMap smap{};
    gno_v90_probe_and_build_map(hot_ops.data(), n_hot, 4u, GNO_V87_REMAP_LPT64, &feat, &smap);

    auto run_hot = [&](bool coal_en, uint64_t *saved_out) -> GnoV86GlobalState {
        const uint32_t sc = 256u;
        const size_t cstr = sc + 16u;
        std::vector<uint8_t> ctrl_b(4u * 2u * cstr, 0u);
        std::vector<GnoV86KvPair> pair_b(4u * 2u * sc);
        std::vector<GnoV86Undo> undo_b(4u * 1024u);
        GnoV86GlobalState st{};
        st.n_shards = 4u;
        st.reg_dim = 8u;
        for (uint32_t s = 0u; s < 4u; s++) {
            st.shards[s].buf_ctrl[0] = ctrl_b.data() + (s * 2u) * cstr;
            st.shards[s].buf_ctrl[1] = ctrl_b.data() + (s * 2u + 1u) * cstr;
            st.shards[s].buf_pairs[0] = pair_b.data() + (s * 2u) * sc;
            st.shards[s].buf_pairs[1] = pair_b.data() + (s * 2u + 1u) * sc;
            st.shards[s].cap = sc;
            st.shards[s].mask = sc - 1u;
            st.shards[s].min_cap = sc;
            st.shards[s].max_cap = sc;
            st.shards[s].peak_cap = sc;
            st.shards[s].undo = undo_b.data() + s * 1024u;
            st.shards[s].undo_cap = 1024u;
        }
        GnoV97AdaptiveCtrl c{};
        gno_v97_ctrl_init(&c, 256u, 8192u, 4u, coal_en ? 1u : 0u);
        std::vector<GnoV97MicroCoalTbl> mt(1u);
        gno_v97_micro_tbl_init(&mt[0]);
        uint64_t seq = 0ULL;
        gno_v97_exec_subrange_fused_simd<80u, 12u, false, GNO_V92_SIMD_NATIVE>(
            hot_ops.data(), n_hot, true, &c, &mt[0], &seq, &smap, &st, nullptr
        );
        gno_v87_finalize_digest(&st);
        *saved_out = c.coalesce_ops_saved;
        return st;
    };

    uint64_t saved_off = 0ULL, saved_on = 0ULL;
    auto st_off = run_hot(false, &saved_off);
    auto st_on = run_hot(true, &saved_on);
    if (st_off.final_vm_digest != st_on.final_vm_digest ||
        st_off.final_kv_hash != st_on.final_kv_hash) {
        return 18u;
    }
    if (saved_off != 0ULL || saved_on == 0ULL) return 19u;

    *pass_out = 1u;
    return 0u;
}

extern "C" int gno_v97_run_benchmark(
    const GnoV86Inst *all_ops,
    uint32_t n_ops,
    const GnoV96TaskSpec *tasks,
    uint32_t n_tasks,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t init_total_cap,
    uint32_t max_total_cap,
    uint32_t sched_policy,
    uint32_t q_min,
    uint32_t q_max,
    uint32_t idle_cooldown,
    uint32_t aging_limit,
    uint32_t enable_coalesce,
    uint32_t simd_mode,
    uint32_t n_exec_trials,
    GnoV86Inst *out_committed_trace,
    GnoV97RunResult *out
) {
    if (!all_ops || !tasks || !out) return -1;
    if (n_shards < 1u || n_shards > GNO_V86_MAX_SHARDS) return -2;
    if (reg_dim < 1u || reg_dim > GNO_V86_MAX_REG_DIM) return -3;
    if (n_tasks == 0u) return -4;

    bool stream_needs_undo = false;
    for (uint32_t i = 0u; i < n_ops; i++) {
        if (all_ops[i].op == GNO_V86_OP_CRASH_RECOVER) {
            stream_needs_undo = true;
            break;
        }
    }
    uint32_t lo_has_tx = 0u;
    for (uint32_t t = 0u; t < n_tasks && !lo_has_tx; t++) {
        if (tasks[t].priority == GNO_V96_PRIO_LO) {
            const uint32_t off = tasks[t].op_offset;
            const uint32_t end = off + tasks[t].op_len;
            for (uint32_t i = off; i < end; i++) {
                if (all_ops[i].op == GNO_V86_OP_TX_BEGIN) {
                    lo_has_tx = 1u;
                    break;
                }
            }
        }
    }

    uint32_t init_sc = init_total_cap / n_shards;
    if (init_sc < 128u) init_sc = 128u;
    uint32_t p2 = 128u;
    while (p2 < init_sc) p2 <<= 1u;
    init_sc = p2;

    uint32_t max_sc = max_total_cap / n_shards;
    if (max_sc < init_sc) max_sc = init_sc;
    uint32_t mp2 = init_sc;
    while (mp2 < max_sc) mp2 <<= 1u;
    max_sc = mp2;

    GnoV90ProbeFeatures feat{};
    GnoV87ShardMap smap{};
    gno_v90_probe_and_build_map(all_ops, n_ops, n_shards, GNO_V87_REMAP_LPT64, &feat, &smap);

    /* Pre-allocate ALL buffers prior to timed trials (zero-malloc kernel execution) */
    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = n_ops + reg_dim + 256u;
    std::vector<uint8_t> ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo(static_cast<size_t>(n_shards) * undo_cap);
    std::vector<GnoV96WorkQueue> q_storage(1u);
    std::vector<GnoV97MicroCoalTbl> micro_storage(1u);
    std::vector<double> hi_lat_buf(n_tasks + 1u, 0.0);
    std::vector<double> lo_lat_buf(n_tasks + 1u, 0.0);

    const uint32_t trials = (n_exec_trials == 0u) ? 1u : n_exec_trials;
    const bool use_warmup = (trials > 1u);
    const uint32_t total_iters = use_warmup ? (trials + 1u) : trials;

    std::vector<double> trial_total_us;
    std::vector<double> trial_hi_first;
    std::vector<double> trial_hi_p50, trial_hi_p95, trial_hi_p99, trial_hi_max;
    std::vector<double> trial_lo_p50, trial_lo_p99, trial_lo_max;
    trial_total_us.reserve(trials);
    trial_hi_first.reserve(trials);
    trial_hi_p50.reserve(trials);
    trial_hi_p95.reserve(trials);
    trial_hi_p99.reserve(trials);
    trial_hi_max.reserve(trials);
    trial_lo_p50.reserve(trials);
    trial_lo_p99.reserve(trials);
    trial_lo_max.reserve(trials);

    GnoV86GlobalState final_st{};
    GnoV96WorkQueue final_q_stats{};
    GnoV97AdaptiveCtrl final_ctrl_stats{};
    uint32_t final_hi_cnt = 0u;
    uint32_t final_lo_cnt = 0u;
    uint32_t heap_allocs = 0u;

    for (uint32_t tr = 0u; tr < total_iters; tr++) {
        GnoV86GlobalState st{};
        st.n_shards = n_shards;
        st.reg_dim = reg_dim;
        for (uint32_t s = 0u; s < n_shards; s++) {
            uint8_t *c0 = ctrl.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
            uint8_t *c1 = ctrl.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
            std::memset(c0, 0, ctrl_stride);
            std::memset(c1, 0, ctrl_stride);
            st.shards[s].buf_ctrl[0] = c0;
            st.shards[s].buf_ctrl[1] = c1;
            st.shards[s].buf_pairs[0] = pairs.data() + static_cast<size_t>(s * 2u) * max_sc;
            st.shards[s].buf_pairs[1] = pairs.data() + static_cast<size_t>(s * 2u + 1u) * max_sc;
            st.shards[s].cap = init_sc;
            st.shards[s].mask = init_sc - 1u;
            st.shards[s].min_cap = init_sc;
            st.shards[s].max_cap = max_sc;
            st.shards[s].peak_cap = init_sc;
            st.shards[s].undo = undo.data() + static_cast<size_t>(s) * undo_cap;
            st.shards[s].undo_cap = undo_cap;
        }

        GnoV86Inst *trace_ptr = (tr == 0u) ? out_committed_trace : nullptr;
        GnoV97AdaptiveCtrl cur_ctrl{};
        uint32_t hi_cnt = 0u;
        uint32_t lo_cnt = 0u;
        double first_hi_us = 0.0;
        double exec_us = 0.0;

#if GNO_V97_HAS_MALLINFO2
        const struct mallinfo2 mi_before = mallinfo2();
#endif
        gno_v97_dispatch_simd(
            all_ops, tasks, n_tasks, sched_policy, q_min, q_max, idle_cooldown, aging_limit,
            enable_coalesce, lo_has_tx, simd_mode, stream_needs_undo, &smap, &q_storage[0], &cur_ctrl,
            &micro_storage[0], &st, trace_ptr, hi_lat_buf.data(), &hi_cnt,
            lo_lat_buf.data(), &lo_cnt, &first_hi_us, &exec_us
        );
#if GNO_V97_HAS_MALLINFO2
        const struct mallinfo2 mi_after = mallinfo2();
        if (mi_after.uordblks > mi_before.uordblks) {
            heap_allocs++;
        }
#endif

        if (tr == 0u) {
            final_st = st;
            final_q_stats.next_commit_seq = q_storage[0].next_commit_seq;
            final_q_stats.hi_dispatches = q_storage[0].hi_dispatches;
            final_q_stats.lo_dispatches = q_storage[0].lo_dispatches;
            final_q_stats.total_quanta = q_storage[0].total_quanta;
            final_q_stats.preemptions = q_storage[0].preemptions;
            final_q_stats.aging_forced_lo_grants = q_storage[0].aging_forced_lo_grants;
            final_q_stats.max_lo_starvation_gap = q_storage[0].max_lo_starvation_gap;
            final_q_stats.ring_overflows = q_storage[0].ring_overflows;
            final_ctrl_stats = cur_ctrl;
            final_hi_cnt = hi_cnt;
            final_lo_cnt = lo_cnt;
        } else {
            if (st.final_vm_digest != final_st.final_vm_digest ||
                st.final_kv_hash != final_st.final_kv_hash) {
                return -5;
            }
        }

        if (!use_warmup || tr > 0u) {
            std::sort(hi_lat_buf.data(), hi_lat_buf.data() + hi_cnt);
            std::sort(lo_lat_buf.data(), lo_lat_buf.data() + lo_cnt);
            trial_total_us.push_back(exec_us);
            trial_hi_first.push_back(first_hi_us);
            trial_hi_p50.push_back(gno_v97_percentile_sorted(hi_lat_buf.data(), hi_cnt, 0.50));
            trial_hi_p95.push_back(gno_v97_percentile_sorted(hi_lat_buf.data(), hi_cnt, 0.95));
            trial_hi_p99.push_back(gno_v97_percentile_sorted(hi_lat_buf.data(), hi_cnt, 0.99));
            trial_hi_max.push_back(hi_cnt > 0u ? hi_lat_buf[hi_cnt - 1u] : 0.0);
            trial_lo_p50.push_back(gno_v97_percentile_sorted(lo_lat_buf.data(), lo_cnt, 0.50));
            trial_lo_p99.push_back(gno_v97_percentile_sorted(lo_lat_buf.data(), lo_cnt, 0.99));
            trial_lo_max.push_back(lo_cnt > 0u ? lo_lat_buf[lo_cnt - 1u] : 0.0);
        }
    }

    auto median_of = [](std::vector<double> &v) -> double {
        std::sort(v.begin(), v.end());
        return gno_v97_percentile_sorted(v.data(), static_cast<uint32_t>(v.size()), 0.50);
    };

    std::sort(trial_total_us.begin(), trial_total_us.end());
    const uint32_t n_rec = static_cast<uint32_t>(trial_total_us.size());
    const double tot_p50 = gno_v97_percentile_sorted(trial_total_us.data(), n_rec, 0.50);
    const double tot_p95 = gno_v97_percentile_sorted(trial_total_us.data(), n_rec, 0.95);
    const double tot_p99 = gno_v97_percentile_sorted(trial_total_us.data(), n_rec, 0.99);

    uint32_t dropped = 0u, grows = 0u, shrinks = 0u, max_ps = 0u;
    uint64_t tot_probes = 0ULL, tot_kv = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        dropped += final_st.shards[s].dropped_inserts;
        grows += final_st.shards[s].grow_count;
        shrinks += final_st.shards[s].shrink_count;
        if (final_st.shards[s].max_probe_steps > max_ps) max_ps = final_st.shards[s].max_probe_steps;
        tot_probes += final_st.shards[s].total_probes;
        tot_kv += final_st.shards[s].kv_ops_exec;
    }

    std::memset(out, 0, sizeof(*out));
    out->kv_hash = final_st.final_kv_hash;
    out->reg_hash = final_st.final_reg_hash;
    out->vm_digest = final_st.final_vm_digest;
    out->ipc_xor = final_st.ipc_xor;
    out->tx_commits = final_st.tx_commits;
    out->tx_aborts = final_st.tx_aborts;
    out->sched_policy = sched_policy;
    out->q_min = q_min;
    out->q_max = q_max;
    out->idle_cooldown = idle_cooldown;
    out->aging_limit = aging_limit;
    out->enable_coalesce = enable_coalesce ? 1u : 0u;
    out->simd_mode_used = simd_mode;
    out->hi_tasks_completed = final_hi_cnt;
    out->lo_tasks_completed = final_lo_cnt;
    out->hi_dispatches = final_q_stats.hi_dispatches;
    out->lo_dispatches = final_q_stats.lo_dispatches;
    out->total_quanta = final_q_stats.total_quanta;
    out->preemptions = final_q_stats.preemptions;
    out->aging_forced_lo_grants = final_q_stats.aging_forced_lo_grants;
    out->max_lo_starvation_gap = final_q_stats.max_lo_starvation_gap;
    out->ring_overflows = final_q_stats.ring_overflows;
    out->heap_allocs_during_exec = heap_allocs;
    out->quantum_widens = final_ctrl_stats.quantum_widens;
    out->quantum_snaps = final_ctrl_stats.quantum_snaps;
    out->min_quantum_used = (final_ctrl_stats.lo_quantum_count > 0u) ? final_ctrl_stats.min_quantum_used : 0u;
    out->max_quantum_used = final_ctrl_stats.max_quantum_used;
    out->coalesce_windows_scanned = final_ctrl_stats.coalesce_windows_scanned;
    out->coalesce_windows_hit = final_ctrl_stats.coalesce_windows_hit;
    out->dropped_inserts = dropped;
    out->grow_count = grows;
    out->shrink_count = shrinks;
    out->max_probe_steps = max_ps;
    out->total_probes = tot_probes;
    out->kv_ops_exec = tot_kv;
    out->total_committed_ops = final_q_stats.next_commit_seq;
    out->coalesce_ops_in = final_ctrl_stats.coalesce_ops_in;
    out->coalesce_ops_out = final_ctrl_stats.coalesce_ops_out;
    out->coalesce_ops_saved = final_ctrl_stats.coalesce_ops_saved;
    out->avg_lo_quantum_ops = (final_ctrl_stats.lo_quantum_count > 0u)
        ? (static_cast<double>(final_ctrl_stats.sum_lo_quantum_ops) /
           static_cast<double>(final_ctrl_stats.lo_quantum_count))
        : 0.0;
    out->hi_first_wakeup_us = median_of(trial_hi_first);
    out->hi_p50_us = median_of(trial_hi_p50);
    out->hi_p95_us = median_of(trial_hi_p95);
    out->hi_p99_us = median_of(trial_hi_p99);
    out->hi_max_us = median_of(trial_hi_max);
    out->lo_p50_us = median_of(trial_lo_p50);
    out->lo_p99_us = median_of(trial_lo_p99);
    out->lo_max_us = median_of(trial_lo_max);
    out->total_exec_p50_us = tot_p50;
    out->total_exec_p95_us = tot_p95;
    out->total_exec_p99_us = tot_p99;
    out->throughput_mops = (tot_p50 > 1e-6)
        ? (static_cast<double>(final_q_stats.next_commit_seq) / tot_p50)
        : 0.0;

    const char *bname = "SCALAR";
    if (simd_mode == GNO_V92_SIMD_SWAR64) {
        bname = "SWAR64";
    } else if (simd_mode == GNO_V92_SIMD_SSE2_128) {
#if defined(__SSE2__)
        bname = "SSE2_128";
#else
        bname = "SWAR64";
#endif
    }
    std::strncpy(out->simd_backend_name, bname, sizeof(out->simd_backend_name) - 1u);
    out->simd_backend_name[sizeof(out->simd_backend_name) - 1u] = '\0';
    return 0;
}
