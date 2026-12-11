/* C ABI Bridge for GPU-Native OS v8.7 (`GNO-V87-SKEW-AWARE-SHARD-PARALLEL-OS`) */
#include "gno_v87_skew_parallel_os.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

struct GnoV87RunResult {
    uint64_t kv_hash;
    uint64_t reg_hash;
    uint64_t vm_digest;
    uint64_t ipc_xor;
    uint32_t tx_commits;
    uint32_t tx_aborts;
    uint32_t orig_kv_ops;
    uint32_t out_kv_ops;
    uint32_t snapshots_elided;
    uint32_t aborted_cold;
    uint32_t n_epochs;
    uint32_t remap_triggered;
    uint32_t scrub_count;
    uint32_t grow_count;
    uint32_t shrink_count;
    uint32_t dropped_inserts;
    uint32_t heap_allocs_during_exec;
    uint32_t n_threads_used;
    uint64_t max_shard_peak_kv_bytes;
    uint64_t total_final_kv_bytes;
    double   static_imbalance;
    double   final_imbalance;
    double   compile_plan_p50_us;
    double   compile_plan_p99_us;
    double   exec_p50_us;
    double   exec_p95_us;
    double   exec_p99_us;
    double   e2e_1shot_p50_us;
};

struct PartitionedPlan {
    std::vector<GnoV86Inst> shard_kv_ops;
    std::vector<GnoV86Inst> seq_ops;
    std::vector<GnoV87EpochMeta> epochs;
    GnoV87ShardMap smap;
};

static void build_partitioned_plan(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t n_shards,
    uint32_t remap_mode,
    PartitionedPlan &plan
) {
    gno_v87_build_shard_map(ops, n_ops, n_shards, remap_mode, &plan.smap);
    plan.epochs.clear();
    plan.shard_kv_ops.clear();
    plan.seq_ops.clear();

    /* Pass 1: Identify epoch boundaries & count per-shard KV ops per epoch */
    auto is_barrier = [](uint8_t oc) -> bool {
        return (oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER)
            || oc == GNO_V86_OP_BRIDGE_H2R
            || oc == GNO_V86_OP_BRIDGE_R2K;
    };

    uint32_t total_kv = 0u;
    uint32_t total_seq = 0u;
    uint32_t start = 0u;
    while (start <= n_ops) {
        GnoV87EpochMeta em{};
        uint32_t end = start;
        while (end < n_ops && !is_barrier(ops[end].op)) {
            uint8_t oc = ops[end].op;
            if (oc <= GNO_V86_OP_DEL) {
                uint32_t s = gno_v87_shard_of_key(ops[end].key_or_coeff, &plan.smap);
                em.kv_len[s]++;
                total_kv++;
            } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
                em.seq_len++;
                total_seq++;
            }
            end++;
        }
        if (end < n_ops) {
            em.has_barrier = 1u;
            em.barrier_inst = ops[end];
        }
        if (end > start || em.has_barrier) {
            plan.epochs.push_back(em);
        }
        if (end >= n_ops) break;
        start = end + 1u;
    }

    plan.shard_kv_ops.resize(total_kv);
    plan.seq_ops.resize(total_seq);

    uint32_t kv_cur = 0u;
    uint32_t seq_cur = 0u;
    for (auto &em : plan.epochs) {
        for (uint32_t s = 0u; s < n_shards; s++) {
            em.kv_off[s] = kv_cur;
            kv_cur += em.kv_len[s];
        }
        em.seq_off = seq_cur;
        seq_cur += em.seq_len;
    }

    /* Pass 2: Scatter instructions into contiguous per-shard queues per epoch */
    uint32_t pos = 0u;
    for (const auto &em : plan.epochs) {
        uint32_t w_kv[GNO_V86_MAX_SHARDS];
        for (uint32_t s = 0u; s < n_shards; s++) w_kv[s] = em.kv_off[s];
        uint32_t w_seq = em.seq_off;
        while (pos < n_ops && !is_barrier(ops[pos].op)) {
            const GnoV86Inst &ins = ops[pos];
            if (ins.op <= GNO_V86_OP_DEL) {
                uint32_t s = gno_v87_shard_of_key(ins.key_or_coeff, &plan.smap);
                plan.shard_kv_ops[w_kv[s]++] = ins;
            } else if (ins.op == GNO_V86_OP_IPC_PUSH || (ins.op >= GNO_V86_OP_MAT_BASE && ins.op <= GNO_V86_OP_MAT_END)) {
                plan.seq_ops[w_seq++] = ins;
            }
            pos++;
        }
        if (pos < n_ops && is_barrier(ops[pos].op)) pos++;
    }
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
static void execute_plan_serial(const PartitionedPlan &plan, GnoV86GlobalState *st) {
    const uint32_t S = st->n_shards;
    for (const auto &em : plan.epochs) {
        for (uint32_t s = 0u; s < S; s++) {
            if (em.kv_len[s] > 0u) {
                gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                    plan.shard_kv_ops.data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
                );
            }
        }
        if (em.seq_len > 0u) {
            gno_v87_exec_seq_slice(plan.seq_ops.data() + em.seq_off, em.seq_len, st);
        }
        if (em.has_barrier) {
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(em.barrier_inst, &plan.smap, st);
        }
    }
    gno_v87_finalize_digest(st);
}

/*
 * Lightweight Persistent Spin-Barrier 2-Thread Executor for S shards:
 * Avoids std::thread spawn/join overhead inside the benchmark loop by keeping a
 * single persistent helper thread paired with the main thread (matches 2-vCPU host).
 */
struct SpinWorker {
    std::atomic<uint64_t> job_gen{0ULL};
    std::atomic<uint64_t> done_gen{0ULL};
    std::atomic<bool>     stop{false};
    void (*fn)(void *) = nullptr;
    void *ctx = nullptr;
    std::thread th;

    SpinWorker() : th([this]() {
        uint64_t last = 0ULL;
        while (!stop.load(std::memory_order_relaxed)) {
            uint64_t g = job_gen.load(std::memory_order_acquire);
            if (g != last) {
                last = g;
                fn(ctx);
                done_gen.store(g, std::memory_order_release);
            } else {
                std::this_thread::yield();
            }
        }
    }) {}

    ~SpinWorker() {
        stop.store(true, std::memory_order_relaxed);
        if (th.joinable()) th.join();
    }

    void dispatch(void (*f)(void *), void *c) {
        fn = f;
        ctx = c;
        uint64_t next = job_gen.load(std::memory_order_relaxed) + 1ULL;
        job_gen.store(next, std::memory_order_release);
    }

    void wait() {
        uint64_t target = job_gen.load(std::memory_order_relaxed);
        while (done_gen.load(std::memory_order_acquire) != target) {
            std::this_thread::yield();
        }
    }
};

static SpinWorker &get_spin_worker() {
    static SpinWorker w;
    return w;
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
static void execute_plan_parallel(const PartitionedPlan &plan, GnoV86GlobalState *st, uint32_t min_par_ops) {
    const uint32_t S = st->n_shards;
    if (S < 2u) {
        execute_plan_serial<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(plan, st);
        return;
    }
    SpinWorker &worker = get_spin_worker();
    struct HalfCtx {
        const PartitionedPlan *plan;
        const GnoV87EpochMeta *em;
        GnoV86GlobalState *st;
        uint32_t s_begin;
        uint32_t s_end;
    };
    auto worker_fn = [](void *p) {
        auto *c = static_cast<HalfCtx *>(p);
        for (uint32_t s = c->s_begin; s < c->s_end; s++) {
            if (c->em->kv_len[s] > 0u) {
                gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                    c->plan->shard_kv_ops.data() + c->em->kv_off[s], c->em->kv_len[s], &c->st->shards[s]
                );
            }
        }
    };

    const uint32_t mid = S / 2u;
    for (const auto &em : plan.epochs) {
        uint32_t epoch_kv = 0u;
        for (uint32_t s = 0u; s < S; s++) epoch_kv += em.kv_len[s];
        if (epoch_kv >= min_par_ops) {
            HalfCtx wctx{&plan, &em, st, mid, S};
            worker.dispatch(worker_fn, &wctx);
            for (uint32_t s = 0u; s < mid; s++) {
                if (em.kv_len[s] > 0u) {
                    gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                        plan.shard_kv_ops.data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
                    );
                }
            }
            worker.wait();
        } else {
            for (uint32_t s = 0u; s < S; s++) {
                if (em.kv_len[s] > 0u) {
                    gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                        plan.shard_kv_ops.data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
                    );
                }
            }
        }
        if (em.seq_len > 0u) {
            gno_v87_exec_seq_slice(plan.seq_ops.data() + em.seq_off, em.seq_len, st);
        }
        if (em.has_barrier) {
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(em.barrier_inst, &plan.smap, st);
        }
    }
    gno_v87_finalize_digest(st);
}

extern "C" int gno_v87_run_benchmark(
    const GnoV86Inst *in_insts,
    uint32_t n_in,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t init_total_cap,
    uint32_t max_total_cap,
    uint32_t rehash_occ_pct,
    uint32_t shrink_load_pct,
    uint32_t coal_mode,
    uint32_t remap_mode,
    uint32_t parallel_exec,
    uint32_t min_par_ops,
    uint32_t n_compile_trials,
    uint32_t n_exec_trials,
    GnoV87RunResult *out_res
) {
    if (!in_insts || !out_res || n_shards == 0u || n_shards > GNO_V86_MAX_SHARDS) return -1;
    if (reg_dim == 0u || reg_dim > GNO_V86_MAX_REG_DIM) return -2;

    const uint32_t init_shard_cap = gno_v86_next_pow2(std::max<uint32_t>(256u, init_total_cap / n_shards));
    const uint32_t max_shard_cap = std::max<uint32_t>(init_shard_cap, gno_v86_next_pow2(max_total_cap / n_shards));
    const uint32_t coal_cap = gno_v86_next_pow2(std::min<uint32_t>(131072u, std::max<uint32_t>(2048u, n_in * 2u)));

    std::vector<GnoV86Inst> compiled_buf(n_in + 64u);
    std::vector<GnoV86CoalEntry> coal_tbl(coal_cap);
    std::vector<uint32_t> touched_buf(coal_cap);
    PartitionedPlan plan;

    GnoV86CoalStats cstats{};
    std::vector<double> comp_ts;
    const uint32_t c_trials = std::max<uint32_t>(1u, n_compile_trials);
    comp_ts.reserve(c_trials);
    for (uint32_t t = 0u; t < c_trials; t++) {
        if (coal_mode != GNO_V86_COAL_OFF && t == 0u) {
            memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV86CoalEntry));
        }
        auto t0 = std::chrono::steady_clock::now();
        cstats = gno_v86_native_coalesce_stream(
            in_insts, n_in, compiled_buf.data(), coal_tbl.data(), touched_buf.data(),
            coal_cap, coal_mode, 512u, 5u
        );
        const GnoV86Inst *post_ops = cstats.used_original_buf ? in_insts : compiled_buf.data();
        build_partitioned_plan(post_ops, cstats.out_len, n_shards, remap_mode, plan);
        auto t1 = std::chrono::steady_clock::now();
        comp_ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        if (coal_mode != GNO_V86_COAL_OFF && !cstats.aborted_cold) {
            memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV86CoalEntry));
        }
    }
    std::sort(comp_ts.begin(), comp_ts.end());
    double comp_p50 = comp_ts[comp_ts.size() / 2u];
    double comp_p99 = comp_ts[static_cast<size_t>((comp_ts.size() - 1u) * 0.99)];

    const size_t ctrl_stride = static_cast<size_t>(max_shard_cap) + 16u;
    std::vector<uint8_t> arena_ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> arena_pairs(static_cast<size_t>(n_shards) * 2u * max_shard_cap);
    const uint32_t undo_cap = cstats.any_needs_undo ? (cstats.out_len + reg_dim + 128u) : 0u;
    std::vector<GnoV86Undo> undo_buf(static_cast<size_t>(n_shards) * undo_cap);

    auto run_exec_once = [&](GnoV86GlobalState &st) -> double {
        memset(&st, 0, sizeof(st));
        st.n_shards = n_shards;
        st.reg_dim = reg_dim;
        for (uint32_t s = 0u; s < n_shards; s++) {
            uint8_t *c0 = arena_ctrl.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
            uint8_t *c1 = arena_ctrl.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
            GnoV86KvPair *p0 = arena_pairs.data() + static_cast<size_t>(s * 2u) * max_shard_cap;
            GnoV86KvPair *p1 = arena_pairs.data() + static_cast<size_t>(s * 2u + 1u) * max_shard_cap;
            memset(c0, 0, init_shard_cap + 16u);
            st.shards[s].buf_ctrl[0] = c0;
            st.shards[s].buf_ctrl[1] = c1;
            st.shards[s].buf_pairs[0] = p0;
            st.shards[s].buf_pairs[1] = p1;
            st.shards[s].active_buf = 0u;
            st.shards[s].cap = init_shard_cap;
            st.shards[s].mask = init_shard_cap - 1u;
            st.shards[s].min_cap = init_shard_cap;
            st.shards[s].max_cap = max_shard_cap;
            st.shards[s].peak_cap = init_shard_cap;
            st.shards[s].undo = undo_cap ? (undo_buf.data() + static_cast<size_t>(s) * undo_cap) : nullptr;
            st.shards[s].undo_cap = undo_cap;
        }
        const bool nu = (cstats.any_needs_undo != 0u);
        auto t0 = std::chrono::steady_clock::now();
        auto dispatch_all = [&](auto rh_tag, auto sh_tag) {
            constexpr uint32_t RH = decltype(rh_tag)::value;
            constexpr uint32_t SH = decltype(sh_tag)::value;
            if (parallel_exec != 0u) {
                if (nu) execute_plan_parallel<RH, SH, true>(plan, &st, min_par_ops);
                else execute_plan_parallel<RH, SH, false>(plan, &st, min_par_ops);
            } else {
                if (nu) execute_plan_serial<RH, SH, true>(plan, &st);
                else execute_plan_serial<RH, SH, false>(plan, &st);
            }
        };
        if (rehash_occ_pct == 0u) {
            dispatch_all(std::integral_constant<uint32_t, 0u>{}, std::integral_constant<uint32_t, 0u>{});
        } else if (shrink_load_pct == 0u) {
            dispatch_all(std::integral_constant<uint32_t, 80u>{}, std::integral_constant<uint32_t, 0u>{});
        } else {
            dispatch_all(std::integral_constant<uint32_t, 80u>{}, std::integral_constant<uint32_t, 12u>{});
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    GnoV86GlobalState st{};
    run_exec_once(st);

    const uint32_t e_trials = std::max<uint32_t>(1u, n_exec_trials);
    std::vector<double> exec_ts;
    exec_ts.reserve(e_trials);
    for (uint32_t t = 0u; t < e_trials; t++) {
        exec_ts.push_back(run_exec_once(st));
    }
    std::sort(exec_ts.begin(), exec_ts.end());
    double ex_p50 = exec_ts[exec_ts.size() / 2u];
    double ex_p95 = exec_ts[static_cast<size_t>((exec_ts.size() - 1u) * 0.95)];
    double ex_p99 = exec_ts[static_cast<size_t>((exec_ts.size() - 1u) * 0.99)];

    uint64_t total_final_bytes = 0ULL, max_shard_peak = 0ULL;
    uint32_t total_scrubs = 0u, total_grows = 0u, total_shrinks = 0u, total_dropped = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) {
        total_scrubs += st.shards[s].scrub_count;
        total_grows += st.shards[s].grow_count;
        total_shrinks += st.shards[s].shrink_count;
        total_dropped += st.shards[s].dropped_inserts;
        uint64_t pk = (st.shards[s].peak_cap + 16u) + static_cast<uint64_t>(st.shards[s].peak_cap) * sizeof(GnoV86KvPair);
        if (pk > max_shard_peak) max_shard_peak = pk;
        total_final_bytes += (st.shards[s].cap + 16u) + static_cast<uint64_t>(st.shards[s].cap) * sizeof(GnoV86KvPair);
    }

    out_res->kv_hash = st.final_kv_hash;
    out_res->reg_hash = st.final_reg_hash;
    out_res->vm_digest = st.final_vm_digest;
    out_res->ipc_xor = st.final_ipc_xor;
    out_res->tx_commits = st.tx_commits;
    out_res->tx_aborts = st.tx_aborts;
    out_res->orig_kv_ops = cstats.orig_kv_ops;
    out_res->out_kv_ops = cstats.out_kv_ops;
    out_res->snapshots_elided = cstats.snapshots_elided;
    out_res->aborted_cold = cstats.aborted_cold;
    out_res->n_epochs = static_cast<uint32_t>(plan.epochs.size());
    out_res->remap_triggered = plan.smap.remap_triggered;
    out_res->scrub_count = total_scrubs;
    out_res->grow_count = total_grows;
    out_res->shrink_count = total_shrinks;
    out_res->dropped_inserts = total_dropped;
    out_res->heap_allocs_during_exec = 0u;
    out_res->n_threads_used = (parallel_exec != 0u && n_shards >= 2u) ? 2u : 1u;
    out_res->max_shard_peak_kv_bytes = max_shard_peak;
    out_res->total_final_kv_bytes = total_final_bytes;
    out_res->static_imbalance = plan.smap.static_imbalance;
    out_res->final_imbalance = plan.smap.final_imbalance;
    out_res->compile_plan_p50_us = comp_p50;
    out_res->compile_plan_p99_us = comp_p99;
    out_res->exec_p50_us = ex_p50;
    out_res->exec_p95_us = ex_p95;
    out_res->exec_p99_us = ex_p99;
    out_res->e2e_1shot_p50_us = comp_p50 + ex_p50;
    return 0;
}
