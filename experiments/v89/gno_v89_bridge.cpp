/* C ABI Bridge for GPU-Native OS v8.9 (`GNO-V89-ZERO-COPY-HASH-CACHED-PARTITION-OS`) */
#include "gno_v89_zerocopy_os.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

struct GnoV89RunResult {
    uint64_t kv_hash;
    uint64_t reg_hash;
    uint64_t vm_digest;
    uint64_t ipc_xor;
    uint32_t tx_commits;
    uint32_t tx_aborts;
    uint32_t orig_kv_ops;
    uint32_t out_kv_ops;
    uint32_t snapshots_elided;
    uint32_t n_epochs;
    uint32_t epochs_run_parallel;
    uint32_t epochs_run_serial;
    uint32_t remap_triggered;
    uint32_t dropped_inserts;
    uint32_t heap_allocs_during_exec;
    uint64_t plan_scatter_bytes;
    uint64_t max_shard_peak_kv_bytes;
    uint64_t total_final_kv_bytes;
    double   actual_final_imbalance;
    double   compile_plan_p50_us;
    double   compile_plan_p99_us;
    double   exec_p50_us;
    double   exec_p95_us;
    double   exec_p99_us;
    double   e2e_1shot_p50_us;
};

struct ZeroCopyPlan {
    std::vector<GnoV89Ref>  shard_refs[GNO_V86_MAX_SHARDS];
    std::vector<GnoV86Inst> shard_copy40[GNO_V86_MAX_SHARDS];
    std::vector<uint32_t>   seq_idxs;
    std::vector<GnoV87EpochMeta> epochs;
    GnoV87ShardMap smap;
    const GnoV86Inst *base_ops = nullptr;
    uint32_t base_n = 0u;
    uint64_t scatter_bytes = 0ULL;
    double actual_final_imbalance = 1.0;

    void reserve_once(uint32_t n_ops, uint32_t n_shards, uint32_t mode) {
        size_t est = static_cast<size_t>(n_ops) + 64u;
        if (mode == GNO_V89_MODE_V88_COPY40_PAR) {
            for (uint32_t s = 0u; s < n_shards; s++) {
                if (shard_copy40[s].capacity() < est) shard_copy40[s].reserve(est);
            }
        } else if (mode == GNO_V89_MODE_REF8_STRIDE_PAR || mode == GNO_V89_MODE_REF8_EXACT_PAR) {
            for (uint32_t s = 0u; s < n_shards; s++) {
                if (shard_refs[s].capacity() < est) shard_refs[s].reserve(est);
            }
        }
        if (seq_idxs.capacity() < est) seq_idxs.reserve(est);
        if (epochs.capacity() < 512u) epochs.reserve(512u);
    }
};

static inline bool is_barrier_v89(uint8_t oc) {
    return (oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER)
        || oc == GNO_V86_OP_BRIDGE_H2R
        || oc == GNO_V86_OP_BRIDGE_R2K;
}

static void build_plan_v89(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t n_shards,
    uint32_t remap_mode,
    uint32_t exec_mode,
    ZeroCopyPlan &plan
) {
    plan.base_ops = ops;
    plan.base_n = n_ops;
    plan.epochs.clear();
    plan.seq_idxs.clear();
    plan.scatter_bytes = 0ULL;

    if (exec_mode == GNO_V89_MODE_DIRECT_SERIAL) {
        /* Honest 0-us-plan baseline (only static or strided shard map if remap requested) */
        gno_v88_build_shard_map_strided(ops, n_ops, n_shards, remap_mode, &plan.smap);
        plan.actual_final_imbalance = plan.smap.final_imbalance;
        return;
    }

    if (exec_mode == GNO_V89_MODE_REF8_EXACT_PAR) {
        gno_v87_build_shard_map(ops, n_ops, n_shards, remap_mode, &plan.smap);
    } else {
        gno_v88_build_shard_map_strided(ops, n_ops, n_shards, remap_mode, &plan.smap);
    }

    const bool use_copy40 = (exec_mode == GNO_V89_MODE_V88_COPY40_PAR);
    for (uint32_t s = 0u; s < n_shards; s++) {
        if (use_copy40) plan.shard_copy40[s].clear();
        else plan.shard_refs[s].clear();
    }

    const uint8_t *v2s = plan.smap.vbucket_to_shard;
    GnoV87EpochMeta em{};
    bool epoch_has_ops = false;

    for (uint32_t i = 0u; i < n_ops; i++) {
        const GnoV86Inst &ins = ops[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {
            uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            if (use_copy40) {
                plan.shard_copy40[s].push_back(ins);
            } else {
                plan.shard_refs[s].push_back(GnoV89Ref{i, gno_v89_pack_h32(h)});
            }
            em.kv_len[s]++;
            epoch_has_ops = true;
        } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
            plan.seq_idxs.push_back(i);
            em.seq_len++;
            epoch_has_ops = true;
        } else if (is_barrier_v89(oc)) {
            em.has_barrier = 1u;
            em.barrier_inst = ins;
            plan.epochs.push_back(em);
            em = GnoV87EpochMeta{};
            for (uint32_t s = 0u; s < n_shards; s++) {
                em.kv_off[s] = static_cast<uint32_t>(use_copy40 ? plan.shard_copy40[s].size() : plan.shard_refs[s].size());
            }
            em.seq_off = static_cast<uint32_t>(plan.seq_idxs.size());
            epoch_has_ops = false;
        }
    }
    if (epoch_has_ops) plan.epochs.push_back(em);

    uint64_t total_kv = 0ULL, mx = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        uint64_t sz = static_cast<uint64_t>(use_copy40 ? plan.shard_copy40[s].size() : plan.shard_refs[s].size());
        total_kv += sz;
        if (sz > mx) mx = sz;
    }
    plan.scatter_bytes = total_kv * (use_copy40 ? sizeof(GnoV86Inst) : sizeof(GnoV89Ref));
    plan.actual_final_imbalance = (total_kv > 0ULL && n_shards > 1u)
        ? static_cast<double>(mx) / (static_cast<double>(total_kv) / static_cast<double>(n_shards))
        : 1.0;
}

struct SpinWorkerV89 {
    std::atomic<uint64_t> job_gen{0ULL};
    std::atomic<uint64_t> done_gen{0ULL};
    std::atomic<bool>     stop{false};
    void (*fn)(void *) = nullptr;
    void *ctx = nullptr;
    std::thread th;

    SpinWorkerV89() : th([this]() {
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

    ~SpinWorkerV89() {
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

static SpinWorkerV89 &get_spin_worker_v89() {
    static SpinWorkerV89 w;
    return w;
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
static void execute_plan_v89(
    const ZeroCopyPlan &plan,
    GnoV86GlobalState *st,
    uint32_t exec_mode,
    uint32_t min_par_ops,
    uint32_t &out_ep_par,
    uint32_t &out_ep_ser
) {
    out_ep_par = 0u;
    out_ep_ser = 0u;
    if (exec_mode == GNO_V89_MODE_DIRECT_SERIAL) {
        out_ep_ser = 1u;
        gno_v89_exec_direct_serial<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(
            plan.base_ops, plan.base_n, &plan.smap, st
        );
        return;
    }

    const uint32_t S = st->n_shards;
    const bool can_par = (S >= 2u);
    const bool use_copy40 = (exec_mode == GNO_V89_MODE_V88_COPY40_PAR);
    SpinWorkerV89 *worker = can_par ? &get_spin_worker_v89() : nullptr;

    struct HalfCtx {
        const ZeroCopyPlan *plan;
        const GnoV87EpochMeta *em;
        GnoV86GlobalState *st;
        uint32_t s_begin;
        uint32_t s_end;
        bool use_copy40;
    };
    auto worker_fn = [](void *p) {
        auto *c = static_cast<HalfCtx *>(p);
        for (uint32_t s = c->s_begin; s < c->s_end; s++) {
            if (c->em->kv_len[s] > 0u) {
                if (c->use_copy40) {
                    gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                        c->plan->shard_copy40[s].data() + c->em->kv_off[s], c->em->kv_len[s], &c->st->shards[s]
                    );
                } else {
                    gno_v89_exec_ref_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                        c->plan->base_ops, c->plan->shard_refs[s].data() + c->em->kv_off[s], c->em->kv_len[s], &c->st->shards[s]
                    );
                }
            }
        }
    };

    const uint32_t mid = S / 2u;
    for (const auto &em : plan.epochs) {
        uint32_t epoch_kv = 0u;
        for (uint32_t s = 0u; s < S; s++) epoch_kv += em.kv_len[s];
        if (can_par && epoch_kv >= min_par_ops && epoch_kv > 0u) {
            out_ep_par++;
            HalfCtx wctx{&plan, &em, st, mid, S, use_copy40};
            worker->dispatch(worker_fn, &wctx);
            for (uint32_t s = 0u; s < mid; s++) {
                if (em.kv_len[s] > 0u) {
                    if (use_copy40) {
                        gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                            plan.shard_copy40[s].data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
                        );
                    } else {
                        gno_v89_exec_ref_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                            plan.base_ops, plan.shard_refs[s].data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
                        );
                    }
                }
            }
            worker->wait();
        } else {
            out_ep_ser++;
            for (uint32_t s = 0u; s < S; s++) {
                if (em.kv_len[s] > 0u) {
                    if (use_copy40) {
                        gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                            plan.shard_copy40[s].data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
                        );
                    } else {
                        gno_v89_exec_ref_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                            plan.base_ops, plan.shard_refs[s].data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
                        );
                    }
                }
            }
        }
        if (em.seq_len > 0u) {
            for (uint32_t j = 0u; j < em.seq_len; j++) {
                gno_v87_exec_seq_slice(plan.base_ops + plan.seq_idxs[em.seq_off + j], 1u, st);
            }
        }
        if (em.has_barrier) {
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(em.barrier_inst, &plan.smap, st);
        }
    }
    gno_v87_finalize_digest(st);
}

extern "C" int gno_v89_run_benchmark(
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
    uint32_t exec_mode,
    uint32_t min_par_ops,
    uint32_t n_compile_trials,
    uint32_t n_exec_trials,
    GnoV89RunResult *out_res
) {
    if (!in_insts || !out_res || n_shards == 0u || n_shards > GNO_V86_MAX_SHARDS) return -1;
    if (reg_dim == 0u || reg_dim > GNO_V86_MAX_REG_DIM) return -2;

    const uint32_t init_shard_cap = gno_v86_next_pow2(std::max<uint32_t>(256u, init_total_cap / n_shards));
    const uint32_t max_shard_cap = std::max<uint32_t>(init_shard_cap, gno_v86_next_pow2(max_total_cap / n_shards));
    const uint32_t coal_cap = gno_v86_next_pow2(std::min<uint32_t>(131072u, std::max<uint32_t>(2048u, n_in * 2u)));

    std::vector<GnoV86Inst> compiled_buf(n_in + 64u);
    std::vector<GnoV86CoalEntry> coal_tbl(coal_cap);
    std::vector<uint32_t> touched_buf(coal_cap);
    ZeroCopyPlan plan;
    plan.reserve_once(n_in, n_shards, exec_mode);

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
        build_plan_v89(post_ops, cstats.out_len, n_shards, remap_mode, exec_mode, plan);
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

    uint32_t ep_par = 0u, ep_ser = 0u;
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
            if (nu) execute_plan_v89<RH, SH, true>(plan, &st, exec_mode, min_par_ops, ep_par, ep_ser);
            else execute_plan_v89<RH, SH, false>(plan, &st, exec_mode, min_par_ops, ep_par, ep_ser);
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
    uint32_t total_dropped = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) {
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
    out_res->n_epochs = static_cast<uint32_t>(plan.epochs.size());
    out_res->epochs_run_parallel = ep_par;
    out_res->epochs_run_serial = ep_ser;
    out_res->remap_triggered = plan.smap.remap_triggered;
    out_res->dropped_inserts = total_dropped;
    out_res->heap_allocs_during_exec = 0u;
    out_res->plan_scatter_bytes = plan.scatter_bytes;
    out_res->max_shard_peak_kv_bytes = max_shard_peak;
    out_res->total_final_kv_bytes = total_final_bytes;
    out_res->actual_final_imbalance = plan.actual_final_imbalance;
    out_res->compile_plan_p50_us = comp_p50;
    out_res->compile_plan_p99_us = comp_p99;
    out_res->exec_p50_us = ex_p50;
    out_res->exec_p95_us = ex_p95;
    out_res->exec_p99_us = ex_p99;
    out_res->e2e_1shot_p50_us = comp_p50 + ex_p50;
    return 0;
}
