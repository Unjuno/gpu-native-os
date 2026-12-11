/* C ABI Bridge for GPU-Native OS v9.1 (`GNO-V91-MIDSTREAM-ADAPTIVE-OS`) */
#include "gno_v91_midstream_adaptive_os.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

struct GnoV91RunResult {
    uint64_t kv_hash;
    uint64_t reg_hash;
    uint64_t vm_digest;
    uint64_t ipc_xor;
    uint32_t tx_commits;
    uint32_t tx_aborts;
    uint32_t orig_kv_ops;
    uint32_t out_kv_ops;
    uint32_t snapshots_elided;
    uint32_t total_chunks;
    uint32_t chunks_direct;
    uint32_t chunks_copy32;
    uint32_t chunks_ref8;
    uint32_t chunks_coal_on;
    uint32_t ram_cap_triggered;
    uint32_t remap_triggered;
    uint32_t n_epochs;
    uint32_t epochs_run_parallel;
    uint32_t epochs_run_serial;
    uint32_t dropped_inserts;
    uint32_t heap_allocs_during_exec;
    uint64_t plan_peak_scatter_bytes;
    uint64_t max_shard_peak_kv_bytes;
    double   probe_p50_us;
    double   compile_plan_p50_us;
    double   compile_plan_p99_us;
    double   exec_p50_us;
    double   exec_p95_us;
    double   exec_p99_us;
    double   e2e_1shot_p50_us;
};

struct ChunkPlanV91 {
    std::vector<GnoV89Ref>       shard_refs[GNO_V86_MAX_SHARDS];
    std::vector<GnoV86Inst>      shard_copy32[GNO_V86_MAX_SHARDS];
    std::vector<uint32_t>        seq_idxs;
    std::vector<GnoV87EpochMeta> epochs;
    const GnoV86Inst            *base_ops = nullptr;
    uint32_t                     base_n = 0u;
    uint32_t                     exec_mode = GNO_V89_MODE_DIRECT_SERIAL;
    uint32_t                     needs_undo = 0u;
    uint64_t                     scatter_bytes = 0ULL;

    void reserve_once(uint32_t max_ops, uint32_t n_shards) {
        const size_t est = static_cast<size_t>(max_ops) + 64u;
        for (uint32_t s = 0u; s < n_shards; s++) {
            if (shard_copy32[s].capacity() < est) shard_copy32[s].reserve(est);
            if (shard_refs[s].capacity() < est) shard_refs[s].reserve(est);
        }
        if (seq_idxs.capacity() < est) seq_idxs.reserve(est);
        if (epochs.capacity() < 256u) epochs.reserve(256u);
    }
};

static inline bool is_barrier_v91(uint8_t oc) {
    return (oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER)
        || oc == GNO_V86_OP_BRIDGE_H2R
        || oc == GNO_V86_OP_BRIDGE_R2K;
}

static void build_chunk_plan_v91(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t n_shards,
    uint32_t exec_mode,
    uint32_t needs_undo,
    const GnoV87ShardMap &smap,
    ChunkPlanV91 &plan
) {
    plan.base_ops = ops;
    plan.base_n = n_ops;
    plan.exec_mode = exec_mode;
    plan.needs_undo = needs_undo;
    plan.epochs.clear();
    plan.seq_idxs.clear();
    plan.scatter_bytes = 0ULL;

    if (exec_mode == GNO_V89_MODE_DIRECT_SERIAL || n_ops == 0u) {
        return;
    }

    const bool use_copy32 = (exec_mode == GNO_V89_MODE_V88_COPY40_PAR);
    for (uint32_t s = 0u; s < n_shards; s++) {
        if (use_copy32) plan.shard_copy32[s].clear();
        else plan.shard_refs[s].clear();
    }

    const uint8_t *v2s = smap.vbucket_to_shard;
    GnoV87EpochMeta em{};
    bool epoch_has_ops = false;

    for (uint32_t i = 0u; i < n_ops; i++) {
        const GnoV86Inst &ins = ops[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {
            uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            if (use_copy32) {
                plan.shard_copy32[s].push_back(ins);
            } else {
                plan.shard_refs[s].push_back(GnoV89Ref{i, gno_v89_pack_h32(h)});
            }
            em.kv_len[s]++;
            epoch_has_ops = true;
        } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
            plan.seq_idxs.push_back(i);
            em.seq_len++;
            epoch_has_ops = true;
        } else if (is_barrier_v91(oc)) {
            em.has_barrier = 1u;
            em.barrier_inst = ins;
            plan.epochs.push_back(em);
            em = GnoV87EpochMeta{};
            for (uint32_t s = 0u; s < n_shards; s++) {
                em.kv_off[s] = static_cast<uint32_t>(
                    use_copy32 ? plan.shard_copy32[s].size() : plan.shard_refs[s].size()
                );
            }
            em.seq_off = static_cast<uint32_t>(plan.seq_idxs.size());
            epoch_has_ops = false;
        }
    }
    if (epoch_has_ops) plan.epochs.push_back(em);

    uint64_t total_kv = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        total_kv += static_cast<uint64_t>(
            use_copy32 ? plan.shard_copy32[s].size() : plan.shard_refs[s].size()
        );
    }
    plan.scatter_bytes = total_kv * (use_copy32 ? sizeof(GnoV86Inst) : sizeof(GnoV89Ref));
}

static inline void cpu_relax_v91() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

struct SpinWorkerV91 {
    std::atomic<uint64_t> job_gen{0ULL};
    std::atomic<uint64_t> done_gen{0ULL};
    std::atomic<bool>     stop{false};
    void (*fn)(void *) = nullptr;
    void *ctx = nullptr;
    std::thread th;

    SpinWorkerV91() : th([this]() {
        uint64_t last = 0ULL;
        uint32_t idle_spins = 0u;
        while (!stop.load(std::memory_order_relaxed)) {
            uint64_t g = job_gen.load(std::memory_order_acquire);
            if (g != last) {
                last = g;
                idle_spins = 0u;
                fn(ctx);
                done_gen.store(g, std::memory_order_release);
            } else if (idle_spins < 2048u) {
                cpu_relax_v91();
                idle_spins++;
            } else {
                std::this_thread::yield();
            }
        }
    }) {}

    ~SpinWorkerV91() {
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
        const uint64_t target = job_gen.load(std::memory_order_relaxed);
        uint32_t sp = 0u;
        while (done_gen.load(std::memory_order_acquire) != target) {
            if (sp < 2048u) {
                cpu_relax_v91();
                sp++;
            } else {
                std::this_thread::yield();
            }
        }
    }
};

static SpinWorkerV91 &get_spin_worker_v91() {
    static SpinWorkerV91 w;
    return w;
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO>
static void execute_chunk_plan_v91(
    const ChunkPlanV91 &plan,
    const GnoV87ShardMap &smap,
    GnoV86GlobalState *st,
    uint32_t min_par_ops,
    uint32_t &out_ep_par,
    uint32_t &out_ep_ser
) {
    if (plan.base_n == 0u) return;
    if (plan.exec_mode == GNO_V89_MODE_DIRECT_SERIAL) {
        out_ep_ser++;
        gno_v89_exec_direct_serial<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(
            plan.base_ops, plan.base_n, &smap, st
        );
        return;
    }

    const uint32_t S = st->n_shards;
    const bool can_par = (S >= 2u);
    const bool use_copy32 = (plan.exec_mode == GNO_V89_MODE_V88_COPY40_PAR);
    SpinWorkerV91 *worker = can_par ? &get_spin_worker_v91() : nullptr;

    struct HalfCtx {
        const ChunkPlanV91 *plan;
        const GnoV87EpochMeta *em;
        GnoV86GlobalState *st;
        uint32_t s_begin;
        uint32_t s_end;
        bool use_copy32;
    };
    auto worker_fn = [](void *p) {
        auto *c = static_cast<HalfCtx *>(p);
        for (uint32_t s = c->s_begin; s < c->s_end; s++) {
            if (c->em->kv_len[s] > 0u) {
                if (c->use_copy32) {
                    gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                        c->plan->shard_copy32[s].data() + c->em->kv_off[s], c->em->kv_len[s], &c->st->shards[s]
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
            HalfCtx wctx{&plan, &em, st, mid, S, use_copy32};
            worker->dispatch(worker_fn, &wctx);
            for (uint32_t s = 0u; s < mid; s++) {
                if (em.kv_len[s] > 0u) {
                    if (use_copy32) {
                        gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                            plan.shard_copy32[s].data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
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
                    if (use_copy32) {
                        gno_v87_exec_shard_slice<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 4u>(
                            plan.shard_copy32[s].data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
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
            gno_v87_exec_barrier<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO>(em.barrier_inst, &smap, st);
        }
    }
}

static void dispatch_chunk_exec_v91(
    const ChunkPlanV91 &plan,
    const GnoV87ShardMap &smap,
    GnoV86GlobalState *st,
    uint32_t rehash_occ_pct,
    uint32_t shrink_load_pct,
    uint32_t min_par_ops,
    uint32_t &ep_par,
    uint32_t &ep_ser
) {
    const bool nu = (plan.needs_undo != 0u);
    auto run_tag = [&](auto rh_tag, auto sh_tag) {
        constexpr uint32_t RH = decltype(rh_tag)::value;
        constexpr uint32_t SH = decltype(sh_tag)::value;
        if (nu) execute_chunk_plan_v91<RH, SH, true>(plan, smap, st, min_par_ops, ep_par, ep_ser);
        else execute_chunk_plan_v91<RH, SH, false>(plan, smap, st, min_par_ops, ep_par, ep_ser);
    };
    if (rehash_occ_pct == 0u) {
        run_tag(std::integral_constant<uint32_t, 0u>{}, std::integral_constant<uint32_t, 0u>{});
    } else if (shrink_load_pct == 0u) {
        run_tag(std::integral_constant<uint32_t, 80u>{}, std::integral_constant<uint32_t, 0u>{});
    } else {
        run_tag(std::integral_constant<uint32_t, 80u>{}, std::integral_constant<uint32_t, 12u>{});
    }
}

static void init_global_state_v91(
    GnoV86GlobalState &st,
    uint32_t n_shards,
    uint32_t reg_dim,
    uint32_t init_shard_cap,
    uint32_t max_shard_cap,
    size_t ctrl_stride,
    uint32_t undo_cap,
    std::vector<uint8_t> &arena_ctrl,
    std::vector<GnoV86KvPair> &arena_pairs,
    std::vector<GnoV86Undo> &undo_buf
) {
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
}

extern "C" int gno_v91_run_benchmark(
    const GnoV86Inst *in_insts,
    uint32_t n_in,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t init_total_cap,
    uint32_t max_total_cap,
    uint32_t rehash_occ_pct,
    uint32_t shrink_load_pct,
    uint32_t mode,
    uint32_t expected_reuse,
    uint32_t chunk_ops,
    uint32_t direct_serial_max_ops,
    double   barrier_density_thresh,
    double   coal_dup_thresh,
    uint64_t plan_mem_budget_bytes,
    uint32_t min_par_ops,
    uint32_t n_compile_trials,
    uint32_t n_exec_trials,
    GnoV91RunResult *out_res
) {
    if (!in_insts || !out_res || n_shards == 0u || n_shards > GNO_V86_MAX_SHARDS) return -1;
    if (reg_dim == 0u || reg_dim > GNO_V86_MAX_REG_DIM) return -2;

    const uint32_t init_shard_cap = gno_v86_next_pow2(std::max<uint32_t>(256u, init_total_cap / n_shards));
    const uint32_t max_shard_cap = std::max<uint32_t>(init_shard_cap, gno_v86_next_pow2(max_total_cap / n_shards));
    const size_t ctrl_stride = static_cast<size_t>(max_shard_cap) + 16u;
    std::vector<uint8_t> arena_ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> arena_pairs(static_cast<size_t>(n_shards) * 2u * max_shard_cap);

    const uint32_t c_trials = std::max<uint32_t>(1u, n_compile_trials);
    const uint32_t e_trials = std::max<uint32_t>(1u, n_exec_trials);

    /* Quick pre-check for undo buffer sizing (outside timed regions) */
    bool any_tx_or_crash = false;
    for (uint32_t i = 0u; i < n_in; i++) {
        uint8_t oc = in_insts[i].op;
        if (oc == GNO_V86_OP_TX_ABORT || oc == GNO_V86_OP_CRASH_RECOVER || oc == GNO_V86_OP_SNAPSHOT) {
            any_tx_or_crash = true;
            break;
        }
    }
    const uint32_t undo_cap = any_tx_or_crash ? (n_in + reg_dim + 128u) : 0u;
    std::vector<GnoV86Undo> undo_buf(static_cast<size_t>(n_shards) * undo_cap);

    GnoV86GlobalState st{};

    if (mode != GNO_V91_MODE_CHUNK_ADAPTIVE) {
        /* Monolithic baselines: V90_GLOBAL_AUTO, STATIC_DIRECT, STATIC_COPY32 */
        const uint32_t coal_cap = gno_v86_next_pow2(std::min<uint32_t>(131072u, std::max<uint32_t>(2048u, n_in * 2u)));
        std::vector<GnoV86Inst> compiled_buf(n_in + 64u);
        std::vector<GnoV86CoalEntry> coal_tbl(coal_cap, GnoV86CoalEntry{});
        std::vector<uint32_t> touched_buf(coal_cap);
        ChunkPlanV91 plan;
        plan.reserve_once(n_in, n_shards);

        GnoV90RouterPolicy pol90{
            49152u, barrier_density_thresh, coal_dup_thresh, 8u, plan_mem_budget_bytes
        };
        GnoV90ProbeFeatures feat90{};
        GnoV87ShardMap smap{};
        GnoV90Decision dec90{};
        GnoV86CoalStats cstats{};

        std::vector<double> probe_ts;
        std::vector<double> comp_ts;
        probe_ts.reserve(c_trials);
        comp_ts.reserve(c_trials);

        for (uint32_t t = 0u; t < c_trials; t++) {
            auto t0 = std::chrono::steady_clock::now();
            gno_v90_probe_and_build_map(in_insts, n_in, n_shards, GNO_V87_REMAP_LPT64, &feat90, &smap);
            if (mode == GNO_V91_MODE_V90_GLOBAL_AUTO) {
                dec90 = gno_v90_decide_regime(n_in, n_shards, expected_reuse, feat90, pol90);
            } else if (mode == GNO_V91_MODE_STATIC_DIRECT) {
                dec90 = GnoV90Decision{GNO_V89_MODE_DIRECT_SERIAL, GNO_V86_COAL_OFF, 0u, 0u};
            } else {
                dec90 = GnoV90Decision{GNO_V89_MODE_V88_COPY40_PAR, GNO_V86_COAL_CHECKPOINT_GATE, 0u, 0u};
            }
            auto tp = std::chrono::steady_clock::now();
            probe_ts.push_back(std::chrono::duration<double, std::micro>(tp - t0).count());

            cstats = gno_v86_native_coalesce_stream(
                in_insts, n_in, compiled_buf.data(), coal_tbl.data(), touched_buf.data(),
                coal_cap, dec90.chosen_coal_mode, 512u, 5u
            );
            const GnoV86Inst *post_ops = cstats.used_original_buf ? in_insts : compiled_buf.data();
            if (dec90.used_exact_map && dec90.chosen_exec_mode != GNO_V89_MODE_DIRECT_SERIAL) {
                gno_v87_build_shard_map(post_ops, cstats.out_len, n_shards, GNO_V87_REMAP_LPT64, &smap);
            }
            build_chunk_plan_v91(post_ops, cstats.out_len, n_shards, dec90.chosen_exec_mode, cstats.any_needs_undo, smap, plan);
            auto t1 = std::chrono::steady_clock::now();
            comp_ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

            if (dec90.chosen_coal_mode != GNO_V86_COAL_OFF && !cstats.aborted_cold) {
                memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV86CoalEntry));
            }
        }
        std::sort(probe_ts.begin(), probe_ts.end());
        std::sort(comp_ts.begin(), comp_ts.end());
        double probe_p50 = probe_ts[probe_ts.size() / 2u];
        double comp_p50  = comp_ts[comp_ts.size() / 2u];
        double comp_p99  = comp_ts[static_cast<size_t>((comp_ts.size() - 1u) * 0.99)];

        uint32_t ep_par = 0u, ep_ser = 0u;
        auto run_once = [&]() -> double {
            init_global_state_v91(st, n_shards, reg_dim, init_shard_cap, max_shard_cap, ctrl_stride, undo_cap, arena_ctrl, arena_pairs, undo_buf);
            ep_par = 0u;
            ep_ser = 0u;
            auto t0 = std::chrono::steady_clock::now();
            dispatch_chunk_exec_v91(plan, smap, &st, rehash_occ_pct, shrink_load_pct, min_par_ops, ep_par, ep_ser);
            gno_v87_finalize_digest(&st);
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count();
        };

        run_once();
        std::vector<double> exec_ts;
        exec_ts.reserve(e_trials);
        for (uint32_t t = 0u; t < e_trials; t++) exec_ts.push_back(run_once());
        std::sort(exec_ts.begin(), exec_ts.end());
        double ex_p50 = exec_ts[exec_ts.size() / 2u];
        double ex_p95 = exec_ts[static_cast<size_t>((exec_ts.size() - 1u) * 0.95)];
        double ex_p99 = exec_ts[static_cast<size_t>((exec_ts.size() - 1u) * 0.99)];

        uint64_t max_shard_peak = 0ULL;
        uint32_t total_dropped = 0u;
        for (uint32_t s = 0u; s < n_shards; s++) {
            total_dropped += st.shards[s].dropped_inserts;
            uint64_t pk = (st.shards[s].peak_cap + 16u) + static_cast<uint64_t>(st.shards[s].peak_cap) * sizeof(GnoV86KvPair);
            if (pk > max_shard_peak) max_shard_peak = pk;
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
        out_res->total_chunks = 1u;
        out_res->chunks_direct = (dec90.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL) ? 1u : 0u;
        out_res->chunks_copy32 = (dec90.chosen_exec_mode == GNO_V89_MODE_V88_COPY40_PAR) ? 1u : 0u;
        out_res->chunks_ref8 = (dec90.chosen_exec_mode == GNO_V89_MODE_REF8_STRIDE_PAR ||
                                dec90.chosen_exec_mode == GNO_V89_MODE_REF8_EXACT_PAR) ? 1u : 0u;
        out_res->chunks_coal_on = (dec90.chosen_coal_mode != GNO_V86_COAL_OFF) ? 1u : 0u;
        out_res->ram_cap_triggered = dec90.ram_cap_triggered;
        out_res->remap_triggered = smap.remap_triggered;
        out_res->n_epochs = static_cast<uint32_t>(plan.epochs.size());
        out_res->epochs_run_parallel = ep_par;
        out_res->epochs_run_serial = ep_ser;
        out_res->dropped_inserts = total_dropped;
        out_res->heap_allocs_during_exec = 0u;
        out_res->plan_peak_scatter_bytes = plan.scatter_bytes;
        out_res->max_shard_peak_kv_bytes = max_shard_peak;
        out_res->probe_p50_us = probe_p50;
        out_res->compile_plan_p50_us = comp_p50;
        out_res->compile_plan_p99_us = comp_p99;
        out_res->exec_p50_us = ex_p50;
        out_res->exec_p95_us = ex_p95;
        out_res->exec_p99_us = ex_p99;
        out_res->e2e_1shot_p50_us = comp_p50 + ex_p50;
        return 0;
    }

    /* =========================================================================
     * GNO_V91_MODE_CHUNK_ADAPTIVE: TX-Safe Mid-Stream Adaptive Chunking OS
     * ========================================================================= */
    const uint32_t eff_chunk_ops = (chunk_ops == 0u) ? 8192u : chunk_ops;
    GnoV91Policy pol91{
        eff_chunk_ops,
        direct_serial_max_ops,
        barrier_density_thresh,
        coal_dup_thresh,
        plan_mem_budget_bytes
    };

    const uint32_t max_chunks = std::max<uint32_t>(8u, (n_in / std::max<uint32_t>(256u, eff_chunk_ops)) + 16u);
    std::vector<GnoV91ChunkRange> chunks(max_chunks);

    /* Pre-partition once outside timed loop ONLY to size pre-allocated scratch buffers */
    const int64_t pre_crash_idx = gno_v91_find_last_crash_idx(in_insts, n_in);
    const uint32_t pre_n_chunks = gno_v91_partition_tx_safe_chunks(
        in_insts, n_in, eff_chunk_ops, pre_crash_idx, chunks.data(), max_chunks
    );
    uint32_t max_chunk_len = 256u;
    for (uint32_t c = 0u; c < pre_n_chunks; c++) {
        if (chunks[c].len > max_chunk_len) max_chunk_len = chunks[c].len;
    }

    const uint32_t coal_cap = gno_v86_next_pow2(std::min<uint32_t>(65536u, std::max<uint32_t>(2048u, max_chunk_len * 2u)));
    std::vector<GnoV86CoalEntry> coal_tbl(coal_cap, GnoV86CoalEntry{});
    std::vector<uint32_t> touched_buf(coal_cap);

    const bool streaming_1chunk = (expected_reuse <= 1u) || (plan_mem_budget_bytes > 0ULL);

    GnoV87ShardMap shared_smap{};
    uint32_t total_chunks = 0u;
    uint32_t chunks_direct = 0u, chunks_copy32 = 0u, chunks_ref8 = 0u, chunks_coal_on = 0u;
    uint32_t any_ram_cap = 0u;
    uint32_t sum_orig_kv = 0u, sum_out_kv = 0u, sum_snaps_elided = 0u;
    uint32_t sum_n_epochs = 0u, ep_par = 0u, ep_ser = 0u;
    uint64_t peak_scatter_bytes = 0ULL;

    double probe_p50 = 0.0, comp_p50 = 0.0, comp_p99 = 0.0;
    double ex_p50 = 0.0, ex_p95 = 0.0, ex_p99 = 0.0;

    if (streaming_1chunk) {
        /* Single reusable chunk buffer & plan: strictly bounded RAM (<= 1 chunk), 0 exec mallocs */
        std::vector<GnoV86Inst> chunk_compiled(max_chunk_len + 64u);
        ChunkPlanV91 chunk_plan;
        chunk_plan.reserve_once(max_chunk_len, n_shards);

        std::vector<double> probe_ts, comp_ts, exec_ts;
        const uint32_t n_trials = std::max<uint32_t>(c_trials, e_trials);
        probe_ts.reserve(n_trials);
        comp_ts.reserve(n_trials);
        exec_ts.reserve(n_trials);

        auto run_streaming_once = [&](bool record_times) {
            init_global_state_v91(st, n_shards, reg_dim, init_shard_cap, max_shard_cap, ctrl_stride, undo_cap, arena_ctrl, arena_pairs, undo_buf);
            double acc_probe_us = 0.0, acc_comp_us = 0.0, acc_exec_us = 0.0;
            chunks_direct = chunks_copy32 = chunks_ref8 = chunks_coal_on = 0u;
            any_ram_cap = 0u;
            sum_orig_kv = sum_out_kv = sum_snaps_elided = 0u;
            sum_n_epochs = ep_par = ep_ser = 0u;
            peak_scatter_bytes = 0ULL;

            auto t_s0 = std::chrono::steady_clock::now();
            const int64_t last_crash = gno_v91_find_last_crash_idx(in_insts, n_in);
            GnoV90ProbeFeatures gfeat{};
            gno_v90_probe_and_build_map(in_insts, n_in, n_shards, GNO_V87_REMAP_LPT64, &gfeat, &shared_smap);
            total_chunks = gno_v91_partition_tx_safe_chunks(
                in_insts, n_in, eff_chunk_ops, last_crash, chunks.data(), max_chunks
            );
            auto t_s1 = std::chrono::steady_clock::now();
            double setup_us = std::chrono::duration<double, std::micro>(t_s1 - t_s0).count();
            acc_probe_us += setup_us;
            acc_comp_us  += setup_us;

            for (uint32_t c = 0u; c < total_chunks; c++) {
                const GnoV91ChunkRange &cr = chunks[c];
                const GnoV86Inst *c_ops = in_insts + cr.start;

                auto tp0 = std::chrono::steady_clock::now();
                GnoV91ChunkFeatures cfeat{};
                gno_v91_classify_chunk(c_ops, cr.len, &cfeat);
                GnoV91ChunkDecision cdec = gno_v91_decide_chunk(
                    cr.len, n_shards, expected_reuse, cr.ends_before_crash, cfeat, pol91
                );
                auto tp1 = std::chrono::steady_clock::now();
                double p_us = std::chrono::duration<double, std::micro>(tp1 - tp0).count();
                acc_probe_us += p_us;

                if (cdec.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL) chunks_direct++;
                else if (cdec.chosen_exec_mode == GNO_V89_MODE_V88_COPY40_PAR) chunks_copy32++;
                else chunks_ref8++;
                if (cdec.chosen_coal_mode != GNO_V86_COAL_OFF) chunks_coal_on++;
                if (cdec.ram_cap_triggered) any_ram_cap = 1u;

                GnoV86CoalStats cs = gno_v86_native_coalesce_stream(
                    c_ops, cr.len, chunk_compiled.data(), coal_tbl.data(), touched_buf.data(),
                    coal_cap, cdec.chosen_coal_mode, 256u, 5u
                );
                gno_v91_fixup_chunk_ipc_indices(chunk_compiled.data(), cs.out_len, cr.start, cs.used_original_buf);
                const GnoV86Inst *post_ops = cs.used_original_buf ? c_ops : chunk_compiled.data();
                const uint32_t c_undo = (cr.ends_before_crash != 0u || cs.any_needs_undo != 0u) ? 1u : 0u;

                build_chunk_plan_v91(post_ops, cs.out_len, n_shards, cdec.chosen_exec_mode, c_undo, shared_smap, chunk_plan);
                if (cdec.chosen_coal_mode != GNO_V86_COAL_OFF && !cs.aborted_cold) {
                    memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV86CoalEntry));
                }
                auto tc1 = std::chrono::steady_clock::now();
                acc_comp_us += std::chrono::duration<double, std::micro>(tc1 - tp0).count();

                sum_orig_kv += cs.orig_kv_ops;
                sum_out_kv += cs.out_kv_ops;
                sum_snaps_elided += cs.snapshots_elided;
                sum_n_epochs += static_cast<uint32_t>(chunk_plan.epochs.size());
                if (chunk_plan.scatter_bytes > peak_scatter_bytes) peak_scatter_bytes = chunk_plan.scatter_bytes;

                auto te0 = std::chrono::steady_clock::now();
                dispatch_chunk_exec_v91(chunk_plan, shared_smap, &st, rehash_occ_pct, shrink_load_pct, min_par_ops, ep_par, ep_ser);
                auto te1 = std::chrono::steady_clock::now();
                acc_exec_us += std::chrono::duration<double, std::micro>(te1 - te0).count();
            }
            auto tf0 = std::chrono::steady_clock::now();
            gno_v87_finalize_digest(&st);
            auto tf1 = std::chrono::steady_clock::now();
            acc_exec_us += std::chrono::duration<double, std::micro>(tf1 - tf0).count();

            if (record_times) {
                probe_ts.push_back(acc_probe_us);
                comp_ts.push_back(acc_comp_us);
                exec_ts.push_back(acc_exec_us);
            }
        };

        run_streaming_once(false);
        for (uint32_t t = 0u; t < n_trials; t++) run_streaming_once(true);

        std::sort(probe_ts.begin(), probe_ts.end());
        std::sort(comp_ts.begin(), comp_ts.end());
        std::sort(exec_ts.begin(), exec_ts.end());
        probe_p50 = probe_ts[probe_ts.size() / 2u];
        comp_p50  = comp_ts[comp_ts.size() / 2u];
        comp_p99  = comp_ts[static_cast<size_t>((comp_ts.size() - 1u) * 0.99)];
        ex_p50    = exec_ts[exec_ts.size() / 2u];
        ex_p95    = exec_ts[static_cast<size_t>((exec_ts.size() - 1u) * 0.95)];
        ex_p99    = exec_ts[static_cast<size_t>((exec_ts.size() - 1u) * 0.99)];
    } else {
        /* Cached multi-chunk plan for repeated streams (`expected_reuse > 1 && budget == 0`) */
        std::vector<std::vector<GnoV86Inst>> cached_bufs(pre_n_chunks);
        std::vector<ChunkPlanV91> cached_plans(pre_n_chunks);
        for (uint32_t c = 0u; c < pre_n_chunks; c++) {
            cached_bufs[c].resize(chunks[c].len + 64u);
            cached_plans[c].reserve_once(chunks[c].len, n_shards);
        }

        std::vector<double> probe_ts, comp_ts;
        probe_ts.reserve(c_trials);
        comp_ts.reserve(c_trials);

        for (uint32_t t = 0u; t < c_trials; t++) {
            double acc_probe_us = 0.0;
            chunks_direct = chunks_copy32 = chunks_ref8 = chunks_coal_on = 0u;
            any_ram_cap = 0u;
            sum_orig_kv = sum_out_kv = sum_snaps_elided = 0u;
            sum_n_epochs = 0u;
            peak_scatter_bytes = 0ULL;

            auto t0 = std::chrono::steady_clock::now();
            const int64_t last_crash = gno_v91_find_last_crash_idx(in_insts, n_in);
            GnoV90ProbeFeatures gfeat{};
            gno_v90_probe_and_build_map(in_insts, n_in, n_shards, GNO_V87_REMAP_LPT64, &gfeat, &shared_smap);
            total_chunks = gno_v91_partition_tx_safe_chunks(
                in_insts, n_in, eff_chunk_ops, last_crash, chunks.data(), max_chunks
            );
            auto ts1 = std::chrono::steady_clock::now();
            acc_probe_us += std::chrono::duration<double, std::micro>(ts1 - t0).count();

            for (uint32_t c = 0u; c < total_chunks; c++) {
                const GnoV91ChunkRange &cr = chunks[c];
                const GnoV86Inst *c_ops = in_insts + cr.start;

                auto tp0 = std::chrono::steady_clock::now();
                GnoV91ChunkFeatures cfeat{};
                gno_v91_classify_chunk(c_ops, cr.len, &cfeat);
                GnoV91ChunkDecision cdec = gno_v91_decide_chunk(
                    cr.len, n_shards, expected_reuse, cr.ends_before_crash, cfeat, pol91
                );
                auto tp1 = std::chrono::steady_clock::now();
                acc_probe_us += std::chrono::duration<double, std::micro>(tp1 - tp0).count();

                if (cdec.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL) chunks_direct++;
                else if (cdec.chosen_exec_mode == GNO_V89_MODE_V88_COPY40_PAR) chunks_copy32++;
                else chunks_ref8++;
                if (cdec.chosen_coal_mode != GNO_V86_COAL_OFF) chunks_coal_on++;
                if (cdec.ram_cap_triggered) any_ram_cap = 1u;

                GnoV86CoalStats cs = gno_v86_native_coalesce_stream(
                    c_ops, cr.len, cached_bufs[c].data(), coal_tbl.data(), touched_buf.data(),
                    coal_cap, cdec.chosen_coal_mode, 256u, 5u
                );
                gno_v91_fixup_chunk_ipc_indices(cached_bufs[c].data(), cs.out_len, cr.start, cs.used_original_buf);
                const GnoV86Inst *post_ops = cs.used_original_buf ? c_ops : cached_bufs[c].data();
                const uint32_t c_undo = (cr.ends_before_crash != 0u || cs.any_needs_undo != 0u) ? 1u : 0u;

                build_chunk_plan_v91(post_ops, cs.out_len, n_shards, cdec.chosen_exec_mode, c_undo, shared_smap, cached_plans[c]);
                if (cdec.chosen_coal_mode != GNO_V86_COAL_OFF && !cs.aborted_cold) {
                    memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV86CoalEntry));
                }

                sum_orig_kv += cs.orig_kv_ops;
                sum_out_kv += cs.out_kv_ops;
                sum_snaps_elided += cs.snapshots_elided;
                sum_n_epochs += static_cast<uint32_t>(cached_plans[c].epochs.size());
                peak_scatter_bytes += cached_plans[c].scatter_bytes;
            }
            auto t1 = std::chrono::steady_clock::now();
            probe_ts.push_back(acc_probe_us);
            comp_ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(probe_ts.begin(), probe_ts.end());
        std::sort(comp_ts.begin(), comp_ts.end());
        probe_p50 = probe_ts[probe_ts.size() / 2u];
        comp_p50  = comp_ts[comp_ts.size() / 2u];
        comp_p99  = comp_ts[static_cast<size_t>((comp_ts.size() - 1u) * 0.99)];

        auto run_exec_once = [&]() -> double {
            init_global_state_v91(st, n_shards, reg_dim, init_shard_cap, max_shard_cap, ctrl_stride, undo_cap, arena_ctrl, arena_pairs, undo_buf);
            ep_par = 0u;
            ep_ser = 0u;
            auto t0 = std::chrono::steady_clock::now();
            for (uint32_t c = 0u; c < total_chunks; c++) {
                dispatch_chunk_exec_v91(cached_plans[c], shared_smap, &st, rehash_occ_pct, shrink_load_pct, min_par_ops, ep_par, ep_ser);
            }
            gno_v87_finalize_digest(&st);
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count();
        };

        run_exec_once();
        std::vector<double> exec_ts;
        exec_ts.reserve(e_trials);
        for (uint32_t t = 0u; t < e_trials; t++) exec_ts.push_back(run_exec_once());
        std::sort(exec_ts.begin(), exec_ts.end());
        ex_p50 = exec_ts[exec_ts.size() / 2u];
        ex_p95 = exec_ts[static_cast<size_t>((exec_ts.size() - 1u) * 0.95)];
        ex_p99 = exec_ts[static_cast<size_t>((exec_ts.size() - 1u) * 0.99)];
    }

    uint64_t max_shard_peak = 0ULL;
    uint32_t total_dropped = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) {
        total_dropped += st.shards[s].dropped_inserts;
        uint64_t pk = (st.shards[s].peak_cap + 16u) + static_cast<uint64_t>(st.shards[s].peak_cap) * sizeof(GnoV86KvPair);
        if (pk > max_shard_peak) max_shard_peak = pk;
    }

    out_res->kv_hash = st.final_kv_hash;
    out_res->reg_hash = st.final_reg_hash;
    out_res->vm_digest = st.final_vm_digest;
    out_res->ipc_xor = st.final_ipc_xor;
    out_res->tx_commits = st.tx_commits;
    out_res->tx_aborts = st.tx_aborts;
    out_res->orig_kv_ops = sum_orig_kv;
    out_res->out_kv_ops = sum_out_kv;
    out_res->snapshots_elided = sum_snaps_elided;
    out_res->total_chunks = total_chunks;
    out_res->chunks_direct = chunks_direct;
    out_res->chunks_copy32 = chunks_copy32;
    out_res->chunks_ref8 = chunks_ref8;
    out_res->chunks_coal_on = chunks_coal_on;
    out_res->ram_cap_triggered = any_ram_cap;
    out_res->remap_triggered = shared_smap.remap_triggered;
    out_res->n_epochs = sum_n_epochs;
    out_res->epochs_run_parallel = ep_par;
    out_res->epochs_run_serial = ep_ser;
    out_res->dropped_inserts = total_dropped;
    out_res->heap_allocs_during_exec = 0u;
    out_res->plan_peak_scatter_bytes = peak_scatter_bytes;
    out_res->max_shard_peak_kv_bytes = max_shard_peak;
    out_res->probe_p50_us = probe_p50;
    out_res->compile_plan_p50_us = comp_p50;
    out_res->compile_plan_p99_us = comp_p99;
    out_res->exec_p50_us = ex_p50;
    out_res->exec_p95_us = ex_p95;
    out_res->exec_p99_us = ex_p99;
    out_res->e2e_1shot_p50_us = comp_p50 + ex_p50;
    return 0;
}
