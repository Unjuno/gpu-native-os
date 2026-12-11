/* C ABI Bridge for GPU-Native OS v9.2 (`GNO-V92-SIMD-WARP-BALLOT-SWISSTABLE-OS`) */
#include "gno_v92_simd_swisstable_os.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

struct GnoV92RunResult {
    uint64_t kv_hash;
    uint64_t reg_hash;
    uint64_t vm_digest;
    uint64_t ipc_xor;
    uint32_t tx_commits;
    uint32_t tx_aborts;
    uint32_t orig_kv_ops;
    uint32_t out_kv_ops;
    uint32_t snapshots_elided;
    uint32_t chosen_exec_mode;
    uint32_t chosen_coal_mode;
    uint32_t remap_triggered;
    uint32_t simd_mode_used;
    uint32_t prefetch_dist_used;
    uint32_t rehash_occ_pct_used;
    uint32_t n_epochs;
    uint32_t epochs_run_parallel;
    uint32_t epochs_run_serial;
    uint32_t dropped_inserts;
    uint32_t grow_count;
    uint32_t shrink_count;
    uint32_t scrub_count;
    uint32_t max_probe_steps;
    uint64_t total_probes;
    uint64_t kv_ops_exec;
    uint64_t plan_scatter_bytes;
    uint64_t max_shard_peak_kv_bytes;
    double   probe_p50_us;
    double   compile_plan_p50_us;
    double   compile_plan_p99_us;
    double   exec_p50_us;
    double   exec_p95_us;
    double   exec_p99_us;
    double   e2e_1shot_p50_us;
    double   e2e_1shot_p95_us;
    double   e2e_1shot_p99_us;
    char     simd_backend_name[16];
};

struct UnifiedPlanV92 {
    std::vector<GnoV89Ref>  shard_refs[GNO_V86_MAX_SHARDS];
    std::vector<GnoV86Inst> shard_copy32[GNO_V86_MAX_SHARDS];
    std::vector<uint32_t>   seq_idxs;
    std::vector<GnoV87EpochMeta> epochs;
    GnoV87ShardMap smap;
    const GnoV86Inst *base_ops = nullptr;
    uint32_t base_n = 0u;
    uint64_t scatter_bytes = 0ULL;

    void reserve_once(uint32_t n_ops, uint32_t n_shards) {
        size_t est = static_cast<size_t>(n_ops) + 64u;
        for (uint32_t s = 0u; s < n_shards; s++) {
            if (shard_copy32[s].capacity() < est) shard_copy32[s].reserve(est);
            if (shard_refs[s].capacity() < est) shard_refs[s].reserve(est);
        }
        if (seq_idxs.capacity() < est) seq_idxs.reserve(est);
        if (epochs.capacity() < 512u) epochs.reserve(512u);
    }
};

static inline bool is_barrier_v92(uint8_t oc) {
    return (oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER)
        || oc == GNO_V86_OP_BRIDGE_H2R
        || oc == GNO_V86_OP_BRIDGE_R2K;
}

static void build_plan_v92(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t n_shards,
    uint32_t remap_mode,
    const GnoV90Decision &dec,
    const GnoV87ShardMap &probe_smap,
    UnifiedPlanV92 &plan
) {
    plan.base_ops = ops;
    plan.base_n = n_ops;
    plan.epochs.clear();
    plan.seq_idxs.clear();
    plan.scatter_bytes = 0ULL;

    if (dec.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL) {
        plan.smap = probe_smap;
        return;
    }

    if (dec.used_exact_map) {
        gno_v87_build_shard_map(ops, n_ops, n_shards, remap_mode, &plan.smap);
    } else {
        plan.smap = probe_smap;
    }

    const bool use_copy32 = (dec.chosen_exec_mode == GNO_V89_MODE_V88_COPY40_PAR);
    for (uint32_t s = 0u; s < n_shards; s++) {
        if (use_copy32) plan.shard_copy32[s].clear();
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
        } else if (is_barrier_v92(oc)) {
            em.has_barrier = 1u;
            em.barrier_inst = ins;
            plan.epochs.push_back(em);
            em = GnoV87EpochMeta{};
            for (uint32_t s = 0u; s < n_shards; s++) {
                em.kv_off[s] = static_cast<uint32_t>(use_copy32 ? plan.shard_copy32[s].size() : plan.shard_refs[s].size());
            }
            em.seq_off = static_cast<uint32_t>(plan.seq_idxs.size());
            epoch_has_ops = false;
        }
    }
    if (epoch_has_ops) plan.epochs.push_back(em);

    uint64_t total_kv = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        total_kv += static_cast<uint64_t>(use_copy32 ? plan.shard_copy32[s].size() : plan.shard_refs[s].size());
    }
    plan.scatter_bytes = total_kv * (use_copy32 ? sizeof(GnoV86Inst) : sizeof(GnoV89Ref));
}

/*
 * Hybrid Spin-Then-Sleep Worker:
 * Spins briefly (~2000 pauses) for sub-microsecond back-to-back epoch dispatch,
 * then parks cleanly on a condition_variable so idle periods burn 0% vCPU
 * (preventing Linux CFS quota throttling on 2-vCPU containers).
 */
struct SpinWorkerV92 {
    std::atomic<uint64_t> job_gen{0ULL};
    std::atomic<uint64_t> done_gen{0ULL};
    std::atomic<bool>     stop{false};
    std::atomic<bool>     sleeping{false};
    std::mutex            mu;
    std::condition_variable cv;
    void (*fn)(void *) = nullptr;
    void *ctx = nullptr;
    std::thread th;

    SpinWorkerV92() : th([this]() {
        uint64_t last = 0ULL;
        while (!stop.load(std::memory_order_relaxed)) {
            uint64_t g = job_gen.load(std::memory_order_acquire);
            if (g != last) {
                last = g;
                fn(ctx);
                done_gen.store(g, std::memory_order_release);
                continue;
            }
            bool got_work = false;
            for (int spin = 0; spin < 2000; spin++) {
                if (job_gen.load(std::memory_order_acquire) != last || stop.load(std::memory_order_relaxed)) {
                    got_work = true;
                    break;
                }
#if defined(__SSE2__)
                _mm_pause();
#endif
            }
            if (!got_work) {
                std::unique_lock<std::mutex> lk(mu);
                sleeping.store(true, std::memory_order_release);
                cv.wait(lk, [this, last]() {
                    return job_gen.load(std::memory_order_acquire) != last || stop.load(std::memory_order_relaxed);
                });
                sleeping.store(false, std::memory_order_release);
            }
        }
    }) {}

    ~SpinWorkerV92() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop.store(true, std::memory_order_release);
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }

    void dispatch(void (*f)(void *), void *c) {
        fn = f;
        ctx = c;
        uint64_t next = job_gen.load(std::memory_order_relaxed) + 1ULL;
        job_gen.store(next, std::memory_order_release);
        if (sleeping.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_one();
        }
    }

    void wait() {
        uint64_t target = job_gen.load(std::memory_order_relaxed);
        int spins = 0;
        while (done_gen.load(std::memory_order_acquire) != target) {
            if (spins < 128) {
                spins++;
#if defined(__SSE2__)
                _mm_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }
    }
};

static SpinWorkerV92 &get_spin_worker_v92() {
    static SpinWorkerV92 w;
    return w;
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t PREFETCH_DIST, uint32_t SIMD_MODE>
static void execute_plan_v92(
    const UnifiedPlanV92 &plan,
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
        gno_v92_exec_direct_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, PREFETCH_DIST, SIMD_MODE>(
            plan.base_ops, plan.base_n, &plan.smap, st
        );
        return;
    }

    const uint32_t S = st->n_shards;
    const bool can_par = (S >= 2u);
    const bool use_copy32 = (exec_mode == GNO_V89_MODE_V88_COPY40_PAR);
    SpinWorkerV92 *worker = can_par ? &get_spin_worker_v92() : nullptr;

    struct HalfCtx {
        const UnifiedPlanV92 *plan;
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
                    gno_v92_exec_shard_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, PREFETCH_DIST, SIMD_MODE>(
                        c->plan->shard_copy32[s].data() + c->em->kv_off[s], c->em->kv_len[s], &c->st->shards[s]
                    );
                } else {
                    gno_v92_exec_ref_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, PREFETCH_DIST, SIMD_MODE>(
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
                        gno_v92_exec_shard_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, PREFETCH_DIST, SIMD_MODE>(
                            plan.shard_copy32[s].data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
                        );
                    } else {
                        gno_v92_exec_ref_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, PREFETCH_DIST, SIMD_MODE>(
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
                        gno_v92_exec_shard_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, PREFETCH_DIST, SIMD_MODE>(
                            plan.shard_copy32[s].data() + em.kv_off[s], em.kv_len[s], &st->shards[s]
                        );
                    } else {
                        gno_v92_exec_ref_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, PREFETCH_DIST, SIMD_MODE>(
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
            gno_v92_exec_barrier_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                em.barrier_inst, &plan.smap, st
            );
        }
    }
    gno_v87_finalize_digest(st);
}

template <uint32_t RH, uint32_t SH, bool NU, uint32_t PF>
static void dispatch_simd_mode_v92(
    uint32_t simd_mode,
    const UnifiedPlanV92 &plan,
    GnoV86GlobalState *st,
    uint32_t exec_mode,
    uint32_t min_par_ops,
    uint32_t &ep_par,
    uint32_t &ep_ser
) {
    if (simd_mode == GNO_V92_SIMD_SCALAR) {
        execute_plan_v92<RH, SH, NU, PF, GNO_V92_SIMD_SCALAR>(plan, st, exec_mode, min_par_ops, ep_par, ep_ser);
    } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
        execute_plan_v92<RH, SH, NU, PF, GNO_V92_SIMD_SWAR64>(plan, st, exec_mode, min_par_ops, ep_par, ep_ser);
    } else {
        execute_plan_v92<RH, SH, NU, PF, GNO_V92_SIMD_SSE2_128>(plan, st, exec_mode, min_par_ops, ep_par, ep_ser);
    }
}

template <uint32_t RH, uint32_t SH, bool NU>
static void dispatch_pf_v92(
    uint32_t pf_dist,
    uint32_t simd_mode,
    const UnifiedPlanV92 &plan,
    GnoV86GlobalState *st,
    uint32_t exec_mode,
    uint32_t min_par_ops,
    uint32_t &ep_par,
    uint32_t &ep_ser
) {
    if (pf_dist == 0u) {
        dispatch_simd_mode_v92<RH, SH, NU, 0u>(simd_mode, plan, st, exec_mode, min_par_ops, ep_par, ep_ser);
    } else if (pf_dist <= 4u) {
        dispatch_simd_mode_v92<RH, SH, NU, 4u>(simd_mode, plan, st, exec_mode, min_par_ops, ep_par, ep_ser);
    } else if (pf_dist <= 8u) {
        dispatch_simd_mode_v92<RH, SH, NU, 8u>(simd_mode, plan, st, exec_mode, min_par_ops, ep_par, ep_ser);
    } else {
        dispatch_simd_mode_v92<RH, SH, NU, 16u>(simd_mode, plan, st, exec_mode, min_par_ops, ep_par, ep_ser);
    }
}

template <uint32_t RH, uint32_t SH>
static void dispatch_nu_v92(
    bool nu,
    uint32_t pf_dist,
    uint32_t simd_mode,
    const UnifiedPlanV92 &plan,
    GnoV86GlobalState *st,
    uint32_t exec_mode,
    uint32_t min_par_ops,
    uint32_t &ep_par,
    uint32_t &ep_ser
) {
    if (nu) dispatch_pf_v92<RH, SH, true>(pf_dist, simd_mode, plan, st, exec_mode, min_par_ops, ep_par, ep_ser);
    else dispatch_pf_v92<RH, SH, false>(pf_dist, simd_mode, plan, st, exec_mode, min_par_ops, ep_par, ep_ser);
}

extern "C" uint32_t gno_v92_test_match_primitives(
    const uint8_t *ctrl16,
    uint8_t tag,
    uint32_t *out_swar_tag,
    uint32_t *out_native_tag,
    uint32_t *out_swar_empty,
    uint32_t *out_native_empty,
    uint32_t *out_swar_eod,
    uint32_t *out_native_eod
) {
    if (!ctrl16) return 1u;
    if (out_swar_tag) *out_swar_tag = gno_v92_match_group16_swar64(ctrl16, tag);
    if (out_native_tag) *out_native_tag = gno_v92_match_group16(ctrl16, tag);
    if (out_swar_empty) *out_swar_empty = gno_v92_match_empty16_swar64(ctrl16);
    if (out_native_empty) *out_native_empty = gno_v92_match_empty16(ctrl16);
    if (out_swar_eod) *out_swar_eod = gno_v92_match_empty_or_deleted16_swar64(ctrl16);
    if (out_native_eod) *out_native_eod = gno_v92_match_empty_or_deleted16(ctrl16);
    return 0u;
}

extern "C" int gno_v92_run_benchmark(
    const GnoV86Inst *in_insts,
    uint32_t n_in,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t init_total_cap,
    uint32_t max_total_cap,
    uint32_t rehash_occ_pct,
    uint32_t shrink_load_pct,
    uint32_t engine_mode,      /* 0=SCALAR_BASELINE, 1=SIMD_PREFETCH */
    uint32_t simd_mode,        /* 0=SCALAR_V86, 1=SWAR64, 2=SSE2_128 */
    uint32_t prefetch_dist,    /* 0, 4, 8, 16 */
    uint32_t router_mode,      /* GNO_V90_ROUTER_* */
    uint32_t expected_reuse,
    uint32_t direct_serial_max_ops,
    double   barrier_density_thresh,
    double   coal_dup_thresh,
    uint32_t exact_map_reuse_thresh,
    uint64_t plan_mem_budget_bytes,
    uint32_t min_par_ops,
    uint32_t n_compile_trials,
    uint32_t n_exec_trials,
    GnoV92RunResult *out_res
) {
    if (!in_insts || !out_res || n_shards == 0u || n_shards > GNO_V86_MAX_SHARDS) return -1;
    if (reg_dim == 0u || reg_dim > GNO_V86_MAX_REG_DIM) return -2;

    uint32_t eff_simd = (engine_mode == GNO_V92_ENGINE_SCALAR_BASELINE) ? GNO_V92_SIMD_SCALAR : simd_mode;
#if !defined(__SSE2__)
    if (eff_simd == GNO_V92_SIMD_SSE2_128) eff_simd = GNO_V92_SIMD_SWAR64;
#endif
    uint32_t eff_pf = (engine_mode == GNO_V92_ENGINE_SCALAR_BASELINE) ? 0u : prefetch_dist;
    if (eff_pf != 0u && eff_pf <= 4u) eff_pf = 4u;
    else if (eff_pf > 4u && eff_pf <= 8u) eff_pf = 8u;
    else if (eff_pf > 8u) eff_pf = 16u;

    const uint32_t init_shard_cap = gno_v86_next_pow2(std::max<uint32_t>(256u, init_total_cap / n_shards));
    const uint32_t max_shard_cap = std::max<uint32_t>(init_shard_cap, gno_v86_next_pow2(max_total_cap / n_shards));
    const uint32_t coal_cap = gno_v86_next_pow2(std::min<uint32_t>(131072u, std::max<uint32_t>(2048u, n_in * 2u)));

    std::vector<GnoV86Inst> compiled_buf(n_in + 64u);
    std::vector<GnoV86CoalEntry> coal_tbl(coal_cap, GnoV86CoalEntry{});
    std::vector<uint32_t> touched_buf(coal_cap);
    UnifiedPlanV92 plan;
    plan.reserve_once(n_in, n_shards);

    GnoV90RouterPolicy pol{
        direct_serial_max_ops,
        barrier_density_thresh,
        coal_dup_thresh,
        exact_map_reuse_thresh,
        plan_mem_budget_bytes,
    };

    GnoV90ProbeFeatures feat{};
    GnoV87ShardMap probe_smap{};
    GnoV90Decision dec{};
    GnoV86CoalStats cstats{};

    std::vector<double> probe_ts;
    std::vector<double> comp_ts;
    const uint32_t c_trials = std::max<uint32_t>(1u, n_compile_trials);
    probe_ts.reserve(c_trials);
    comp_ts.reserve(c_trials);

    for (uint32_t t = 0u; t < c_trials; t++) {
        auto t0 = std::chrono::steady_clock::now();
        gno_v90_probe_and_build_map(in_insts, n_in, n_shards, GNO_V87_REMAP_LPT64, &feat, &probe_smap);
        if (router_mode == GNO_V90_ROUTER_AUTO) {
            dec = gno_v90_decide_regime(n_in, n_shards, expected_reuse, feat, pol);
        } else if (router_mode == GNO_V90_ROUTER_STATIC_DIRECT) {
            dec = GnoV90Decision{GNO_V89_MODE_DIRECT_SERIAL, GNO_V86_COAL_OFF, 0u, 0u};
        } else if (router_mode == GNO_V90_ROUTER_STATIC_COPY32) {
            dec = GnoV90Decision{GNO_V89_MODE_V88_COPY40_PAR, GNO_V86_COAL_CHECKPOINT_GATE, 0u, 0u};
        } else {
            dec = GnoV90Decision{GNO_V89_MODE_REF8_EXACT_PAR, GNO_V86_COAL_CHECKPOINT_GATE, 1u, 0u};
        }
        auto tp = std::chrono::steady_clock::now();
        probe_ts.push_back(std::chrono::duration<double, std::micro>(tp - t0).count());

        cstats = gno_v86_native_coalesce_stream(
            in_insts, n_in, compiled_buf.data(), coal_tbl.data(), touched_buf.data(),
            coal_cap, dec.chosen_coal_mode, 512u, 5u
        );
        const GnoV86Inst *post_ops = cstats.used_original_buf ? in_insts : compiled_buf.data();
        build_plan_v92(post_ops, cstats.out_len, n_shards, GNO_V87_REMAP_LPT64, dec, probe_smap, plan);
        auto t1 = std::chrono::steady_clock::now();
        comp_ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

        if (dec.chosen_coal_mode != GNO_V86_COAL_OFF && !cstats.aborted_cold) {
            memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV86CoalEntry));
        }
    }
    std::sort(probe_ts.begin(), probe_ts.end());
    std::sort(comp_ts.begin(), comp_ts.end());
    double probe_p50 = probe_ts[probe_ts.size() / 2u];
    double comp_p50 = comp_ts[comp_ts.size() / 2u];
    double comp_p95 = comp_ts[static_cast<size_t>((comp_ts.size() - 1u) * 0.95)];
    double comp_p99 = comp_ts[static_cast<size_t>((comp_ts.size() - 1u) * 0.99)];

    const size_t ctrl_stride = static_cast<size_t>(max_shard_cap) + 16u;
    std::vector<uint8_t> arena_ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> arena_pairs(static_cast<size_t>(n_shards) * 2u * max_shard_cap);
    const uint32_t undo_cap = cstats.any_needs_undo ? (cstats.out_len + reg_dim + 128u) : 0u;
    std::vector<GnoV86Undo> undo_buf(static_cast<size_t>(n_shards) * undo_cap);

    uint32_t eff_rh = rehash_occ_pct;
    if (eff_rh != 0u) {
        if (eff_rh <= 65u) eff_rh = 65u;
        else if (eff_rh <= 75u) eff_rh = 75u;
        else if (eff_rh <= 80u) eff_rh = 80u;
        else eff_rh = 85u;
    }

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
        if (eff_rh == 0u) {
            dispatch_nu_v92<0u, 0u>(nu, eff_pf, eff_simd, plan, &st, dec.chosen_exec_mode, min_par_ops, ep_par, ep_ser);
        } else if (shrink_load_pct == 0u) {
            if (eff_rh == 65u)      dispatch_nu_v92<65u, 0u>(nu, eff_pf, eff_simd, plan, &st, dec.chosen_exec_mode, min_par_ops, ep_par, ep_ser);
            else if (eff_rh == 75u) dispatch_nu_v92<75u, 0u>(nu, eff_pf, eff_simd, plan, &st, dec.chosen_exec_mode, min_par_ops, ep_par, ep_ser);
            else if (eff_rh == 80u) dispatch_nu_v92<80u, 0u>(nu, eff_pf, eff_simd, plan, &st, dec.chosen_exec_mode, min_par_ops, ep_par, ep_ser);
            else                    dispatch_nu_v92<85u, 0u>(nu, eff_pf, eff_simd, plan, &st, dec.chosen_exec_mode, min_par_ops, ep_par, ep_ser);
        } else {
            if (eff_rh == 65u)      dispatch_nu_v92<65u, 12u>(nu, eff_pf, eff_simd, plan, &st, dec.chosen_exec_mode, min_par_ops, ep_par, ep_ser);
            else if (eff_rh == 75u) dispatch_nu_v92<75u, 12u>(nu, eff_pf, eff_simd, plan, &st, dec.chosen_exec_mode, min_par_ops, ep_par, ep_ser);
            else if (eff_rh == 80u) dispatch_nu_v92<80u, 12u>(nu, eff_pf, eff_simd, plan, &st, dec.chosen_exec_mode, min_par_ops, ep_par, ep_ser);
            else                    dispatch_nu_v92<85u, 12u>(nu, eff_pf, eff_simd, plan, &st, dec.chosen_exec_mode, min_par_ops, ep_par, ep_ser);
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

    uint64_t max_shard_peak = 0ULL;
    uint32_t total_dropped = 0u;
    uint32_t total_grow = 0u, total_shrink = 0u, total_scrub = 0u, max_ps = 0u;
    uint64_t total_probes = 0ULL, total_kv_exec = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        total_dropped += st.shards[s].dropped_inserts;
        total_grow += st.shards[s].grow_count;
        total_shrink += st.shards[s].shrink_count;
        total_scrub += st.shards[s].scrub_count;
        total_probes += st.shards[s].total_probes;
        total_kv_exec += st.shards[s].kv_ops_exec;
        if (st.shards[s].max_probe_steps > max_ps) max_ps = st.shards[s].max_probe_steps;
        uint64_t pk = (st.shards[s].peak_cap + 16u) + static_cast<uint64_t>(st.shards[s].peak_cap) * sizeof(GnoV86KvPair);
        if (pk > max_shard_peak) max_shard_peak = pk;
    }

    memset(out_res, 0, sizeof(*out_res));
    out_res->kv_hash = st.final_kv_hash;
    out_res->reg_hash = st.final_reg_hash;
    out_res->vm_digest = st.final_vm_digest;
    out_res->ipc_xor = st.final_ipc_xor;
    out_res->tx_commits = st.tx_commits;
    out_res->tx_aborts = st.tx_aborts;
    out_res->orig_kv_ops = cstats.orig_kv_ops;
    out_res->out_kv_ops = cstats.out_kv_ops;
    out_res->snapshots_elided = cstats.snapshots_elided;
    out_res->chosen_exec_mode = dec.chosen_exec_mode;
    out_res->chosen_coal_mode = dec.chosen_coal_mode;
    out_res->remap_triggered = plan.smap.remap_triggered;
    out_res->simd_mode_used = eff_simd;
    out_res->prefetch_dist_used = eff_pf;
    out_res->rehash_occ_pct_used = eff_rh;
    out_res->n_epochs = static_cast<uint32_t>(plan.epochs.size());
    out_res->epochs_run_parallel = ep_par;
    out_res->epochs_run_serial = ep_ser;
    out_res->dropped_inserts = total_dropped;
    out_res->grow_count = total_grow;
    out_res->shrink_count = total_shrink;
    out_res->scrub_count = total_scrub;
    out_res->max_probe_steps = max_ps;
    out_res->total_probes = total_probes;
    out_res->kv_ops_exec = total_kv_exec;
    out_res->plan_scatter_bytes = plan.scatter_bytes;
    out_res->max_shard_peak_kv_bytes = max_shard_peak;
    out_res->probe_p50_us = probe_p50;
    out_res->compile_plan_p50_us = comp_p50;
    out_res->compile_plan_p99_us = comp_p99;
    out_res->exec_p50_us = ex_p50;
    out_res->exec_p95_us = ex_p95;
    out_res->exec_p99_us = ex_p99;
    out_res->e2e_1shot_p50_us = comp_p50 + ex_p50;
    out_res->e2e_1shot_p95_us = comp_p95 + ex_p95;
    out_res->e2e_1shot_p99_us = comp_p99 + ex_p99;

    const char *bname = (eff_simd == GNO_V92_SIMD_SSE2_128) ? "SSE2_128"
                      : (eff_simd == GNO_V92_SIMD_SWAR64)   ? "SWAR64"
                      : "SCALAR";
    strncpy(out_res->simd_backend_name, bname, sizeof(out_res->simd_backend_name) - 1u);
    out_res->simd_backend_name[sizeof(out_res->simd_backend_name) - 1u] = '\0';
    return 0;
}
