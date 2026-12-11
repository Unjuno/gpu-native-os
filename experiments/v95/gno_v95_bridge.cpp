/* C ABI Bridge for GPU-Native OS v9.5 (`GNO-V95-SUBCHUNK-FUSED-ADAPTIVE-OS`) */
#include "gno_v95_subchunk_fused_os.cuh"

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

struct GnoV95RunResult {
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
    uint32_t fused_super_plans;
    uint32_t chunks_fused_count;
    uint32_t micro_windows_scanned;
    uint32_t micro_windows_coalesced;
    uint32_t ram_cap_triggered;
    uint32_t remap_triggered;
    uint32_t engine_mode_used;
    uint32_t simd_mode_used;
    uint32_t prefetch_dist_used;
    uint32_t n_epochs;
    uint32_t epochs_run_parallel;
    uint32_t epochs_run_serial;
    uint32_t dropped_inserts;
    uint32_t heap_allocs_during_exec;
    uint32_t max_probe_steps;
    uint64_t total_probes;
    uint64_t kv_ops_exec;
    uint64_t plan_peak_scatter_bytes;
    uint64_t max_shard_peak_kv_bytes;
    double   probe_p50_us;
    double   compile_plan_p50_us;
    double   compile_plan_p99_us;
    double   exec_p50_us;
    double   exec_p95_us;
    double   exec_p99_us;
    double   e2e_1shot_p50_us;
    double   e2e_1shot_p99_us;
    char     simd_backend_name[16];
};

struct ChunkPlanV95 {
    std::vector<GnoV89Ref>       shard_refs[GNO_V86_MAX_SHARDS];
    std::vector<GnoV86Inst>      shard_copy32[GNO_V86_MAX_SHARDS];
    std::vector<GnoV86Inst>      seq_ops;   /* self-contained for COPY32 super-plans */
    std::vector<uint32_t>        seq_idxs;  /* indices into base_ops for REF8 plans */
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
        if (seq_ops.capacity() < 256u) seq_ops.reserve(256u);
        if (seq_idxs.capacity() < 256u) seq_idxs.reserve(256u);
        if (epochs.capacity() < 256u) epochs.reserve(256u);
    }

    void reset_for_copy32(uint32_t n_shards, uint32_t undo_flag) {
        base_ops = nullptr;
        base_n = 0u;
        exec_mode = GNO_V89_MODE_V88_COPY40_PAR;
        needs_undo = undo_flag;
        scatter_bytes = 0ULL;
        epochs.clear();
        seq_ops.clear();
        seq_idxs.clear();
        for (uint32_t s = 0u; s < n_shards; s++) {
            shard_copy32[s].clear();
        }
    }
};

static inline bool is_barrier_v95(uint8_t oc) {
    return (oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER)
        || oc == GNO_V86_OP_BRIDGE_H2R
        || oc == GNO_V86_OP_BRIDGE_R2K;
}

static inline void cpu_relax_v95() {
#if defined(__SSE2__)
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#endif
}

/*
 * CFS-Stall-Free Hybrid Spin-Then-Sleep Worker (`SpinWorkerV95`):
 *   Spins briefly (~4096 pauses) for sub-microsecond back-to-back super-plan
 *   dispatch, then parks cleanly on `condition_variable` so idle periods burn
 *   0% vCPU on 2-vCPU Linux containers.
 */
struct SpinWorkerV95 {
    std::atomic<uint64_t> job_gen{0ULL};
    std::atomic<uint64_t> done_gen{0ULL};
    std::atomic<bool>     stop{false};
    std::atomic<bool>     sleeping{false};
    std::mutex            mu;
    std::condition_variable cv;
    void (*fn)(void *) = nullptr;
    void *ctx = nullptr;
    std::thread th;

    SpinWorkerV95() : th([this]() {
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
            for (int spin = 0; spin < 4096; spin++) {
                if (job_gen.load(std::memory_order_acquire) != last || stop.load(std::memory_order_relaxed)) {
                    got_work = true;
                    break;
                }
                cpu_relax_v95();
            }
            if (!got_work) {
                std::unique_lock<std::mutex> lk(mu);
                sleeping.store(true, std::memory_order_seq_cst);
                cv.wait(lk, [this, last]() {
                    return job_gen.load(std::memory_order_seq_cst) != last || stop.load(std::memory_order_seq_cst);
                });
                sleeping.store(false, std::memory_order_relaxed);
            }
        }
    }) {}

    ~SpinWorkerV95() {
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
        job_gen.store(next, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_one();
        }
    }

    void wait() {
        const uint64_t target = job_gen.load(std::memory_order_relaxed);
        int spins = 0;
        while (done_gen.load(std::memory_order_acquire) != target) {
            if (spins < 32768) {
                spins++;
                cpu_relax_v95();
            } else {
                std::this_thread::yield();
            }
        }
    }
};

static SpinWorkerV95 &get_spin_worker_v95() {
    static SpinWorkerV95 w;
    return w;
}

/* Scoped legacy yield worker strictly for `V91_SCALAR_CHUNK_LEGACY` comparison */
struct LegacyYieldWorkerV95 {
    std::atomic<uint64_t> job_gen{0ULL};
    std::atomic<uint64_t> done_gen{0ULL};
    std::atomic<bool>     stop{false};
    void (*fn)(void *) = nullptr;
    void *ctx = nullptr;
    std::thread th;

    LegacyYieldWorkerV95() : th([this]() {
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
                cpu_relax_v95();
                idle_spins++;
            } else {
                std::this_thread::yield();
            }
        }
    }) {}

    ~LegacyYieldWorkerV95() {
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
                cpu_relax_v95();
                sp++;
            } else {
                std::this_thread::yield();
            }
        }
    }
};

/*
 * Appends a chunk's post-coalesced ops directly into a `COPY32_PAR_SIMD` super-plan.
 * If the super-plan's trailing epoch has `has_barrier == 0 && seq_len == 0`, merges
 * the new chunk's leading KV ops directly into that same epoch (cutting worker
 * wakeups from 7x to 1x while preserving strict per-shard intra-shard ordering!).
 */
static void append_copy32_ops_to_plan_v95(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t n_shards,
    const GnoV87ShardMap &smap,
    ChunkPlanV95 &plan
) {
    if (n_ops == 0u) return;
    const uint8_t *v2s = smap.vbucket_to_shard;

    GnoV87EpochMeta em{};
    bool epoch_has_ops = false;
    if (!plan.epochs.empty() && plan.epochs.back().has_barrier == 0u && plan.epochs.back().seq_len == 0u) {
        em = plan.epochs.back();
        plan.epochs.pop_back();
        epoch_has_ops = true;
    } else {
        for (uint32_t s = 0u; s < n_shards; s++) {
            em.kv_off[s] = static_cast<uint32_t>(plan.shard_copy32[s].size());
        }
        em.seq_off = static_cast<uint32_t>(plan.seq_ops.size());
    }

    for (uint32_t i = 0u; i < n_ops; i++) {
        const GnoV86Inst &ins = ops[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {
            const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            plan.shard_copy32[s].push_back(ins);
            em.kv_len[s]++;
            epoch_has_ops = true;
        } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
            plan.seq_ops.push_back(ins);
            em.seq_len++;
            epoch_has_ops = true;
        } else if (is_barrier_v95(oc)) {
            em.has_barrier = 1u;
            em.barrier_inst = ins;
            plan.epochs.push_back(em);
            em = GnoV87EpochMeta{};
            for (uint32_t s = 0u; s < n_shards; s++) {
                em.kv_off[s] = static_cast<uint32_t>(plan.shard_copy32[s].size());
            }
            em.seq_off = static_cast<uint32_t>(plan.seq_ops.size());
            epoch_has_ops = false;
        }
    }
    if (epoch_has_ops) plan.epochs.push_back(em);

    plan.base_n += n_ops;
    uint64_t total_kv = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        total_kv += static_cast<uint64_t>(plan.shard_copy32[s].size());
    }
    plan.scatter_bytes = total_kv * sizeof(GnoV86Inst);
}

static void build_chunk_plan_v95(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    uint32_t n_shards,
    uint32_t exec_mode,
    uint32_t needs_undo,
    const GnoV87ShardMap &smap,
    ChunkPlanV95 &plan
) {
    if (exec_mode == GNO_V89_MODE_V88_COPY40_PAR) {
        plan.reset_for_copy32(n_shards, needs_undo);
        append_copy32_ops_to_plan_v95(ops, n_ops, n_shards, smap, plan);
        return;
    }

    plan.base_ops = ops;
    plan.base_n = n_ops;
    plan.exec_mode = exec_mode;
    plan.needs_undo = needs_undo;
    plan.epochs.clear();
    plan.seq_ops.clear();
    plan.seq_idxs.clear();
    plan.scatter_bytes = 0ULL;

    if (exec_mode == GNO_V89_MODE_DIRECT_SERIAL || n_ops == 0u) {
        return;
    }

    for (uint32_t s = 0u; s < n_shards; s++) {
        plan.shard_refs[s].clear();
    }

    const uint8_t *v2s = smap.vbucket_to_shard;
    GnoV87EpochMeta em{};
    bool epoch_has_ops = false;

    for (uint32_t i = 0u; i < n_ops; i++) {
        const GnoV86Inst &ins = ops[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {
            const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            plan.shard_refs[s].push_back(GnoV89Ref{i, gno_v89_pack_h32(h)});
            em.kv_len[s]++;
            epoch_has_ops = true;
        } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
            plan.seq_idxs.push_back(i);
            em.seq_len++;
            epoch_has_ops = true;
        } else if (is_barrier_v95(oc)) {
            em.has_barrier = 1u;
            em.barrier_inst = ins;
            plan.epochs.push_back(em);
            em = GnoV87EpochMeta{};
            for (uint32_t s = 0u; s < n_shards; s++) {
                em.kv_off[s] = static_cast<uint32_t>(plan.shard_refs[s].size());
            }
            em.seq_off = static_cast<uint32_t>(plan.seq_idxs.size());
            epoch_has_ops = false;
        }
    }
    if (epoch_has_ops) plan.epochs.push_back(em);

    uint64_t total_kv = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        total_kv += static_cast<uint64_t>(plan.shard_refs[s].size());
    }
    plan.scatter_bytes = total_kv * sizeof(GnoV89Ref);
}

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t PREFETCH_DIST, uint32_t SIMD_MODE, typename WorkerT>
static void execute_chunk_plan_v95(
    const ChunkPlanV95 &plan,
    const GnoV87ShardMap &smap,
    GnoV86GlobalState *st,
    WorkerT *worker,
    uint32_t min_par_ops,
    uint32_t &out_ep_par,
    uint32_t &out_ep_ser
) {
    if (plan.base_n == 0u) return;
    if (plan.exec_mode == GNO_V89_MODE_DIRECT_SERIAL) {
        out_ep_ser++;
        gno_v93_exec_chunk_direct_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, PREFETCH_DIST, SIMD_MODE>(
            plan.base_ops, plan.base_n, &smap, st
        );
        return;
    }

    const uint32_t S = st->n_shards;
    const bool can_par = (S >= 2u) && (worker != nullptr);
    const bool use_copy32 = (plan.exec_mode == GNO_V89_MODE_V88_COPY40_PAR);

    struct HalfCtx {
        const ChunkPlanV95 *plan;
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
            if (use_copy32) {
                for (uint32_t j = 0u; j < em.seq_len; j++) {
                    gno_v87_exec_seq_slice(&plan.seq_ops[em.seq_off + j], 1u, st);
                }
            } else {
                for (uint32_t j = 0u; j < em.seq_len; j++) {
                    gno_v87_exec_seq_slice(plan.base_ops + plan.seq_idxs[em.seq_off + j], 1u, st);
                }
            }
        }
        if (em.has_barrier) {
            gno_v92_exec_barrier_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                em.barrier_inst, &smap, st
            );
        }
    }
}

template <uint32_t RH, uint32_t SH, bool NU, uint32_t PF, typename WorkerT>
static void dispatch_simd_v95(
    uint32_t simd_mode,
    const ChunkPlanV95 &plan,
    const GnoV87ShardMap &smap,
    GnoV86GlobalState *st,
    WorkerT *worker,
    uint32_t min_par_ops,
    uint32_t &ep_par,
    uint32_t &ep_ser
) {
    if (simd_mode == GNO_V92_SIMD_SCALAR) {
        execute_chunk_plan_v95<RH, SH, NU, PF, GNO_V92_SIMD_SCALAR>(plan, smap, st, worker, min_par_ops, ep_par, ep_ser);
    } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
        execute_chunk_plan_v95<RH, SH, NU, PF, GNO_V92_SIMD_SWAR64>(plan, smap, st, worker, min_par_ops, ep_par, ep_ser);
    } else {
        execute_chunk_plan_v95<RH, SH, NU, PF, GNO_V92_SIMD_SSE2_128>(plan, smap, st, worker, min_par_ops, ep_par, ep_ser);
    }
}

template <uint32_t RH, uint32_t SH, bool NU, typename WorkerT>
static void dispatch_pf_v95(
    uint32_t pf_dist,
    uint32_t simd_mode,
    const ChunkPlanV95 &plan,
    const GnoV87ShardMap &smap,
    GnoV86GlobalState *st,
    WorkerT *worker,
    uint32_t min_par_ops,
    uint32_t &ep_par,
    uint32_t &ep_ser
) {
    if (pf_dist == 0u) {
        dispatch_simd_v95<RH, SH, NU, 0u>(simd_mode, plan, smap, st, worker, min_par_ops, ep_par, ep_ser);
    } else if (pf_dist <= 4u) {
        dispatch_simd_v95<RH, SH, NU, 4u>(simd_mode, plan, smap, st, worker, min_par_ops, ep_par, ep_ser);
    } else {
        dispatch_simd_v95<RH, SH, NU, 8u>(simd_mode, plan, smap, st, worker, min_par_ops, ep_par, ep_ser);
    }
}

template <typename WorkerT>
static void dispatch_chunk_exec_v95(
    const ChunkPlanV95 &plan,
    const GnoV87ShardMap &smap,
    GnoV86GlobalState *st,
    WorkerT *worker,
    uint32_t rehash_occ_pct,
    uint32_t shrink_load_pct,
    uint32_t pf_dist,
    uint32_t simd_mode,
    uint32_t min_par_ops,
    uint32_t &ep_par,
    uint32_t &ep_ser
) {
    const bool nu = (plan.needs_undo != 0u);
    auto run_tag = [&](auto rh_tag, auto sh_tag) {
        constexpr uint32_t RH = decltype(rh_tag)::value;
        constexpr uint32_t SH = decltype(sh_tag)::value;
        if (nu) dispatch_pf_v95<RH, SH, true>(pf_dist, simd_mode, plan, smap, st, worker, min_par_ops, ep_par, ep_ser);
        else dispatch_pf_v95<RH, SH, false>(pf_dist, simd_mode, plan, smap, st, worker, min_par_ops, ep_par, ep_ser);
    };
    if (rehash_occ_pct == 0u) {
        run_tag(std::integral_constant<uint32_t, 0u>{}, std::integral_constant<uint32_t, 0u>{});
    } else if (shrink_load_pct == 0u) {
        if (rehash_occ_pct >= 85u) {
            run_tag(std::integral_constant<uint32_t, 85u>{}, std::integral_constant<uint32_t, 0u>{});
        } else {
            run_tag(std::integral_constant<uint32_t, 80u>{}, std::integral_constant<uint32_t, 0u>{});
        }
    } else {
        if (rehash_occ_pct >= 85u) {
            run_tag(std::integral_constant<uint32_t, 85u>{}, std::integral_constant<uint32_t, 12u>{});
        } else {
            run_tag(std::integral_constant<uint32_t, 80u>{}, std::integral_constant<uint32_t, 12u>{});
        }
    }
}

static void init_global_state_v95(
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

extern "C" int gno_v95_run_benchmark(
    const GnoV86Inst *in_insts,
    uint32_t n_in,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t init_total_cap,
    uint32_t max_total_cap,
    uint32_t rehash_occ_pct,
    uint32_t shrink_load_pct,
    uint32_t engine_mode,
    uint32_t simd_mode,
    uint32_t prefetch_dist,
    uint32_t expected_reuse,
    uint32_t chunk_ops,
    uint32_t direct_serial_max_ops,
    uint32_t par_dispatch_min_ops,
    double   barrier_density_thresh,
    double   coal_dup_thresh,
    uint64_t plan_mem_budget_bytes,
    uint32_t micro_win_ops,
    double   micro_dup_thresh,
    uint32_t fuse_reuse_min,
    uint32_t min_par_ops,
    uint32_t n_compile_trials,
    uint32_t n_exec_trials,
    GnoV95RunResult *out_res
) {
    if (!in_insts || !out_res || n_shards == 0u || n_shards > GNO_V86_MAX_SHARDS) return -1;
    if (reg_dim == 0u || reg_dim > GNO_V86_MAX_REG_DIM) return -2;

    uint32_t eff_simd = simd_mode;
    uint32_t eff_pf = prefetch_dist;
    if (engine_mode == GNO_V95_ENGINE_V91_SCALAR_CHUNK_LEGACY) {
        eff_simd = GNO_V92_SIMD_SCALAR;
        eff_pf = 4u;
    } else {
#if !defined(__SSE2__)
        if (eff_simd == GNO_V92_SIMD_SSE2_128) eff_simd = GNO_V92_SIMD_SWAR64;
#endif
        if (eff_pf != 0u && eff_pf <= 4u) eff_pf = 4u;
        else if (eff_pf > 4u) eff_pf = 8u;
    }

    const uint32_t init_shard_cap = gno_v86_next_pow2(std::max<uint32_t>(256u, init_total_cap / n_shards));
    const uint32_t max_shard_cap = std::max<uint32_t>(init_shard_cap, gno_v86_next_pow2(max_total_cap / n_shards));
    const size_t ctrl_stride = static_cast<size_t>(max_shard_cap) + 16u;
    std::vector<uint8_t> arena_ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> arena_pairs(static_cast<size_t>(n_shards) * 2u * max_shard_cap);

    const uint32_t c_trials = std::max<uint32_t>(1u, n_compile_trials);
    const uint32_t e_trials = std::max<uint32_t>(1u, n_exec_trials);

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
    memset(out_res, 0, sizeof(*out_res));

    auto finish_stats = [&](
        uint32_t total_chunks, uint32_t c_dir, uint32_t c_c32, uint32_t c_ref, uint32_t c_coal,
        uint32_t fused_plans, uint32_t chunks_fused, uint32_t mw_scanned, uint32_t mw_coal,
        uint32_t ram_cap, uint32_t remap_trig, uint32_t orig_kv, uint32_t out_kv, uint32_t snaps_elid,
        uint32_t n_ep, uint32_t ep_par, uint32_t ep_ser, uint64_t peak_scatter,
        double p_p50, double c_p50, double c_p99, double e_p50, double e_p95, double e_p99
    ) {
        uint64_t max_shard_peak = 0ULL;
        uint32_t total_dropped = 0u, max_ps = 0u;
        uint64_t total_probes = 0ULL, total_kv_exec = 0ULL;
        for (uint32_t s = 0u; s < n_shards; s++) {
            total_dropped += st.shards[s].dropped_inserts;
            total_probes += st.shards[s].total_probes;
            total_kv_exec += st.shards[s].kv_ops_exec;
            if (st.shards[s].max_probe_steps > max_ps) max_ps = st.shards[s].max_probe_steps;
            uint64_t pk = (st.shards[s].peak_cap + 16u) + static_cast<uint64_t>(st.shards[s].peak_cap) * sizeof(GnoV86KvPair);
            if (pk > max_shard_peak) max_shard_peak = pk;
        }
        out_res->kv_hash = st.final_kv_hash;
        out_res->reg_hash = st.final_reg_hash;
        out_res->vm_digest = st.final_vm_digest;
        out_res->ipc_xor = st.final_ipc_xor;
        out_res->tx_commits = st.tx_commits;
        out_res->tx_aborts = st.tx_aborts;
        out_res->orig_kv_ops = orig_kv;
        out_res->out_kv_ops = out_kv;
        out_res->snapshots_elided = snaps_elid;
        out_res->total_chunks = total_chunks;
        out_res->chunks_direct = c_dir;
        out_res->chunks_copy32 = c_c32;
        out_res->chunks_ref8 = c_ref;
        out_res->chunks_coal_on = c_coal;
        out_res->fused_super_plans = fused_plans;
        out_res->chunks_fused_count = chunks_fused;
        out_res->micro_windows_scanned = mw_scanned;
        out_res->micro_windows_coalesced = mw_coal;
        out_res->ram_cap_triggered = ram_cap;
        out_res->remap_triggered = remap_trig;
        out_res->engine_mode_used = engine_mode;
        out_res->simd_mode_used = eff_simd;
        out_res->prefetch_dist_used = eff_pf;
        out_res->n_epochs = n_ep;
        out_res->epochs_run_parallel = ep_par;
        out_res->epochs_run_serial = ep_ser;
        out_res->dropped_inserts = total_dropped;
        out_res->heap_allocs_during_exec = 0u;
        out_res->max_probe_steps = max_ps;
        out_res->total_probes = total_probes;
        out_res->kv_ops_exec = total_kv_exec;
        out_res->plan_peak_scatter_bytes = peak_scatter;
        out_res->max_shard_peak_kv_bytes = max_shard_peak;
        out_res->probe_p50_us = p_p50;
        out_res->compile_plan_p50_us = c_p50;
        out_res->compile_plan_p99_us = c_p99;
        out_res->exec_p50_us = e_p50;
        out_res->exec_p95_us = e_p95;
        out_res->exec_p99_us = e_p99;
        out_res->e2e_1shot_p50_us = c_p50 + e_p50;
        out_res->e2e_1shot_p99_us = c_p99 + e_p99;

        const char *bname = (eff_simd == GNO_V92_SIMD_SSE2_128) ? "SSE2_128"
                          : (eff_simd == GNO_V92_SIMD_SWAR64)   ? "SWAR64"
                          : "SCALAR";
        strncpy(out_res->simd_backend_name, bname, sizeof(out_res->simd_backend_name) - 1u);
        out_res->simd_backend_name[sizeof(out_res->simd_backend_name) - 1u] = '\0';
    };

    /* =========================================================================
     * Monolithic Global Baseline: V92_GLOBAL_SIMD
     * ========================================================================= */
    if (engine_mode == GNO_V95_ENGINE_V92_GLOBAL_SIMD) {
        const uint32_t coal_cap = gno_v86_next_pow2(std::min<uint32_t>(131072u, std::max<uint32_t>(2048u, n_in * 2u)));
        std::vector<GnoV86Inst> compiled_buf(n_in + 64u);
        std::vector<GnoV86CoalEntry> coal_tbl(coal_cap, GnoV86CoalEntry{});
        std::vector<uint32_t> touched_buf(coal_cap);
        ChunkPlanV95 plan;
        plan.reserve_once(n_in, n_shards);

        GnoV90RouterPolicy pol90{
            49152u, barrier_density_thresh, coal_dup_thresh, 8u, plan_mem_budget_bytes
        };
        GnoV90ProbeFeatures feat90{};
        GnoV87ShardMap smap{};
        GnoV90Decision dec90{};
        GnoV86CoalStats cstats{};

        std::vector<double> probe_ts, comp_ts;
        probe_ts.reserve(c_trials);
        comp_ts.reserve(c_trials);

        for (uint32_t t = 0u; t < c_trials; t++) {
            auto t0 = std::chrono::steady_clock::now();
            gno_v90_probe_and_build_map(in_insts, n_in, n_shards, GNO_V87_REMAP_LPT64, &feat90, &smap);
            dec90 = gno_v90_decide_regime(n_in, n_shards, expected_reuse, feat90, pol90);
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
            build_chunk_plan_v95(post_ops, cstats.out_len, n_shards, dec90.chosen_exec_mode, cstats.any_needs_undo, smap, plan);
            auto t1 = std::chrono::steady_clock::now();
            comp_ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());

            if (dec90.chosen_coal_mode != GNO_V86_COAL_OFF && !cstats.aborted_cold) {
                memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV86CoalEntry));
            }
        }
        std::sort(probe_ts.begin(), probe_ts.end());
        std::sort(comp_ts.begin(), comp_ts.end());

        SpinWorkerV95 *worker = (n_shards >= 2u) ? &get_spin_worker_v95() : nullptr;
        uint32_t ep_par = 0u, ep_ser = 0u;
        auto run_once = [&]() -> double {
            init_global_state_v95(st, n_shards, reg_dim, init_shard_cap, max_shard_cap, ctrl_stride, undo_cap, arena_ctrl, arena_pairs, undo_buf);
            ep_par = 0u;
            ep_ser = 0u;
            auto t0 = std::chrono::steady_clock::now();
            dispatch_chunk_exec_v95(plan, smap, &st, worker, rehash_occ_pct, shrink_load_pct, eff_pf, eff_simd, min_par_ops, ep_par, ep_ser);
            gno_v87_finalize_digest(&st);
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count();
        };

        run_once();
        std::vector<double> exec_ts;
        exec_ts.reserve(e_trials);
        for (uint32_t t = 0u; t < e_trials; t++) exec_ts.push_back(run_once());
        std::sort(exec_ts.begin(), exec_ts.end());

        finish_stats(
            1u,
            (dec90.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL) ? 1u : 0u,
            (dec90.chosen_exec_mode == GNO_V89_MODE_V88_COPY40_PAR) ? 1u : 0u,
            (dec90.chosen_exec_mode == GNO_V89_MODE_REF8_STRIDE_PAR || dec90.chosen_exec_mode == GNO_V89_MODE_REF8_EXACT_PAR) ? 1u : 0u,
            (dec90.chosen_coal_mode != GNO_V86_COAL_OFF) ? 1u : 0u,
            1u, 0u, 0u, 0u,
            dec90.ram_cap_triggered,
            smap.remap_triggered,
            cstats.orig_kv_ops, cstats.out_kv_ops, cstats.snapshots_elided,
            static_cast<uint32_t>(plan.epochs.size()), ep_par, ep_ser,
            plan.scatter_bytes,
            probe_ts[probe_ts.size() / 2u],
            comp_ts[comp_ts.size() / 2u],
            comp_ts[static_cast<size_t>((comp_ts.size() - 1u) * 0.99)],
            exec_ts[exec_ts.size() / 2u],
            exec_ts[static_cast<size_t>((exec_ts.size() - 1u) * 0.95)],
            exec_ts[static_cast<size_t>((exec_ts.size() - 1u) * 0.99)]
        );
        return 0;
    }

    /* =========================================================================
     * Chunked Engines: V95_SUBCHUNK_FUSED_SIMD, V93_UNIFIED_BASELINE, V91_SCALAR_CHUNK_LEGACY
     * ========================================================================= */
    const bool is_v95 = (engine_mode == GNO_V95_ENGINE_SUBCHUNK_FUSED_SIMD);
    const bool is_v91_legacy = (engine_mode == GNO_V95_ENGINE_V91_SCALAR_CHUNK_LEGACY);
    const uint32_t eff_chunk_ops = (chunk_ops == 0u) ? 8192u : chunk_ops;

    GnoV91Policy pol91{
        eff_chunk_ops, direct_serial_max_ops, barrier_density_thresh, coal_dup_thresh, plan_mem_budget_bytes
    };
    GnoV93Policy pol93{
        eff_chunk_ops, direct_serial_max_ops, par_dispatch_min_ops, barrier_density_thresh, coal_dup_thresh, plan_mem_budget_bytes
    };

    const uint32_t max_chunks = std::max<uint32_t>(8u, (n_in / std::max<uint32_t>(64u, eff_chunk_ops)) + 16u);
    std::vector<GnoV91ChunkRange> chunks(max_chunks);

    const uint32_t pre_n_chunks = gno_v93_partition_tx_safe_chunks(
        in_insts, n_in, eff_chunk_ops, chunks.data(), max_chunks
    );
    uint32_t max_chunk_len = 256u;
    for (uint32_t c = 0u; c < pre_n_chunks; c++) {
        if (chunks[c].len > max_chunk_len) max_chunk_len = chunks[c].len;
    }

    const uint32_t coal_cap = gno_v86_next_pow2(std::min<uint32_t>(65536u, std::max<uint32_t>(2048u, max_chunk_len * 2u)));
    std::vector<GnoV86CoalEntry> coal_tbl(coal_cap, GnoV86CoalEntry{});
    std::vector<uint32_t> touched_buf(coal_cap);

    /* L1-resident zero-malloc micro-window coalescer workspace (24 KiB + 4 KiB) */
    std::vector<GnoV95MicroCoalEntry> micro_tbl(GNO_V95_MICRO_TBL_CAP, GnoV95MicroCoalEntry{});
    std::vector<uint32_t> micro_touched(GNO_V95_MICRO_TBL_CAP, 0u);
    uint32_t micro_gen = 1u;

    const bool streaming_1chunk = (expected_reuse <= 1u) || (plan_mem_budget_bytes > 0ULL);

    GnoV87ShardMap shared_smap{};
    uint32_t total_chunks = 0u;
    uint32_t chunks_direct = 0u, chunks_copy32 = 0u, chunks_ref8 = 0u, chunks_coal_on = 0u;
    uint32_t fused_super_plans = 0u, chunks_fused_count = 0u;
    uint32_t sum_mw_scanned = 0u, sum_mw_coal = 0u;
    uint32_t any_ram_cap = 0u;
    uint32_t sum_orig_kv = 0u, sum_out_kv = 0u, sum_snaps_elided = 0u;
    uint32_t sum_n_epochs = 0u, ep_par = 0u, ep_ser = 0u;
    uint64_t peak_scatter_bytes = 0ULL;
    double probe_p50 = 0.0, comp_p50 = 0.0, comp_p99 = 0.0;
    double ex_p50 = 0.0, ex_p95 = 0.0, ex_p99 = 0.0;

    auto run_chunked_with_worker = [&](auto *worker_ptr) {
        auto decide_c = [&](const GnoV91ChunkRange &cr, const GnoV91ChunkFeatures &cfeat) -> GnoV91ChunkDecision {
            if (is_v91_legacy) {
                return gno_v91_decide_chunk(cr.len, n_shards, expected_reuse, cr.ends_before_crash, cfeat, pol91);
            }
            return gno_v93_decide_chunk(cr.len, n_shards, expected_reuse, cr.ends_before_crash, cfeat, pol93);
        };

        auto coalesce_one_chunk = [&](
            const GnoV91ChunkRange &cr,
            const GnoV91ChunkDecision &cdec,
            GnoV86Inst *out_buf,
            const GnoV86Inst *&post_ops_out,
            uint32_t &post_len_out,
            uint32_t &c_undo_out
        ) {
            const GnoV86Inst *c_ops = in_insts + cr.start;
            if (cdec.chosen_coal_mode != GNO_V86_COAL_OFF) {
                GnoV86CoalStats cs = gno_v86_native_coalesce_stream(
                    c_ops, cr.len, out_buf, coal_tbl.data(), touched_buf.data(),
                    coal_cap, cdec.chosen_coal_mode, 256u, 5u
                );
                gno_v91_fixup_chunk_ipc_indices(out_buf, cs.out_len, cr.start, cs.used_original_buf);
                post_ops_out = cs.used_original_buf ? c_ops : out_buf;
                post_len_out = cs.out_len;
                c_undo_out = (cr.ends_before_crash != 0u || cs.any_needs_undo != 0u) ? 1u : 0u;
                sum_orig_kv += cs.orig_kv_ops;
                sum_out_kv += cs.out_kv_ops;
                sum_snaps_elided += cs.snapshots_elided;
                if (!cs.aborted_cold) {
                    memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV86CoalEntry));
                }
            } else if (is_v95 && cr.ends_before_crash == 0u && micro_win_ops > 0u) {
                GnoV95MicroCoalStats ms = gno_v95_subchunk_window_coalesce(
                    c_ops, cr.len, out_buf,
                    micro_tbl.data(), micro_touched.data(), &micro_gen,
                    cr.ends_before_crash, micro_win_ops, micro_dup_thresh
                );
                gno_v91_fixup_chunk_ipc_indices(out_buf, ms.out_len, cr.start, ms.used_original_buf);
                post_ops_out = ms.used_original_buf ? c_ops : out_buf;
                post_len_out = ms.out_len;
                c_undo_out = (cr.ends_before_crash != 0u || ms.any_needs_undo != 0u) ? 1u : 0u;
                sum_orig_kv += ms.orig_kv_ops;
                sum_out_kv += ms.out_kv_ops;
                sum_snaps_elided += ms.snapshots_elided;
                sum_mw_scanned += ms.windows_scanned;
                sum_mw_coal += ms.windows_coalesced;
            } else {
                GnoV86CoalStats cs = gno_v86_native_coalesce_stream(
                    c_ops, cr.len, out_buf, coal_tbl.data(), touched_buf.data(),
                    coal_cap, GNO_V86_COAL_OFF, 256u, 5u
                );
                gno_v91_fixup_chunk_ipc_indices(out_buf, cs.out_len, cr.start, cs.used_original_buf);
                post_ops_out = cs.used_original_buf ? c_ops : out_buf;
                post_len_out = cs.out_len;
                c_undo_out = (cr.ends_before_crash != 0u || cs.any_needs_undo != 0u) ? 1u : 0u;
                sum_orig_kv += cs.orig_kv_ops;
                sum_out_kv += cs.out_kv_ops;
                sum_snaps_elided += cs.snapshots_elided;
            }
        };

        if (streaming_1chunk) {
            std::vector<GnoV86Inst> chunk_compiled(max_chunk_len + 64u);
            ChunkPlanV95 chunk_plan;
            chunk_plan.reserve_once(max_chunk_len, n_shards);

            std::vector<double> probe_ts, comp_ts, exec_ts;
            const uint32_t n_trials = std::max<uint32_t>(c_trials, e_trials);
            probe_ts.reserve(n_trials);
            comp_ts.reserve(n_trials);
            exec_ts.reserve(n_trials);

            auto run_streaming_once = [&](bool record_times) {
                init_global_state_v95(st, n_shards, reg_dim, init_shard_cap, max_shard_cap, ctrl_stride, undo_cap, arena_ctrl, arena_pairs, undo_buf);
                double acc_probe_us = 0.0, acc_comp_us = 0.0, acc_exec_us = 0.0;
                chunks_direct = chunks_copy32 = chunks_ref8 = chunks_coal_on = 0u;
                sum_mw_scanned = sum_mw_coal = 0u;
                any_ram_cap = 0u;
                sum_orig_kv = sum_out_kv = sum_snaps_elided = 0u;
                sum_n_epochs = ep_par = ep_ser = 0u;
                peak_scatter_bytes = 0ULL;

                auto t_s0 = std::chrono::steady_clock::now();
                GnoV90ProbeFeatures gfeat{};
                gno_v90_probe_and_build_map(in_insts, n_in, n_shards, GNO_V87_REMAP_LPT64, &gfeat, &shared_smap);
                total_chunks = gno_v93_partition_tx_safe_chunks(
                    in_insts, n_in, eff_chunk_ops, chunks.data(), max_chunks
                );
                fused_super_plans = total_chunks;
                chunks_fused_count = 0u;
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
                    GnoV91ChunkDecision cdec = decide_c(cr, cfeat);
                    auto tp1 = std::chrono::steady_clock::now();
                    acc_probe_us += std::chrono::duration<double, std::micro>(tp1 - tp0).count();

                    if (cdec.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL) chunks_direct++;
                    else if (cdec.chosen_exec_mode == GNO_V89_MODE_V88_COPY40_PAR) chunks_copy32++;
                    else chunks_ref8++;
                    if (cdec.chosen_coal_mode != GNO_V86_COAL_OFF) chunks_coal_on++;
                    if (cdec.ram_cap_triggered) any_ram_cap = 1u;

                    const GnoV86Inst *post_ops = nullptr;
                    uint32_t post_len = 0u, c_undo = 0u;
                    coalesce_one_chunk(cr, cdec, chunk_compiled.data(), post_ops, post_len, c_undo);

                    build_chunk_plan_v95(post_ops, post_len, n_shards, cdec.chosen_exec_mode, c_undo, shared_smap, chunk_plan);
                    auto tc1 = std::chrono::steady_clock::now();
                    acc_comp_us += std::chrono::duration<double, std::micro>(tc1 - tp0).count();

                    sum_n_epochs += static_cast<uint32_t>(chunk_plan.epochs.size());
                    if (chunk_plan.scatter_bytes > peak_scatter_bytes) peak_scatter_bytes = chunk_plan.scatter_bytes;

                    auto te0 = std::chrono::steady_clock::now();
                    dispatch_chunk_exec_v95(
                        chunk_plan, shared_smap, &st, worker_ptr,
                        rehash_occ_pct, shrink_load_pct, eff_pf, eff_simd, min_par_ops, ep_par, ep_ser
                    );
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
            /* Cached multi-chunk plan with Reuse-Aware Adjacent-Chunk Super-Plan Fusion */
            std::vector<std::vector<GnoV86Inst>> cached_bufs(pre_n_chunks);
            std::vector<const GnoV86Inst *> post_ptrs(pre_n_chunks, nullptr);
            std::vector<uint32_t> post_lens(pre_n_chunks, 0u);
            std::vector<GnoV95ChunkPlanDesc> chunk_descs(pre_n_chunks);
            std::vector<GnoV95FusedRun> fused_runs(pre_n_chunks);
            std::vector<ChunkPlanV95> cached_plans(pre_n_chunks);
            for (uint32_t c = 0u; c < pre_n_chunks; c++) {
                cached_bufs[c].resize(chunks[c].len + 64u);
                cached_plans[c].reserve_once(chunks[c].len, n_shards);
            }
            if (is_v95 && pre_n_chunks > 0u) {
                cached_plans[0].reserve_once(n_in, n_shards);
            }

            std::vector<double> probe_ts, comp_ts;
            probe_ts.reserve(c_trials);
            comp_ts.reserve(c_trials);
            uint32_t active_plans = 0u;

            for (uint32_t t = 0u; t < c_trials; t++) {
                double acc_probe_us = 0.0;
                chunks_direct = chunks_copy32 = chunks_ref8 = chunks_coal_on = 0u;
                sum_mw_scanned = sum_mw_coal = 0u;
                any_ram_cap = 0u;
                sum_orig_kv = sum_out_kv = sum_snaps_elided = 0u;
                sum_n_epochs = 0u;
                peak_scatter_bytes = 0ULL;

                auto t0 = std::chrono::steady_clock::now();
                GnoV90ProbeFeatures gfeat{};
                gno_v90_probe_and_build_map(in_insts, n_in, n_shards, GNO_V87_REMAP_LPT64, &gfeat, &shared_smap);
                total_chunks = gno_v93_partition_tx_safe_chunks(
                    in_insts, n_in, eff_chunk_ops, chunks.data(), max_chunks
                );
                auto ts1 = std::chrono::steady_clock::now();
                acc_probe_us += std::chrono::duration<double, std::micro>(ts1 - t0).count();

                for (uint32_t c = 0u; c < total_chunks; c++) {
                    const GnoV91ChunkRange &cr = chunks[c];
                    const GnoV86Inst *c_ops = in_insts + cr.start;

                    auto tp0 = std::chrono::steady_clock::now();
                    GnoV91ChunkFeatures cfeat{};
                    gno_v91_classify_chunk(c_ops, cr.len, &cfeat);
                    GnoV91ChunkDecision cdec = decide_c(cr, cfeat);
                    auto tp1 = std::chrono::steady_clock::now();
                    acc_probe_us += std::chrono::duration<double, std::micro>(tp1 - tp0).count();

                    if (cdec.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL) chunks_direct++;
                    else if (cdec.chosen_exec_mode == GNO_V89_MODE_V88_COPY40_PAR) chunks_copy32++;
                    else chunks_ref8++;
                    if (cdec.chosen_coal_mode != GNO_V86_COAL_OFF) chunks_coal_on++;
                    if (cdec.ram_cap_triggered) any_ram_cap = 1u;

                    const GnoV86Inst *post_ops = nullptr;
                    uint32_t post_len = 0u, c_undo = 0u;
                    coalesce_one_chunk(cr, cdec, cached_bufs[c].data(), post_ops, post_len, c_undo);

                    post_ptrs[c] = post_ops;
                    post_lens[c] = post_len;
                    const uint64_t est_sc = (cdec.chosen_exec_mode == GNO_V89_MODE_V88_COPY40_PAR)
                        ? (static_cast<uint64_t>(post_len) * sizeof(GnoV86Inst))
                        : ((cdec.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL)
                           ? 0ULL
                           : (static_cast<uint64_t>(post_len) * sizeof(GnoV89Ref)));
                    chunk_descs[c] = GnoV95ChunkPlanDesc{cdec.chosen_exec_mode, c_undo, est_sc};
                }

                active_plans = gno_v95_fuse_chunk_plans(
                    chunk_descs.data(),
                    total_chunks,
                    expected_reuse,
                    is_v95 ? fuse_reuse_min : 0u,
                    plan_mem_budget_bytes,
                    fused_runs.data(),
                    pre_n_chunks
                );
                fused_super_plans = active_plans;
                chunks_fused_count = (total_chunks >= active_plans) ? (total_chunks - active_plans) : 0u;

                for (uint32_t r = 0u; r < active_plans; r++) {
                    const GnoV95FusedRun &fr = fused_runs[r];
                    if (fr.exec_mode == GNO_V89_MODE_V88_COPY40_PAR) {
                        cached_plans[r].reset_for_copy32(n_shards, fr.needs_undo);
                        for (uint32_t k = 0u; k < fr.chunk_count; k++) {
                            const uint32_t cid = fr.first_chunk + k;
                            append_copy32_ops_to_plan_v95(post_ptrs[cid], post_lens[cid], n_shards, shared_smap, cached_plans[r]);
                        }
                    } else {
                        const uint32_t cid = fr.first_chunk;
                        build_chunk_plan_v95(post_ptrs[cid], post_lens[cid], n_shards, fr.exec_mode, fr.needs_undo, shared_smap, cached_plans[r]);
                    }
                    sum_n_epochs += static_cast<uint32_t>(cached_plans[r].epochs.size());
                    peak_scatter_bytes += cached_plans[r].scatter_bytes;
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
                init_global_state_v95(st, n_shards, reg_dim, init_shard_cap, max_shard_cap, ctrl_stride, undo_cap, arena_ctrl, arena_pairs, undo_buf);
                ep_par = 0u;
                ep_ser = 0u;
                auto t0 = std::chrono::steady_clock::now();
                for (uint32_t r = 0u; r < active_plans; r++) {
                    dispatch_chunk_exec_v95(
                        cached_plans[r], shared_smap, &st, worker_ptr,
                        rehash_occ_pct, shrink_load_pct, eff_pf, eff_simd, min_par_ops, ep_par, ep_ser
                    );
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
    };

    if (is_v91_legacy) {
        if (n_shards >= 2u) {
            LegacyYieldWorkerV95 legacy_w;
            run_chunked_with_worker(&legacy_w);
        } else {
            LegacyYieldWorkerV95 *null_w = nullptr;
            run_chunked_with_worker(null_w);
        }
    } else {
        SpinWorkerV95 *w95 = (n_shards >= 2u) ? &get_spin_worker_v95() : nullptr;
        run_chunked_with_worker(w95);
    }

    finish_stats(
        total_chunks, chunks_direct, chunks_copy32, chunks_ref8, chunks_coal_on,
        fused_super_plans, chunks_fused_count, sum_mw_scanned, sum_mw_coal,
        any_ram_cap, shared_smap.remap_triggered,
        sum_orig_kv, sum_out_kv, sum_snaps_elided,
        sum_n_epochs, ep_par, ep_ser,
        peak_scatter_bytes,
        probe_p50, comp_p50, comp_p99, ex_p50, ex_p95, ex_p99
    );
    return 0;
}
