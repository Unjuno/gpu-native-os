/* C ABI Bridge for GPU-Native OS v9.4 (`GNO-V94-SPECULATIVE-TX-CONFLICT-OS`) */
#include "gno_v94_speculative_tx_os.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

struct GnoV94RunResult {
    uint64_t kv_hash;
    uint64_t reg_hash;
    uint64_t vm_digest;
    uint64_t ipc_xor;
    uint32_t tx_commits;
    uint32_t tx_aborts;
    uint32_t total_txs;
    uint32_t spec_batches_committed;
    uint32_t spec_txs_attempted;
    uint32_t spec_txs_committed_parallel;
    uint32_t spec_txs_rolled_back;
    uint32_t conflict_abort_count;
    uint32_t explicit_abort_count;
    uint32_t bloom_false_positives;
    uint32_t adaptive_throttles;
    uint32_t final_batch_size;
    uint32_t simd_mode_used;
    uint32_t dropped_inserts;
    uint32_t grow_count;
    uint32_t shrink_count;
    uint32_t scrub_count;
    uint32_t max_probe_steps;
    uint64_t total_probes;
    uint64_t kv_ops_exec;
    double   recomputation_rate;
    double   conflict_rate;
    double   exec_p50_us;
    double   exec_p95_us;
    double   exec_p99_us;
    char     simd_backend_name[16];
};

/* Hybrid Spin-Then-Sleep Worker (parks cleanly on CV to avoid CFS throttling) */
struct SpinWorkerV94 {
    std::atomic<uint64_t> job_gen{0ULL};
    std::atomic<uint64_t> done_gen{0ULL};
    std::atomic<bool>     stop{false};
    std::atomic<bool>     sleeping{false};
    std::mutex            mu;
    std::condition_variable cv;
    void (*fn)(void *) = nullptr;
    void *ctx = nullptr;
    std::thread th;

    SpinWorkerV94() : th([this]() {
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
            for (int spin = 0; spin < 1000; spin++) {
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
                sleeping.store(true, std::memory_order_seq_cst);
                cv.wait(lk, [this, last]() {
                    return job_gen.load(std::memory_order_seq_cst) != last || stop.load(std::memory_order_seq_cst);
                });
                sleeping.store(false, std::memory_order_seq_cst);
            }
        }
    }) {}

    ~SpinWorkerV94() {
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

static SpinWorkerV94 &get_spin_worker_v94() {
    static SpinWorkerV94 w;
    return w;
}

struct V94ScratchBuffers {
    std::vector<GnoV94KeySlot> conflict_slots;
    std::vector<uint64_t>      batch_hashes;
    std::vector<GnoV89Ref>     shard_refs[GNO_V86_MAX_SHARDS];
    uint32_t                   conflict_gen = 1u;

    void ensure(uint32_t conflict_cap, uint32_t n_shards, uint32_t est_batch_ops) {
        if (conflict_slots.size() < conflict_cap) {
            conflict_slots.assign(conflict_cap, GnoV94KeySlot{});
            conflict_gen = 1u;
        }
        if (batch_hashes.size() < 16384u) {
            batch_hashes.resize(16384u, 0ULL);
        }
        for (uint32_t s = 0u; s < n_shards; s++) {
            if (shard_refs[s].capacity() < est_batch_ops) {
                shard_refs[s].reserve(est_batch_ops);
            }
        }
    }
};

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE>
struct ParShardRefWaveCtx {
    const GnoV86Inst *base_ops;
    const std::vector<GnoV89Ref> *shard_refs;
    GnoV86GlobalState *st;
    uint32_t s_begin;
    uint32_t s_end;

    static void run(void *p) {
        auto *c = static_cast<ParShardRefWaveCtx *>(p);
        for (uint32_t s = c->s_begin; s < c->s_end; s++) {
            if (!c->shard_refs[s].empty()) {
                gno_v92_exec_ref_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 8u, SIMD_MODE>(
                    c->base_ops,
                    c->shard_refs[s].data(),
                    static_cast<uint32_t>(c->shard_refs[s].size()),
                    &c->st->shards[s]
                );
            }
        }
    }
};

template <uint32_t REHASH_OCC_PCT, uint32_t SHRINK_LOAD_PCT, bool NEEDS_UNDO, uint32_t SIMD_MODE>
static void execute_stream_v94(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    const GnoV87ShardMap *smap,
    uint32_t engine_mode,
    uint32_t max_batch_size,
    uint32_t conflict_abort_thresh,
    uint32_t min_par_ops,
    V94ScratchBuffers &bufs,
    GnoV86GlobalState *st,
    GnoV94SpecStats *stats
) {
    memset(stats, 0, sizeof(*stats));
    if (max_batch_size < 1u) max_batch_size = 1u;
    if (max_batch_size > GNO_V94_MAX_SPEC_BATCH) max_batch_size = GNO_V94_MAX_SPEC_BATCH;

    uint32_t cur_batch_size = (engine_mode == GNO_V94_ENGINE_SERIAL_BARRIER) ? 1u : max_batch_size;
    uint32_t clean_streak = 0u;
    uint32_t cooldown = 0u;

    const uint32_t n_shards = st->n_shards;
    const uint8_t *v2s = smap->vbucket_to_shard;

    GnoV94ConflictScratch sc{};
    sc.slots = bufs.conflict_slots.data();
    sc.batch_hashes = bufs.batch_hashes.data();
    sc.cap = static_cast<uint32_t>(bufs.conflict_slots.size());
    sc.mask = sc.cap - 1u;
    sc.hashes_cap = static_cast<uint32_t>(bufs.batch_hashes.size());
    sc.gen = bufs.conflict_gen;
    sc.used = 0u;

    GnoV94TxSpan spans[GNO_V94_MAX_SPEC_BATCH];

    uint32_t i = 0u;
    while (i < n_ops) {
        const GnoV86Inst &ins = ops[i];
        const uint8_t oc = ins.op;

        if (!st->in_tx && oc == GNO_V86_OP_TX_BEGIN) {
            if (cur_batch_size <= 1u) {
                GnoV94TxSpan sp{};
                if (gno_v94_try_parse_spec_tx(ops, n_ops, i, &sp)) {
                    gno_v94_exec_single_tx_serial<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                        ops, sp, smap, st
                    );
                    stats->total_txs++;
                    if (sp.explicit_abort) stats->explicit_abort_count++;
                    if (engine_mode == GNO_V94_ENGINE_ADAPTIVE_SPEC && max_batch_size > 1u) {
                        if (cooldown > 0u) {
                            cooldown--;
                        } else {
                            cur_batch_size = 2u;
                            clean_streak = 0u;
                        }
                    }
                    i = sp.end_idx + 1u;
                    continue;
                }
            } else {
                uint32_t nb = 0u;
                uint32_t cursor = i;
                while (nb < cur_batch_size && cursor < n_ops && ops[cursor].op == GNO_V86_OP_TX_BEGIN) {
                    if (!gno_v94_try_parse_spec_tx(ops, n_ops, cursor, &spans[nb])) break;
                    cursor = spans[nb].end_idx + 1u;
                    nb++;
                }

                if (nb == 1u) {
                    gno_v94_exec_single_tx_serial<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                        ops, spans[0], smap, st
                    );
                    stats->total_txs++;
                    if (spans[0].explicit_abort) stats->explicit_abort_count++;
                    i = spans[0].end_idx + 1u;
                    continue;
                } else if (nb >= 2u) {
                    uint32_t n_conf = 0u;
                    uint32_t n_fp = 0u;
                    gno_v94_detect_tx_conflicts<SIMD_MODE>(ops, spans, nb, &sc, &n_conf, &n_fp);

                    stats->total_txs += nb;
                    stats->spec_txs_attempted += nb;
                    stats->conflict_abort_count += n_conf;
                    stats->spec_txs_rolled_back += n_conf;
                    stats->bloom_false_positives += n_fp;

                    /* Gather all CONFLICT_FREE committing TXs into zero-copy 8B GnoV89Ref shard slices */
                    for (uint32_t s = 0u; s < n_shards; s++) bufs.shard_refs[s].clear();
                    uint32_t n_par_commit = 0u;
                    uint32_t total_par_kv = 0u;

                    for (uint32_t t = 0u; t < nb; t++) {
                        const GnoV94TxSpan &sp = spans[t];
                        if (sp.status == GNO_V94_TX_CONFLICT_FREE && sp.explicit_abort == 0u) {
                            n_par_commit++;
                            const uint64_t *th = sc.batch_hashes + sp.hash_off;
                            for (uint32_t j = 0u; j < sp.body_len; j++) {
                                const uint32_t op_idx = sp.body_start + j;
                                const GnoV86Inst &bi = ops[op_idx];
                                if (bi.op <= GNO_V86_OP_DEL) {
                                    const uint64_t h = th[j];
                                    const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
                                    bufs.shard_refs[s].push_back(GnoV89Ref{op_idx, gno_v89_pack_h32(h)});
                                    total_par_kv++;
                                } else if (bi.op == GNO_V86_OP_IPC_PUSH) {
                                    gno_v87_exec_seq_slice(&bi, 1u, st);
                                }
                            }
                        }
                    }

                    /* Execute CONFLICT_FREE wave with 8-way prefetched 16-lane SIMD shard slices */
                    if (n_par_commit > 0u) {
                        if (n_shards >= 2u && total_par_kv >= min_par_ops) {
                            SpinWorkerV94 &worker = get_spin_worker_v94();
                            const uint32_t mid = n_shards >> 1;
                            ParShardRefWaveCtx<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE> wctx{
                                ops, bufs.shard_refs, st, 0u, mid
                            };
                            worker.dispatch(&ParShardRefWaveCtx<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>::run, &wctx);
                            for (uint32_t s = mid; s < n_shards; s++) {
                                if (!bufs.shard_refs[s].empty()) {
                                    gno_v92_exec_ref_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 8u, SIMD_MODE>(
                                        ops,
                                        bufs.shard_refs[s].data(),
                                        static_cast<uint32_t>(bufs.shard_refs[s].size()),
                                        &st->shards[s]
                                    );
                                }
                            }
                            worker.wait();
                        } else {
                            for (uint32_t s = 0u; s < n_shards; s++) {
                                if (!bufs.shard_refs[s].empty()) {
                                    gno_v92_exec_ref_slice_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, 8u, SIMD_MODE>(
                                        ops,
                                        bufs.shard_refs[s].data(),
                                        static_cast<uint32_t>(bufs.shard_refs[s].size()),
                                        &st->shards[s]
                                    );
                                }
                            }
                        }
                        for (uint32_t s = 0u; s < n_shards; s++) {
                            gno_v86_maybe_rehash<REHASH_OCC_PCT, SHRINK_LOAD_PCT>(&st->shards[s]);
                        }
                        st->tx_commits += n_par_commit;
                        stats->spec_batches_committed++;
                        stats->spec_txs_committed_parallel += n_par_commit;
                    }

                    /* Execute CONFLICT_FREE explicit-abort TXs with isolated undo rollback */
                    for (uint32_t t = 0u; t < nb; t++) {
                        if (spans[t].status == GNO_V94_TX_CONFLICT_FREE && spans[t].explicit_abort != 0u) {
                            gno_v94_exec_single_tx_serial<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                                ops, spans[t], smap, st
                            );
                            stats->explicit_abort_count++;
                        }
                    }

                    /* Deterministically re-execute CONFLICTING TXs in exact program order */
                    if (n_conf > 0u) {
                        for (uint32_t t = 0u; t < nb; t++) {
                            if (spans[t].status == GNO_V94_TX_CONFLICTING) {
                                gno_v94_exec_single_tx_serial<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(
                                    ops, spans[t], smap, st
                                );
                                if (spans[t].explicit_abort) stats->explicit_abort_count++;
                            }
                        }
                    }

                    /* Adaptive batch size throttling (AIMD) */
                    if (engine_mode == GNO_V94_ENGINE_ADAPTIVE_SPEC) {
                        const uint32_t conflict_pct = (n_conf * 100u) / nb;
                        if (conflict_pct > conflict_abort_thresh) {
                            cur_batch_size = cur_batch_size >> 1;
                            if (cur_batch_size < 1u) cur_batch_size = 1u;
                            clean_streak = 0u;
                            if (cur_batch_size == 1u) cooldown = 16u;
                            stats->adaptive_throttles++;
                        } else if (n_conf == 0u) {
                            clean_streak++;
                            if (clean_streak >= 2u && cur_batch_size < max_batch_size) {
                                cur_batch_size = cur_batch_size << 1;
                                if (cur_batch_size > max_batch_size) cur_batch_size = max_batch_size;
                                clean_streak = 0u;
                            }
                        } else {
                            clean_streak = 0u;
                        }
                    }

                    i = spans[nb - 1u].end_idx + 1u;
                    continue;
                }
            }
        }

        if (oc <= GNO_V86_OP_DEL) {
            const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            if (NEEDS_UNDO || st->in_tx) {
                gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, true, SIMD_MODE>(&st->shards[s], ins, h);
            } else {
                gno_v92_shard_op_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, false, SIMD_MODE>(&st->shards[s], ins, h);
            }
        } else if (oc == GNO_V86_OP_IPC_PUSH || (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END)) {
            gno_v87_exec_seq_slice(&ins, 1u, st);
        } else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
                   oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {
            gno_v92_exec_barrier_simd<REHASH_OCC_PCT, SHRINK_LOAD_PCT, NEEDS_UNDO, SIMD_MODE>(ins, smap, st);
        }
        i++;
    }

    /* Persist monotonic generation counter across trials! */
    bufs.conflict_gen = sc.gen;
    stats->final_batch_size = cur_batch_size;
    gno_v87_finalize_digest(st);
}

static void dispatch_execute_v94(
    const GnoV86Inst *ops,
    uint32_t n_ops,
    const GnoV87ShardMap *smap,
    uint32_t engine_mode,
    uint32_t max_batch_size,
    uint32_t conflict_abort_thresh,
    uint32_t simd_mode,
    bool needs_undo,
    uint32_t min_par_ops,
    V94ScratchBuffers &bufs,
    GnoV86GlobalState *st,
    GnoV94SpecStats *stats
) {
    if (needs_undo) {
        if (simd_mode == GNO_V92_SIMD_SCALAR) {
            execute_stream_v94<80u, 12u, true, GNO_V92_SIMD_SCALAR>(
                ops, n_ops, smap, engine_mode, max_batch_size, conflict_abort_thresh, min_par_ops, bufs, st, stats);
        } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
            execute_stream_v94<80u, 12u, true, GNO_V92_SIMD_SWAR64>(
                ops, n_ops, smap, engine_mode, max_batch_size, conflict_abort_thresh, min_par_ops, bufs, st, stats);
        } else {
            execute_stream_v94<80u, 12u, true, GNO_V92_SIMD_SSE2_128>(
                ops, n_ops, smap, engine_mode, max_batch_size, conflict_abort_thresh, min_par_ops, bufs, st, stats);
        }
    } else {
        if (simd_mode == GNO_V92_SIMD_SCALAR) {
            execute_stream_v94<80u, 12u, false, GNO_V92_SIMD_SCALAR>(
                ops, n_ops, smap, engine_mode, max_batch_size, conflict_abort_thresh, min_par_ops, bufs, st, stats);
        } else if (simd_mode == GNO_V92_SIMD_SWAR64) {
            execute_stream_v94<80u, 12u, false, GNO_V92_SIMD_SWAR64>(
                ops, n_ops, smap, engine_mode, max_batch_size, conflict_abort_thresh, min_par_ops, bufs, st, stats);
        } else {
            execute_stream_v94<80u, 12u, false, GNO_V92_SIMD_SSE2_128>(
                ops, n_ops, smap, engine_mode, max_batch_size, conflict_abort_thresh, min_par_ops, bufs, st, stats);
        }
    }
}

static double percentile_sorted(const std::vector<double> &v, double q) {
    if (v.empty()) return 0.0;
    double idx = q * static_cast<double>(v.size() - 1u);
    size_t lo = static_cast<size_t>(idx);
    size_t hi = std::min(v.size() - 1u, lo + 1u);
    double frac = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

extern "C" {

uint32_t gno_v94_test_conflict_primitives(
    const uint8_t *a16,
    const uint8_t *b16,
    uint32_t *scalar_out,
    uint32_t *swar_out,
    uint32_t *native_out
) {
    if (!a16 || !b16) return 1u;
    if (scalar_out) *scalar_out = gno_v94_simd_sig_overlap16_scalar(a16, b16);
    if (swar_out) *swar_out = gno_v94_simd_sig_overlap16_swar64(a16, b16);
    if (native_out) *native_out = gno_v94_simd_sig_overlap16_native(a16, b16);
    return 0u;
}

uint32_t gno_v94_test_rollback_isolation(
    const GnoV86Inst *in_insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t *zero_leak_out
) {
    if (!in_insts || n_insts == 0u || !zero_leak_out) return 1u;
    if (n_shards < 1u || n_shards > GNO_V86_MAX_SHARDS) return 2u;

    std::vector<GnoV86Inst> ops(in_insts, in_insts + n_insts);
    for (uint32_t i = 0u; i < n_insts; i++) {
        if (ops[i].op == GNO_V86_OP_IPC_PUSH) ops[i].c = i;
    }

    const uint32_t init_sc = 512u;
    const uint32_t max_sc = 4096u;
    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = n_insts + reg_dim + 256u;

    std::vector<uint8_t> ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo(static_cast<size_t>(n_shards) * undo_cap);

    GnoV86GlobalState st{};
    st.n_shards = n_shards;
    st.reg_dim = reg_dim;
    for (uint32_t s = 0u; s < n_shards; s++) {
        st.shards[s].buf_ctrl[0] = ctrl.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
        st.shards[s].buf_ctrl[1] = ctrl.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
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

    GnoV90ProbeFeatures feat{};
    GnoV87ShardMap smap{};
    gno_v90_probe_and_build_map(ops.data(), n_insts, n_shards, GNO_V87_REMAP_LPT64, &feat, &smap);

    for (uint32_t k = 1u; k <= 64u; k++) {
        GnoV86Inst p{};
        p.op = static_cast<uint8_t>(GNO_V86_OP_PUT);
        p.key_or_coeff = k;
        p.val_or_imm = k * 997ULL;
        const uint64_t h = gno_v86_splitmix64(k);
        const uint32_t s = static_cast<uint32_t>(smap.vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
        gno_v92_shard_op_simd<80u, 12u, false, GNO_V92_SIMD_NATIVE>(&st.shards[s], p, h);
    }

    bool all_clean = true;
    for (uint32_t i = 0u; i < n_insts; i++) {
        if (ops[i].op == GNO_V86_OP_TX_BEGIN) {
            GnoV94TxSpan sp{};
            if (gno_v94_try_parse_spec_tx(ops.data(), n_insts, i, &sp)) {
                if (!gno_v94_exec_speculative_tx_and_verify_rollback<80u, 12u, GNO_V92_SIMD_NATIVE>(
                        ops.data(), sp, &smap, &st)) {
                    all_clean = false;
                    break;
                }
                i = sp.end_idx;
            }
        }
    }
    *zero_leak_out = all_clean ? 1u : 0u;
    return 0u;
}

int gno_v94_run_benchmark(
    const GnoV86Inst *in_insts,
    uint32_t n_insts,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t init_total_cap,
    uint32_t max_total_cap,
    uint32_t engine_mode,
    uint32_t spec_batch_size,
    uint32_t conflict_abort_thresh,
    uint32_t simd_mode,
    uint32_t min_par_ops,
    uint32_t n_exec_trials,
    GnoV94RunResult *out
) {
    if (!in_insts || !out || n_shards < 1u || n_shards > GNO_V86_MAX_SHARDS) return -1;
    if (reg_dim < 1u || reg_dim > GNO_V86_MAX_REG_DIM) return -2;

    std::vector<GnoV86Inst> ops(in_insts, in_insts + n_insts);
    bool stream_needs_undo = false;
    bool has_any_tx = false;
    for (uint32_t i = 0u; i < n_insts; i++) {
        if (ops[i].op == GNO_V86_OP_IPC_PUSH) ops[i].c = i;
        if (ops[i].op == GNO_V86_OP_CRASH_RECOVER) stream_needs_undo = true;
        if (ops[i].op == GNO_V86_OP_TX_BEGIN) has_any_tx = true;
    }

    uint32_t init_sc = gno_v86_next_pow2(std::max<uint32_t>(256u, init_total_cap / n_shards));
    uint32_t max_sc = gno_v86_next_pow2(std::max<uint32_t>(init_sc, max_total_cap / n_shards));
    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = (stream_needs_undo || has_any_tx) ? (n_insts + reg_dim + 256u) : 0u;

    std::vector<uint8_t> ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo(static_cast<size_t>(n_shards) * undo_cap);

    GnoV90ProbeFeatures feat{};
    GnoV87ShardMap smap{};
    gno_v90_probe_and_build_map(ops.data(), n_insts, n_shards, GNO_V87_REMAP_LPT64, &feat, &smap);

    V94ScratchBuffers bufs;
    bufs.ensure(8192u, n_shards, 4096u);

    const uint32_t trials = std::max<uint32_t>(1u, n_exec_trials);
    std::vector<double> exec_times;
    exec_times.reserve(trials);

    GnoV86GlobalState last_st{};
    GnoV94SpecStats last_stats{};

    auto reset_state = [&](GnoV86GlobalState &st) {
        st = GnoV86GlobalState{};
        st.n_shards = n_shards;
        st.reg_dim = reg_dim;
        for (uint32_t s = 0u; s < n_shards; s++) {
            uint8_t *c0 = ctrl.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
            uint8_t *c1 = ctrl.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
            memset(c0, 0, static_cast<size_t>(init_sc) + 16u);
            st.shards[s].buf_ctrl[0] = c0;
            st.shards[s].buf_ctrl[1] = c1;
            st.shards[s].buf_pairs[0] = pairs.data() + static_cast<size_t>(s * 2u) * max_sc;
            st.shards[s].buf_pairs[1] = pairs.data() + static_cast<size_t>(s * 2u + 1u) * max_sc;
            st.shards[s].cap = init_sc;
            st.shards[s].mask = init_sc - 1u;
            st.shards[s].min_cap = init_sc;
            st.shards[s].max_cap = max_sc;
            st.shards[s].peak_cap = init_sc;
            st.shards[s].undo = undo_cap ? (undo.data() + static_cast<size_t>(s) * undo_cap) : nullptr;
            st.shards[s].undo_cap = undo_cap;
        }
    };

    if (trials > 1u) {
        GnoV86GlobalState warm_st{};
        GnoV94SpecStats warm_stats{};
        reset_state(warm_st);
        dispatch_execute_v94(
            ops.data(), n_insts, &smap, engine_mode, spec_batch_size,
            conflict_abort_thresh, simd_mode, stream_needs_undo, min_par_ops,
            bufs, &warm_st, &warm_stats
        );
    }

    for (uint32_t tr = 0u; tr < trials; tr++) {
        GnoV86GlobalState st{};
        GnoV94SpecStats stats{};
        reset_state(st);
        auto t0 = std::chrono::steady_clock::now();
        dispatch_execute_v94(
            ops.data(), n_insts, &smap, engine_mode, spec_batch_size,
            conflict_abort_thresh, simd_mode, stream_needs_undo, min_par_ops,
            bufs, &st, &stats
        );
        auto t1 = std::chrono::steady_clock::now();
        double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        exec_times.push_back(us);
        last_st = st;
        last_stats = stats;
    }

    std::sort(exec_times.begin(), exec_times.end());

    memset(out, 0, sizeof(*out));
    out->kv_hash = last_st.final_kv_hash;
    out->reg_hash = last_st.final_reg_hash;
    out->vm_digest = last_st.final_vm_digest;
    out->ipc_xor = last_st.final_ipc_xor;
    out->tx_commits = last_st.tx_commits;
    out->tx_aborts = last_st.tx_aborts;
    out->total_txs = last_stats.total_txs;
    out->spec_batches_committed = last_stats.spec_batches_committed;
    out->spec_txs_attempted = last_stats.spec_txs_attempted;
    out->spec_txs_committed_parallel = last_stats.spec_txs_committed_parallel;
    out->spec_txs_rolled_back = last_stats.spec_txs_rolled_back;
    out->conflict_abort_count = last_stats.conflict_abort_count;
    out->explicit_abort_count = last_stats.explicit_abort_count;
    out->bloom_false_positives = last_stats.bloom_false_positives;
    out->adaptive_throttles = last_stats.adaptive_throttles;
    out->final_batch_size = last_stats.final_batch_size;
    out->simd_mode_used = simd_mode;

    uint32_t dropped = 0u, grow = 0u, shrink = 0u, scrub = 0u, max_ps = 0u;
    uint64_t tot_probes = 0ULL, tot_kv = 0ULL;
    for (uint32_t s = 0u; s < n_shards; s++) {
        dropped += last_st.shards[s].dropped_inserts;
        grow += last_st.shards[s].grow_count;
        shrink += last_st.shards[s].shrink_count;
        scrub += last_st.shards[s].scrub_count;
        if (last_st.shards[s].max_probe_steps > max_ps) max_ps = last_st.shards[s].max_probe_steps;
        tot_probes += last_st.shards[s].total_probes;
        tot_kv += last_st.shards[s].kv_ops_exec;
    }
    out->dropped_inserts = dropped;
    out->grow_count = grow;
    out->shrink_count = shrink;
    out->scrub_count = scrub;
    out->max_probe_steps = max_ps;
    out->total_probes = tot_probes;
    out->kv_ops_exec = tot_kv;

    out->recomputation_rate = (last_stats.total_txs > 0u)
        ? static_cast<double>(last_stats.conflict_abort_count) / static_cast<double>(last_stats.total_txs)
        : 0.0;
    out->conflict_rate = (last_stats.spec_txs_attempted > 0u)
        ? static_cast<double>(last_stats.conflict_abort_count) / static_cast<double>(last_stats.spec_txs_attempted)
        : 0.0;

    out->exec_p50_us = percentile_sorted(exec_times, 0.50);
    out->exec_p95_us = percentile_sorted(exec_times, 0.95);
    out->exec_p99_us = percentile_sorted(exec_times, 0.99);

    const char *bname = "SWAR64";
    if (simd_mode == GNO_V92_SIMD_SCALAR) {
        bname = "SCALAR";
    } else if (simd_mode == GNO_V92_SIMD_SSE2_128) {
#if defined(__SSE2__)
        bname = "SSE2_128";
#else
        bname = "SWAR64";
#endif
    }
    strncpy(out->simd_backend_name, bname, sizeof(out->simd_backend_name) - 1u);
    out->simd_backend_name[sizeof(out->simd_backend_name) - 1u] = '\0';
    return 0;
}

} /* extern "C" */
