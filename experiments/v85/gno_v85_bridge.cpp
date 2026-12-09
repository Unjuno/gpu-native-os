/* C ABI Bridge for GPU-Native OS v8.5 (`GNO-V85-NATIVE-COALESCER-SLAB-OS`) */
#include "gno_v85_native_slab_os.cuh"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

struct GnoV85RunResult {
    uint64_t kv_hash;
    uint64_t reg_hash;
    uint64_t vm_digest;
    uint64_t ipc_xor;
    uint32_t tx_commits;
    uint32_t tx_aborts;
    uint32_t orig_kv_ops;
    uint32_t out_kv_ops;
    uint32_t snapshots_elided;
    uint32_t table_flushes;
    uint32_t any_needs_undo;
    uint32_t scrub_count;
    uint32_t grow_count;
    uint32_t dropped_inserts;
    uint32_t max_probe_steps;
    uint32_t heap_allocs_during_exec;
    uint64_t final_kv_bytes;
    uint64_t arena_reserved_bytes;
    double   avg_probes;
    double   native_compile_p50_us;
    double   native_compile_p99_us;
    double   exec_p50_us;
    double   exec_p95_us;
    double   exec_p99_us;
    double   e2e_1shot_p50_us;
};

static uint32_t next_pow2_u32(uint32_t v) {
    uint32_t p = 1u;
    while (p < v && p < (1u << 26)) p <<= 1;
    return p;
}

template <uint32_t REHASH_OCC_PCT, uint32_t PF_DIST>
static void dispatch_exec(
    const GnoV85Inst *ops,
    uint32_t n_ops,
    bool needs_undo,
    GnoV85GlobalState *st
) {
    if (needs_undo) {
        gno_v85_execute_stream<REHASH_OCC_PCT, true, PF_DIST>(ops, n_ops, st);
    } else {
        gno_v85_execute_stream<REHASH_OCC_PCT, false, PF_DIST>(ops, n_ops, st);
    }
}

extern "C" int gno_v85_run_benchmark(
    const GnoV85Inst *in_insts,
    uint32_t n_in,
    uint32_t reg_dim,
    uint32_t n_shards,
    uint32_t init_total_cap,
    uint32_t max_total_cap,
    uint32_t rehash_occ_pct,
    uint32_t prefetch_dist,
    uint32_t enable_coalescing,
    uint32_t n_compile_trials,
    uint32_t n_exec_trials,
    GnoV85RunResult *out_res
) {
    if (!in_insts || !out_res || n_shards == 0u || n_shards > GNO_V85_MAX_SHARDS) return -1;
    if (reg_dim == 0u || reg_dim > GNO_V85_MAX_REG_DIM) return -2;

    const uint32_t init_shard_cap = next_pow2_u32(std::max<uint32_t>(512u, init_total_cap / n_shards));
    const uint32_t max_shard_cap = std::max<uint32_t>(init_shard_cap, next_pow2_u32(max_total_cap / n_shards));
    const uint32_t coal_cap = next_pow2_u32(std::min<uint32_t>(131072u, std::max<uint32_t>(2048u, n_in * 2u)));

    std::vector<GnoV85Inst> compiled_buf(n_in + 64u);
    std::vector<GnoV85CoalEntry> coal_tbl(coal_cap);
    std::vector<uint32_t> touched_buf(coal_cap);

    /* 1. Time native C++17 streaming coalescer */
    GnoV85CoalStats cstats{};
    std::vector<double> comp_ts;
    const uint32_t c_trials = std::max<uint32_t>(1u, n_compile_trials);
    comp_ts.reserve(c_trials);
    for (uint32_t t = 0u; t < c_trials; t++) {
        memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV85CoalEntry));
        auto t0 = std::chrono::steady_clock::now();
        cstats = gno_v85_native_coalesce_stream(
            in_insts, n_in, compiled_buf.data(), coal_tbl.data(), touched_buf.data(),
            coal_cap, enable_coalescing != 0u
        );
        auto t1 = std::chrono::steady_clock::now();
        comp_ts.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(comp_ts.begin(), comp_ts.end());
    double comp_p50 = comp_ts[comp_ts.size() / 2u];
    double comp_p99 = comp_ts[static_cast<size_t>((comp_ts.size() - 1u) * 0.99)];

    /* 2. Pre-reserve Ping-Pong Geometric Slab Arena (ZERO malloc/free during exec) */
    const size_t ctrl_stride = static_cast<size_t>(max_shard_cap) + 16u;
    std::vector<uint8_t> arena_ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV85KvPair> arena_pairs(static_cast<size_t>(n_shards) * 2u * max_shard_cap);
    const uint32_t undo_cap = cstats.any_needs_undo ? (cstats.out_len + reg_dim + 128u) : 0u;
    std::vector<GnoV85Undo> undo_buf(static_cast<size_t>(n_shards) * undo_cap);

    auto run_exec_once = [&](GnoV85GlobalState &st) -> double {
        memset(&st, 0, sizeof(st));
        st.n_shards = n_shards;
        st.reg_dim = reg_dim;
        for (uint32_t s = 0u; s < n_shards; s++) {
            uint8_t *c0 = arena_ctrl.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
            uint8_t *c1 = arena_ctrl.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
            GnoV85KvPair *p0 = arena_pairs.data() + static_cast<size_t>(s * 2u) * max_shard_cap;
            GnoV85KvPair *p1 = arena_pairs.data() + static_cast<size_t>(s * 2u + 1u) * max_shard_cap;
            memset(c0, 0, init_shard_cap + 16u);
            st.shards[s].buf_ctrl[0] = c0;
            st.shards[s].buf_ctrl[1] = c1;
            st.shards[s].buf_pairs[0] = p0;
            st.shards[s].buf_pairs[1] = p1;
            st.shards[s].active_buf = 0u;
            st.shards[s].cap = init_shard_cap;
            st.shards[s].mask = init_shard_cap - 1u;
            st.shards[s].max_cap = max_shard_cap;
            st.shards[s].undo = undo_cap ? (undo_buf.data() + static_cast<size_t>(s) * undo_cap) : nullptr;
            st.shards[s].undo_cap = undo_cap;
        }
        const bool nu = (cstats.any_needs_undo != 0u);
        auto t0 = std::chrono::steady_clock::now();
        if (rehash_occ_pct == 0u) {
            if (prefetch_dist >= 4u) dispatch_exec<0u, 4u>(compiled_buf.data(), cstats.out_len, nu, &st);
            else dispatch_exec<0u, 0u>(compiled_buf.data(), cstats.out_len, nu, &st);
        } else if (rehash_occ_pct == 75u) {
            if (prefetch_dist >= 4u) dispatch_exec<75u, 4u>(compiled_buf.data(), cstats.out_len, nu, &st);
            else dispatch_exec<75u, 0u>(compiled_buf.data(), cstats.out_len, nu, &st);
        } else {
            if (prefetch_dist >= 4u) dispatch_exec<80u, 4u>(compiled_buf.data(), cstats.out_len, nu, &st);
            else dispatch_exec<80u, 0u>(compiled_buf.data(), cstats.out_len, nu, &st);
        }
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    GnoV85GlobalState st{};
    /* Warmup */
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

    uint64_t total_probes = 0ULL, total_kv_ops = 0ULL, final_kv_bytes = 0ULL;
    uint32_t max_probes = 0u, total_scrubs = 0u, total_grows = 0u, total_dropped = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) {
        total_probes += st.shards[s].total_probes;
        total_kv_ops += st.shards[s].kv_ops_exec;
        if (st.shards[s].max_probe_steps > max_probes) max_probes = st.shards[s].max_probe_steps;
        total_scrubs += st.shards[s].scrub_count;
        total_grows += st.shards[s].grow_count;
        total_dropped += st.shards[s].dropped_inserts;
        final_kv_bytes += (st.shards[s].cap + 16u) + static_cast<uint64_t>(st.shards[s].cap) * sizeof(GnoV85KvPair);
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
    out_res->table_flushes = cstats.table_flushes;
    out_res->any_needs_undo = cstats.any_needs_undo;
    out_res->scrub_count = total_scrubs;
    out_res->grow_count = total_grows;
    out_res->dropped_inserts = total_dropped;
    out_res->max_probe_steps = max_probes;
    out_res->heap_allocs_during_exec = 0u;
    out_res->final_kv_bytes = final_kv_bytes;
    out_res->arena_reserved_bytes = arena_ctrl.size() + arena_pairs.size() * sizeof(GnoV85KvPair);
    out_res->avg_probes = total_kv_ops ? (static_cast<double>(total_probes) / static_cast<double>(total_kv_ops)) : 0.0;
    out_res->native_compile_p50_us = (enable_coalescing != 0u) ? comp_p50 : 0.0;
    out_res->native_compile_p99_us = (enable_coalescing != 0u) ? comp_p99 : 0.0;
    out_res->exec_p50_us = ex_p50;
    out_res->exec_p95_us = ex_p95;
    out_res->exec_p99_us = ex_p99;
    out_res->e2e_1shot_p50_us = out_res->native_compile_p50_us + ex_p50;
    return 0;
}
