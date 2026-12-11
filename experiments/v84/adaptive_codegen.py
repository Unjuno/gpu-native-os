"""GPU-Native OS v8.4 (`GNO-V84-ADAPTIVE-TOMBSTONE-COALESCING-OS`):
Exact 4-State Algebraic Shard-Span Coalescer (mod 2^64) + Adaptive Tombstone-Scrubbing Codegen.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v60.oracle_v60 import MASK64
from experiments.v73.dag_compiler import FlatInst
from experiments.v81.spatial_codegen import compile_stream_to_v81_spatial_ir

OP_PUT = 0
OP_ADD = 2
OP_CAS = 3
OP_DEL = 4


def coalesce_shard_span_exact(ops: Sequence[FlatInst]) -> List[FlatInst]:
    """Exact 4-state per-key algebraic coalescer (mod 2^64) within a barrier-free shard span.

    State per key `k`:
      - None: no pending op
      - (OP_PUT, v): final value is v (overwrites any prior PUT/ADD/DEL)
      - (OP_ADD, d): cumulative delta mod 2^64 (inserts d if absent, adds d if present)
      - (OP_DEL, 0): key is deleted
    CAS(k, exp, new) acts as a per-key barrier: flushes k's pending op, emits CAS, resets k.
    Distinct keys commute, so flushing remaining pending ops at span end is bit-exact.
    """
    out: List[FlatInst] = []
    pending: Dict[int, Tuple[int, int]] = {}

    def _flush_key(k: int) -> None:
        st = pending.pop(k, None)
        if st is None:
            return
        oc, val = st
        out.append((oc, 0, 0, 0, k, val, 0))

    for ins in ops:
        oc = ins[0]
        k = ins[4] & MASK64
        v = ins[5] & MASK64
        if oc == OP_PUT:
            pending[k] = (OP_PUT, v)
        elif oc == OP_ADD:
            cur = pending.get(k)
            if cur is None:
                pending[k] = (OP_ADD, v)
            elif cur[0] == OP_PUT:
                pending[k] = (OP_PUT, (cur[1] + v) & MASK64)
            elif cur[0] == OP_ADD:
                pending[k] = (OP_ADD, (cur[1] + v) & MASK64)
            else:  # OP_DEL followed by OP_ADD(v) == OP_PUT(v)
                pending[k] = (OP_PUT, v)
        elif oc == OP_DEL:
            pending[k] = (OP_DEL, 0)
        elif oc == OP_CAS:
            _flush_key(k)
            out.append(ins)
        else:
            out.append(ins)

    for k, (oc, val) in pending.items():
        out.append((oc, 0, 0, 0, k, val, 0))
    return out



def elide_dead_snapshots(insts: Sequence[FlatInst]) -> Tuple[List[FlatInst], int]:
    """Sound backward-liveness dead-SNAPSHOT elision.
    A SNAPSHOT (op=9) is dead iff `not in_tx` at that point AND no CRASH_RECOVER (op=10)
    appears anywhere after it in the stream. Eliding dead SNAPSHOTs unlocks cross-epoch fusion.
    """
    n = len(insts)
    future_crash = [False] * n
    seen_crash = False
    for i in range(n - 1, -1, -1):
        future_crash[i] = seen_crash
        if insts[i][0] == 10:  # CRASH_RECOVER
            seen_crash = True
    out: List[FlatInst] = []
    in_tx = False
    elided = 0
    for i, ins in enumerate(insts):
        oc = ins[0]
        if oc == 6:  # TX_BEGIN
            in_tx = True
            out.append(ins)
        elif oc in (7, 8, 10):  # TX_COMMIT, TX_ABORT, CRASH_RECOVER
            in_tx = False
            out.append(ins)
        elif oc == 9:  # SNAPSHOT
            if (not in_tx) and (not future_crash[i]):
                elided += 1
                continue
            in_tx = False
            out.append(ins)
        else:
            out.append(ins)
    return out, elided


def apply_v84_coalescing_to_ir(ir: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
    """Applies exact per-shard algebraic coalescing across all OS_SHARDED nodes; returns (new_ir, compile_us)."""
    t0 = time.perf_counter()
    old_os = ir["sharded_os_buf"]
    new_os: List[FlatInst] = []
    new_spans: List[Tuple[int, int]] = []
    for off, ln in ir["spans"]:
        c_ops = coalesce_shard_span_exact(old_os[off : off + ln])
        new_spans.append((len(new_os), len(c_ops)))
        new_os.extend(c_ops)
    dt_us = (time.perf_counter() - t0) * 1e6
    out = dict(ir)
    out["sharded_os_buf"] = new_os
    out["spans"] = new_spans
    out["orig_sharded_ops"] = len(old_os)
    out["coalesced_sharded_ops"] = len(new_os)
    return out, dt_us


def _fmt_v84_inst_array(name: str, arr: Sequence[FlatInst]) -> str:
    if not arr:
        return f"static const GnoV84Inst {name}[1] = {{{{0,0,0,0,0ULL,0ULL,0ULL}}}};"
    lines = [f"static const GnoV84Inst {name}[{len(arr)}] = {{"]
    for oc, a, b, c, kc, vi, aux in arr:
        lines.append(f"  {{{oc}u,{a}u,{b}u,{c}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},")
    lines.append("};")
    return "\n".join(lines)


def emit_v84_adaptive_cu_source(
    ir: Dict[str, Any],
    total_kv_cap: int = 8192,
    rehash_occ_pct: int = 80,
    prefetch_dist: int = 4,
    n_warm_trials: int = 15,
) -> str:
    reg_dim = ir["reg_dim"]
    n_shards = ir["n_shards"]
    nodes = ir["nodes"]
    spans = ir["spans"]
    sharded_os = ir["sharded_os_buf"]
    raw_af = ir["raw_affine_buf"]
    super_mats = ir["super_mats"]
    any_needs_undo = ir["any_needs_undo"]

    shard_kv_cap = max(512, total_kv_cap // n_shards)
    p2 = 1
    while p2 < shard_kv_cap:
        p2 <<= 1
    shard_kv_cap = p2

    if any_needs_undo:
        max_shard_ops = max((ln for _off, ln in spans), default=0)
        shard_undo_cap = max(256, max_shard_ops + reg_dim + 128)
    else:
        shard_undo_cap = 0

    node_lines = [f"static const GnoV84DagNode G_NODES[{max(1, len(nodes))}] = {{"]
    if nodes:
        for nd in nodes:
            node_lines.append(
                f"  {{{nd['kind']}u,{nd['off']}u,{nd['len']}u,{nd['aux_id']}u,"
                f"{nd['bridge_arg']}u,{nd['needs_undo']}u,{nd['tx_commits_delta']}u,"
                f"{nd['tx_aborts_delta']}u,{nd['ipc_xor_delta'] & MASK64}ULL}},"
            )
    else:
        node_lines.append("  {0u,0u,0u,0u,0u,0u,0u,0u,0ULL},")
    node_lines.append("};")

    span_lines = [f"static const GnoV84ShardSpan G_SPANS[{max(1, len(spans))}] = {{"]
    if spans:
        for off, ln in spans:
            span_lines.append(f"  {{{off}u,{ln}u}},")
    else:
        span_lines.append("  {0u,0u},")
    span_lines.append("};")

    flat_mats = [v for m in super_mats for v in m]
    if not flat_mats:
        mat_block = f"static const uint64_t G_SUPER_MATS[{(reg_dim + 1) * (reg_dim + 1)}] = {{0ULL}};"
    else:
        mat_vals = ",".join(f"{v}ULL" for v in flat_mats)
        mat_block = f"static const uint64_t G_SUPER_MATS[{len(flat_mats)}] = {{{mat_vals}}};"

    return f"""// Auto-generated by GPU-Native OS v8.4 (`GNO-V84-ADAPTIVE-TOMBSTONE-COALESCING-OS`)
#include "gno_v84_adaptive_megakernel.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

{chr(10).join(node_lines)}
{chr(10).join(span_lines)}
{_fmt_v84_inst_array("G_SHARDED_OS", sharded_os)}
{_fmt_v84_inst_array("G_RAW_AFFINE", raw_af)}
{mat_block}

int main() {{
    static constexpr uint32_t REHASH_OCC_PCT = {rehash_occ_pct}u;
    static constexpr uint32_t PF_DIST = {prefetch_dist}u;
    const uint32_t n_shards = {n_shards}u;
    const uint32_t shard_kv_cap = {shard_kv_cap}u;
    const uint32_t ctrl_stride = shard_kv_cap + 16u;
    const uint32_t shard_undo_cap = {shard_undo_cap}u;
    const uint32_t reg_dim = {reg_dim}u;
    const uint32_t n_nodes = {len(nodes)}u;
    const uint32_t n_warm = {n_warm_trials}u;

    const size_t mem_undo_bytes = static_cast<size_t>(n_shards) * shard_undo_cap * sizeof(GnoV84Undo);

#ifdef __CUDACC__
    /* CUDA path launches <<<n_shards, 64>>> with pre-allocated scratch buffers for same-cap tombstone scrub */
    GnoV84DagNode *d_nodes = nullptr;
    GnoV84ShardSpan *d_spans = nullptr;
    GnoV84Inst *d_os = nullptr, *d_af = nullptr;
    uint64_t *d_mats = nullptr;
    uint8_t *d_ctrl = nullptr, *d_sctrl = nullptr;
    GnoV84KvPair *d_pairs = nullptr, *d_spairs = nullptr;
    GnoV84Undo *d_undo = nullptr;
    GnoV84GlobalState *d_st = nullptr;

    cudaMalloc(&d_nodes, sizeof(G_NODES));
    cudaMalloc(&d_spans, sizeof(G_SPANS));
    cudaMalloc(&d_os, sizeof(G_SHARDED_OS));
    cudaMalloc(&d_af, sizeof(G_RAW_AFFINE));
    cudaMalloc(&d_mats, sizeof(G_SUPER_MATS));
    cudaMalloc(&d_ctrl, static_cast<size_t>(n_shards) * ctrl_stride);
    cudaMalloc(&d_sctrl, static_cast<size_t>(n_shards) * ctrl_stride);
    cudaMalloc(&d_pairs, static_cast<size_t>(n_shards) * shard_kv_cap * sizeof(GnoV84KvPair));
    cudaMalloc(&d_spairs, static_cast<size_t>(n_shards) * shard_kv_cap * sizeof(GnoV84KvPair));
    if (shard_undo_cap > 0u) cudaMalloc(&d_undo, mem_undo_bytes);
    cudaMalloc(&d_st, sizeof(GnoV84GlobalState));

    cudaMemcpy(d_nodes, G_NODES, sizeof(G_NODES), cudaMemcpyHostToDevice);
    cudaMemcpy(d_spans, G_SPANS, sizeof(G_SPANS), cudaMemcpyHostToDevice);
    cudaMemcpy(d_os, G_SHARDED_OS, sizeof(G_SHARDED_OS), cudaMemcpyHostToDevice);
    cudaMemcpy(d_af, G_RAW_AFFINE, sizeof(G_RAW_AFFINE), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mats, G_SUPER_MATS, sizeof(G_SUPER_MATS), cudaMemcpyHostToDevice);
    cudaMemset(d_ctrl, 0, static_cast<size_t>(n_shards) * ctrl_stride);

    GnoV84GlobalState h_st;
    memset(&h_st, 0, sizeof(h_st));
    h_st.n_shards = n_shards;
    h_st.reg_dim = reg_dim;
    for (uint32_t s = 0u; s < n_shards; s++) {{
        h_st.shards[s].ctrl = d_ctrl + static_cast<size_t>(s) * ctrl_stride;
        h_st.shards[s].pairs = d_pairs + static_cast<size_t>(s) * shard_kv_cap;
        h_st.shards[s].scratch_ctrl = d_sctrl + static_cast<size_t>(s) * ctrl_stride;
        h_st.shards[s].scratch_pairs = d_spairs + static_cast<size_t>(s) * shard_kv_cap;
        h_st.shards[s].cap = shard_kv_cap;
        h_st.shards[s].mask = shard_kv_cap - 1u;
        h_st.shards[s].undo = shard_undo_cap ? (d_undo + static_cast<size_t>(s) * shard_undo_cap) : nullptr;
        h_st.shards[s].undo_cap = shard_undo_cap;
    }}
    cudaMemcpy(d_st, &h_st, sizeof(h_st), cudaMemcpyHostToDevice);
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    gno_v84_execute_dag<REHASH_OCC_PCT, 0u><<<n_shards, 64>>>(d_nodes, n_nodes, d_spans, d_os, d_af, d_mats, d_st);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    cudaMemcpy(&h_st, d_st, sizeof(h_st), cudaMemcpyDeviceToHost);
    double us = static_cast<double>(ms) * 1000.0;
    printf("{{\\"domain\\":\\"cuda_gpu\\",\\"warm_p50_us\\":%.4f,\\"kv_hash\\":\\"%llu\\"}}\\n", us, (unsigned long long)h_st.final_kv_hash);
#else
    std::vector<uint8_t> ctrl_buf(static_cast<size_t>(n_shards) * ctrl_stride, 0u);
    std::vector<uint8_t> sctrl_buf(static_cast<size_t>(n_shards) * ctrl_stride, 0u);
    std::vector<GnoV84KvPair> pairs_buf(static_cast<size_t>(n_shards) * shard_kv_cap);
    std::vector<GnoV84KvPair> spairs_buf(static_cast<size_t>(n_shards) * shard_kv_cap);
    std::vector<GnoV84Undo> undo_buf(static_cast<size_t>(n_shards) * shard_undo_cap);

    auto cleanup_dynamic = [&](GnoV84GlobalState &st) {{
        for (uint32_t s = 0u; s < n_shards; s++) {{
            if (st.shards[s].owns_dynamic) {{
                free(st.shards[s].ctrl);
                free(st.shards[s].pairs);
                free(st.shards[s].scratch_ctrl);
                free(st.shards[s].scratch_pairs);
                st.shards[s].owns_dynamic = 0u;
            }}
        }}
    }};

    auto run_once = [&](GnoV84GlobalState &st) -> double {{
        memset(&st, 0, sizeof(st));
        st.n_shards = n_shards;
        st.reg_dim = reg_dim;
        memset(ctrl_buf.data(), 0, ctrl_buf.size());
        for (uint32_t s = 0u; s < n_shards; s++) {{
            st.shards[s].ctrl = ctrl_buf.data() + static_cast<size_t>(s) * ctrl_stride;
            st.shards[s].pairs = pairs_buf.data() + static_cast<size_t>(s) * shard_kv_cap;
            st.shards[s].scratch_ctrl = sctrl_buf.data() + static_cast<size_t>(s) * ctrl_stride;
            st.shards[s].scratch_pairs = spairs_buf.data() + static_cast<size_t>(s) * shard_kv_cap;
            st.shards[s].cap = shard_kv_cap;
            st.shards[s].mask = shard_kv_cap - 1u;
            st.shards[s].undo = shard_undo_cap ? (undo_buf.data() + static_cast<size_t>(s) * shard_undo_cap) : nullptr;
            st.shards[s].undo_cap = shard_undo_cap;
        }}
        auto t0 = std::chrono::steady_clock::now();
        gno_v84_execute_dag<REHASH_OCC_PCT, PF_DIST>(
            G_NODES, n_nodes, G_SPANS, G_SHARDED_OS, G_RAW_AFFINE, G_SUPER_MATS, &st
        );
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    }};

    GnoV84GlobalState st;
    memset(&st, 0, sizeof(st));
    double cold_us = run_once(st);
    cleanup_dynamic(st);
    std::vector<double> warm_ts;
    warm_ts.reserve(n_warm);
    for (uint32_t t = 0u; t < n_warm; t++) {{
        if (t > 0u) cleanup_dynamic(st);
        warm_ts.push_back(run_once(st));
    }}
    std::sort(warm_ts.begin(), warm_ts.end());
    double w_min = warm_ts.front();
    double w_p50 = warm_ts[warm_ts.size() / 2u];
    double w_p95 = warm_ts[static_cast<size_t>((warm_ts.size() - 1u) * 0.95)];
    double w_p99 = warm_ts[static_cast<size_t>((warm_ts.size() - 1u) * 0.99)];

    uint64_t total_probes = 0ULL, total_kv_ops = 0ULL;
    uint32_t max_probes = 0u, total_rehashes = 0u, total_grows = 0u, total_dropped = 0u;
    size_t final_kv_bytes = 0u;
    for (uint32_t s = 0u; s < n_shards; s++) {{
        total_probes += st.shards[s].total_probes;
        total_kv_ops += st.shards[s].kv_ops_exec;
        if (st.shards[s].max_probe_steps > max_probes) max_probes = st.shards[s].max_probe_steps;
        total_rehashes += st.shards[s].rehash_count;
        total_grows += st.shards[s].grow_count;
        total_dropped += st.shards[s].dropped_inserts;
        final_kv_bytes += (st.shards[s].cap + 16u) + static_cast<size_t>(st.shards[s].cap) * sizeof(GnoV84KvPair);
    }}
    double avg_probes = total_kv_ops ? (static_cast<double>(total_probes) / static_cast<double>(total_kv_ops)) : 0.0;

    printf(
        "{{\\"domain\\":\\"cpu_emulated_x86_64\\",\\"n_shards\\":%u,\\"rehash_occ_pct\\":%u,\\"prefetch_dist\\":%u,"
        "\\"kv_hash\\":\\"%llu\\",\\"reg_hash\\":\\"%llu\\",\\"vm_digest\\":\\"%llu\\","
        "\\"ipc_xor\\":\\"%llu\\",\\"tx_commits\\":%u,\\"tx_aborts\\":%u,"
        "\\"cold_us\\":%.4f,\\"warm_min_us\\":%.4f,\\"warm_p50_us\\":%.4f,\\"warm_p95_us\\":%.4f,\\"warm_p99_us\\":%.4f,"
        "\\"avg_probes\\":%.4f,\\"max_probe_steps\\":%u,\\"rehash_count\\":%u,\\"grow_count\\":%u,\\"dropped_inserts\\":%u,"
        "\\"mem_kv_bytes\\":%zu,\\"mem_undo_bytes\\":%zu}}\\n",
        n_shards, REHASH_OCC_PCT, PF_DIST,
        (unsigned long long)st.final_kv_hash, (unsigned long long)st.final_reg_hash,
        (unsigned long long)st.final_vm_digest, (unsigned long long)st.final_ipc_xor,
        st.tx_commits, st.tx_aborts, cold_us, w_min, w_p50, w_p95, w_p99,
        avg_probes, max_probes, total_rehashes, total_grows, total_dropped,
        final_kv_bytes, mem_undo_bytes
    );
    cleanup_dynamic(st);
#endif
    return 0;
}}
"""


def compile_and_run_v84_adaptive(
    insts: Sequence[FlatInst],
    reg_dim: int,
    n_shards: int = 2,
    rehash_occ_pct: int = 80,
    prefetch_dist: int = 4,
    enable_coalescing: bool = True,
    total_kv_cap: int = 8192,
    enable_undo_elision: bool = True,
    n_warm_trials: int = 15,
    use_asan: bool = False,
    save_cu_path: str | None = None,
    n_proc_repeats: int = 1,
) -> Dict[str, Any]:
    orig_inst_ops = sum(1 for ins in insts if ins[0] in (0, 2, 3, 4))
    coalesce_us = 0.0
    snapshots_elided = 0
    work_insts = insts
    if enable_coalescing:
        t_el = time.perf_counter()
        work_insts, snapshots_elided = elide_dead_snapshots(insts)
        coalesce_us += (time.perf_counter() - t_el) * 1e6
    ir = compile_stream_to_v81_spatial_ir(
        work_insts, reg_dim=reg_dim, n_shards=n_shards, enable_undo_elision=enable_undo_elision
    )
    if enable_coalescing:
        ir, c_us = apply_v84_coalescing_to_ir(ir)
        coalesce_us += c_us
    orig_ops = orig_inst_ops
    coal_ops = len(ir["sharded_os_buf"])

    cu_src = emit_v84_adaptive_cu_source(
        ir,
        total_kv_cap=total_kv_cap,
        rehash_occ_pct=rehash_occ_pct,
        prefetch_dist=prefetch_dist,
        n_warm_trials=n_warm_trials,
    )
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    if save_cu_path:
        with open(save_cu_path, "w", encoding="utf-8") as f:
            f.write(cu_src)

    with tempfile.TemporaryDirectory(dir=exp_dir) as td:
        cpp_path = os.path.join(td, "gno_v84_prog.cpp")
        bin_path = os.path.join(td, "gno_v84_prog")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(cu_src)

        cmd = [
            "g++",
            "-std=c++17",
            "-O3" if not use_asan else "-O1",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{exp_dir}",
            cpp_path,
            "-o",
            bin_path,
        ]
        if use_asan:
            cmd.insert(2, "-fsanitize=address,undefined")
            cmd.insert(3, "-fno-omit-frame-pointer")
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v8.4 host compile failed:\n{res.stderr}")

        runs = []
        for _ in range(max(1, n_proc_repeats)):
            run = subprocess.run([bin_path], capture_output=True, text=True, check=False)
            if run.returncode != 0:
                raise RuntimeError(f"v8.4 host run failed (rc={run.returncode}):\n{run.stderr}")
            r = json.loads(run.stdout.strip().splitlines()[-1])
            r["kv_hash"] = int(r["kv_hash"])
            r["reg_hash"] = int(r["reg_hash"])
            r["vm_digest"] = int(r["vm_digest"])
            r["ipc_xor"] = int(r["ipc_xor"])
            runs.append(r)
        for r in runs[1:]:
            if r["vm_digest"] != runs[0]["vm_digest"] or r["kv_hash"] != runs[0]["kv_hash"]:
                raise RuntimeError("Non-deterministic digest across repeated runs!")
        out = dict(runs[0])
        if len(runs) > 1:
            out["warm_min_us"] = statistics.median([r["warm_min_us"] for r in runs])
            out["warm_p50_us"] = statistics.median([r["warm_p50_us"] for r in runs])
            out["warm_p95_us"] = statistics.median([r["warm_p95_us"] for r in runs])
            out["warm_p99_us"] = statistics.median([r["warm_p99_us"] for r in runs])
        out["orig_sharded_ops"] = orig_ops
        out["coalesced_sharded_ops"] = coal_ops
        out["coalesce_pass_us"] = round(coalesce_us, 2)
        out["op_reduction_pct"] = round(100.0 * (orig_ops - coal_ops) / max(1, orig_ops), 2)
        out["snapshots_elided"] = snapshots_elided
        return out
