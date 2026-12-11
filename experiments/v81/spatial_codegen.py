"""GPU-Native OS v8.1 (`GNO-V81-MULTISM-SPATIAL-MEGAKERNEL`):
Compile-time S-way spatial sharding + backward rollback-liveness Static Undo-Log Elision
+ dual-target SM80/SM90 CUDA & C++17 persistent multi-worker megakernel code generator.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Sequence

from experiments.v60.oracle_v60 import (
    MASK64,
    OP_ADD,
    OP_CAS,
    OP_CRASH_RECOVER,
    OP_DEL,
    OP_PUT,
    OP_SNAPSHOT,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    splitmix64,
)
from experiments.v73.dag_compiler import (
    OP_BRIDGE_REGS_TO_KV,
    FlatInst,
)
from experiments.v80.cuda_codegen import (
    OP_IPC_XOR_CONST,
    compile_stream_to_v80_ir,
)

BARRIER_OPS = (
    OP_SNAPSHOT,
    OP_CRASH_RECOVER,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    OP_TX_ABORT,
)


def compile_stream_to_v81_spatial_ir(
    insts: Sequence[FlatInst],
    reg_dim: int,
    n_shards: int = 1,
    enable_undo_elision: bool = True,
) -> Dict[str, Any]:
    """Compiles raw 18-op flat bytecode into v8.1 Multi-SM spatially sharded DAG IR
    with exact backward rollback-liveness Static Undo-Log Elision."""
    assert n_shards in (1, 2, 4, 8), f"n_shards must be power of 2 in [1..8], got {n_shards}"
    v80 = compile_stream_to_v80_ir(insts, reg_dim)
    opt_os_buf: List[FlatInst] = v80["opt_os_buf"]
    raw_affine_buf: List[FlatInst] = v80["raw_affine_buf"]
    super_mats: List[List[int]] = v80["super_mats"]

    nodes: List[Dict[str, Any]] = []
    spans: List[tuple[int, int]] = []
    sharded_os_buf: List[FlatInst] = []
    shard_mask = n_shards - 1

    def _emit_sharded_epoch(
        epoch_ops: List[FlatInst],
        ipc_xor_delta: int,
        tx_c: int,
        tx_a: int,
    ) -> None:
        if not epoch_ops and ipc_xor_delta == 0 and tx_c == 0 and tx_a == 0:
            return
        buckets: List[List[FlatInst]] = [[] for _ in range(n_shards)]
        for op_ins in epoch_ops:
            if op_ins[0] in (OP_PUT, OP_ADD, OP_CAS, OP_DEL):
                sid = splitmix64(op_ins[4] & MASK64) & shard_mask
                buckets[sid].append(op_ins)
        span_base = len(spans)
        for sid in range(n_shards):
            off = len(sharded_os_buf)
            sharded_os_buf.extend(buckets[sid])
            spans.append((off, len(buckets[sid])))
        nodes.append({
            "kind": 0,  # GNO_V81_NODE_OS_SHARDED
            "off": span_base,
            "len": len(epoch_ops),
            "aux_id": 0,
            "bridge_arg": 0,
            "needs_undo": 1,
            "tx_commits_delta": tx_c,
            "tx_aborts_delta": tx_a,
            "ipc_xor_delta": ipc_xor_delta & MASK64,
        })

    for nd in v80["nodes"]:
        k = nd["kind"]
        if k == 0:  # v80 OS_OPT -> split into shard-parallel sub-epochs + global barriers
            sub_ops: List[FlatInst] = []
            sub_ipc = 0
            tx_c_rem = nd["tx_commits_delta"]
            tx_a_rem = nd["tx_aborts_delta"]
            for idx in range(nd["off"], nd["off"] + nd["len"]):
                ins = opt_os_buf[idx]
                iop = ins[0]
                if iop == OP_IPC_XOR_CONST:
                    sub_ipc ^= (ins[5] & MASK64)
                elif iop in BARRIER_OPS:
                    _emit_sharded_epoch(sub_ops, sub_ipc, tx_c_rem, tx_a_rem)
                    sub_ops = []
                    sub_ipc = 0
                    tx_c_rem = 0
                    tx_a_rem = 0
                    nodes.append({
                        "kind": 1,  # GNO_V81_NODE_OS_BARRIER
                        "off": 0,
                        "len": 0,
                        "aux_id": iop,
                        "bridge_arg": 0,
                        "needs_undo": 0,
                        "tx_commits_delta": 0,
                        "tx_aborts_delta": 0,
                        "ipc_xor_delta": 0,
                    })
                else:
                    sub_ops.append(ins)
            _emit_sharded_epoch(sub_ops, sub_ipc, tx_c_rem, tx_a_rem)
        elif k == 1:  # AFF_SPARSE
            nodes.append({
                "kind": 2,
                "off": nd["off"],
                "len": nd["len"],
                "aux_id": 0,
                "bridge_arg": 0,
                "needs_undo": 0,
                "tx_commits_delta": 0,
                "tx_aborts_delta": 0,
                "ipc_xor_delta": 0,
            })
        elif k == 2:  # SUPER_MAT
            nodes.append({
                "kind": 3,
                "off": 0,
                "len": 0,
                "aux_id": nd["aux_id"],
                "bridge_arg": 0,
                "needs_undo": 0,
                "tx_commits_delta": 0,
                "tx_aborts_delta": 0,
                "ipc_xor_delta": 0,
            })
        elif k == 3:  # BRIDGE
            nodes.append({
                "kind": 4,
                "off": 0,
                "len": 1,
                "aux_id": nd["aux_id"],
                "bridge_arg": nd["bridge_arg"],
                "needs_undo": 1 if nd["aux_id"] == OP_BRIDGE_REGS_TO_KV else 0,
                "tx_commits_delta": 0,
                "tx_aborts_delta": 0,
                "ipc_xor_delta": 0,
            })

    # Forward TX-active state at each barrier (to know if SNAPSHOT implicitly aborts an open TX)
    in_tx_at_node: List[bool] = [False] * len(nodes)
    cur_tx = False
    for idx, nd in enumerate(nodes):
        in_tx_at_node[idx] = cur_tx
        if nd["kind"] == 1:
            op = nd["aux_id"]
            if op == OP_TX_BEGIN:
                cur_tx = True
            elif op in (OP_TX_COMMIT, OP_TX_ABORT, OP_SNAPSHOT, OP_CRASH_RECOVER):
                cur_tx = False

    # Backward rollback-liveness analysis for sound Static Undo-Log Elision
    elided_nodes = 0
    total_kv_nodes = 0
    if enable_undo_elision:
        live_rollback = False
        for idx in range(len(nodes) - 1, -1, -1):
            nd = nodes[idx]
            if nd["kind"] == 1:
                op = nd["aux_id"]
                if op in (OP_CRASH_RECOVER, OP_TX_ABORT):
                    live_rollback = True
                elif op == OP_SNAPSHOT:
                    if in_tx_at_node[idx]:
                        # SNAPSHOT aborts open TX, so ops inside that TX need undo; earlier ops do not
                        live_rollback = True
                    else:
                        live_rollback = False
            elif nd["kind"] == 0 or (nd["kind"] == 4 and nd["aux_id"] == OP_BRIDGE_REGS_TO_KV):
                total_kv_nodes += 1
                nd["needs_undo"] = 1 if live_rollback else 0
                if not live_rollback:
                    elided_nodes += 1
    else:
        for nd in nodes:
            if nd["kind"] == 0 or (nd["kind"] == 4 and nd["aux_id"] == OP_BRIDGE_REGS_TO_KV):
                total_kv_nodes += 1
                nd["needs_undo"] = 1

    any_needs_undo = any(nd["needs_undo"] != 0 for nd in nodes)

    return {
        "reg_dim": reg_dim,
        "n_shards": n_shards,
        "nodes": nodes,
        "spans": spans,
        "sharded_os_buf": sharded_os_buf,
        "raw_affine_buf": raw_affine_buf,
        "super_mats": super_mats,
        "total_os_raw": v80["total_os_raw"],
        "total_os_compiled": len(sharded_os_buf),
        "total_affine_raw": v80["total_affine_raw"],
        "detected_loops": v80["detected_loops"],
        "any_needs_undo": any_needs_undo,
        "elided_kv_nodes": elided_nodes,
        "total_kv_nodes": total_kv_nodes,
    }


def _fmt_v81_inst_array(name: str, arr: Sequence[FlatInst]) -> str:
    if not arr:
        return f"static const GnoV81Inst {name}[1] = {{{{0,0,0,0,0ULL,0ULL,0ULL}}}};"
    lines = [f"static const GnoV81Inst {name}[{len(arr)}] = {{"]
    for oc, a, b, c, kc, vi, aux in arr:
        lines.append(f"  {{{oc}u,{a}u,{b}u,{c}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},")
    lines.append("};")
    return "\n".join(lines)


def emit_v81_multism_cu_source(
    ir: Dict[str, Any],
    total_kv_cap: int = 8192,
    n_workers: int = 1,
    n_warm_trials: int = 21,
) -> str:
    """Emits a standalone dual-target SM80/SM90 CUDA + C++17 multi-worker `.cu` megakernel program."""
    reg_dim = ir["reg_dim"]
    n_shards = ir["n_shards"]
    nodes = ir["nodes"]
    spans = ir["spans"]
    sharded_os = ir["sharded_os_buf"]
    raw_af = ir["raw_affine_buf"]
    super_mats = ir["super_mats"]
    any_needs_undo = ir["any_needs_undo"]

    # Ensure per-shard KV capacity is a power of 2 and large enough to avoid probe saturation
    shard_kv_cap = max(512, total_kv_cap // n_shards)
    p2 = 1
    while p2 < shard_kv_cap:
        p2 <<= 1
    shard_kv_cap = p2

    # Static Undo-Log Elision: 0 bytes allocated when no rollback is reachable!
    if any_needs_undo:
        max_shard_ops = max((ln for _off, ln in spans), default=0)
        shard_undo_cap = max(256, max_shard_ops + reg_dim + 128)
    else:
        shard_undo_cap = 0

    node_lines = [f"static const GnoV81DagNode G_NODES[{max(1, len(nodes))}] = {{"]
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

    span_lines = [f"static const GnoV81ShardSpan G_SPANS[{max(1, len(spans))}] = {{"]
    if spans:
        for off, ln in spans:
            span_lines.append(f"  {{{off}u,{ln}u}},")
    else:
        span_lines.append("  {0u,0u},")
    span_lines.append("};")

    flat_mats = [v for m in super_mats for v in m]
    if not flat_mats:
        mat_block = "static const uint64_t G_SUPER_MATS[1] = {0ULL};"
    else:
        mat_vals = ",".join(f"{v}ULL" for v in flat_mats)
        mat_block = f"static const uint64_t G_SUPER_MATS[{len(flat_mats)}] = {{{mat_vals}}};"

    return f"""// Auto-generated by GPU-Native OS v8.1 (`GNO-V81-MULTISM-SPATIAL-MEGAKERNEL`)
#include "gno_v81_multism_megakernel.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

{chr(10).join(node_lines)}
{chr(10).join(span_lines)}
{_fmt_v81_inst_array("G_SHARDED_OS", sharded_os)}
{_fmt_v81_inst_array("G_RAW_AFFINE", raw_af)}
{mat_block}

int main() {{
    const uint32_t n_shards = {n_shards}u;
    const uint32_t n_workers = {n_workers}u;
    const uint32_t shard_kv_cap = {shard_kv_cap}u;
    const uint32_t shard_undo_cap = {shard_undo_cap}u;
    const uint32_t reg_dim = {reg_dim}u;
    const uint32_t n_nodes = {len(nodes)}u;
    const uint32_t n_warm = {n_warm_trials}u;

    const size_t mem_kv_bytes = static_cast<size_t>(n_shards) * shard_kv_cap * sizeof(GnoV81KvSlot);
    const size_t mem_undo_bytes = static_cast<size_t>(n_shards) * shard_undo_cap * sizeof(GnoV81Undo);
    const size_t mem_ir_bytes = sizeof(G_NODES) + sizeof(G_SPANS) + sizeof(G_SHARDED_OS) + sizeof(G_RAW_AFFINE) + sizeof(G_SUPER_MATS);
    const size_t mem_total_bytes = mem_kv_bytes + mem_undo_bytes + mem_ir_bytes + sizeof(GnoV81GlobalState);

#ifdef __CUDACC__
    GnoV81DagNode *d_nodes = nullptr;
    GnoV81ShardSpan *d_spans = nullptr;
    GnoV81Inst *d_os = nullptr, *d_af = nullptr;
    uint64_t *d_mats = nullptr;
    GnoV81KvSlot *d_slots = nullptr;
    GnoV81Undo *d_undo = nullptr;
    GnoV81GlobalState *d_st = nullptr;

    cudaMalloc(&d_nodes, sizeof(G_NODES));
    cudaMalloc(&d_spans, sizeof(G_SPANS));
    cudaMalloc(&d_os, sizeof(G_SHARDED_OS));
    cudaMalloc(&d_af, sizeof(G_RAW_AFFINE));
    cudaMalloc(&d_mats, sizeof(G_SUPER_MATS));
    cudaMalloc(&d_slots, mem_kv_bytes);
    if (mem_undo_bytes > 0) cudaMalloc(&d_undo, mem_undo_bytes);
    cudaMalloc(&d_st, sizeof(GnoV81GlobalState));

    cudaMemcpy(d_nodes, G_NODES, sizeof(G_NODES), cudaMemcpyHostToDevice);
    cudaMemcpy(d_spans, G_SPANS, sizeof(G_SPANS), cudaMemcpyHostToDevice);
    cudaMemcpy(d_os, G_SHARDED_OS, sizeof(G_SHARDED_OS), cudaMemcpyHostToDevice);
    cudaMemcpy(d_af, G_RAW_AFFINE, sizeof(G_RAW_AFFINE), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mats, G_SUPER_MATS, sizeof(G_SUPER_MATS), cudaMemcpyHostToDevice);
    cudaMemset(d_slots, 0, mem_kv_bytes);

    GnoV81GlobalState h_st;
    memset(&h_st, 0, sizeof(h_st));
    h_st.n_shards = n_shards;
    h_st.reg_dim = reg_dim;
    for (uint32_t s = 0u; s < n_shards; s++) {{
        h_st.shards[s].slots = d_slots + static_cast<size_t>(s) * shard_kv_cap;
        h_st.shards[s].cap = shard_kv_cap;
        h_st.shards[s].mask = shard_kv_cap - 1u;
        h_st.shards[s].undo = d_undo ? (d_undo + static_cast<size_t>(s) * shard_undo_cap) : nullptr;
        h_st.shards[s].undo_cap = shard_undo_cap;
    }}
    cudaMemcpy(d_st, &h_st, sizeof(h_st), cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    gno_v81_multism_megakernel<<<n_shards, 64>>>(d_nodes, n_nodes, d_spans, d_os, d_af, d_mats, d_st);
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    double cold_us = static_cast<double>(ms) * 1000.0;
    double p50_us = cold_us, p95_us = cold_us, p99_us = cold_us, min_us = cold_us;
    cudaMemcpy(&h_st, d_st, sizeof(h_st), cudaMemcpyDeviceToHost);
    const char *domain = "physical_cuda_gpu";
#else
    GnoV81KvSlot *all_slots = static_cast<GnoV81KvSlot *>(calloc(static_cast<size_t>(n_shards) * shard_kv_cap, sizeof(GnoV81KvSlot)));
    GnoV81Undo *all_undo = (shard_undo_cap > 0u)
        ? static_cast<GnoV81Undo *>(calloc(static_cast<size_t>(n_shards) * shard_undo_cap, sizeof(GnoV81Undo)))
        : nullptr;
    GnoV81GlobalState h_st;

    auto reset_state = [&]() {{
        memset(all_slots, 0, mem_kv_bytes);
        memset(&h_st, 0, sizeof(h_st));
        h_st.n_shards = n_shards;
        h_st.reg_dim = reg_dim;
        for (uint32_t s = 0u; s < n_shards; s++) {{
            h_st.shards[s].slots = all_slots + static_cast<size_t>(s) * shard_kv_cap;
            h_st.shards[s].cap = shard_kv_cap;
            h_st.shards[s].mask = shard_kv_cap - 1u;
            h_st.shards[s].undo = all_undo ? (all_undo + static_cast<size_t>(s) * shard_undo_cap) : nullptr;
            h_st.shards[s].undo_cap = shard_undo_cap;
        }}
    }};

    GnoV81HostPool pool(n_workers);

    // Cold first shot
    reset_state();
    auto tc0 = std::chrono::steady_clock::now();
    gno_v81_host_execute_dag(pool, G_NODES, n_nodes, G_SPANS, G_SHARDED_OS, G_RAW_AFFINE, G_SUPER_MATS, &h_st);
    auto tc1 = std::chrono::steady_clock::now();
    double cold_us = std::chrono::duration<double, std::micro>(tc1 - tc0).count();

    // Warm trials (3 warmup + n_warm measured)
    for (uint32_t w = 0u; w < 3u; w++) {{
        reset_state();
        gno_v81_host_execute_dag(pool, G_NODES, n_nodes, G_SPANS, G_SHARDED_OS, G_RAW_AFFINE, G_SUPER_MATS, &h_st);
    }}
    std::vector<double> samples;
    samples.reserve(n_warm);
    for (uint32_t t = 0u; t < n_warm; t++) {{
        reset_state();
        auto t0 = std::chrono::steady_clock::now();
        gno_v81_host_execute_dag(pool, G_NODES, n_nodes, G_SPANS, G_SHARDED_OS, G_RAW_AFFINE, G_SUPER_MATS, &h_st);
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }}
    std::sort(samples.begin(), samples.end());
    double min_us = samples.front();
    double p50_us = samples[samples.size() / 2];
    double p95_us = samples[static_cast<size_t>(samples.size() * 95 / 100)];
    double p99_us = samples[static_cast<size_t>(samples.size() * 99 / 100)];

    free(all_slots);
    free(all_undo);
    const char *domain = "cpu_emulated_x86_64_dual_target";
#endif

    std::printf(
        "{{\\"domain\\":\\"%s\\",\\"cold_us\\":%.3f,\\"warm_min_us\\":%.3f,\\"warm_p50_us\\":%.3f,"
        "\\"warm_p95_us\\":%.3f,\\"warm_p99_us\\":%.3f,\\"mem_kv_bytes\\":%zu,\\"mem_undo_bytes\\":%zu,"
        "\\"mem_total_bytes\\":%zu,\\"kv_hash\\":%llu,\\"reg_hash\\":%llu,\\"vm_digest\\":%llu,"
        "\\"ipc_xor\\":%llu,\\"tx_commits\\":%u,\\"tx_aborts\\":%u}}\\n",
        domain, cold_us, min_us, p50_us, p95_us, p99_us,
        mem_kv_bytes, mem_undo_bytes, mem_total_bytes,
        static_cast<unsigned long long>(h_st.final_kv_hash),
        static_cast<unsigned long long>(h_st.final_reg_hash),
        static_cast<unsigned long long>(h_st.final_vm_digest),
        static_cast<unsigned long long>(h_st.final_ipc_xor),
        h_st.tx_commits, h_st.tx_aborts
    );
    return 0;
}}
"""


def compile_and_run_v81_multism(
    insts: Sequence[FlatInst],
    reg_dim: int,
    n_shards: int = 1,
    n_workers: int = 1,
    total_kv_cap: int = 8192,
    enable_undo_elision: bool = True,
    n_warm_trials: int = 21,
    use_asan: bool = False,
    save_cu_path: str | None = None,
) -> Dict[str, Any]:
    """Compiles raw bytecode -> v8.1 spatially sharded `.cu` megakernel -> compiles with g++ -pthread (-Wall -Wextra -Werror) -> runs and returns parsed JSON."""
    ir = compile_stream_to_v81_spatial_ir(
        insts, reg_dim, n_shards=n_shards, enable_undo_elision=enable_undo_elision
    )
    cu_src = emit_v81_multism_cu_source(
        ir, total_kv_cap=total_kv_cap, n_workers=n_workers, n_warm_trials=n_warm_trials
    )
    hdr_dir = os.path.dirname(os.path.abspath(__file__))

    if save_cu_path is not None:
        with open(save_cu_path, "w") as f:
            f.write(cu_src)

    with tempfile.TemporaryDirectory(dir=hdr_dir) as td:
        cpp_path = os.path.join(td, "megakernel_v81.cpp")
        bin_path = os.path.join(td, "megakernel_v81_bin")
        with open(cpp_path, "w") as f:
            f.write(cu_src)
        cmd = ["g++", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror", f"-I{hdr_dir}"]
        if use_asan:
            cmd += ["-O1", "-g", "-fsanitize=address,undefined"]
        else:
            cmd += ["-O3", "-march=native"]
        cmd += [cpp_path, "-o", bin_path]
        subprocess.run(cmd, check=True)
        out = subprocess.check_output([bin_path], text=True).strip()
        res = json.loads(out)
        res["n_shards"] = n_shards
        res["n_workers"] = n_workers
        res["undo_elision"] = enable_undo_elision
        res["any_needs_undo"] = ir["any_needs_undo"]
        res["elided_kv_nodes"] = ir["elided_kv_nodes"]
        res["total_kv_nodes"] = ir["total_kv_nodes"]
        res["total_os_raw"] = ir["total_os_raw"]
        res["total_os_compiled"] = ir["total_os_compiled"]
        res["super_matrices_built"] = len(ir["super_mats"])
        res["detected_loops"] = ir["detected_loops"]
        res["dag_nodes"] = len(ir["nodes"])
        return res
