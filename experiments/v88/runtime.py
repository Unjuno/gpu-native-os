"""GPU-Native OS v8.8 (`GNO-V88-SINGLE-PASS-FUSED-PARTITION-ADAPTIVE-GATE-OS`):
ctypes Runtime Wrapper, Dual-Target CUDA/C++17 Standalone Generator, and ASan/UBSan Verifier.
"""
from __future__ import annotations

import ctypes
import os
import statistics
import subprocess
import tempfile
from typing import Any, Dict, Sequence

from experiments.v60.oracle_v60 import MASK64
from experiments.v73.dag_compiler import FlatInst
from experiments.v86.runtime import (
    COAL_CHECKPOINT_GATE,
    COAL_OFF,
    _GnoV86InstC,
)
from experiments.v87.runtime import REMAP_LPT64, REMAP_STATIC

PLAN_V87_3PASS = 0
PLAN_1PASS_EXACT = 1
PLAN_1PASS_STRIDE = 2


class _GnoV88RunResultC(ctypes.Structure):
    _fields_ = [
        ("kv_hash", ctypes.c_uint64),
        ("reg_hash", ctypes.c_uint64),
        ("vm_digest", ctypes.c_uint64),
        ("ipc_xor", ctypes.c_uint64),
        ("tx_commits", ctypes.c_uint32),
        ("tx_aborts", ctypes.c_uint32),
        ("orig_kv_ops", ctypes.c_uint32),
        ("out_kv_ops", ctypes.c_uint32),
        ("snapshots_elided", ctypes.c_uint32),
        ("aborted_cold", ctypes.c_uint32),
        ("n_epochs", ctypes.c_uint32),
        ("epochs_run_parallel", ctypes.c_uint32),
        ("epochs_run_serial", ctypes.c_uint32),
        ("remap_triggered", ctypes.c_uint32),
        ("scrub_count", ctypes.c_uint32),
        ("grow_count", ctypes.c_uint32),
        ("shrink_count", ctypes.c_uint32),
        ("dropped_inserts", ctypes.c_uint32),
        ("heap_allocs_during_exec", ctypes.c_uint32),
        ("n_threads_used", ctypes.c_uint32),
        ("max_shard_peak_kv_bytes", ctypes.c_uint64),
        ("total_final_kv_bytes", ctypes.c_uint64),
        ("static_imbalance", ctypes.c_double),
        ("final_imbalance", ctypes.c_double),
        ("actual_final_imbalance", ctypes.c_double),
        ("compile_plan_p50_us", ctypes.c_double),
        ("compile_plan_p99_us", ctypes.c_double),
        ("exec_p50_us", ctypes.c_double),
        ("exec_p95_us", ctypes.c_double),
        ("exec_p99_us", ctypes.c_double),
        ("e2e_1shot_p50_us", ctypes.c_double),
    ]


_LIB_CACHE: ctypes.CDLL | None = None


def _get_v88_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(exp_dir, "libgno_v88.so")
    src_path = os.path.join(exp_dir, "gno_v88_bridge.cpp")
    hdr_path = os.path.join(exp_dir, "gno_v88_single_pass_os.cuh")

    need_build = not os.path.exists(so_path)
    if not need_build:
        so_mtime = os.path.getmtime(so_path)
        if os.path.getmtime(src_path) > so_mtime or os.path.getmtime(hdr_path) > so_mtime:
            need_build = True

    if need_build:
        cmd = [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-pthread",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{exp_dir}",
            src_path,
            "-o",
            so_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v8.8 shared lib compile failed:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.gno_v88_run_benchmark.argtypes = [
        ctypes.POINTER(_GnoV86InstC),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV88RunResultC),
    ]
    lib.gno_v88_run_benchmark.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def run_v88_single_pass(
    insts: Sequence[FlatInst],
    reg_dim: int,
    n_shards: int = 4,
    init_total_cap: int = 4096,
    max_total_cap: int = 65536,
    rehash_occ_pct: int = 80,
    shrink_load_pct: int = 12,
    coal_mode: int = COAL_OFF,
    remap_mode: int = REMAP_LPT64,
    plan_mode: int = PLAN_1PASS_STRIDE,
    parallel_exec: bool = True,
    min_par_ops: int = 512,
    n_compile_trials: int = 7,
    n_exec_trials: int = 15,
    n_repeats: int = 1,
) -> Dict[str, Any]:
    lib = _get_v88_lib()
    n = len(insts)
    arr_t = _GnoV86InstC * max(1, n)
    arr = arr_t()
    for i, (oc, a, b, c, kc, vi, aux) in enumerate(insts):
        arr[i] = _GnoV86InstC(oc & 0xFF, a & 0xFF, b & 0xFFFF, c & 0xFFFFFFFF, kc & MASK64, vi & MASK64, aux & MASK64)

    runs = []
    for _ in range(max(1, n_repeats)):
        out = _GnoV88RunResultC()
        rc = lib.gno_v88_run_benchmark(
            arr, n, reg_dim, n_shards, init_total_cap, max_total_cap,
            rehash_occ_pct, shrink_load_pct, coal_mode, remap_mode, plan_mode,
            1 if parallel_exec else 0, min_par_ops,
            n_compile_trials, n_exec_trials, ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v88_run_benchmark failed with rc={rc}")
        runs.append({
            "kv_hash": int(out.kv_hash),
            "reg_hash": int(out.reg_hash),
            "vm_digest": int(out.vm_digest),
            "ipc_xor": int(out.ipc_xor),
            "tx_commits": int(out.tx_commits),
            "tx_aborts": int(out.tx_aborts),
            "orig_kv_ops": int(out.orig_kv_ops),
            "out_kv_ops": int(out.out_kv_ops),
            "op_reduction_pct": round(100.0 * (out.orig_kv_ops - out.out_kv_ops) / max(1, out.orig_kv_ops), 2),
            "snapshots_elided": int(out.snapshots_elided),
            "aborted_cold": bool(out.aborted_cold),
            "n_epochs": int(out.n_epochs),
            "epochs_run_parallel": int(out.epochs_run_parallel),
            "epochs_run_serial": int(out.epochs_run_serial),
            "remap_triggered": bool(out.remap_triggered),
            "scrub_count": int(out.scrub_count),
            "grow_count": int(out.grow_count),
            "shrink_count": int(out.shrink_count),
            "dropped_inserts": int(out.dropped_inserts),
            "heap_allocs_during_exec": int(out.heap_allocs_during_exec),
            "n_threads_used": int(out.n_threads_used),
            "max_shard_peak_kv_kib": round(out.max_shard_peak_kv_bytes / 1024.0, 2),
            "total_final_kv_kib": round(out.total_final_kv_bytes / 1024.0, 2),
            "static_imbalance": round(float(out.static_imbalance), 3),
            "final_imbalance": round(float(out.final_imbalance), 3),
            "actual_final_imbalance": round(float(out.actual_final_imbalance), 3),
            "compile_plan_p50_us": float(out.compile_plan_p50_us),
            "compile_plan_p99_us": float(out.compile_plan_p99_us),
            "exec_p50_us": float(out.exec_p50_us),
            "exec_p95_us": float(out.exec_p95_us),
            "exec_p99_us": float(out.exec_p99_us),
            "e2e_1shot_p50_us": float(out.e2e_1shot_p50_us),
        })

    for r in runs[1:]:
        if r["vm_digest"] != runs[0]["vm_digest"] or r["kv_hash"] != runs[0]["kv_hash"]:
            raise RuntimeError("Non-deterministic digest across repeated v8.8 runs!")

    res = dict(runs[0])
    if len(runs) > 1:
        for k in ("compile_plan_p50_us", "compile_plan_p99_us", "exec_p50_us", "exec_p95_us", "exec_p99_us"):
            res[k] = statistics.median([r[k] for r in runs])
        res["e2e_1shot_p50_us"] = res["compile_plan_p50_us"] + res["exec_p50_us"]
    return res


def emit_v88_standalone_cu_source(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 2048,
    max_total_cap: int = 32768,
    coal_mode: int = COAL_CHECKPOINT_GATE,
    remap_mode: int = REMAP_LPT64,
) -> str:
    """Generates a self-contained dual-target C++17 / CUDA SM80/SM90 benchmark (zero runtime malloc)."""
    lines = [f"static const GnoV86Inst G_IN_INSTS[{max(1, len(insts))}] = {{"]
    for oc, a, b, c, kc, vi, aux in insts:
        lines.append(f"  {{{oc}u,{a}u,{b}u,{c}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},")
    lines.append("};")
    init_sc = max(256, init_total_cap // n_shards)
    max_sc = max(init_sc, max_total_cap // n_shards)
    return f"""// Auto-generated by GPU-Native OS v8.8 (`GNO-V88-SINGLE-PASS-FUSED-PARTITION-ADAPTIVE-GATE-OS`)
#include "gno_v88_single_pass_os.cuh"
#include <cstdio>
#include <vector>

{chr(10).join(lines)}

int main() {{
    const uint32_t n_in = {len(insts)}u;
    const uint32_t n_shards = {n_shards}u;
    const uint32_t reg_dim = {reg_dim}u;
    const uint32_t init_sc = {init_sc}u;
    const uint32_t max_sc = {max_sc}u;
    const uint32_t coal_cap = 65536u;

    std::vector<GnoV86Inst> out_ops(n_in + 64u);
    std::vector<GnoV86CoalEntry> coal_tbl(coal_cap);
    std::vector<uint32_t> touched(coal_cap);
    GnoV86CoalStats cs = gno_v86_native_coalesce_stream(
        G_IN_INSTS, n_in, out_ops.data(), coal_tbl.data(), touched.data(),
        coal_cap, {coal_mode}u, 512u, 5u
    );
    const GnoV86Inst *ops = cs.used_original_buf ? G_IN_INSTS : out_ops.data();
    GnoV87ShardMap smap{{}};
    gno_v88_build_shard_map_strided(ops, cs.out_len, n_shards, {remap_mode}u, &smap);

    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = cs.any_needs_undo ? (cs.out_len + reg_dim + 128u) : 0u;
    std::vector<uint8_t> ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo(static_cast<size_t>(n_shards) * undo_cap);
    GnoV86GlobalState st{{}};
    st.n_shards = n_shards;
    st.reg_dim = reg_dim;
    for (uint32_t s = 0u; s < n_shards; s++) {{
        st.shards[s].buf_ctrl[0] = ctrl.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
        st.shards[s].buf_ctrl[1] = ctrl.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
        st.shards[s].buf_pairs[0] = pairs.data() + static_cast<size_t>(s * 2u) * max_sc;
        st.shards[s].buf_pairs[1] = pairs.data() + static_cast<size_t>(s * 2u + 1u) * max_sc;
        st.shards[s].cap = init_sc;
        st.shards[s].mask = init_sc - 1u;
        st.shards[s].min_cap = init_sc;
        st.shards[s].max_cap = max_sc;
        st.shards[s].peak_cap = init_sc;
        st.shards[s].undo = undo_cap ? (undo.data() + static_cast<size_t>(s) * undo_cap) : nullptr;
        st.shards[s].undo_cap = undo_cap;
    }}

    std::vector<GnoV86Inst> shard_buf[GNO_V86_MAX_SHARDS];
    for (uint32_t i = 0u; i < cs.out_len; i++) {{
        const GnoV86Inst &ins = ops[i];
        if (ins.op <= GNO_V86_OP_DEL) {{
            shard_buf[gno_v87_shard_of_key(ins.key_or_coeff, &smap)].push_back(ins);
        }} else {{
            for (uint32_t s = 0u; s < n_shards; s++) {{
                if (!shard_buf[s].empty()) {{
                    if (cs.any_needs_undo) gno_v87_exec_shard_slice<80u, 12u, true, 4u>(shard_buf[s].data(), static_cast<uint32_t>(shard_buf[s].size()), &st.shards[s]);
                    else gno_v87_exec_shard_slice<80u, 12u, false, 4u>(shard_buf[s].data(), static_cast<uint32_t>(shard_buf[s].size()), &st.shards[s]);
                    shard_buf[s].clear();
                }}
            }}
            if (ins.op == GNO_V86_OP_IPC_PUSH || (ins.op >= GNO_V86_OP_MAT_BASE && ins.op <= GNO_V86_OP_MAT_END)) {{
                gno_v87_exec_seq_slice(&ins, 1u, &st);
            }} else {{
                if (cs.any_needs_undo) gno_v87_exec_barrier<80u, 12u, true>(ins, &smap, &st);
                else gno_v87_exec_barrier<80u, 12u, false>(ins, &smap, &st);
            }}
        }}
    }}
    for (uint32_t s = 0u; s < n_shards; s++) {{
        if (!shard_buf[s].empty()) {{
            if (cs.any_needs_undo) gno_v87_exec_shard_slice<80u, 12u, true, 4u>(shard_buf[s].data(), static_cast<uint32_t>(shard_buf[s].size()), &st.shards[s]);
            else gno_v87_exec_shard_slice<80u, 12u, false, 4u>(shard_buf[s].data(), static_cast<uint32_t>(shard_buf[s].size()), &st.shards[s]);
        }}
    }}
    gno_v87_finalize_digest(&st);
    printf("HOST_V88 digest=%llu kv=%llu remap=%u static_imb=%.2f final_imb=%.2f\\n",
           static_cast<unsigned long long>(st.final_vm_digest),
           static_cast<unsigned long long>(st.final_kv_hash),
           smap.remap_triggered, smap.static_imbalance, smap.final_imbalance);
    return 0;
}}
"""


def emit_standalone_cu(out_path: str) -> None:
    insts: list[FlatInst] = []
    for k in range(1, 2001):
        insts.append((0, 0, 0, 0, k, k * 13, 0))
    src = emit_v88_standalone_cu_source(insts, reg_dim=16, n_shards=4)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(src)


def run_v88_asan_ubsan_check(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
    coal_mode: int = COAL_CHECKPOINT_GATE,
    remap_mode: int = REMAP_LPT64,
) -> Dict[str, Any]:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    src = emit_v88_standalone_cu_source(
        insts, reg_dim=reg_dim, n_shards=n_shards,
        coal_mode=coal_mode, remap_mode=remap_mode,
    )
    with tempfile.TemporaryDirectory() as td:
        cpp_path = os.path.join(td, "v88_asan.cpp")
        bin_path = os.path.join(td, "v88_asan_bin")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(src)
        cc = subprocess.run(
            [
                "g++", "-std=c++17", "-O1", "-g", "-pthread",
                "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                "-Wall", "-Wextra", "-Werror",
                f"-I{exp_dir}", cpp_path, "-o", bin_path,
            ],
            capture_output=True, text=True, check=False,
        )
        if cc.returncode != 0:
            return {"pass": False, "stage": "compile", "stderr": cc.stderr}
        run = subprocess.run([bin_path], capture_output=True, text=True, check=False)
        return {
            "pass": run.returncode == 0 and "HOST_V88" in run.stdout,
            "stage": "run",
            "stdout": run.stdout.strip(),
            "stderr": run.stderr.strip(),
        }
