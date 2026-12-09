"""GPU-Native OS v8.5 (`GNO-V85-NATIVE-COALESCER-SLAB-OS`):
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


class _GnoV85InstC(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("a", ctypes.c_uint8),
        ("b", ctypes.c_uint16),
        ("c", ctypes.c_uint32),
        ("key_or_coeff", ctypes.c_uint64),
        ("val_or_imm", ctypes.c_uint64),
        ("aux", ctypes.c_uint64),
    ]


class _GnoV85RunResultC(ctypes.Structure):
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
        ("table_flushes", ctypes.c_uint32),
        ("any_needs_undo", ctypes.c_uint32),
        ("scrub_count", ctypes.c_uint32),
        ("grow_count", ctypes.c_uint32),
        ("dropped_inserts", ctypes.c_uint32),
        ("max_probe_steps", ctypes.c_uint32),
        ("heap_allocs_during_exec", ctypes.c_uint32),
        ("final_kv_bytes", ctypes.c_uint64),
        ("arena_reserved_bytes", ctypes.c_uint64),
        ("avg_probes", ctypes.c_double),
        ("native_compile_p50_us", ctypes.c_double),
        ("native_compile_p99_us", ctypes.c_double),
        ("exec_p50_us", ctypes.c_double),
        ("exec_p95_us", ctypes.c_double),
        ("exec_p99_us", ctypes.c_double),
        ("e2e_1shot_p50_us", ctypes.c_double),
    ]


_LIB_CACHE: ctypes.CDLL | None = None


def _get_v85_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(exp_dir, "libgno_v85.so")
    src_path = os.path.join(exp_dir, "gno_v85_bridge.cpp")
    hdr_path = os.path.join(exp_dir, "gno_v85_native_slab_os.cuh")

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
            raise RuntimeError(f"v8.5 shared lib compile failed:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.gno_v85_run_benchmark.argtypes = [
        ctypes.POINTER(_GnoV85InstC),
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
        ctypes.POINTER(_GnoV85RunResultC),
    ]
    lib.gno_v85_run_benchmark.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def run_v85_native_slab(
    insts: Sequence[FlatInst],
    reg_dim: int,
    n_shards: int = 2,
    init_total_cap: int = 4096,
    max_total_cap: int = 65536,
    rehash_occ_pct: int = 80,
    prefetch_dist: int = 4,
    enable_coalescing: bool = True,
    n_compile_trials: int = 9,
    n_exec_trials: int = 15,
    n_repeats: int = 1,
) -> Dict[str, Any]:
    lib = _get_v85_lib()
    n = len(insts)
    arr_t = _GnoV85InstC * max(1, n)
    arr = arr_t()
    for i, (oc, a, b, c, kc, vi, aux) in enumerate(insts):
        arr[i] = _GnoV85InstC(oc & 0xFF, a & 0xFF, b & 0xFFFF, c & 0xFFFFFFFF, kc & MASK64, vi & MASK64, aux & MASK64)

    runs = []
    for _ in range(max(1, n_repeats)):
        out = _GnoV85RunResultC()
        rc = lib.gno_v85_run_benchmark(
            arr, n, reg_dim, n_shards, init_total_cap, max_total_cap,
            rehash_occ_pct, prefetch_dist, 1 if enable_coalescing else 0,
            n_compile_trials, n_exec_trials, ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v85_run_benchmark failed with rc={rc}")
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
            "table_flushes": int(out.table_flushes),
            "any_needs_undo": bool(out.any_needs_undo),
            "scrub_count": int(out.scrub_count),
            "grow_count": int(out.grow_count),
            "dropped_inserts": int(out.dropped_inserts),
            "max_probe_steps": int(out.max_probe_steps),
            "heap_allocs_during_exec": int(out.heap_allocs_during_exec),
            "final_kv_kib": round(out.final_kv_bytes / 1024.0, 2),
            "arena_reserved_kib": round(out.arena_reserved_bytes / 1024.0, 2),
            "avg_probes": round(float(out.avg_probes), 4),
            "native_compile_p50_us": float(out.native_compile_p50_us),
            "native_compile_p99_us": float(out.native_compile_p99_us),
            "exec_p50_us": float(out.exec_p50_us),
            "exec_p95_us": float(out.exec_p95_us),
            "exec_p99_us": float(out.exec_p99_us),
            "e2e_1shot_p50_us": float(out.e2e_1shot_p50_us),
        })

    for r in runs[1:]:
        if r["vm_digest"] != runs[0]["vm_digest"] or r["kv_hash"] != runs[0]["kv_hash"]:
            raise RuntimeError("Non-deterministic digest across repeated v8.5 runs!")

    res = dict(runs[0])
    if len(runs) > 1:
        for k in ("native_compile_p50_us", "native_compile_p99_us", "exec_p50_us", "exec_p95_us", "exec_p99_us"):
            res[k] = statistics.median([r[k] for r in runs])
        res["e2e_1shot_p50_us"] = res["native_compile_p50_us"] + res["exec_p50_us"]
    return res


def emit_v85_standalone_cu_source(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 2,
    init_total_cap: int = 4096,
    max_total_cap: int = 65536,
    rehash_occ_pct: int = 80,
    prefetch_dist: int = 4,
    enable_coalescing: bool = True,
) -> str:
    """Generates a self-contained dual-target C++17 / CUDA SM80/SM90 benchmark (zero runtime malloc)."""
    lines = [f"static const GnoV85Inst G_IN_INSTS[{max(1, len(insts))}] = {{"]
    for oc, a, b, c, kc, vi, aux in insts:
        lines.append(f"  {{{oc}u,{a}u,{b}u,{c}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},")
    lines.append("};")
    init_sc = max(512, init_total_cap // n_shards)
    max_sc = max(init_sc, max_total_cap // n_shards)
    return f"""// Auto-generated by GPU-Native OS v8.5 (`GNO-V85-NATIVE-COALESCER-SLAB-OS`)
#include "gno_v85_native_slab_os.cuh"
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

    std::vector<GnoV85Inst> out_ops(n_in + 64u);
    std::vector<GnoV85CoalEntry> coal_tbl(coal_cap);
    std::vector<uint32_t> touched(coal_cap);
    GnoV85CoalStats cs = gno_v85_native_coalesce_stream(
        G_IN_INSTS, n_in, out_ops.data(), coal_tbl.data(), touched.data(),
        coal_cap, {"true" if enable_coalescing else "false"}
    );

    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = cs.any_needs_undo ? (cs.out_len + reg_dim + 128u) : 0u;
#ifdef __CUDACC__
    GnoV85Inst *d_ops = nullptr;
    uint8_t *d_ctrl = nullptr;
    GnoV85KvPair *d_pairs = nullptr;
    GnoV85Undo *d_undo = nullptr;
    GnoV85GlobalState *d_st = nullptr;
    cudaMalloc(&d_ops, cs.out_len * sizeof(GnoV85Inst));
    cudaMalloc(&d_ctrl, static_cast<size_t>(n_shards) * 2u * ctrl_stride);
    cudaMalloc(&d_pairs, static_cast<size_t>(n_shards) * 2u * max_sc * sizeof(GnoV85KvPair));
    if (undo_cap) cudaMalloc(&d_undo, static_cast<size_t>(n_shards) * undo_cap * sizeof(GnoV85Undo));
    cudaMalloc(&d_st, sizeof(GnoV85GlobalState));
    cudaMemcpy(d_ops, out_ops.data(), cs.out_len * sizeof(GnoV85Inst), cudaMemcpyHostToDevice);
    cudaMemset(d_ctrl, 0, static_cast<size_t>(n_shards) * 2u * ctrl_stride);
    GnoV85GlobalState h_st{{}};
    h_st.n_shards = n_shards;
    h_st.reg_dim = reg_dim;
    for (uint32_t s = 0u; s < n_shards; s++) {{
        h_st.shards[s].buf_ctrl[0] = d_ctrl + static_cast<size_t>(s * 2u) * ctrl_stride;
        h_st.shards[s].buf_ctrl[1] = d_ctrl + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
        h_st.shards[s].buf_pairs[0] = d_pairs + static_cast<size_t>(s * 2u) * max_sc;
        h_st.shards[s].buf_pairs[1] = d_pairs + static_cast<size_t>(s * 2u + 1u) * max_sc;
        h_st.shards[s].cap = init_sc;
        h_st.shards[s].mask = init_sc - 1u;
        h_st.shards[s].max_cap = max_sc;
        h_st.shards[s].undo = undo_cap ? (d_undo + static_cast<size_t>(s) * undo_cap) : nullptr;
        h_st.shards[s].undo_cap = undo_cap;
    }}
    cudaMemcpy(d_st, &h_st, sizeof(h_st), cudaMemcpyHostToDevice);
    if (cs.any_needs_undo) gno_v85_execute_stream<{rehash_occ_pct}u, true, 0u><<<n_shards, 64>>>(d_ops, cs.out_len, d_st);
    else gno_v85_execute_stream<{rehash_occ_pct}u, false, 0u><<<n_shards, 64>>>(d_ops, cs.out_len, d_st);
    cudaDeviceSynchronize();
    cudaMemcpy(&h_st, d_st, sizeof(h_st), cudaMemcpyDeviceToHost);
    printf("{{\\"domain\\":\\"cuda_gpu\\",\\"kv_hash\\":\\"%llu\\",\\"vm_digest\\":\\"%llu\\"}}\\n",
           (unsigned long long)h_st.final_kv_hash, (unsigned long long)h_st.final_vm_digest);
#else
    std::vector<uint8_t> ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV85KvPair> pairs(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV85Undo> undo(static_cast<size_t>(n_shards) * undo_cap);
    GnoV85GlobalState st{{}};
    st.n_shards = n_shards;
    st.reg_dim = reg_dim;
    for (uint32_t s = 0u; s < n_shards; s++) {{
        st.shards[s].buf_ctrl[0] = ctrl.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
        st.shards[s].buf_ctrl[1] = ctrl.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
        st.shards[s].buf_pairs[0] = pairs.data() + static_cast<size_t>(s * 2u) * max_sc;
        st.shards[s].buf_pairs[1] = pairs.data() + static_cast<size_t>(s * 2u + 1u) * max_sc;
        st.shards[s].cap = init_sc;
        st.shards[s].mask = init_sc - 1u;
        st.shards[s].max_cap = max_sc;
        st.shards[s].undo = undo_cap ? (undo.data() + static_cast<size_t>(s) * undo_cap) : nullptr;
        st.shards[s].undo_cap = undo_cap;
    }}
    if (cs.any_needs_undo) gno_v85_execute_stream<{rehash_occ_pct}u, true, {prefetch_dist}u>(out_ops.data(), cs.out_len, &st);
    else gno_v85_execute_stream<{rehash_occ_pct}u, false, {prefetch_dist}u>(out_ops.data(), cs.out_len, &st);
    printf("{{\\"domain\\":\\"cpu_emulated_x86_64\\",\\"kv_hash\\":\\"%llu\\",\\"vm_digest\\":\\"%llu\\"}}\\n",
           (unsigned long long)st.final_kv_hash, (unsigned long long)st.final_vm_digest);
#endif
    return 0;
}}
"""


def run_v85_asan_ubsan_check(
    insts: Sequence[FlatInst],
    reg_dim: int,
    n_shards: int = 2,
    init_total_cap: int = 1024,
    max_total_cap: int = 16384,
    rehash_occ_pct: int = 80,
    enable_coalescing: bool = True,
) -> Dict[str, Any]:
    """Compiles and executes the standalone source with -fsanitize=address,undefined -Wall -Wextra -Werror."""
    import json
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    src = emit_v85_standalone_cu_source(
        insts, reg_dim=reg_dim, n_shards=n_shards,
        init_total_cap=init_total_cap, max_total_cap=max_total_cap,
        rehash_occ_pct=rehash_occ_pct, prefetch_dist=4,
        enable_coalescing=enable_coalescing,
    )
    with tempfile.TemporaryDirectory(dir=exp_dir) as td:
        cpp = os.path.join(td, "v85_asan.cpp")
        exe = os.path.join(td, "v85_asan")
        with open(cpp, "w", encoding="utf-8") as f:
            f.write(src)
        cmd = [
            "g++", "-std=c++17", "-O1", "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer", "-Wall", "-Wextra", "-Werror",
            f"-I{exp_dir}", cpp, "-o", exe,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v8.5 ASan compile failed:\n{res.stderr}")
        run = subprocess.run([exe], capture_output=True, text=True, check=False)
        if run.returncode != 0:
            raise RuntimeError(f"v8.5 ASan run failed (rc={run.returncode}):\n{run.stderr}")
        d = json.loads(run.stdout.strip().splitlines()[-1])
        d["kv_hash"] = int(d["kv_hash"])
        d["vm_digest"] = int(d["vm_digest"])
        return d
