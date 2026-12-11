"""GPU-Native OS v9.3 (`GNO-V93-UNIFIED-CHUNK-SIMD-OS`):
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
from experiments.v86.runtime import _GnoV86InstC

V93_ENGINE_UNIFIED_CHUNK_SIMD = 0
V93_ENGINE_V91_SCALAR_CHUNK_LEGACY = 1
V93_ENGINE_V90_GLOBAL_SCALAR = 2
V93_ENGINE_V92_GLOBAL_SIMD = 3

V93_SIMD_SCALAR = 0
V93_SIMD_SWAR64 = 1
V93_SIMD_SSE2_128 = 2

SIMD_MODE_NAMES = {
    V93_SIMD_SCALAR: "SCALAR",
    V93_SIMD_SWAR64: "SWAR64",
    V93_SIMD_SSE2_128: "SSE2_128",
}


class _GnoV93RunResultC(ctypes.Structure):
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
        ("total_chunks", ctypes.c_uint32),
        ("chunks_direct", ctypes.c_uint32),
        ("chunks_copy32", ctypes.c_uint32),
        ("chunks_ref8", ctypes.c_uint32),
        ("chunks_coal_on", ctypes.c_uint32),
        ("ram_cap_triggered", ctypes.c_uint32),
        ("remap_triggered", ctypes.c_uint32),
        ("engine_mode_used", ctypes.c_uint32),
        ("simd_mode_used", ctypes.c_uint32),
        ("prefetch_dist_used", ctypes.c_uint32),
        ("n_epochs", ctypes.c_uint32),
        ("epochs_run_parallel", ctypes.c_uint32),
        ("epochs_run_serial", ctypes.c_uint32),
        ("dropped_inserts", ctypes.c_uint32),
        ("heap_allocs_during_exec", ctypes.c_uint32),
        ("max_probe_steps", ctypes.c_uint32),
        ("total_probes", ctypes.c_uint64),
        ("kv_ops_exec", ctypes.c_uint64),
        ("plan_peak_scatter_bytes", ctypes.c_uint64),
        ("max_shard_peak_kv_bytes", ctypes.c_uint64),
        ("probe_p50_us", ctypes.c_double),
        ("compile_plan_p50_us", ctypes.c_double),
        ("compile_plan_p99_us", ctypes.c_double),
        ("exec_p50_us", ctypes.c_double),
        ("exec_p95_us", ctypes.c_double),
        ("exec_p99_us", ctypes.c_double),
        ("e2e_1shot_p50_us", ctypes.c_double),
        ("e2e_1shot_p99_us", ctypes.c_double),
        ("simd_backend_name", ctypes.c_char * 16),
    ]


_LIB_CACHE: ctypes.CDLL | None = None


def _get_v93_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(exp_dir, "libgno_v93.so")
    src_path = os.path.join(exp_dir, "gno_v93_bridge.cpp")
    hdr_path = os.path.join(exp_dir, "gno_v93_unified_chunk_simd_os.cuh")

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
            raise RuntimeError(f"v9.3 shared lib compile failed:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.gno_v93_run_benchmark.argtypes = [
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
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint64,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV93RunResultC),
    ]
    lib.gno_v93_run_benchmark.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def run_v93_unified(
    insts: Sequence[FlatInst],
    reg_dim: int,
    n_shards: int = 4,
    init_total_cap: int = 4096,
    max_total_cap: int = 65536,
    rehash_occ_pct: int = 80,
    shrink_load_pct: int = 12,
    engine_mode: int = V93_ENGINE_UNIFIED_CHUNK_SIMD,
    simd_mode: int = V93_SIMD_SSE2_128,
    prefetch_dist: int = 8,
    expected_reuse: int = 1,
    chunk_ops: int = 8192,
    direct_serial_max_ops: int = 4096,
    par_dispatch_min_ops: int = 16384,
    barrier_density_thresh: float = 0.004,
    coal_dup_thresh: float = 0.25,
    plan_mem_budget_bytes: int = 0,
    min_par_ops: int = 512,
    n_compile_trials: int = 7,
    n_exec_trials: int = 15,
    n_repeats: int = 1,
) -> Dict[str, Any]:
    lib = _get_v93_lib()
    n = len(insts)
    arr_t = _GnoV86InstC * max(1, n)
    arr = arr_t()
    for i, (oc, a, b, c, kc, vi, aux) in enumerate(insts):
        arr[i] = _GnoV86InstC(
            oc & 0xFF, a & 0xFF, b & 0xFFFF, c & 0xFFFFFFFF,
            kc & MASK64, vi & MASK64, aux & MASK64,
        )

    runs = []
    for _ in range(max(1, n_repeats)):
        out = _GnoV93RunResultC()
        rc = lib.gno_v93_run_benchmark(
            arr, n, reg_dim, n_shards, init_total_cap, max_total_cap,
            rehash_occ_pct, shrink_load_pct, engine_mode, simd_mode,
            prefetch_dist, expected_reuse, chunk_ops, direct_serial_max_ops,
            par_dispatch_min_ops, barrier_density_thresh, coal_dup_thresh,
            plan_mem_budget_bytes, min_par_ops, n_compile_trials,
            n_exec_trials, ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v93_run_benchmark failed with rc={rc}")
        runs.append({
            "kv_hash": int(out.kv_hash),
            "reg_hash": int(out.reg_hash),
            "vm_digest": int(out.vm_digest),
            "ipc_xor": int(out.ipc_xor),
            "tx_commits": int(out.tx_commits),
            "tx_aborts": int(out.tx_aborts),
            "orig_kv_ops": int(out.orig_kv_ops),
            "out_kv_ops": int(out.out_kv_ops),
            "snapshots_elided": int(out.snapshots_elided),
            "total_chunks": int(out.total_chunks),
            "chunks_direct": int(out.chunks_direct),
            "chunks_copy32": int(out.chunks_copy32),
            "chunks_ref8": int(out.chunks_ref8),
            "chunks_coal_on": int(out.chunks_coal_on),
            "ram_cap_triggered": bool(out.ram_cap_triggered),
            "remap_triggered": bool(out.remap_triggered),
            "engine_mode_used": int(out.engine_mode_used),
            "simd_mode_used": int(out.simd_mode_used),
            "simd_backend_name": out.simd_backend_name.decode("ascii", errors="replace"),
            "prefetch_dist_used": int(out.prefetch_dist_used),
            "n_epochs": int(out.n_epochs),
            "epochs_run_parallel": int(out.epochs_run_parallel),
            "epochs_run_serial": int(out.epochs_run_serial),
            "dropped_inserts": int(out.dropped_inserts),
            "heap_allocs_during_exec": int(out.heap_allocs_during_exec),
            "max_probe_steps": int(out.max_probe_steps),
            "total_probes": int(out.total_probes),
            "kv_ops_exec": int(out.kv_ops_exec),
            "plan_peak_scatter_bytes": int(out.plan_peak_scatter_bytes),
            "plan_peak_scatter_kib": round(out.plan_peak_scatter_bytes / 1024.0, 2),
            "max_shard_peak_kv_kib": round(out.max_shard_peak_kv_bytes / 1024.0, 2),
            "probe_p50_us": float(out.probe_p50_us),
            "compile_plan_p50_us": float(out.compile_plan_p50_us),
            "compile_plan_p99_us": float(out.compile_plan_p99_us),
            "exec_p50_us": float(out.exec_p50_us),
            "exec_p95_us": float(out.exec_p95_us),
            "exec_p99_us": float(out.exec_p99_us),
            "e2e_1shot_p50_us": float(out.e2e_1shot_p50_us),
            "e2e_1shot_p99_us": float(out.e2e_1shot_p99_us),
        })

    for r in runs[1:]:
        if r["vm_digest"] != runs[0]["vm_digest"] or r["kv_hash"] != runs[0]["kv_hash"]:
            raise RuntimeError("Non-deterministic digest across repeated v9.3 runs!")

    res = dict(runs[0])
    if len(runs) > 1:
        for k in ("probe_p50_us", "compile_plan_p50_us", "compile_plan_p99_us", "exec_p50_us", "exec_p95_us", "exec_p99_us"):
            res[k] = statistics.median([r[k] for r in runs])
        res["e2e_1shot_p50_us"] = res["compile_plan_p50_us"] + res["exec_p50_us"]
        res["e2e_1shot_p99_us"] = res["compile_plan_p99_us"] + res["exec_p99_us"]
    return res


def emit_v93_standalone_cu_source(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 2048,
    max_total_cap: int = 32768,
    chunk_ops: int = 512,
    par_dispatch_min_ops: int = 256,
    plan_mem_budget_bytes: int = 0,
) -> str:
    """Generates a self-contained dual-target C++17 / CUDA SM80/SM90 v9.3 unified chunk+SIMD binary."""
    lines = [f"static const GnoV86Inst G_IN_INSTS[{max(1, len(insts))}] = {{"]
    for oc, a, b, c, kc, vi, aux in insts:
        lines.append(f"  {{{oc}u,{a}u,{b}u,{c}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},")
    lines.append("};")
    init_sc = max(256, init_total_cap // n_shards)
    max_sc = max(init_sc, max_total_cap // n_shards)
    return f"""// Auto-generated by GPU-Native OS v9.3 (`GNO-V93-UNIFIED-CHUNK-SIMD-OS`)
#include "gno_v93_unified_chunk_simd_os.cuh"
#include <cstdio>
#include <vector>

{chr(10).join(lines)}

int main() {{
    const uint32_t n_in = {len(insts)}u;
    const uint32_t n_shards = {n_shards}u;
    const uint32_t reg_dim = {reg_dim}u;
    const uint32_t init_sc = {init_sc}u;
    const uint32_t max_sc = {max_sc}u;
    const uint32_t chunk_ops = {chunk_ops}u;
    const uint32_t coal_cap = 32768u;

    const int64_t last_crash = gno_v91_find_last_crash_idx(G_IN_INSTS, n_in);
    GnoV90ProbeFeatures gfeat{{}};
    GnoV87ShardMap smap{{}};
    gno_v90_probe_and_build_map(G_IN_INSTS, n_in, n_shards, GNO_V87_REMAP_LPT64, &gfeat, &smap);

    std::vector<GnoV91ChunkRange> chunks(n_in / 64u + 16u);
    const uint32_t n_chunks = gno_v91_partition_tx_safe_chunks(
        G_IN_INSTS, n_in, chunk_ops, last_crash, chunks.data(), static_cast<uint32_t>(chunks.size())
    );
    uint32_t max_clen = 256u;
    for (uint32_t c = 0u; c < n_chunks; c++) {{
        if (chunks[c].len > max_clen) max_clen = chunks[c].len;
    }}

    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = n_in + reg_dim + 128u;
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
        st.shards[s].undo = undo.data() + static_cast<size_t>(s) * undo_cap;
        st.shards[s].undo_cap = undo_cap;
    }}

    std::vector<GnoV86Inst> out_ops(max_clen + 64u);
    std::vector<GnoV86CoalEntry> coal_tbl(coal_cap, GnoV86CoalEntry{{}});
    std::vector<uint32_t> touched(coal_cap);
    GnoV93Policy pol{{chunk_ops, 128u, {par_dispatch_min_ops}u, 0.004, 0.25, {plan_mem_budget_bytes}ULL}};

    uint32_t c_dir = 0u, c_c32 = 0u, c_ref = 0u, c_coal = 0u;
    for (uint32_t c = 0u; c < n_chunks; c++) {{
        const GnoV91ChunkRange &cr = chunks[c];
        const GnoV86Inst *c_ops = G_IN_INSTS + cr.start;
        GnoV91ChunkFeatures cf{{}};
        gno_v91_classify_chunk(c_ops, cr.len, &cf);
        GnoV91ChunkDecision dec = gno_v93_decide_chunk(cr.len, n_shards, 1u, cr.ends_before_crash, cf, pol);

        if (dec.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL) c_dir++;
        else if (dec.chosen_exec_mode == GNO_V89_MODE_V88_COPY40_PAR) c_c32++;
        else c_ref++;
        if (dec.chosen_coal_mode != GNO_V86_COAL_OFF) c_coal++;

        GnoV86CoalStats cs = gno_v86_native_coalesce_stream(
            c_ops, cr.len, out_ops.data(), coal_tbl.data(), touched.data(),
            coal_cap, dec.chosen_coal_mode, 256u, 5u
        );
        gno_v91_fixup_chunk_ipc_indices(out_ops.data(), cs.out_len, cr.start, cs.used_original_buf);
        const GnoV86Inst *ops = cs.used_original_buf ? c_ops : out_ops.data();
        const bool nu = (cr.ends_before_crash != 0u || cs.any_needs_undo != 0u);

        if (dec.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL) {{
            if (nu) gno_v93_exec_chunk_direct_simd<80u, 12u, true, 8u, GNO_V92_SIMD_NATIVE>(ops, cs.out_len, &smap, &st);
            else gno_v93_exec_chunk_direct_simd<80u, 12u, false, 8u, GNO_V92_SIMD_NATIVE>(ops, cs.out_len, &smap, &st);
        }} else {{
            std::vector<GnoV89Ref> shard_refs[GNO_V86_MAX_SHARDS];
            for (uint32_t i = 0u; i < cs.out_len; i++) {{
                const GnoV86Inst &ins = ops[i];
                if (ins.op <= GNO_V86_OP_DEL) {{
                    uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
                    uint32_t s = static_cast<uint32_t>(smap.vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
                    shard_refs[s].push_back(GnoV89Ref{{i, gno_v89_pack_h32(h)}});
                }} else {{
                    for (uint32_t s = 0u; s < n_shards; s++) {{
                        if (!shard_refs[s].empty()) {{
                            if (nu) gno_v92_exec_ref_slice_simd<80u, 12u, true, 8u, GNO_V92_SIMD_NATIVE>(ops, shard_refs[s].data(), static_cast<uint32_t>(shard_refs[s].size()), &st.shards[s]);
                            else gno_v92_exec_ref_slice_simd<80u, 12u, false, 8u, GNO_V92_SIMD_NATIVE>(ops, shard_refs[s].data(), static_cast<uint32_t>(shard_refs[s].size()), &st.shards[s]);
                            shard_refs[s].clear();
                        }}
                    }}
                    if (ins.op == GNO_V86_OP_IPC_PUSH || (ins.op >= GNO_V86_OP_MAT_BASE && ins.op <= GNO_V86_OP_MAT_END)) {{
                        gno_v87_exec_seq_slice(&ins, 1u, &st);
                    }} else {{
                        if (nu) gno_v92_exec_barrier_simd<80u, 12u, true, GNO_V92_SIMD_NATIVE>(ins, &smap, &st);
                        else gno_v92_exec_barrier_simd<80u, 12u, false, GNO_V92_SIMD_NATIVE>(ins, &smap, &st);
                    }}
                }}
            }}
            for (uint32_t s = 0u; s < n_shards; s++) {{
                if (!shard_refs[s].empty()) {{
                    if (nu) gno_v92_exec_ref_slice_simd<80u, 12u, true, 8u, GNO_V92_SIMD_NATIVE>(ops, shard_refs[s].data(), static_cast<uint32_t>(shard_refs[s].size()), &st.shards[s]);
                    else gno_v92_exec_ref_slice_simd<80u, 12u, false, 8u, GNO_V92_SIMD_NATIVE>(ops, shard_refs[s].data(), static_cast<uint32_t>(shard_refs[s].size()), &st.shards[s]);
                }}
            }}
        }}
        if (dec.chosen_coal_mode != GNO_V86_COAL_OFF && !cs.aborted_cold) {{
            memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV86CoalEntry));
        }}
    }}
    gno_v87_finalize_digest(&st);
    printf("HOST_V93 digest=%llu kv=%llu chunks=%u dir=%u c32=%u ref8=%u coal=%u simd=%u\\n",
           static_cast<unsigned long long>(st.final_vm_digest),
           static_cast<unsigned long long>(st.final_kv_hash),
           n_chunks, c_dir, c_c32, c_ref, c_coal, GNO_V92_SIMD_NATIVE);
    return 0;
}}
"""


def emit_standalone_cu(out_path: str) -> None:
    insts: list[FlatInst] = []
    # 1024 cold uniform + 1024 hot duplicates to exercise mid-stream chunk + SIMD switching
    for k in range(1, 1025):
        insts.append((0, 0, 0, 0, k, k * 13, 0))
    for i in range(1024):
        k = (i % 16) + 1
        insts.append((0, 0, 0, 0, k, i * 7 + 1, 0))
    src = emit_v93_standalone_cu_source(insts, reg_dim=16, n_shards=4, chunk_ops=512, par_dispatch_min_ops=256)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(src)


def run_v93_asan_ubsan_check(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
    chunk_ops: int = 256,
    par_dispatch_min_ops: int = 128,
    plan_mem_budget_bytes: int = 0,
) -> Dict[str, Any]:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    src = emit_v93_standalone_cu_source(
        insts, reg_dim=reg_dim, n_shards=n_shards,
        chunk_ops=chunk_ops, par_dispatch_min_ops=par_dispatch_min_ops,
        plan_mem_budget_bytes=plan_mem_budget_bytes,
    )
    with tempfile.TemporaryDirectory() as td:
        cpp_path = os.path.join(td, "v93_asan.cpp")
        bin_path = os.path.join(td, "v93_asan_bin")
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
            "pass": run.returncode == 0 and "HOST_V93" in run.stdout,
            "stage": "run",
            "stdout": run.stdout.strip(),
            "stderr": run.stderr.strip(),
        }
