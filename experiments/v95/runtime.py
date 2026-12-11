"""GPU-Native OS v9.5 (`GNO-V95-SUBCHUNK-FUSED-ADAPTIVE-OS`):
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

V95_ENGINE_SUBCHUNK_FUSED_SIMD = 0
V95_ENGINE_V93_UNIFIED_BASELINE = 1
V95_ENGINE_V92_GLOBAL_SIMD = 2
V95_ENGINE_V91_SCALAR_CHUNK_LEGACY = 3

V95_SIMD_SCALAR = 0
V95_SIMD_SWAR64 = 1
V95_SIMD_SSE2_128 = 2

SIMD_MODE_NAMES = {
    V95_SIMD_SCALAR: "SCALAR",
    V95_SIMD_SWAR64: "SWAR64",
    V95_SIMD_SSE2_128: "SSE2_128",
}


class _GnoV95RunResultC(ctypes.Structure):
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
        ("fused_super_plans", ctypes.c_uint32),
        ("chunks_fused_count", ctypes.c_uint32),
        ("micro_windows_scanned", ctypes.c_uint32),
        ("micro_windows_coalesced", ctypes.c_uint32),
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


def _get_v95_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(exp_dir, "libgno_v95.so")
    src_path = os.path.join(exp_dir, "gno_v95_bridge.cpp")
    hdr_path = os.path.join(exp_dir, "gno_v95_subchunk_fused_os.cuh")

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
            raise RuntimeError(f"v9.5 shared lib compile failed:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.gno_v95_run_benchmark.argtypes = [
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
        ctypes.c_double,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV95RunResultC),
    ]
    lib.gno_v95_run_benchmark.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def run_v95_subchunk_fused(
    insts: Sequence[FlatInst],
    reg_dim: int,
    n_shards: int = 4,
    init_total_cap: int = 4096,
    max_total_cap: int = 65536,
    rehash_occ_pct: int = 80,
    shrink_load_pct: int = 12,
    engine_mode: int = V95_ENGINE_SUBCHUNK_FUSED_SIMD,
    simd_mode: int = V95_SIMD_SSE2_128,
    prefetch_dist: int = 8,
    expected_reuse: int = 1,
    chunk_ops: int = 8192,
    direct_serial_max_ops: int = 4096,
    par_dispatch_min_ops: int = 16384,
    barrier_density_thresh: float = 0.004,
    coal_dup_thresh: float = 0.25,
    plan_mem_budget_bytes: int = 0,
    micro_win_ops: int = 256,
    micro_dup_thresh: float = 0.25,
    fuse_reuse_min: int = 2,
    min_par_ops: int = 512,
    n_compile_trials: int = 7,
    n_exec_trials: int = 15,
    n_repeats: int = 1,
) -> Dict[str, Any]:
    lib = _get_v95_lib()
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
        out = _GnoV95RunResultC()
        rc = lib.gno_v95_run_benchmark(
            arr, n, reg_dim, n_shards, init_total_cap, max_total_cap,
            rehash_occ_pct, shrink_load_pct, engine_mode, simd_mode,
            prefetch_dist, expected_reuse, chunk_ops, direct_serial_max_ops,
            par_dispatch_min_ops, barrier_density_thresh, coal_dup_thresh,
            plan_mem_budget_bytes, micro_win_ops, micro_dup_thresh,
            fuse_reuse_min, min_par_ops, n_compile_trials,
            n_exec_trials, ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v95_run_benchmark failed with rc={rc}")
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
            "fused_super_plans": int(out.fused_super_plans),
            "chunks_fused_count": int(out.chunks_fused_count),
            "micro_windows_scanned": int(out.micro_windows_scanned),
            "micro_windows_coalesced": int(out.micro_windows_coalesced),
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
            raise RuntimeError("Non-deterministic digest across repeated v9.5 runs!")

    res = dict(runs[0])
    if len(runs) > 1:
        for k in ("probe_p50_us", "compile_plan_p50_us", "compile_plan_p99_us", "exec_p50_us", "exec_p95_us", "exec_p99_us"):
            res[k] = statistics.median([r[k] for r in runs])
        res["e2e_1shot_p50_us"] = res["compile_plan_p50_us"] + res["exec_p50_us"]
        res["e2e_1shot_p99_us"] = res["compile_plan_p99_us"] + res["exec_p99_us"]
    return res


def emit_v95_standalone_cu_source(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 2048,
    max_total_cap: int = 32768,
    chunk_ops: int = 512,
    par_dispatch_min_ops: int = 256,
    expected_reuse: int = 4,
    plan_mem_budget_bytes: int = 0,
    micro_win_ops: int = 128,
    micro_dup_thresh: float = 0.25,
    fuse_reuse_min: int = 2,
) -> str:
    """Generates a self-contained dual-target C++17 / CUDA SM80/SM90 v9.5 binary."""
    lines = [f"static const GnoV86Inst G_IN_INSTS[{max(1, len(insts))}] = {{"]
    for oc, a, b, c, kc, vi, aux in insts:
        lines.append(f"  {{{oc}u,{a}u,{b}u,{c}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},")
    lines.append("};")
    init_sc = max(256, init_total_cap // n_shards)
    max_sc = max(init_sc, max_total_cap // n_shards)
    return f"""// Auto-generated by GPU-Native OS v9.5 (`GNO-V95-SUBCHUNK-FUSED-ADAPTIVE-OS`)
#include "gno_v95_subchunk_fused_os.cuh"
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
    const uint32_t expected_reuse = {expected_reuse}u;
    const uint32_t micro_win_ops = {micro_win_ops}u;
    const double   micro_dup_thresh = {micro_dup_thresh};
    const uint32_t fuse_reuse_min = {fuse_reuse_min}u;
    const uint64_t plan_budget = {plan_mem_budget_bytes}ULL;
    const uint32_t coal_cap = 32768u;

    GnoV90ProbeFeatures gfeat{{}};
    GnoV87ShardMap smap{{}};
    gno_v90_probe_and_build_map(G_IN_INSTS, n_in, n_shards, GNO_V87_REMAP_LPT64, &gfeat, &smap);

    std::vector<GnoV91ChunkRange> chunks(n_in / 64u + 16u);
    const uint32_t n_chunks = gno_v93_partition_tx_safe_chunks(
        G_IN_INSTS, n_in, chunk_ops, chunks.data(), static_cast<uint32_t>(chunks.size())
    );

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

    std::vector<GnoV86CoalEntry> coal_tbl(coal_cap, GnoV86CoalEntry{{}});
    std::vector<uint32_t> touched(coal_cap);
    std::vector<GnoV95MicroCoalEntry> micro_tbl(GNO_V95_MICRO_TBL_CAP, GnoV95MicroCoalEntry{{}});
    std::vector<uint32_t> micro_touched(GNO_V95_MICRO_TBL_CAP, 0u);
    uint32_t micro_gen = 1u;

    GnoV93Policy pol{{chunk_ops, 128u, {par_dispatch_min_ops}u, 0.004, 0.25, plan_budget}};

    std::vector<std::vector<GnoV86Inst>> bufs(n_chunks);
    std::vector<const GnoV86Inst *> post_ptrs(n_chunks, nullptr);
    std::vector<uint32_t> post_lens(n_chunks, 0u);
    std::vector<GnoV95ChunkPlanDesc> descs(n_chunks);
    uint32_t mw_scanned = 0u, mw_coal = 0u, orig_kv = 0u, out_kv = 0u;

    for (uint32_t c = 0u; c < n_chunks; c++) {{
        const GnoV91ChunkRange &cr = chunks[c];
        const GnoV86Inst *c_ops = G_IN_INSTS + cr.start;
        bufs[c].resize(cr.len + 64u);
        GnoV91ChunkFeatures cf{{}};
        gno_v91_classify_chunk(c_ops, cr.len, &cf);
        GnoV91ChunkDecision dec = gno_v93_decide_chunk(cr.len, n_shards, expected_reuse, cr.ends_before_crash, cf, pol);

        uint32_t nu = 0u;
        if (dec.chosen_coal_mode != GNO_V86_COAL_OFF) {{
            GnoV86CoalStats cs = gno_v86_native_coalesce_stream(
                c_ops, cr.len, bufs[c].data(), coal_tbl.data(), touched.data(),
                coal_cap, dec.chosen_coal_mode, 256u, 5u
            );
            gno_v91_fixup_chunk_ipc_indices(bufs[c].data(), cs.out_len, cr.start, cs.used_original_buf);
            post_ptrs[c] = cs.used_original_buf ? c_ops : bufs[c].data();
            post_lens[c] = cs.out_len;
            nu = (cr.ends_before_crash != 0u || cs.any_needs_undo != 0u) ? 1u : 0u;
            orig_kv += cs.orig_kv_ops;
            out_kv += cs.out_kv_ops;
            if (!cs.aborted_cold) memset(coal_tbl.data(), 0, coal_tbl.size() * sizeof(GnoV86CoalEntry));
        }} else {{
            GnoV95MicroCoalStats ms = gno_v95_subchunk_window_coalesce(
                c_ops, cr.len, bufs[c].data(),
                micro_tbl.data(), micro_touched.data(), &micro_gen,
                cr.ends_before_crash, micro_win_ops, micro_dup_thresh
            );
            gno_v91_fixup_chunk_ipc_indices(bufs[c].data(), ms.out_len, cr.start, ms.used_original_buf);
            post_ptrs[c] = ms.used_original_buf ? c_ops : bufs[c].data();
            post_lens[c] = ms.out_len;
            nu = (cr.ends_before_crash != 0u || ms.any_needs_undo != 0u) ? 1u : 0u;
            orig_kv += ms.orig_kv_ops;
            out_kv += ms.out_kv_ops;
            mw_scanned += ms.windows_scanned;
            mw_coal += ms.windows_coalesced;
        }}
        uint64_t sc_b = (dec.chosen_exec_mode == GNO_V89_MODE_V88_COPY40_PAR)
            ? (static_cast<uint64_t>(post_lens[c]) * sizeof(GnoV86Inst))
            : ((dec.chosen_exec_mode == GNO_V89_MODE_DIRECT_SERIAL) ? 0ULL : (static_cast<uint64_t>(post_lens[c]) * sizeof(GnoV89Ref)));
        descs[c] = GnoV95ChunkPlanDesc{{dec.chosen_exec_mode, nu, sc_b}};
    }}

    std::vector<GnoV95FusedRun> runs(n_chunks);
    const uint32_t n_runs = gno_v95_fuse_chunk_plans(
        descs.data(), n_chunks, expected_reuse, fuse_reuse_min, plan_budget, runs.data(), n_chunks
    );

    for (uint32_t r = 0u; r < n_runs; r++) {{
        const GnoV95FusedRun &fr = runs[r];
        const bool nu = (fr.needs_undo != 0u);
        if (fr.exec_mode == GNO_V89_MODE_DIRECT_SERIAL) {{
            const uint32_t cid = fr.first_chunk;
            if (nu) gno_v93_exec_chunk_direct_simd<80u, 12u, true, 8u, GNO_V92_SIMD_NATIVE>(post_ptrs[cid], post_lens[cid], &smap, &st);
            else gno_v93_exec_chunk_direct_simd<80u, 12u, false, 8u, GNO_V92_SIMD_NATIVE>(post_ptrs[cid], post_lens[cid], &smap, &st);
        }} else {{
            std::vector<GnoV86Inst> shard_ops[GNO_V86_MAX_SHARDS];
            for (uint32_t k = 0u; k < fr.chunk_count; k++) {{
                const uint32_t cid = fr.first_chunk + k;
                const GnoV86Inst *ops = post_ptrs[cid];
                const uint32_t len = post_lens[cid];
                for (uint32_t i = 0u; i < len; i++) {{
                    const GnoV86Inst &ins = ops[i];
                    if (ins.op <= GNO_V86_OP_DEL) {{
                        uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
                        uint32_t s = static_cast<uint32_t>(smap.vbucket_to_shard[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
                        shard_ops[s].push_back(ins);
                    }} else {{
                        for (uint32_t s = 0u; s < n_shards; s++) {{
                            if (!shard_ops[s].empty()) {{
                                if (nu) gno_v92_exec_shard_slice_simd<80u, 12u, true, 8u, GNO_V92_SIMD_NATIVE>(shard_ops[s].data(), static_cast<uint32_t>(shard_ops[s].size()), &st.shards[s]);
                                else gno_v92_exec_shard_slice_simd<80u, 12u, false, 8u, GNO_V92_SIMD_NATIVE>(shard_ops[s].data(), static_cast<uint32_t>(shard_ops[s].size()), &st.shards[s]);
                                shard_ops[s].clear();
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
            }}
            for (uint32_t s = 0u; s < n_shards; s++) {{
                if (!shard_ops[s].empty()) {{
                    if (nu) gno_v92_exec_shard_slice_simd<80u, 12u, true, 8u, GNO_V92_SIMD_NATIVE>(shard_ops[s].data(), static_cast<uint32_t>(shard_ops[s].size()), &st.shards[s]);
                    else gno_v92_exec_shard_slice_simd<80u, 12u, false, 8u, GNO_V92_SIMD_NATIVE>(shard_ops[s].data(), static_cast<uint32_t>(shard_ops[s].size()), &st.shards[s]);
                }}
            }}
        }}
    }}
    gno_v87_finalize_digest(&st);
    printf("HOST_V95 digest=%llu kv=%llu chunks=%u fused_runs=%u mw_scan=%u mw_coal=%u orig_kv=%u out_kv=%u\\n",
           static_cast<unsigned long long>(st.final_vm_digest),
           static_cast<unsigned long long>(st.final_kv_hash),
           n_chunks, n_runs, mw_scanned, mw_coal, orig_kv, out_kv);
    return 0;
}}
"""


def emit_standalone_cu(out_path: str) -> None:
    insts: list[FlatInst] = []
    # Alternating 128-op cold and 128-op hot bursts across 2048 ops to exercise both
    # sub-chunk micro-window coalescing and adjacent-chunk super-plan fusion.
    cold_k = 10000
    for ph in range(16):
        if ph % 2 == 0:
            for _ in range(128):
                cold_k += 1
                insts.append((0, 0, 0, 0, cold_k, cold_k * 13, 0))
        else:
            for i in range(128):
                k = (i % 8) + 1
                insts.append((0, 0, 0, 0, k, ph * 1000 + i * 7 + 1, 0))
    src = emit_v95_standalone_cu_source(
        insts, reg_dim=16, n_shards=4, chunk_ops=512,
        par_dispatch_min_ops=256, expected_reuse=4,
        micro_win_ops=128, micro_dup_thresh=0.25, fuse_reuse_min=2,
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(src)


def run_v95_asan_ubsan_check(
    insts: Sequence[FlatInst],
    reg_dim: int = 16,
    n_shards: int = 4,
    chunk_ops: int = 256,
    par_dispatch_min_ops: int = 128,
    expected_reuse: int = 4,
    plan_mem_budget_bytes: int = 0,
    micro_win_ops: int = 64,
    micro_dup_thresh: float = 0.20,
    fuse_reuse_min: int = 2,
) -> Dict[str, Any]:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    src = emit_v95_standalone_cu_source(
        insts, reg_dim=reg_dim, n_shards=n_shards,
        chunk_ops=chunk_ops, par_dispatch_min_ops=par_dispatch_min_ops,
        expected_reuse=expected_reuse,
        plan_mem_budget_bytes=plan_mem_budget_bytes,
        micro_win_ops=micro_win_ops,
        micro_dup_thresh=micro_dup_thresh,
        fuse_reuse_min=fuse_reuse_min,
    )
    with tempfile.TemporaryDirectory() as td:
        cpp_path = os.path.join(td, "v95_asan.cpp")
        bin_path = os.path.join(td, "v95_asan_bin")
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
            "pass": run.returncode == 0 and "HOST_V95" in run.stdout,
            "stage": "run",
            "stdout": run.stdout.strip(),
            "stderr": run.stderr.strip(),
        }
