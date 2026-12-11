"""GPU-Native OS v9.7 (`GNO-V97-ADAPTIVE-QOS-FUSED-OS`):
ctypes Runtime Wrapper, Dual-Target CUDA/C++17 Standalone Generator, and ASan/UBSan Verifier.
"""
from __future__ import annotations

import ctypes
import os
import statistics
import subprocess
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v60.oracle_v60 import MASK64
from experiments.v73.dag_compiler import FlatInst
from experiments.v86.runtime import _GnoV86InstC
from experiments.v92.runtime import (
    SIMD_MODE_NAMES,
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)
from experiments.v96.runtime import (
    GNO_V96_PRIO_HI,
    GNO_V96_PRIO_LO,
    TaskSpec,
    _GnoV96TaskSpecC,
    _pack_insts,
    _pack_tasks,
    _unpack_trace,
)

V97_SCHED_FIFO_NONPREEMPT = 0
V97_SCHED_V96_FIXED_AGING = 1
V97_SCHED_ADAPTIVE_QOS_FUSED = 2

V97_SCHED_NAMES = {
    V97_SCHED_FIFO_NONPREEMPT: "fifo_nonpreempt",
    V97_SCHED_V96_FIXED_AGING: "v96_fixed_aging",
    V97_SCHED_ADAPTIVE_QOS_FUSED: "adaptive_qos_fused",
}


class _GnoV97RunResultC(ctypes.Structure):
    _fields_ = [
        ("kv_hash", ctypes.c_uint64),
        ("reg_hash", ctypes.c_uint64),
        ("vm_digest", ctypes.c_uint64),
        ("ipc_xor", ctypes.c_uint64),
        ("tx_commits", ctypes.c_uint32),
        ("tx_aborts", ctypes.c_uint32),
        ("sched_policy", ctypes.c_uint32),
        ("q_min", ctypes.c_uint32),
        ("q_max", ctypes.c_uint32),
        ("idle_cooldown", ctypes.c_uint32),
        ("aging_limit", ctypes.c_uint32),
        ("enable_coalesce", ctypes.c_uint32),
        ("simd_mode_used", ctypes.c_uint32),
        ("hi_tasks_completed", ctypes.c_uint32),
        ("lo_tasks_completed", ctypes.c_uint32),
        ("hi_dispatches", ctypes.c_uint32),
        ("lo_dispatches", ctypes.c_uint32),
        ("total_quanta", ctypes.c_uint32),
        ("preemptions", ctypes.c_uint32),
        ("aging_forced_lo_grants", ctypes.c_uint32),
        ("max_lo_starvation_gap", ctypes.c_uint32),
        ("ring_overflows", ctypes.c_uint32),
        ("heap_allocs_during_exec", ctypes.c_uint32),
        ("quantum_widens", ctypes.c_uint32),
        ("quantum_snaps", ctypes.c_uint32),
        ("min_quantum_used", ctypes.c_uint32),
        ("max_quantum_used", ctypes.c_uint32),
        ("coalesce_windows_scanned", ctypes.c_uint32),
        ("coalesce_windows_hit", ctypes.c_uint32),
        ("dropped_inserts", ctypes.c_uint32),
        ("grow_count", ctypes.c_uint32),
        ("shrink_count", ctypes.c_uint32),
        ("max_probe_steps", ctypes.c_uint32),
        ("pad0", ctypes.c_uint32),
        ("total_probes", ctypes.c_uint64),
        ("kv_ops_exec", ctypes.c_uint64),
        ("total_committed_ops", ctypes.c_uint64),
        ("coalesce_ops_in", ctypes.c_uint64),
        ("coalesce_ops_out", ctypes.c_uint64),
        ("coalesce_ops_saved", ctypes.c_uint64),
        ("avg_lo_quantum_ops", ctypes.c_double),
        ("hi_first_wakeup_us", ctypes.c_double),
        ("hi_p50_us", ctypes.c_double),
        ("hi_p95_us", ctypes.c_double),
        ("hi_p99_us", ctypes.c_double),
        ("hi_max_us", ctypes.c_double),
        ("lo_p50_us", ctypes.c_double),
        ("lo_p99_us", ctypes.c_double),
        ("lo_max_us", ctypes.c_double),
        ("total_exec_p50_us", ctypes.c_double),
        ("total_exec_p95_us", ctypes.c_double),
        ("total_exec_p99_us", ctypes.c_double),
        ("throughput_mops", ctypes.c_double),
        ("simd_backend_name", ctypes.c_char * 16),
    ]


_LIB_CACHE: ctypes.CDLL | None = None


def _get_v97_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(exp_dir, "libgno_v97.so")
    src_path = os.path.join(exp_dir, "gno_v97_bridge.cpp")
    hdr_path = os.path.join(exp_dir, "gno_v97_adaptive_qos_fused_os.cuh")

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
            raise RuntimeError(f"v9.7 shared lib compile failed:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.gno_v97_test_adaptive_primitives.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.gno_v97_test_adaptive_primitives.restype = ctypes.c_uint32

    lib.gno_v97_run_benchmark.argtypes = [
        ctypes.POINTER(_GnoV86InstC),
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV96TaskSpecC),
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
        ctypes.POINTER(_GnoV86InstC),
        ctypes.POINTER(_GnoV97RunResultC),
    ]
    lib.gno_v97_run_benchmark.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def test_v97_adaptive_primitives() -> bool:
    lib = _get_v97_lib()
    passed = ctypes.c_uint32(0)
    rc = lib.gno_v97_test_adaptive_primitives(ctypes.byref(passed))
    if rc != 0:
        raise RuntimeError(f"gno_v97_test_adaptive_primitives failed rc={rc}")
    return bool(passed.value == 1)


def run_v97_adaptive_bench(
    all_ops: Sequence[FlatInst],
    tasks: Sequence[TaskSpec],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 4096,
    max_total_cap: int = 65536,
    sched_policy: int = V97_SCHED_ADAPTIVE_QOS_FUSED,
    q_min: int = 256,
    q_max: int = 8192,
    idle_cooldown: int = 4,
    aging_limit: int = 4,
    enable_coalesce: int = 1,
    simd_mode: int = SIMD_MODE_SSE2_128,
    n_exec_trials: int = 9,
    n_repeats: int = 1,
    return_committed_trace: bool = False,
) -> Dict[str, Any]:
    lib = _get_v97_lib()
    ops_arr, n_ops = _pack_insts(all_ops)
    tasks_arr, n_tasks = _pack_tasks(tasks)

    trace_arr = (_GnoV86InstC * max(1, n_ops))() if return_committed_trace else None
    trace_ptr = trace_arr if return_committed_trace else ctypes.POINTER(_GnoV86InstC)()

    runs = []
    for r_idx in range(max(1, n_repeats)):
        out = _GnoV97RunResultC()
        cur_trace_ptr = trace_ptr if (return_committed_trace and r_idx == 0) else ctypes.POINTER(_GnoV86InstC)()
        rc = lib.gno_v97_run_benchmark(
            ops_arr, n_ops, tasks_arr, n_tasks, reg_dim, n_shards,
            init_total_cap, max_total_cap, sched_policy, q_min, q_max,
            idle_cooldown, aging_limit, 1 if enable_coalesce else 0,
            simd_mode, n_exec_trials, cur_trace_ptr, ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v97_run_benchmark failed with rc={rc}")
        avg_probes = float(out.total_probes) / max(1, int(out.kv_ops_exec))
        runs.append({
            "kv_hash": int(out.kv_hash),
            "reg_hash": int(out.reg_hash),
            "vm_digest": int(out.vm_digest),
            "ipc_xor": int(out.ipc_xor),
            "tx_commits": int(out.tx_commits),
            "tx_aborts": int(out.tx_aborts),
            "sched_policy": int(out.sched_policy),
            "sched_policy_name": V97_SCHED_NAMES.get(int(out.sched_policy), "unknown"),
            "q_min": int(out.q_min),
            "q_max": int(out.q_max),
            "idle_cooldown": int(out.idle_cooldown),
            "aging_limit": int(out.aging_limit),
            "enable_coalesce": int(out.enable_coalesce),
            "simd_mode_used": int(out.simd_mode_used),
            "simd_backend_name": out.simd_backend_name.decode("utf-8", errors="replace"),
            "hi_tasks_completed": int(out.hi_tasks_completed),
            "lo_tasks_completed": int(out.lo_tasks_completed),
            "hi_dispatches": int(out.hi_dispatches),
            "lo_dispatches": int(out.lo_dispatches),
            "total_quanta": int(out.total_quanta),
            "preemptions": int(out.preemptions),
            "aging_forced_lo_grants": int(out.aging_forced_lo_grants),
            "max_lo_starvation_gap": int(out.max_lo_starvation_gap),
            "ring_overflows": int(out.ring_overflows),
            "heap_allocs_during_exec": int(out.heap_allocs_during_exec),
            "quantum_widens": int(out.quantum_widens),
            "quantum_snaps": int(out.quantum_snaps),
            "min_quantum_used": int(out.min_quantum_used),
            "max_quantum_used": int(out.max_quantum_used),
            "avg_lo_quantum_ops": float(out.avg_lo_quantum_ops),
            "coalesce_windows_scanned": int(out.coalesce_windows_scanned),
            "coalesce_windows_hit": int(out.coalesce_windows_hit),
            "coalesce_ops_in": int(out.coalesce_ops_in),
            "coalesce_ops_out": int(out.coalesce_ops_out),
            "coalesce_ops_saved": int(out.coalesce_ops_saved),
            "dropped_inserts": int(out.dropped_inserts),
            "grow_count": int(out.grow_count),
            "shrink_count": int(out.shrink_count),
            "max_probe_steps": int(out.max_probe_steps),
            "avg_probe_steps": round(avg_probes, 4),
            "total_probes": int(out.total_probes),
            "kv_ops_exec": int(out.kv_ops_exec),
            "total_committed_ops": int(out.total_committed_ops),
            "hi_first_wakeup_us": float(out.hi_first_wakeup_us),
            "hi_p50_us": float(out.hi_p50_us),
            "hi_p95_us": float(out.hi_p95_us),
            "hi_p99_us": float(out.hi_p99_us),
            "hi_max_us": float(out.hi_max_us),
            "lo_p50_us": float(out.lo_p50_us),
            "lo_p99_us": float(out.lo_p99_us),
            "lo_max_us": float(out.lo_max_us),
            "total_exec_p50_us": float(out.total_exec_p50_us),
            "total_exec_p95_us": float(out.total_exec_p95_us),
            "total_exec_p99_us": float(out.total_exec_p99_us),
            "throughput_mops": float(out.throughput_mops),
        })

    for r in runs[1:]:
        if r["vm_digest"] != runs[0]["vm_digest"] or r["kv_hash"] != runs[0]["kv_hash"]:
            raise RuntimeError("Non-deterministic digest across repeated v9.7 runs!")

    res = dict(runs[0])
    if len(runs) > 1:
        for k in (
            "hi_first_wakeup_us",
            "hi_p50_us", "hi_p95_us", "hi_p99_us", "hi_max_us",
            "lo_p50_us", "lo_p99_us", "lo_max_us",
            "total_exec_p50_us", "total_exec_p95_us", "total_exec_p99_us",
            "throughput_mops",
        ):
            res[k] = statistics.median([r[k] for r in runs])

    if return_committed_trace and trace_arr is not None:
        res["committed_trace"] = _unpack_trace(trace_arr, int(res["total_committed_ops"]))
    return res


def emit_v97_standalone_cu_source(
    all_ops: Sequence[FlatInst],
    tasks: Sequence[TaskSpec],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 2048,
    max_total_cap: int = 32768,
) -> str:
    """Generates a self-contained dual-target C++17 / CUDA SM80/SM90 verifier for v9.7."""
    op_lines = [f"static const GnoV86Inst G_IN_OPS[{max(1, len(all_ops))}] = {{"]
    for oc, a, b, c, kc, vi, aux in all_ops:
        op_lines.append(
            f"  {{{oc}u,{a}u,{b}u,{c & 0xFFFFFFFF}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},"
        )
    op_lines.append("};")

    task_lines = [f"static const GnoV96TaskSpec G_IN_TASKS[{max(1, len(tasks))}] = {{"]
    for tid, ten, prio, off, ln, tick in tasks:
        task_lines.append(
            f"  {{{tid}u,{ten}u,{prio}u,{off}u,{ln}u,0u,{tick & MASK64}ULL}},"
        )
    task_lines.append("};")

    init_sc = max(256, init_total_cap // n_shards)
    max_sc = max(init_sc, max_total_cap // n_shards)

    return f"""// Auto-generated by GPU-Native OS v9.7 (`GNO-V97-ADAPTIVE-QOS-FUSED-OS`)
#include "gno_v97_adaptive_qos_fused_os.cuh"
#include <cstdio>
#include <cstring>
#include <vector>

{chr(10).join(op_lines)}

{chr(10).join(task_lines)}

template <uint32_t SIMD_MODE>
static GnoV86GlobalState run_policy_host(
    uint32_t sched_policy,
    uint32_t q_min,
    uint32_t q_max,
    uint32_t idle_cooldown,
    uint32_t aging_limit,
    uint32_t enable_coalesce,
    bool needs_undo,
    const GnoV87ShardMap &smap,
    uint32_t n_shards,
    uint32_t reg_dim,
    uint32_t init_sc,
    uint32_t max_sc,
    GnoV96WorkQueue *q_out,
    GnoV97AdaptiveCtrl *ctrl_out
) {{
    const uint32_t n_ops = {len(all_ops)}u;
    const uint32_t n_tasks = {len(tasks)}u;
    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = n_ops + reg_dim + 256u;
    std::vector<uint8_t> ctrl_b(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo(static_cast<size_t>(n_shards) * undo_cap);
    std::vector<GnoV86Inst> committed(n_ops);
    std::vector<GnoV97MicroCoalTbl> micro_tbl(1u);

    GnoV86GlobalState st{{}};
    st.n_shards = n_shards;
    st.reg_dim = reg_dim;
    for (uint32_t s = 0u; s < n_shards; s++) {{
        st.shards[s].buf_ctrl[0] = ctrl_b.data() + static_cast<size_t>(s * 2u) * ctrl_stride;
        st.shards[s].buf_ctrl[1] = ctrl_b.data() + static_cast<size_t>(s * 2u + 1u) * ctrl_stride;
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

    gno_v96_workqueue_init(q_out);
    gno_v97_ctrl_init(ctrl_out, q_min, q_max, idle_cooldown, enable_coalesce);
    gno_v97_micro_tbl_init(&micro_tbl[0]);
    uint32_t next_arrival = 0u;

    auto feed = [&](uint64_t cur_seq) {{
        while (next_arrival < n_tasks && G_IN_TASKS[next_arrival].arrival_op_tick <= cur_seq) {{
            const GnoV96TaskSpec &sp = G_IN_TASKS[next_arrival];
            GnoV96WorkItem item{{}};
            item.task_id = sp.task_id;
            item.tenant_id = sp.tenant_id;
            item.priority = sp.priority;
            item.op_offset = sp.op_offset;
            item.op_len = sp.op_len;
            item.cursor = 0u;
            gno_v96_workqueue_enqueue(q_out, item);
            next_arrival++;
        }}
    }};

    feed(0ULL);
    while (true) {{
        if (gno_v96_ring_empty(&q_out->hi_ring) && gno_v96_ring_empty(&q_out->lo_ring)) {{
            if (next_arrival >= n_tasks) break;
            feed(G_IN_TASKS[next_arrival].arrival_op_tick);
        }}
        GnoV96DispatchDecision dec{{}};
        if (!gno_v97_schedule_next_quantum(q_out, ctrl_out, G_IN_OPS, sched_policy, aging_limit, &dec)) break;
        const bool is_lo = (dec.item.priority == GNO_V96_PRIO_LO);
        uint32_t pos = dec.slice_start;
        while (pos < dec.slice_end) {{
            uint32_t step = dec.slice_end - pos;
            if (next_arrival < n_tasks) {{
                const uint64_t nt = G_IN_TASKS[next_arrival].arrival_op_tick;
                if (nt > q_out->next_commit_seq) {{
                    const uint64_t delta = nt - q_out->next_commit_seq;
                    if (delta < static_cast<uint64_t>(step)) step = static_cast<uint32_t>(delta);
                }} else {{
                    feed(q_out->next_commit_seq);
                    continue;
                }}
            }}
            if (needs_undo) {{
                gno_v97_exec_subrange_fused_simd<80u, 12u, true, SIMD_MODE>(
                    G_IN_OPS + dec.item.op_offset + pos, step, is_lo, ctrl_out, &micro_tbl[0],
                    &q_out->next_commit_seq, &smap, &st, committed.data()
                );
            }} else {{
                gno_v97_exec_subrange_fused_simd<80u, 12u, false, SIMD_MODE>(
                    G_IN_OPS + dec.item.op_offset + pos, step, is_lo, ctrl_out, &micro_tbl[0],
                    &q_out->next_commit_seq, &smap, &st, committed.data()
                );
            }}
            pos += step;
            feed(q_out->next_commit_seq);
        }}
        dec.item.cursor = dec.slice_end;
        if (dec.is_preempted) gno_v96_workqueue_enqueue(q_out, dec.item);
    }}
    gno_v87_finalize_digest(&st);
    return st;
}}

int main() {{
    const uint32_t n_ops = {len(all_ops)}u;
    const uint32_t n_shards = {n_shards}u;
    const uint32_t reg_dim = {reg_dim}u;
    const uint32_t init_sc = {init_sc}u;
    const uint32_t max_sc = {max_sc}u;

    bool needs_undo = false;
    for (uint32_t i = 0u; i < n_ops; i++) {{
        if (G_IN_OPS[i].op == GNO_V86_OP_CRASH_RECOVER) needs_undo = true;
    }}

    GnoV90ProbeFeatures feat{{}};
    GnoV87ShardMap smap{{}};
    gno_v90_probe_and_build_map(G_IN_OPS, n_ops, n_shards, GNO_V87_REMAP_LPT64, &feat, &smap);

    std::vector<GnoV96WorkQueue> qs(4u);
    GnoV97AdaptiveCtrl ctrls[4]{{}};
    const uint32_t aging_lim = 3u;

    auto s_sc = run_policy_host<GNO_V92_SIMD_SCALAR>(V97_SCHED_ADAPTIVE_QOS_FUSED, 256u, 4096u, 3u, aging_lim, 1u, needs_undo, smap, n_shards, reg_dim, init_sc, max_sc, &qs[0], &ctrls[0]);
    auto s_sw = run_policy_host<GNO_V92_SIMD_SWAR64>(V97_SCHED_ADAPTIVE_QOS_FUSED, 256u, 4096u, 3u, aging_lim, 1u, needs_undo, smap, n_shards, reg_dim, init_sc, max_sc, &qs[1], &ctrls[1]);
    auto s_nt = run_policy_host<GNO_V92_SIMD_NATIVE>(V97_SCHED_ADAPTIVE_QOS_FUSED, 256u, 4096u, 3u, aging_lim, 1u, needs_undo, smap, n_shards, reg_dim, init_sc, max_sc, &qs[2], &ctrls[2]);
    auto s_nc = run_policy_host<GNO_V92_SIMD_NATIVE>(V97_SCHED_ADAPTIVE_QOS_FUSED, 256u, 4096u, 3u, aging_lim, 0u, needs_undo, smap, n_shards, reg_dim, init_sc, max_sc, &qs[3], &ctrls[3]);

    if (s_sc.final_vm_digest != s_sw.final_vm_digest ||
        s_sc.final_vm_digest != s_nt.final_vm_digest ||
        s_sc.final_vm_digest != s_nc.final_vm_digest ||
        s_sc.final_kv_hash != s_nt.final_kv_hash ||
        s_sc.final_kv_hash != s_nc.final_kv_hash ||
        s_sc.tx_commits != s_nt.tx_commits ||
        s_sc.tx_aborts != s_nt.tx_aborts) {{
        fprintf(stderr, "MISMATCH across SIMD/coalesce backends in v9.7!\\n");
        return 1;
    }}
    if (qs[2].max_lo_starvation_gap > aging_lim) {{
        fprintf(stderr, "STARVATION BOUND VIOLATION: %u > %u\\n", qs[2].max_lo_starvation_gap, aging_lim);
        return 2;
    }}
    if (qs[2].next_commit_seq != n_ops) {{
        fprintf(stderr, "COMMIT COUNT MISMATCH: %llu != %u\\n",
                static_cast<unsigned long long>(qs[2].next_commit_seq), n_ops);
        return 3;
    }}

    printf("HOST_V97 digest=%llu kv=%llu commits=%u aborts=%u widens=%u snaps=%u coal_saved=%llu max_gap=%u backend=%s\\n",
           static_cast<unsigned long long>(s_nt.final_vm_digest),
           static_cast<unsigned long long>(s_nt.final_kv_hash),
           s_nt.tx_commits,
           s_nt.tx_aborts,
           ctrls[2].quantum_widens,
           ctrls[2].quantum_snaps,
           static_cast<unsigned long long>(ctrls[2].coalesce_ops_saved),
           qs[2].max_lo_starvation_gap,
#if defined(__SSE2__)
           "SSE2_128"
#else
           "SWAR64"
#endif
    );
    return 0;
}}
"""


def emit_standalone_cu(out_path: str) -> None:
    """Emits a multi-tenant standalone verifier with a hot-key LO phase + delayed HI burst."""
    all_ops: List[FlatInst] = []
    tasks: List[TaskSpec] = []

    # Task 0: LO_PRIO 4096-op hot-key PUT/ADD stream arriving at tick 0
    lo_off = len(all_ops)
    for j in range(4096):
        k = 10000 + (j % 32)
        if (j & 1) == 0:
            all_ops.append((0, 0, 0, 0, k, j * 13 + 7, 0))  # PUT
        else:
            all_ops.append((2, 0, 0, 0, k, 5, 0))           # ADD
    tasks.append((0, 0, GNO_V96_PRIO_LO, lo_off, 4096, 0))

    # Tasks 1..16: HI_PRIO interactive TXs arriving after LO widens to exercise snap-back + aging
    for t in range(16):
        off = len(all_ops)
        all_ops.append((6, 0, 0, 0, 0, 0, 0))  # TX_BEGIN
        for j in range(12):
            k = 100 + t * 16 + j
            all_ops.append((0, 0, 0, 0, k, (t + 1) * 1000 + j, 0))
            all_ops.append((2, 0, 0, 0, k, 5, 0))
        all_ops.append((5, t & 0xFF, 1, 0, 0, t * 77 + 3, 0))  # IPC_PUSH
        if t % 5 == 4:
            all_ops.append((8, 0, 0, 0, 0, 0, 0))  # TX_ABORT
        else:
            all_ops.append((7, 0, 0, 0, 0, 0, 0))  # TX_COMMIT
        ln = len(all_ops) - off
        tick = 1600 + (t // 4) * 384
        tasks.append((1 + t, 1 + (t % 3), GNO_V96_PRIO_HI, off, ln, tick))

    src = emit_v97_standalone_cu_source(all_ops, tasks, reg_dim=16, n_shards=4)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(src)


def run_v97_asan_ubsan_check(
    all_ops: Sequence[FlatInst],
    tasks: Sequence[TaskSpec],
    reg_dim: int = 16,
    n_shards: int = 4,
) -> Dict[str, Any]:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    src = emit_v97_standalone_cu_source(all_ops, tasks, reg_dim=reg_dim, n_shards=n_shards)
    with tempfile.TemporaryDirectory() as td:
        cpp_path = os.path.join(td, "v97_asan.cpp")
        bin_path = os.path.join(td, "v97_asan_bin")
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
            "pass": run.returncode == 0 and "HOST_V97" in run.stdout,
            "stage": "run",
            "stdout": run.stdout.strip(),
            "stderr": run.stderr.strip(),
        }
