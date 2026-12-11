"""GPU-Native OS v9.9 (`GNO-V99-UNIFIED-HTAP-QOS-MVCC-OS`):
ctypes Runtime Wrapper, Dual-Target CUDA SM80/SM90 / C++17 Standalone Generator,
and ASan/UBSan Verifier. Reuses `eval_v98_mvcc_oracle` and `eval_v76_flat_vm_oracle`
on the exact executed serialized stream.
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
from experiments.v76.runtime import eval_v76_flat_vm_oracle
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
from experiments.v98.runtime import (
    V98_EV_SNAP_BEGIN,
    V98_EV_SNAP_END,
    V98_EV_SNAP_READ,
    MvccEvent,
    _GnoV98MvccEventC,
    _GnoV98ReadOutC,
    _pack_events,
    eval_v98_mvcc_oracle,
)

V99_MODE_FIFO_STW_BASELINE = 0
V99_MODE_V97_AIMD_FIXED_EBR = 1
V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR = 2

V99_MODE_NAMES = {
    V99_MODE_FIFO_STW_BASELINE: "fifo_stw_baseline",
    V99_MODE_V97_AIMD_FIXED_EBR: "v97_aimd_fixed_ebr",
    V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR: "v99_unified_peek_adaptive_ebr",
}


class _GnoV99RunResultC(ctypes.Structure):
    _fields_ = [
        ("kv_hash", ctypes.c_uint64),
        ("reg_hash", ctypes.c_uint64),
        ("vm_digest", ctypes.c_uint64),
        ("ipc_xor", ctypes.c_uint64),
        ("tx_commits", ctypes.c_uint32),
        ("tx_aborts", ctypes.c_uint32),
        ("v99_mode", ctypes.c_uint32),
        ("q_min", ctypes.c_uint32),
        ("q_max", ctypes.c_uint32),
        ("peek_stride", ctypes.c_uint32),
        ("gc_scale_factor", ctypes.c_uint32),
        ("ebr_head_budget", ctypes.c_uint32),
        ("simd_mode_used", ctypes.c_uint32),
        ("heap_allocs_during_exec", ctypes.c_uint32),
        ("hi_tasks_completed", ctypes.c_uint32),
        ("lo_tasks_completed", ctypes.c_uint32),
        ("hi_dispatches", ctypes.c_uint32),
        ("lo_dispatches", ctypes.c_uint32),
        ("total_quanta", ctypes.c_uint32),
        ("preemptions", ctypes.c_uint32),
        ("aging_forced_lo_grants", ctypes.c_uint32),
        ("max_lo_starvation_gap", ctypes.c_uint32),
        ("ring_overflows", ctypes.c_uint32),
        ("quantum_widens", ctypes.c_uint32),
        ("quantum_snaps", ctypes.c_uint32),
        ("dropped_inserts", ctypes.c_uint32),
        ("grow_count", ctypes.c_uint32),
        ("shrink_count", ctypes.c_uint32),
        ("max_probe_steps", ctypes.c_uint32),
        ("max_chain_steps", ctypes.c_uint32),
        ("peak_active_readers", ctypes.c_uint32),
        ("ebr_max_heads_per_tick", ctypes.c_uint32),
        ("last_effective_gc_interval", ctypes.c_uint32),
        ("pad0", ctypes.c_uint32),
        ("total_probes", ctypes.c_uint64),
        ("kv_ops_exec", ctypes.c_uint64),
        ("total_committed_ops", ctypes.c_uint64),
        ("peek_checks", ctypes.c_uint64),
        ("interrupt_preemptions", ctypes.c_uint64),
        ("tx_deferred_interrupts", ctypes.c_uint64),
        ("live_version_nodes_end", ctypes.c_uint64),
        ("peak_version_nodes", ctypes.c_uint64),
        ("total_nodes_allocated", ctypes.c_uint64),
        ("total_nodes_reclaimed", ctypes.c_uint64),
        ("ebr_runs", ctypes.c_uint64),
        ("ebr_incremental_ticks", ctypes.c_uint64),
        ("ebr_full_sweeps_completed", ctypes.c_uint64),
        ("ebr_heads_scanned_total", ctypes.c_uint64),
        ("fastpath_writes", ctypes.c_uint64),
        ("mvcc_logged_writes", ctypes.c_uint64),
        ("slab_overflows", ctypes.c_uint64),
        ("snapshots_taken", ctypes.c_uint64),
        ("snapshot_reads", ctypes.c_uint64),
        ("total_chain_steps", ctypes.c_uint64),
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
        ("snap_begin_us", ctypes.c_double),
        ("snap_read_us", ctypes.c_double),
        ("throughput_mops", ctypes.c_double),
        ("simd_backend_name", ctypes.c_char * 16),
    ]


_LIB_CACHE: ctypes.CDLL | None = None


def _get_v99_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(exp_dir, "libgno_v99.so")
    src_path = os.path.join(exp_dir, "gno_v99_bridge.cpp")
    hdr_path = os.path.join(exp_dir, "gno_v99_unified_htap_qos_os.cuh")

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
            raise RuntimeError(f"v9.9 shared lib compile failed:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.gno_v99_test_unified_primitives.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.gno_v99_test_unified_primitives.restype = ctypes.c_uint32

    lib.gno_v99_run_benchmark.argtypes = [
        ctypes.POINTER(_GnoV86InstC),     # all_ops
        ctypes.c_uint32,                  # n_ops
        ctypes.POINTER(_GnoV96TaskSpecC), # tasks
        ctypes.c_uint32,                  # n_tasks
        ctypes.POINTER(_GnoV98MvccEventC),# events
        ctypes.c_uint32,                  # n_events
        ctypes.c_uint32,                  # n_reads
        ctypes.c_uint32,                  # reg_dim
        ctypes.c_uint32,                  # n_shards
        ctypes.c_uint32,                  # init_total_cap
        ctypes.c_uint32,                  # max_total_cap
        ctypes.c_uint32,                  # v99_mode
        ctypes.c_uint32,                  # q_min
        ctypes.c_uint32,                  # q_max
        ctypes.c_uint32,                  # idle_cooldown
        ctypes.c_uint32,                  # aging_limit
        ctypes.c_uint32,                  # peek_stride
        ctypes.c_uint32,                  # fixed_gc_interval_ops
        ctypes.c_uint32,                  # gc_scale_factor
        ctypes.c_uint32,                  # gc_min
        ctypes.c_uint32,                  # gc_max
        ctypes.c_uint32,                  # ebr_head_budget
        ctypes.c_uint32,                  # fastpath_bypass
        ctypes.c_uint32,                  # simd_mode
        ctypes.c_uint32,                  # n_exec_trials
        ctypes.POINTER(_GnoV86InstC),     # out_committed_trace
        ctypes.POINTER(_GnoV98ReadOutC),  # read_outs_out
        ctypes.POINTER(_GnoV99RunResultC),# res_out
    ]
    lib.gno_v99_run_benchmark.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def test_v99_unified_primitives() -> bool:
    lib = _get_v99_lib()
    passed = ctypes.c_uint32(0)
    rc = lib.gno_v99_test_unified_primitives(ctypes.byref(passed))
    if rc != 0:
        raise RuntimeError(f"gno_v99_test_unified_primitives failed rc={rc}")
    return bool(passed.value == 1)


def run_v99_unified_bench(
    all_ops: Sequence[FlatInst],
    tasks: Sequence[TaskSpec],
    events: Sequence[MvccEvent],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 4096,
    max_total_cap: int = 65536,
    v99_mode: int = V99_MODE_UNIFIED_PEEK_ADAPTIVE_EBR,
    q_min: int = 256,
    q_max: int = 8192,
    idle_cooldown: int = 3,
    aging_limit: int = 4,
    peek_stride: int = 128,
    fixed_gc_interval_ops: int = 1024,
    gc_scale_factor: int = 2,
    gc_min: int = 256,
    gc_max: int = 32768,
    ebr_head_budget: int = 256,
    fastpath_bypass: int = 1,
    simd_mode: int = SIMD_MODE_SSE2_128,
    n_exec_trials: int = 7,
    n_repeats: int = 1,
    return_committed_trace: bool = False,
    return_snapshot_reads: bool = False,
) -> Dict[str, Any]:
    lib = _get_v99_lib()
    ops_arr, n_ops = _pack_insts(all_ops)
    tasks_arr, n_tasks = _pack_tasks(tasks)
    ev_arr, n_events, n_reads = _pack_events(events)

    trace_arr = (_GnoV86InstC * max(1, n_ops))() if return_committed_trace else None
    read_arr = (_GnoV98ReadOutC * max(1, n_reads))() if (return_snapshot_reads and n_reads > 0) else None

    runs = []
    for r_idx in range(max(1, n_repeats)):
        out = _GnoV99RunResultC()
        cur_trace_ptr = trace_arr if (r_idx == 0 and trace_arr is not None) else ctypes.POINTER(_GnoV86InstC)()
        cur_read_ptr = read_arr if (r_idx == 0 and read_arr is not None) else ctypes.POINTER(_GnoV98ReadOutC)()
        rc = lib.gno_v99_run_benchmark(
            ops_arr,
            n_ops,
            tasks_arr,
            n_tasks,
            ev_arr,
            n_events,
            n_reads,
            reg_dim,
            n_shards,
            init_total_cap,
            max_total_cap,
            v99_mode,
            q_min,
            q_max,
            idle_cooldown,
            aging_limit,
            peek_stride,
            fixed_gc_interval_ops,
            gc_scale_factor,
            gc_min,
            gc_max,
            ebr_head_budget,
            1 if fastpath_bypass else 0,
            simd_mode,
            n_exec_trials,
            cur_trace_ptr,
            cur_read_ptr,
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v99_run_benchmark failed rc={rc}")

        avg_chain = float(out.total_chain_steps) / max(1, int(out.snapshot_reads))
        avg_probes = float(out.total_probes) / max(1, int(out.kv_ops_exec))
        runs.append({
            "kv_hash": int(out.kv_hash),
            "reg_hash": int(out.reg_hash),
            "vm_digest": int(out.vm_digest),
            "ipc_xor": int(out.ipc_xor),
            "tx_commits": int(out.tx_commits),
            "tx_aborts": int(out.tx_aborts),
            "v99_mode": int(out.v99_mode),
            "v99_mode_name": V99_MODE_NAMES.get(int(out.v99_mode), "unknown"),
            "q_min": int(out.q_min),
            "q_max": int(out.q_max),
            "peek_stride": int(out.peek_stride),
            "gc_scale_factor": int(out.gc_scale_factor),
            "ebr_head_budget": int(out.ebr_head_budget),
            "simd_mode_used": int(out.simd_mode_used),
            "simd_backend_name": out.simd_backend_name.decode("utf-8", errors="replace"),
            "heap_allocs_during_exec": int(out.heap_allocs_during_exec),
            "hi_tasks_completed": int(out.hi_tasks_completed),
            "lo_tasks_completed": int(out.lo_tasks_completed),
            "hi_dispatches": int(out.hi_dispatches),
            "lo_dispatches": int(out.lo_dispatches),
            "total_quanta": int(out.total_quanta),
            "preemptions": int(out.preemptions),
            "aging_forced_lo_grants": int(out.aging_forced_lo_grants),
            "max_lo_starvation_gap": int(out.max_lo_starvation_gap),
            "ring_overflows": int(out.ring_overflows),
            "quantum_widens": int(out.quantum_widens),
            "quantum_snaps": int(out.quantum_snaps),
            "dropped_inserts": int(out.dropped_inserts),
            "grow_count": int(out.grow_count),
            "shrink_count": int(out.shrink_count),
            "max_probe_steps": int(out.max_probe_steps),
            "avg_probe_steps": round(avg_probes, 4),
            "max_chain_steps": int(out.max_chain_steps),
            "avg_chain_steps": round(avg_chain, 4),
            "peak_active_readers": int(out.peak_active_readers),
            "ebr_max_heads_per_tick": int(out.ebr_max_heads_per_tick),
            "last_effective_gc_interval": int(out.last_effective_gc_interval),
            "total_probes": int(out.total_probes),
            "kv_ops_exec": int(out.kv_ops_exec),
            "total_committed_ops": int(out.total_committed_ops),
            "peek_checks": int(out.peek_checks),
            "interrupt_preemptions": int(out.interrupt_preemptions),
            "tx_deferred_interrupts": int(out.tx_deferred_interrupts),
            "live_version_nodes_end": int(out.live_version_nodes_end),
            "peak_version_nodes": int(out.peak_version_nodes),
            "total_nodes_allocated": int(out.total_nodes_allocated),
            "total_nodes_reclaimed": int(out.total_nodes_reclaimed),
            "ebr_runs": int(out.ebr_runs),
            "ebr_incremental_ticks": int(out.ebr_incremental_ticks),
            "ebr_full_sweeps_completed": int(out.ebr_full_sweeps_completed),
            "ebr_heads_scanned_total": int(out.ebr_heads_scanned_total),
            "fastpath_writes": int(out.fastpath_writes),
            "mvcc_logged_writes": int(out.mvcc_logged_writes),
            "slab_overflows": int(out.slab_overflows),
            "snapshots_taken": int(out.snapshots_taken),
            "snapshot_reads": int(out.snapshot_reads),
            "total_chain_steps": int(out.total_chain_steps),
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
            "snap_begin_us": float(out.snap_begin_us),
            "snap_read_us": float(out.snap_read_us),
            "throughput_mops": float(out.throughput_mops),
        })

    for r in runs[1:]:
        if r["vm_digest"] != runs[0]["vm_digest"] or r["kv_hash"] != runs[0]["kv_hash"]:
            raise RuntimeError("Non-deterministic digest across repeated v9.9 runs!")

    res = dict(runs[0])
    if len(runs) > 1:
        for k in (
            "hi_first_wakeup_us", "hi_p50_us", "hi_p95_us", "hi_p99_us", "hi_max_us",
            "lo_p50_us", "lo_p99_us", "lo_max_us", "total_exec_p50_us",
            "total_exec_p95_us", "total_exec_p99_us", "snap_begin_us", "snap_read_us",
            "throughput_mops",
        ):
            res[k] = statistics.median([r[k] for r in runs])

    if return_committed_trace and trace_arr is not None:
        res["committed_trace"] = _unpack_trace(trace_arr, int(res["total_committed_ops"]))
    if return_snapshot_reads:
        if read_arr is not None:
            res["snapshot_read_results"] = [
                (int(read_arr[i].present), int(read_arr[i].val)) for i in range(n_reads)
            ]
        else:
            res["snapshot_read_results"] = []
    return res


def emit_v99_standalone_cu_source(
    all_ops: Sequence[FlatInst],
    tasks: Sequence[TaskSpec],
    events: Sequence[MvccEvent],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 2048,
    max_total_cap: int = 32768,
) -> str:
    """Generates a self-contained dual-target C++17 / CUDA SM80/SM90 verifier for v9.9."""
    op_lines = [f"static const GnoV86Inst G_IN_OPS[{max(1, len(all_ops))}] = {{"]
    for oc, a, b, c, kc, vi, aux in all_ops:
        op_lines.append(
            f"  {{{oc}u,{a}u,{b}u,{c & 0xFFFFFFFF}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},"
        )
    op_lines.append("};")

    task_lines = [f"static const GnoV96TaskSpec G_IN_TASKS[{max(1, len(tasks))}] = {{"]
    for tid, ten, prio, off, ln, arr in tasks:
        task_lines.append(f"  {{{tid}u,{ten}u,{prio}u,{off}u,{ln}u,0u,{arr}ULL}},")
    task_lines.append("};")

    ev_lines = [f"static const GnoV98MvccEvent G_IN_EVENTS[{max(1, len(events))}] = {{"]
    n_reads = 0
    for at_op, ev_type, snap_id, read_idx, key in events:
        ev_lines.append(
            f"  {{{at_op}u,{ev_type}u,{snap_id}u,{read_idx}u,{key & MASK64}ULL}},"
        )
        if ev_type == V98_EV_SNAP_READ:
            n_reads += 1
    ev_lines.append("};")

    init_sc = max(256, init_total_cap // n_shards)
    max_sc = max(init_sc, max_total_cap // n_shards)

    return f"""// Auto-generated by GPU-Native OS v9.9 (`GNO-V99-UNIFIED-HTAP-QOS-MVCC-OS`)
#include "gno_v99_unified_htap_qos_os.cuh"
#include <cstdio>
#include <cstring>
#include <vector>

{chr(10).join(op_lines)}

{chr(10).join(task_lines)}

{chr(10).join(ev_lines)}

static uint32_t next_pow2_host(uint32_t v) {{
    uint32_t p = 1u;
    while (p < v && p < (1u << 30)) p <<= 1u;
    return p;
}}

template <uint32_t SIMD_MODE>
static GnoV86GlobalState run_unified_host(
    bool needs_undo,
    bool has_crash,
    const GnoV87ShardMap &smap,
    uint32_t n_shards,
    uint32_t reg_dim,
    uint32_t init_sc,
    uint32_t max_sc,
    std::vector<GnoV98ReadOut> *reads_out,
    GnoV98MvccSlab *sl_stats_out,
    GnoV99UnifiedSchedCtrl *sc_stats_out,
    GnoV99UnifiedEbrCtrl *ec_stats_out
) {{
    const uint32_t n_ops = {len(all_ops)}u;
    const uint32_t n_tasks = {len(tasks)}u;
    const uint32_t n_events = {len(events)}u;
    const uint32_t n_reads = {n_reads}u;
    const size_t ctrl_stride = static_cast<size_t>(max_sc) + 16u;
    const uint32_t undo_cap = n_ops + reg_dim + 256u;

    std::vector<uint8_t> ctrl(static_cast<size_t>(n_shards) * 2u * ctrl_stride, 0u);
    std::vector<GnoV86KvPair> pairs(static_cast<size_t>(n_shards) * 2u * max_sc);
    std::vector<GnoV86Undo> undo(static_cast<size_t>(n_shards) * undo_cap);

    const uint32_t node_cap = next_pow2_host(n_ops * 2u + 4096u);
    const uint32_t head_cap = next_pow2_host(n_ops + 2048u);
    std::vector<GnoV98VersionNode> nodes(node_cap);
    std::vector<uint32_t> nfree(node_cap, 0u);
    std::vector<uint32_t> buckets(head_cap, GNO_V98_NONE);
    std::vector<GnoV98KeyHead> heads(head_cap);
    std::vector<uint32_t> hfree(head_cap, 0u);
    std::vector<uint32_t> act_heads(head_cap, 0u);
    std::vector<GnoV98TxUndoRec> tx_undo(n_ops + 256u);
    std::vector<uint64_t> since_snap(n_ops + reg_dim + 256u);
    std::vector<GnoV96WorkQueue> q_storage(1u);
    std::vector<GnoV86Inst> trace(n_ops);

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

    GnoV98MvccSlab sl{{}};
    sl.nodes = nodes.data();
    sl.node_cap = node_cap;
    sl.node_free_ring = GnoV98FreeRing{{nfree.data(), node_cap, node_cap - 1u, 0u, 0u}};
    sl.head_buckets = buckets.data();
    sl.bucket_cap = head_cap;
    sl.bucket_mask = head_cap - 1u;
    sl.heads = heads.data();
    sl.head_cap = head_cap;
    sl.head_free_ring = GnoV98FreeRing{{hfree.data(), head_cap, head_cap - 1u, 0u, 0u}};
    sl.active_heads = act_heads.data();
    sl.tx_undo = tx_undo.data();
    sl.tx_undo_cap = static_cast<uint32_t>(tx_undo.size());
    sl.since_snap_keys = since_snap.data();
    sl.since_snap_cap = static_cast<uint32_t>(since_snap.size());
    gno_v98_slab_reset(&sl, GNO_V98_MODE_MVCC_EBR_GC_FASTPATH, 0u, 1u, has_crash ? 1u : 0u);

    GnoV96WorkQueue *q = &q_storage[0];
    gno_v96_workqueue_init(q);
    GnoV97AdaptiveCtrl actrl{{}};
    gno_v97_ctrl_init(&actrl, 256u, 4096u, 2u, 0u);
    GnoV99UnifiedSchedCtrl sctrl{{}};
    gno_v99_sched_ctrl_init(&sctrl, 128u);
    GnoV99UnifiedEbrCtrl ectrl{{}};
    gno_v99_ebr_ctrl_init(&ectrl, 1u, 2u, 256u, 32768u, 128u);

    reads_out->assign(n_reads, GnoV98ReadOut{{0ULL, 0u, 0u}});
    uint32_t next_arrival = 0u;
    uint32_t ev_i = 0u;

    auto feed_arrivals = [&](uint64_t cur_seq) {{
        while (next_arrival < n_tasks && G_IN_TASKS[next_arrival].arrival_op_tick <= cur_seq) {{
            const GnoV96TaskSpec &sp = G_IN_TASKS[next_arrival++];
            GnoV96WorkItem it{{}};
            it.task_id = sp.task_id;
            it.tenant_id = sp.tenant_id;
            it.priority = sp.priority;
            it.op_offset = sp.op_offset;
            it.op_len = sp.op_len;
            it.cursor = 0u;
            gno_v96_workqueue_enqueue(q, it);
        }}
    }};

    auto fire_events = [&](uint64_t cur_seq) {{
        while (ev_i < n_events && static_cast<uint64_t>(G_IN_EVENTS[ev_i].at_op) <= cur_seq) {{
            const GnoV98MvccEvent &ev = G_IN_EVENTS[ev_i++];
            if (ev.ev_type == GNO_V98_EV_SNAP_BEGIN) {{
                gno_v98_mvcc_snap_begin(&sl, ev.snap_id);
            }} else if (ev.ev_type == GNO_V98_EV_SNAP_END) {{
                gno_v99_mvcc_snap_end(&sl, &ectrl, ev.snap_id, st.in_tx, !gno_v96_ring_empty(&q->hi_ring));
            }} else if (ev.ev_type == GNO_V98_EV_SNAP_READ) {{
                uint32_t pres = 0u, steps = 0u;
                uint64_t val = 0ULL;
                const uint64_t sep = sl.reader_epochs[ev.snap_id];
                gno_v98_mvcc_read_at_epoch<SIMD_MODE>(&sl, &smap, &st, sep, ev.key, &pres, &val, &steps);
                (*reads_out)[ev.read_idx] = GnoV98ReadOut{{val, pres, steps}};
                sl.snapshot_reads++;
                sl.total_chain_steps += steps;
                if (steps > sl.max_chain_steps) sl.max_chain_steps = steps;
            }}
        }}
    }};

    feed_arrivals(0ULL);
    fire_events(0ULL);

    while (true) {{
        if (gno_v96_ring_empty(&q->hi_ring) && gno_v96_ring_empty(&q->lo_ring)) {{
            if (next_arrival >= n_tasks) break;
            feed_arrivals(G_IN_TASKS[next_arrival].arrival_op_tick);
        }}
        GnoV96DispatchDecision dec{{}};
        if (!gno_v97_schedule_next_quantum(q, &actrl, G_IN_OPS, V97_SCHED_ADAPTIVE_QOS_FUSED, 4u, &dec)) break;

        GnoV96WorkItem &item = dec.item;
        const bool allow_peek = (item.priority == GNO_V96_PRIO_LO) && (!dec.forced_by_aging);
        uint32_t pos = dec.slice_start;
        uint32_t ops_since_peek = 0u;
        bool deferred_hi = false;

        while (pos < dec.slice_end) {{
            const uint64_t seq = q->next_commit_seq;
            if (needs_undo) {{
                gno_v99_exec_single_op_unified<80u, 12u, true, SIMD_MODE>(
                    G_IN_OPS[item.op_offset + pos], seq, &smap, &st, &sl, &ectrl, trace.data()
                );
            }} else {{
                gno_v99_exec_single_op_unified<80u, 12u, false, SIMD_MODE>(
                    G_IN_OPS[item.op_offset + pos], seq, &smap, &st, &sl, &ectrl, trace.data()
                );
            }}
            q->next_commit_seq = seq + 1ULL;
            pos++;
            ops_since_peek++;
            feed_arrivals(q->next_commit_seq);
            fire_events(q->next_commit_seq);

            if (allow_peek && pos < dec.slice_end) {{
                if (ops_since_peek >= sctrl.peek_stride || (deferred_hi && !st.in_tx)) {{
                    ops_since_peek = 0u;
                    sctrl.peek_checks++;
                    if (!gno_v96_ring_empty(&q->hi_ring)) {{
                        if (!st.in_tx) {{
                            if (actrl.cur_quantum > actrl.q_min) actrl.quantum_snaps++;
                            actrl.cur_quantum = actrl.q_min;
                            actrl.hi_idle_lo_quanta = 0u;
                            sctrl.interrupt_preemptions++;
                            break;
                        }} else {{
                            deferred_hi = true;
                            sctrl.tx_deferred_interrupts++;
                        }}
                    }}
                }}
            }}
        }}
        item.cursor = pos;
        if (item.cursor < item.op_len) {{
            gno_v96_workqueue_enqueue(q, item);
        }}
    }}
    fire_events(q->next_commit_seq);
    gno_v87_finalize_digest(&st);
    *sl_stats_out = sl;
    *sc_stats_out = sctrl;
    *ec_stats_out = ectrl;
    return st;
}}

int main() {{
    const uint32_t n_ops = {len(all_ops)}u;
    const uint32_t n_shards = {n_shards}u;
    const uint32_t reg_dim = {reg_dim}u;
    const uint32_t init_sc = {init_sc}u;
    const uint32_t max_sc = {max_sc}u;

    bool has_tx = false, has_crash = false;
    for (uint32_t i = 0u; i < n_ops; i++) {{
        if (G_IN_OPS[i].op == GNO_V86_OP_TX_BEGIN || G_IN_OPS[i].op == GNO_V86_OP_TX_ABORT) has_tx = true;
        if (G_IN_OPS[i].op == GNO_V86_OP_CRASH_RECOVER) has_crash = true;
    }}
    const bool needs_undo = has_tx || has_crash;

    GnoV90ProbeFeatures feat{{}};
    GnoV87ShardMap smap{{}};
    gno_v90_probe_and_build_map(G_IN_OPS, n_ops, n_shards, GNO_V87_REMAP_LPT64, &feat, &smap);

    std::vector<GnoV98ReadOut> r_sc, r_sw, r_nt;
    GnoV98MvccSlab sl_sc{{}}, sl_sw{{}}, sl_nt{{}};
    GnoV99UnifiedSchedCtrl sc_sc{{}}, sc_sw{{}}, sc_nt{{}};
    GnoV99UnifiedEbrCtrl ec_sc{{}}, ec_sw{{}}, ec_nt{{}};

    auto s_sc = run_unified_host<GNO_V92_SIMD_SCALAR>(needs_undo, has_crash, smap, n_shards, reg_dim, init_sc, max_sc, &r_sc, &sl_sc, &sc_sc, &ec_sc);
    auto s_sw = run_unified_host<GNO_V92_SIMD_SWAR64>(needs_undo, has_crash, smap, n_shards, reg_dim, init_sc, max_sc, &r_sw, &sl_sw, &sc_sw, &ec_sw);
    auto s_nt = run_unified_host<GNO_V92_SIMD_NATIVE>(needs_undo, has_crash, smap, n_shards, reg_dim, init_sc, max_sc, &r_nt, &sl_nt, &sc_nt, &ec_nt);

    if (s_sc.final_vm_digest != s_sw.final_vm_digest ||
        s_sc.final_vm_digest != s_nt.final_vm_digest ||
        s_sc.final_kv_hash != s_nt.final_kv_hash ||
        s_sc.tx_commits != s_nt.tx_commits ||
        s_sc.tx_aborts != s_nt.tx_aborts) {{
        fprintf(stderr, "LIVE DIGEST MISMATCH across SIMD backends in v9.9!\\n");
        return 1;
    }}
    if (r_sc.size() != r_nt.size() || r_sw.size() != r_nt.size()) {{
        fprintf(stderr, "SNAPSHOT READ COUNT MISMATCH!\\n");
        return 2;
    }}
    for (size_t i = 0u; i < r_nt.size(); i++) {{
        if (r_sc[i].present != r_nt[i].present || r_sc[i].val != r_nt[i].val ||
            r_sw[i].present != r_nt[i].present || r_sw[i].val != r_nt[i].val) {{
            fprintf(stderr, "SNAPSHOT READ MISMATCH at idx=%zu!\\n", i);
            return 3;
        }}
    }}
    if (sl_nt.slab_overflows != 0ULL) {{
        fprintf(stderr, "SLAB OVERFLOW: %llu\\n", static_cast<unsigned long long>(sl_nt.slab_overflows));
        return 4;
    }}

    printf("HOST_V99 digest=%llu kv=%llu commits=%u aborts=%u snap_reads=%llu intr_preempt=%llu ebr_ticks=%llu max_heads_tick=%u backend=%s\\n",
           static_cast<unsigned long long>(s_nt.final_vm_digest),
           static_cast<unsigned long long>(s_nt.final_kv_hash),
           s_nt.tx_commits,
           s_nt.tx_aborts,
           static_cast<unsigned long long>(sl_nt.snapshot_reads),
           static_cast<unsigned long long>(sc_nt.interrupt_preemptions),
           static_cast<unsigned long long>(ec_nt.ebr_incremental_ticks),
           ec_nt.ebr_max_heads_per_tick,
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
    """Emits a standalone dual-target verifier exercising unified QoS interrupt-peek,
    MVCC snapshots, TX aborts, crash recovery, and adaptive incremental EBR."""
    all_ops: List[FlatInst] = []
    tasks: List[TaskSpec] = []
    events: List[MvccEvent] = []
    next_ridx = 0

    # LO bulk task: 2048 writes + TX abort + durability snapshot + 2048 writes
    lo_start = len(all_ops)
    for k in range(1, 257):
        all_ops.append((0, 0, 0, 0, k, k * 100, 0))
    all_ops.append((9, 0, 0, 0, 0, 0, 0))  # OP_SNAPSHOT
    for rd in range(6):
        all_ops.append((6, 0, 0, 0, 0, 0, 0))  # TX_BEGIN
        for j in range(128):
            k = 1 + ((rd * 19 + j) % 256)
            all_ops.append((0, 0, 0, 0, k, (rd + 2) * 1000 + j, 0))
        all_ops.append((8 if rd % 3 == 2 else 7, 0, 0, 0, 0, 0, 0))
    for i in range(1536):
        k = 1 + (i % 256)
        all_ops.append((2, 0, 0, 0, k, 3, 0))
    lo_len = len(all_ops) - lo_start
    tasks.append((0, 0, GNO_V96_PRIO_LO, lo_start, lo_len, 0))

    # 8 HI interactive OLTP TXs arriving during LO execution
    for h_idx in range(8):
        hi_start = len(all_ops)
        all_ops.append((6, 0, 0, 0, 0, 0, 0))  # TX_BEGIN
        for j in range(8):
            k = 1000 + h_idx * 16 + j
            all_ops.append((0, 0, 0, 0, k, (h_idx + 1) * 777 + j, 0))
        all_ops.append((5, h_idx & 0xFF, 1, 0, 0, 4242 + h_idx, 0))  # IPC_PUSH
        all_ops.append((8 if h_idx % 4 == 3 else 7, 0, 0, 0, 0, 0, 0))
        hi_len = len(all_ops) - hi_start
        arrival = 300 + h_idx * 300
        tasks.append((1 + h_idx, 1, GNO_V96_PRIO_HI, hi_start, hi_len, arrival))

    # Interleaved MVCC snapshots & reads anchored to global commit_seq
    events.append((260, V98_EV_SNAP_BEGIN, 0, 0, 0))
    for s_idx in range(1, 7):
        at = 400 + s_idx * 320
        events.append((at, V98_EV_SNAP_BEGIN, s_idx, 0, 0))
        for j in range(8):
            events.append((at + 20, V98_EV_SNAP_READ, 0, next_ridx, 1 + ((s_idx * 13 + j) % 256)))
            next_ridx += 1
            events.append((at + 20, V98_EV_SNAP_READ, s_idx, next_ridx, 1 + ((s_idx * 13 + j) % 256)))
            next_ridx += 1
        events.append((at + 60, V98_EV_SNAP_END, s_idx, 0, 0))
    events.append((len(all_ops), V98_EV_SNAP_END, 0, 0, 0))

    tasks.sort(key=lambda t: (t[5], t[0]))
    events.sort(key=lambda e: e[0])

    src = emit_v99_standalone_cu_source(all_ops, tasks, events, reg_dim=16, n_shards=4)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(src)


def run_v99_asan_ubsan_check(
    all_ops: Sequence[FlatInst],
    tasks: Sequence[TaskSpec],
    events: Sequence[MvccEvent],
    reg_dim: int = 16,
    n_shards: int = 4,
) -> Dict[str, Any]:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    src = emit_v99_standalone_cu_source(all_ops, tasks, events, reg_dim=reg_dim, n_shards=n_shards)
    with tempfile.TemporaryDirectory() as td:
        cpp_path = os.path.join(td, "v99_asan.cpp")
        bin_path = os.path.join(td, "v99_asan_bin")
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
            "pass": run.returncode == 0 and "HOST_V99" in run.stdout,
            "stage": "run",
            "stdout": run.stdout.strip(),
            "stderr": run.stderr.strip(),
        }
