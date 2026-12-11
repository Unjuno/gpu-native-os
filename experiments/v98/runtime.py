"""GPU-Native OS v9.8 (`GNO-V98-EPOCH-MVCC-SNAPSHOT-OS`):
ctypes Runtime Wrapper, Independent Pure-Python MVCC Reference Oracle (`eval_v98_mvcc_oracle`),
Dual-Target CUDA SM80/SM90 / C++17 Standalone Generator, and ASan/UBSan Verifier.
"""
from __future__ import annotations

import ctypes
import os
import statistics
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.v60.oracle_v60 import (
    MASK64,
    OP_ADD,
    OP_CAS,
    OP_CRASH_RECOVER,
    OP_DEL,
    OP_GET,
    OP_IPC_PUSH,
    OP_PUT,
    OP_SNAPSHOT,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    rotl64,
    splitmix64,
)
from experiments.v73.dag_compiler import (
    OP_BRIDGE_HASH_TO_REGS,
    OP_BRIDGE_REGS_TO_KV,
    OP_MAT_BASE,
    OP_MAT_END,
    FlatInst,
)
from experiments.v86.runtime import _GnoV86InstC
from experiments.v92.runtime import (
    SIMD_MODE_NAMES,
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)

V98_MODE_STW_FULL_COPY = 0
V98_MODE_MVCC_NO_GC = 1
V98_MODE_MVCC_EBR_GC = 2
V98_MODE_MVCC_EBR_GC_FASTPATH = 3

V98_MODE_NAMES = {
    V98_MODE_STW_FULL_COPY: "stop_the_world_full_copy_baseline",
    V98_MODE_MVCC_NO_GC: "mvcc_no_gc_always_log",
    V98_MODE_MVCC_EBR_GC: "mvcc_ebr_gc",
    V98_MODE_MVCC_EBR_GC_FASTPATH: "mvcc_ebr_gc_fastpath",
}

V98_EV_SNAP_BEGIN = 0
V98_EV_SNAP_READ = 1
V98_EV_SNAP_END = 2

# MvccEvent tuple: (at_op, ev_type, snap_id, read_idx, key)
MvccEvent = Tuple[int, int, int, int, int]


class _GnoV98MvccEventC(ctypes.Structure):
    _fields_ = [
        ("at_op", ctypes.c_uint32),
        ("ev_type", ctypes.c_uint32),
        ("snap_id", ctypes.c_uint32),
        ("read_idx", ctypes.c_uint32),
        ("key", ctypes.c_uint64),
    ]


class _GnoV98ReadOutC(ctypes.Structure):
    _fields_ = [
        ("val", ctypes.c_uint64),
        ("present", ctypes.c_uint32),
        ("chain_steps", ctypes.c_uint32),
    ]


class _GnoV98RunResultC(ctypes.Structure):
    _fields_ = [
        ("kv_hash", ctypes.c_uint64),
        ("reg_hash", ctypes.c_uint64),
        ("vm_digest", ctypes.c_uint64),
        ("ipc_xor", ctypes.c_uint64),
        ("tx_commits", ctypes.c_uint32),
        ("tx_aborts", ctypes.c_uint32),
        ("mvcc_mode", ctypes.c_uint32),
        ("gc_interval_ops", ctypes.c_uint32),
        ("fastpath_bypass", ctypes.c_uint32),
        ("simd_mode_used", ctypes.c_uint32),
        ("heap_allocs_during_exec", ctypes.c_uint32),
        ("dropped_inserts", ctypes.c_uint32),
        ("grow_count", ctypes.c_uint32),
        ("shrink_count", ctypes.c_uint32),
        ("max_probe_steps", ctypes.c_uint32),
        ("max_chain_steps", ctypes.c_uint32),
        ("peak_active_readers", ctypes.c_uint32),
        ("pad0", ctypes.c_uint32),
        ("total_probes", ctypes.c_uint64),
        ("kv_ops_exec", ctypes.c_uint64),
        ("live_version_nodes_end", ctypes.c_uint64),
        ("peak_version_nodes", ctypes.c_uint64),
        ("total_nodes_allocated", ctypes.c_uint64),
        ("total_nodes_reclaimed", ctypes.c_uint64),
        ("ebr_runs", ctypes.c_uint64),
        ("fastpath_writes", ctypes.c_uint64),
        ("mvcc_logged_writes", ctypes.c_uint64),
        ("slab_overflows", ctypes.c_uint64),
        ("snapshots_taken", ctypes.c_uint64),
        ("snapshot_reads", ctypes.c_uint64),
        ("total_chain_steps", ctypes.c_uint64),
        ("exec_p50_us", ctypes.c_double),
        ("exec_p95_us", ctypes.c_double),
        ("exec_p99_us", ctypes.c_double),
        ("snap_begin_us", ctypes.c_double),
        ("snap_read_us", ctypes.c_double),
        ("throughput_mops", ctypes.c_double),
        ("simd_backend_name", ctypes.c_char * 16),
    ]


def eval_v98_mvcc_oracle(
    insts: Sequence[FlatInst],
    events: Sequence[MvccEvent],
    reg_dim: int = 16,
) -> Dict[str, Any]:
    """Independent Pure-Python MVCC Snapshot Isolation + 18-Opcode VM Reference Oracle.

    Verifies BOTH:
      (a) Every single point-in-time snapshot read `(snap_id, key) -> (present, val)`
          under strict committed Snapshot Isolation (zero dirty reads from uncommitted TXs).
      (b) Final live KV/reg/digest/IPC/TX state matching `eval_v76_flat_vm_oracle`.
    """
    kv: Dict[int, int] = {}
    snap_kv: Dict[int, int] = {}
    tx_kv: Optional[Dict[int, int]] = None
    regs = [0] * reg_dim
    ipc_xor = 0
    snap_ipc_xor = 0
    tx_ipc_xor = 0
    tx_commits = 0
    tx_aborts = 0

    n_reads = sum(1 for ev in events if ev[1] == V98_EV_SNAP_READ)
    read_results: List[Tuple[int, int]] = [(0, 0)] * n_reads
    pinned_snaps: Dict[int, Dict[int, int]] = {}

    def _cur_kv_hash() -> int:
        kh = 0
        for k, v in kv.items():
            kh ^= splitmix64(k ^ rotl64(v, 17))
        return kh

    ev_i = 0
    n_events = len(events)
    n_ops = len(insts)

    for idx in range(n_ops + 1):
        while ev_i < n_events and events[ev_i][0] == idx:
            _at, et, sid, ridx, key = events[ev_i]
            ev_i += 1
            if et == V98_EV_SNAP_BEGIN:
                committed_view = tx_kv if tx_kv is not None else kv
                pinned_snaps[sid] = dict(committed_view)
            elif et == V98_EV_SNAP_READ:
                view = pinned_snaps[sid]
                if key in view:
                    read_results[ridx] = (1, view[key])
                else:
                    read_results[ridx] = (0, 0)
            elif et == V98_EV_SNAP_END:
                pinned_snaps.pop(sid, None)

        if idx == n_ops:
            break

        oc, a, b, _c, kc, vi, aux = insts[idx]
        if oc == OP_PUT:
            kv[kc] = vi & MASK64
        elif oc == OP_GET:
            _ = kv.get(kc, 0)
        elif oc == OP_ADD:
            kv[kc] = (kv.get(kc, 0) + (vi & MASK64)) & MASK64
        elif oc == OP_CAS:
            if kc in kv and kv[kc] == (aux & MASK64):
                kv[kc] = vi & MASK64
        elif oc == OP_DEL:
            kv.pop(kc, None)
        elif oc == OP_IPC_PUSH:
            term = splitmix64((((idx << 16) | ((a & 0xFF) << 8) | (b & 0xFF)) & MASK64)) ^ rotl64(vi & MASK64, 23)
            ipc_xor ^= term
        elif oc == OP_TX_BEGIN:
            if tx_kv is None:
                tx_kv = dict(kv)
                tx_ipc_xor = ipc_xor
        elif oc == OP_TX_COMMIT:
            if tx_kv is not None:
                tx_kv = None
                tx_commits += 1
        elif oc == OP_TX_ABORT:
            if tx_kv is not None:
                kv = tx_kv
                ipc_xor = tx_ipc_xor
                tx_kv = None
                tx_aborts += 1
        elif oc == OP_SNAPSHOT:
            if tx_kv is not None:
                kv = tx_kv
                ipc_xor = tx_ipc_xor
                tx_kv = None
                tx_aborts += 1
            snap_kv = dict(kv)
            snap_ipc_xor = ipc_xor
        elif oc == OP_CRASH_RECOVER:
            tx_kv = None
            kv = dict(snap_kv)
            ipc_xor = snap_ipc_xor
        elif OP_MAT_BASE <= oc <= OP_MAT_END:
            moc = oc - OP_MAT_BASE
            dst = a % reg_dim
            src = b % reg_dim
            coeff = kc & MASK64
            imm = vi & MASK64
            if moc == 0:
                regs[dst] = imm
            elif moc == 1:
                regs[dst] = (regs[dst] + imm) & MASK64
            elif moc == 2:
                regs[dst] = (regs[dst] + coeff * regs[src]) & MASK64
            elif moc == 3:
                regs[dst] = (regs[src] + imm) & MASK64
            elif moc == 4:
                regs[dst] = (coeff * regs[dst] + imm) & MASK64
        elif oc == OP_BRIDGE_HASH_TO_REGS:
            kh = _cur_kv_hash()
            for i in range(reg_dim):
                regs[i] = splitmix64((kh ^ ((i + 1) * 0x9E3779B97F4A7C15)) & MASK64)
        elif oc == OP_BRIDGE_REGS_TO_KV:
            phase_tag = a & 0xFF
            for i, val in enumerate(regs):
                kv[(1 << 48) | ((phase_tag + 1) << 16) | i] = val & MASK64

    final_kv_hash = _cur_kv_hash()
    reg_h = 0x9E3779B97F4A7C15
    for i, val in enumerate(regs):
        reg_h ^= splitmix64(((i << 32) ^ rotl64(val, (i & 31) + 1)) & MASK64)
    final_reg_hash = splitmix64(reg_h & MASK64)
    vm_digest = splitmix64(final_kv_hash ^ rotl64(final_reg_hash, 23))
    return {
        "live": {
            "kv_hash": final_kv_hash,
            "reg_hash": final_reg_hash,
            "vm_digest": vm_digest,
            "ipc_xor": ipc_xor,
            "tx_commits": tx_commits,
            "tx_aborts": tx_aborts,
        },
        "snapshot_reads": read_results,
    }


_LIB_CACHE: ctypes.CDLL | None = None


def _get_v98_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    so_path = os.path.join(exp_dir, "libgno_v98.so")
    src_path = os.path.join(exp_dir, "gno_v98_bridge.cpp")
    hdr_path = os.path.join(exp_dir, "gno_v98_epoch_mvcc_os.cuh")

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
            raise RuntimeError(f"v9.8 shared lib compile failed:\n{res.stderr}")

    lib = ctypes.CDLL(so_path)
    lib.gno_v98_test_ebr_primitives.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.gno_v98_test_ebr_primitives.restype = ctypes.c_uint32

    lib.gno_v98_run_benchmark.argtypes = [
        ctypes.POINTER(_GnoV86InstC),
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV98MvccEventC),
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
        ctypes.POINTER(_GnoV98ReadOutC),
        ctypes.POINTER(_GnoV98RunResultC),
    ]
    lib.gno_v98_run_benchmark.restype = ctypes.c_int
    _LIB_CACHE = lib
    return lib


def test_v98_ebr_primitives() -> bool:
    lib = _get_v98_lib()
    passed = ctypes.c_uint32(0)
    rc = lib.gno_v98_test_ebr_primitives(ctypes.byref(passed))
    if rc != 0:
        raise RuntimeError(f"gno_v98_test_ebr_primitives failed rc={rc}")
    return bool(passed.value == 1)


def _pack_insts(insts: Sequence[FlatInst]):
    n = len(insts)
    arr_t = _GnoV86InstC * max(1, n)
    arr = arr_t()
    for i, (oc, a, b, c, kc, vi, aux) in enumerate(insts):
        arr[i] = _GnoV86InstC(
            oc & 0xFF, a & 0xFF, b & 0xFFFF, c & 0xFFFFFFFF,
            kc & MASK64, vi & MASK64, aux & MASK64,
        )
    return arr, n


def _pack_events(events: Sequence[MvccEvent]):
    m = len(events)
    arr_t = _GnoV98MvccEventC * max(1, m)
    arr = arr_t()
    n_reads = 0
    for i, (at_op, ev_type, snap_id, read_idx, key) in enumerate(events):
        arr[i] = _GnoV98MvccEventC(
            at_op & 0xFFFFFFFF,
            ev_type & 0xFFFFFFFF,
            snap_id & 0xFFFFFFFF,
            read_idx & 0xFFFFFFFF,
            key & MASK64,
        )
        if ev_type == V98_EV_SNAP_READ:
            n_reads += 1
    return arr, m, n_reads


def run_v98_mvcc_bench(
    all_ops: Sequence[FlatInst],
    events: Sequence[MvccEvent],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 4096,
    max_total_cap: int = 65536,
    mvcc_mode: int = V98_MODE_MVCC_EBR_GC_FASTPATH,
    gc_interval_ops: int = 1024,
    fastpath_bypass: int = 1,
    simd_mode: int = SIMD_MODE_SSE2_128,
    n_exec_trials: int = 9,
    n_repeats: int = 1,
    return_snapshot_reads: bool = False,
) -> Dict[str, Any]:
    lib = _get_v98_lib()
    ops_arr, n_ops = _pack_insts(all_ops)
    ev_arr, n_events, n_reads = _pack_events(events)

    read_arr = (_GnoV98ReadOutC * max(1, n_reads))() if (return_snapshot_reads and n_reads > 0) else None
    read_ptr = read_arr if read_arr is not None else ctypes.POINTER(_GnoV98ReadOutC)()

    runs = []
    for r_idx in range(max(1, n_repeats)):
        out = _GnoV98RunResultC()
        cur_read_ptr = read_ptr if (r_idx == 0 and read_arr is not None) else ctypes.POINTER(_GnoV98ReadOutC)()
        rc = lib.gno_v98_run_benchmark(
            ops_arr,
            n_ops,
            ev_arr,
            n_events,
            n_reads,
            reg_dim,
            n_shards,
            init_total_cap,
            max_total_cap,
            mvcc_mode,
            gc_interval_ops,
            1 if fastpath_bypass else 0,
            simd_mode,
            n_exec_trials,
            cur_read_ptr,
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v98_run_benchmark failed rc={rc}")
        avg_chain = float(out.total_chain_steps) / max(1, int(out.snapshot_reads))
        avg_probes = float(out.total_probes) / max(1, int(out.kv_ops_exec))
        runs.append({
            "kv_hash": int(out.kv_hash),
            "reg_hash": int(out.reg_hash),
            "vm_digest": int(out.vm_digest),
            "ipc_xor": int(out.ipc_xor),
            "tx_commits": int(out.tx_commits),
            "tx_aborts": int(out.tx_aborts),
            "mvcc_mode": int(out.mvcc_mode),
            "mvcc_mode_name": V98_MODE_NAMES.get(int(out.mvcc_mode), "unknown"),
            "gc_interval_ops": int(out.gc_interval_ops),
            "fastpath_bypass": int(out.fastpath_bypass),
            "simd_mode_used": int(out.simd_mode_used),
            "simd_backend_name": out.simd_backend_name.decode("utf-8", errors="replace"),
            "heap_allocs_during_exec": int(out.heap_allocs_during_exec),
            "dropped_inserts": int(out.dropped_inserts),
            "grow_count": int(out.grow_count),
            "shrink_count": int(out.shrink_count),
            "max_probe_steps": int(out.max_probe_steps),
            "avg_probe_steps": round(avg_probes, 4),
            "max_chain_steps": int(out.max_chain_steps),
            "avg_chain_steps": round(avg_chain, 4),
            "peak_active_readers": int(out.peak_active_readers),
            "live_version_nodes_end": int(out.live_version_nodes_end),
            "peak_version_nodes": int(out.peak_version_nodes),
            "total_nodes_allocated": int(out.total_nodes_allocated),
            "total_nodes_reclaimed": int(out.total_nodes_reclaimed),
            "ebr_runs": int(out.ebr_runs),
            "fastpath_writes": int(out.fastpath_writes),
            "mvcc_logged_writes": int(out.mvcc_logged_writes),
            "slab_overflows": int(out.slab_overflows),
            "snapshots_taken": int(out.snapshots_taken),
            "snapshot_reads": int(out.snapshot_reads),
            "total_chain_steps": int(out.total_chain_steps),
            "exec_p50_us": float(out.exec_p50_us),
            "exec_p95_us": float(out.exec_p95_us),
            "exec_p99_us": float(out.exec_p99_us),
            "snap_begin_us": float(out.snap_begin_us),
            "snap_read_us": float(out.snap_read_us),
            "throughput_mops": float(out.throughput_mops),
        })

    for r in runs[1:]:
        if r["vm_digest"] != runs[0]["vm_digest"] or r["kv_hash"] != runs[0]["kv_hash"]:
            raise RuntimeError("Non-deterministic digest across repeated v9.8 runs!")

    res = dict(runs[0])
    if len(runs) > 1:
        for k in ("exec_p50_us", "exec_p95_us", "exec_p99_us", "snap_begin_us", "snap_read_us", "throughput_mops"):
            res[k] = statistics.median([r[k] for r in runs])

    if return_snapshot_reads:
        if read_arr is not None:
            res["snapshot_read_results"] = [
                (int(read_arr[i].present), int(read_arr[i].val)) for i in range(n_reads)
            ]
        else:
            res["snapshot_read_results"] = []
    return res


def emit_v98_standalone_cu_source(
    all_ops: Sequence[FlatInst],
    events: Sequence[MvccEvent],
    reg_dim: int = 16,
    n_shards: int = 4,
    init_total_cap: int = 2048,
    max_total_cap: int = 32768,
) -> str:
    """Generates a self-contained dual-target C++17 / CUDA SM80/SM90 verifier for v9.8."""
    op_lines = [f"static const GnoV86Inst G_IN_OPS[{max(1, len(all_ops))}] = {{"]
    for oc, a, b, c, kc, vi, aux in all_ops:
        op_lines.append(
            f"  {{{oc}u,{a}u,{b}u,{c & 0xFFFFFFFF}u,{kc & MASK64}ULL,{vi & MASK64}ULL,{aux & MASK64}ULL}},"
        )
    op_lines.append("};")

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

    return f"""// Auto-generated by GPU-Native OS v9.8 (`GNO-V98-EPOCH-MVCC-SNAPSHOT-OS`)
#include "gno_v98_epoch_mvcc_os.cuh"
#include <cstdio>
#include <cstring>
#include <vector>

{chr(10).join(op_lines)}

{chr(10).join(ev_lines)}

static uint32_t next_pow2_host(uint32_t v) {{
    uint32_t p = 1u;
    while (p < v && p < (1u << 30)) p <<= 1u;
    return p;
}}

template <uint32_t SIMD_MODE>
static GnoV86GlobalState run_mvcc_host(
    uint32_t mvcc_mode,
    uint32_t gc_interval,
    uint8_t fastpath,
    bool needs_undo,
    bool has_crash,
    const GnoV87ShardMap &smap,
    uint32_t n_shards,
    uint32_t reg_dim,
    uint32_t init_sc,
    uint32_t max_sc,
    std::vector<GnoV98ReadOut> *reads_out,
    GnoV98MvccSlab *sl_stats_out
) {{
    const uint32_t n_ops = {len(all_ops)}u;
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
    gno_v98_slab_reset(&sl, mvcc_mode, gc_interval, fastpath, has_crash ? 1u : 0u);

    reads_out->assign(n_reads, GnoV98ReadOut{{0ULL, 0u, 0u}});
    const uint8_t *v2s = smap.vbucket_to_shard;
    uint32_t ev_i = 0u;
    for (uint32_t i = 0u; i <= n_ops; i++) {{
        while (ev_i < n_events && G_IN_EVENTS[ev_i].at_op == i) {{
            const GnoV98MvccEvent &ev = G_IN_EVENTS[ev_i++];
            if (ev.ev_type == GNO_V98_EV_SNAP_BEGIN) {{
                gno_v98_mvcc_snap_begin(&sl, ev.snap_id);
            }} else if (ev.ev_type == GNO_V98_EV_SNAP_END) {{
                gno_v98_mvcc_snap_end(&sl, ev.snap_id, st.in_tx);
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
        if (i == n_ops) break;
        const GnoV86Inst &ins = G_IN_OPS[i];
        const uint8_t oc = ins.op;
        if (oc <= GNO_V86_OP_DEL) {{
            const uint64_t h = gno_v86_splitmix64(ins.key_or_coeff);
            const uint32_t s = static_cast<uint32_t>(v2s[h & (GNO_V87_NUM_VBUCKETS - 1u)]);
            if (needs_undo) {{
                gno_v98_shard_op_mvcc<80u, 12u, true, SIMD_MODE>(&st.shards[s], &sl, ins, h, st.in_tx);
            }} else {{
                gno_v98_shard_op_mvcc<80u, 12u, false, SIMD_MODE>(&st.shards[s], &sl, ins, h, st.in_tx);
            }}
        }} else if (oc == GNO_V86_OP_IPC_PUSH) {{
            GnoV86Inst ipc_ins = ins;
            ipc_ins.c = i;
            gno_v87_exec_seq_slice(&ipc_ins, 1u, &st);
        }} else if (oc >= GNO_V86_OP_MAT_BASE && oc <= GNO_V86_OP_MAT_END) {{
            gno_v87_exec_seq_slice(&ins, 1u, &st);
        }} else if ((oc >= GNO_V86_OP_TX_BEGIN && oc <= GNO_V86_OP_CRASH_RECOVER) ||
                   oc == GNO_V86_OP_BRIDGE_H2R || oc == GNO_V86_OP_BRIDGE_R2K) {{
            if (needs_undo) {{
                gno_v98_exec_barrier_mvcc<80u, 12u, true, SIMD_MODE>(ins, &smap, &st, &sl);
            }} else {{
                gno_v98_exec_barrier_mvcc<80u, 12u, false, SIMD_MODE>(ins, &smap, &st, &sl);
            }}
        }}
    }}
    gno_v87_finalize_digest(&st);
    *sl_stats_out = sl;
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

    std::vector<GnoV98ReadOut> r_sc, r_sw, r_nt, r_nogc;
    GnoV98MvccSlab sl_sc{{}}, sl_sw{{}}, sl_nt{{}}, sl_nogc{{}};
    auto s_sc = run_mvcc_host<GNO_V92_SIMD_SCALAR>(GNO_V98_MODE_MVCC_EBR_GC_FASTPATH, 256u, 1u, needs_undo, has_crash, smap, n_shards, reg_dim, init_sc, max_sc, &r_sc, &sl_sc);
    auto s_sw = run_mvcc_host<GNO_V92_SIMD_SWAR64>(GNO_V98_MODE_MVCC_EBR_GC_FASTPATH, 256u, 1u, needs_undo, has_crash, smap, n_shards, reg_dim, init_sc, max_sc, &r_sw, &sl_sw);
    auto s_nt = run_mvcc_host<GNO_V92_SIMD_NATIVE>(GNO_V98_MODE_MVCC_EBR_GC_FASTPATH, 256u, 1u, needs_undo, has_crash, smap, n_shards, reg_dim, init_sc, max_sc, &r_nt, &sl_nt);
    auto s_ng = run_mvcc_host<GNO_V92_SIMD_NATIVE>(GNO_V98_MODE_MVCC_NO_GC, 0u, 0u, needs_undo, has_crash, smap, n_shards, reg_dim, init_sc, max_sc, &r_nogc, &sl_nogc);

    if (s_sc.final_vm_digest != s_sw.final_vm_digest ||
        s_sc.final_vm_digest != s_nt.final_vm_digest ||
        s_sc.final_vm_digest != s_ng.final_vm_digest ||
        s_sc.final_kv_hash != s_nt.final_kv_hash ||
        s_sc.tx_commits != s_nt.tx_commits ||
        s_sc.tx_aborts != s_nt.tx_aborts) {{
        fprintf(stderr, "LIVE DIGEST MISMATCH across SIMD/MVCC modes in v9.8!\\n");
        return 1;
    }}
    if (r_sc.size() != r_nt.size() || r_sw.size() != r_nt.size() || r_nogc.size() != r_nt.size()) {{
        fprintf(stderr, "SNAPSHOT READ COUNT MISMATCH!\\n");
        return 2;
    }}
    for (size_t i = 0u; i < r_nt.size(); i++) {{
        if (r_sc[i].present != r_nt[i].present || r_sc[i].val != r_nt[i].val ||
            r_sw[i].present != r_nt[i].present || r_sw[i].val != r_nt[i].val ||
            r_nogc[i].present != r_nt[i].present || r_nogc[i].val != r_nt[i].val) {{
            fprintf(stderr, "SNAPSHOT READ MISMATCH at idx=%zu!\\n", i);
            return 3;
        }}
    }}
    if (sl_nt.slab_overflows != 0ULL) {{
        fprintf(stderr, "SLAB OVERFLOW: %llu\\n", static_cast<unsigned long long>(sl_nt.slab_overflows));
        return 4;
    }}

    printf("HOST_V98 digest=%llu kv=%llu commits=%u aborts=%u snap_reads=%llu peak_nodes=%llu reclaimed=%llu backend=%s\\n",
           static_cast<unsigned long long>(s_nt.final_vm_digest),
           static_cast<unsigned long long>(s_nt.final_kv_hash),
           s_nt.tx_commits,
           s_nt.tx_aborts,
           static_cast<unsigned long long>(sl_nt.snapshot_reads),
           static_cast<unsigned long long>(sl_nt.peak_version_nodes),
           static_cast<unsigned long long>(sl_nt.total_nodes_reclaimed),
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
    """Emits a standalone dual-target verifier exercising MVCC snapshots, TX aborts, crash recovery, and EBR."""
    all_ops: List[FlatInst] = []
    events: List[MvccEvent] = []
    next_ridx = 0

    # Initial 256 keys (written during fastpath before any snapshot)
    for k in range(1, 257):
        all_ops.append((0, 0, 0, 0, k, k * 100, 0))
    all_ops.append((9, 0, 0, 0, 0, 0, 0))  # OP_SNAPSHOT durability checkpoint

    # Pin snapshot 0 before mutations
    events.append((len(all_ops), V98_EV_SNAP_BEGIN, 0, 0, 0))

    # 8 rounds of mutations + TXs (with aborts) + rolling snapshots
    for rd in range(8):
        all_ops.append((6, 0, 0, 0, 0, 0, 0))  # TX_BEGIN
        for j in range(32):
            k = 1 + ((rd * 17 + j) % 256)
            all_ops.append((0, 0, 0, 0, k, (rd + 2) * 1000 + j, 0))
            if j == 15:
                # Mid-TX snapshot & read (must see ZERO dirty writes!)
                sid = 1 + rd
                events.append((len(all_ops), V98_EV_SNAP_BEGIN, sid, 0, 0))
                events.append((len(all_ops), V98_EV_SNAP_READ, sid, next_ridx, k))
                next_ridx += 1
        if rd % 3 == 2:
            all_ops.append((8, 0, 0, 0, 0, 0, 0))  # TX_ABORT
        else:
            all_ops.append((7, 0, 0, 0, 0, 0, 0))  # TX_COMMIT
        # Read at snapshot 0 and at rolling snapshot `1 + rd`, then close `1 + rd`
        for j in range(16):
            k = 1 + ((rd * 17 + j) % 256)
            events.append((len(all_ops), V98_EV_SNAP_READ, 0, next_ridx, k))
            next_ridx += 1
            events.append((len(all_ops), V98_EV_SNAP_READ, 1 + rd, next_ridx, k))
            next_ridx += 1
        events.append((len(all_ops), V98_EV_SNAP_END, 1 + rd, 0, 0))

    # Close snapshot 0 -> triggers full EBR drain
    events.append((len(all_ops), V98_EV_SNAP_END, 0, 0, 0))

    # Post-drain writes (back on fastpath) + crash recover check
    all_ops.append((10, 0, 0, 0, 0, 0, 0))  # CRASH_RECOVER
    events.append((len(all_ops), V98_EV_SNAP_BEGIN, 10, 0, 0))
    for k in range(1, 33):
        events.append((len(all_ops), V98_EV_SNAP_READ, 10, next_ridx, k))
        next_ridx += 1
    events.append((len(all_ops), V98_EV_SNAP_END, 10, 0, 0))

    src = emit_v98_standalone_cu_source(all_ops, events, reg_dim=16, n_shards=4)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(src)


def run_v98_asan_ubsan_check(
    all_ops: Sequence[FlatInst],
    events: Sequence[MvccEvent],
    reg_dim: int = 16,
    n_shards: int = 4,
) -> Dict[str, Any]:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    src = emit_v98_standalone_cu_source(all_ops, events, reg_dim=reg_dim, n_shards=n_shards)
    with tempfile.TemporaryDirectory() as td:
        cpp_path = os.path.join(td, "v98_asan.cpp")
        bin_path = os.path.join(td, "v98_asan_bin")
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
            "pass": run.returncode == 0 and "HOST_V98" in run.stdout,
            "stage": "run",
            "stdout": run.stdout.strip(),
            "stderr": run.stderr.strip(),
        }
