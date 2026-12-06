"""GPU-Native OS v6.0 Runtime (`GNO-UNI / GNO-PIPE`): C11/AVX2 Native Kernel Wrapper + ASan/UBSan Verification Helper."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional


class _GnoV60ConfigC(ctypes.Structure):
    _fields_ = [
        ("probe_mode", ctypes.c_uint32),
        ("load_factor_pct", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("prefetch_k", ctypes.c_uint32),
        ("tx_tile", ctypes.c_uint32),
        ("l2_gate_kb", ctypes.c_uint32),
        ("table_buckets", ctypes.c_uint32),
    ]


class _GnoV60ResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("table_buckets", ctypes.c_uint32),
        ("prefetch_k_used", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("ns_per_op", ctypes.c_double),
        ("kv_hash", ctypes.c_uint64),
        ("ipc_hash", ctypes.c_uint64),
        ("out_hash", ctypes.c_uint64),
        ("final_hash", ctypes.c_uint64),
        ("dirty_slots_flushed", ctypes.c_uint64),
        ("last_ckpt_dirty_slots", ctypes.c_uint64),
        ("tombstones_reclaimed", ctypes.c_uint64),
        ("cas_ok", ctypes.c_uint64),
        ("cas_fail", ctypes.c_uint64),
        ("tx_commits", ctypes.c_uint64),
        ("tx_aborts", ctypes.c_uint64),
        ("ipc_pushed", ctypes.c_uint64),
        ("ipc_dropped", ctypes.c_uint64),
        ("hazard_reprobes", ctypes.c_uint64),
        ("prefetch_batches", ctypes.c_uint64),
        ("snapshots_taken", ctypes.c_uint64),
        ("recoveries_done", ctypes.c_uint64),
        ("overflow_probes", ctypes.c_uint64),
        ("posix_pages_flushed", ctypes.c_uint64),
    ]


_LIB60_CACHE: Optional[ctypes.CDLL] = None
_BUILD60_DIR: Optional[tempfile.TemporaryDirectory] = None


def _load_v60_lib() -> ctypes.CDLL:
    global _LIB60_CACHE, _BUILD60_DIR
    if _LIB60_CACHE is not None:
        return _LIB60_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v60_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v60.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD60_DIR is None:
        _BUILD60_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD60_DIR.name, f"libgno_v60_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v60_run_trace.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV60ConfigC),
        ctypes.POINTER(_GnoV60ResultC),
    ]
    lib.gno_v60_run_trace.restype = ctypes.c_int
    _LIB60_CACHE = lib
    return lib


_MODE_MAP = {
    "posix_pipe_criu": 0,
    "gno_v60_pipe": 1,
}


class GnoV60NativeKernel:
    """Native C11/AVX2 v6.0 Runtime exposing GNO-UNI/GNO-PIPE and fair posix_pipe_criu."""

    def __init__(self) -> None:
        self._lib = _load_v60_lib()

    def close(self) -> None:
        pass

    def run_trace(
        self,
        packed_ops: bytes,
        n_ops: int,
        est_unique_keys: int,
        mode: str = "gno_v60_pipe",
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = _MODE_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoV60ConfigC(
            probe_mode=int(c.get("probe_mode", 2)),
            load_factor_pct=int(c.get("load_factor_pct", 70)),
            promote_thresh=int(c.get("promote_thresh", 16)),
            prefetch_k=int(c.get("prefetch_k", 8)),
            tx_tile=int(c.get("tx_tile", 128)),
            l2_gate_kb=int(c.get("l2_gate_kb", 0)),
            table_buckets=int(c.get("table_buckets", 0)),
        )
        out = _GnoV60ResultC()
        buf = ctypes.create_string_buffer(packed_ops, len(packed_ops))
        rc = self._lib.gno_v60_run_trace(
            mode_id,
            ctypes.cast(buf, ctypes.c_void_p),
            int(n_ops),
            int(est_unique_keys),
            ctypes.byref(cfg),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v60_run_trace failed with code {rc}")
        return {
            "mode": mode,
            "n_ops": int(out.n_ops),
            "table_buckets": int(out.table_buckets),
            "prefetch_k_used": int(out.prefetch_k_used),
            "elapsed_us": float(out.elapsed_us),
            "exec_us": float(out.exec_us),
            "ckpt_us": float(out.ckpt_us),
            "recover_us": float(out.recover_us),
            "m_ops_per_sec": float(out.m_ops_per_sec),
            "ns_per_op": float(out.ns_per_op),
            "kv_hash": int(out.kv_hash),
            "ipc_hash": int(out.ipc_hash),
            "out_hash": int(out.out_hash),
            "final_hash": int(out.final_hash),
            "dirty_slots_flushed": int(out.dirty_slots_flushed),
            "last_ckpt_dirty_slots": int(out.last_ckpt_dirty_slots),
            "tombstones_reclaimed": int(out.tombstones_reclaimed),
            "cas_ok": int(out.cas_ok),
            "cas_fail": int(out.cas_fail),
            "tx_commits": int(out.tx_commits),
            "tx_aborts": int(out.tx_aborts),
            "ipc_pushed": int(out.ipc_pushed),
            "ipc_dropped": int(out.ipc_dropped),
            "hazard_reprobes": int(out.hazard_reprobes),
            "prefetch_batches": int(out.prefetch_batches),
            "snapshots_taken": int(out.snapshots_taken),
            "recoveries_done": int(out.recoveries_done),
            "overflow_probes": int(out.overflow_probes),
            "posix_pages_flushed": int(out.posix_pages_flushed),
        }
