"""GPU-Native OS v6.4 Runtime (`GNO-SHARD-64`): Lock-Free Multi-Shard Spatial Partitioning + Persistent Worker Pool."""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

from experiments.v61.runtime import _GnoV61ConfigC, _GnoV61ResultC


class _GnoV64ConfigC(ctypes.Structure):
    _fields_ = [
        ("base", _GnoV61ConfigC),
        ("n_workers", ctypes.c_uint32),
    ]


_LIB64_CACHE: Optional[ctypes.CDLL] = None
_BUILD64_DIR: Optional[tempfile.TemporaryDirectory] = None


def _shutdown_v64_pool() -> None:
    if _LIB64_CACHE is not None:
        try:
            _LIB64_CACHE.gno_v64_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v64_pool)


def _load_v64_lib() -> ctypes.CDLL:
    global _LIB64_CACHE, _BUILD64_DIR
    if _LIB64_CACHE is not None:
        return _LIB64_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v64_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v64.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD64_DIR is None:
        _BUILD64_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD64_DIR.name, f"libgno_v64_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v64_run_trace.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV64ConfigC),
        ctypes.POINTER(_GnoV61ResultC),
    ]
    lib.gno_v64_run_trace.restype = ctypes.c_int
    lib.gno_v64_pool_shutdown.argtypes = []
    lib.gno_v64_pool_shutdown.restype = None
    _LIB64_CACHE = lib
    return lib


class GnoV64NativeKernel:
    """Native C11/AVX2/pthread v6.4 Runtime (`GNO-SHARD-64`)."""

    def __init__(self) -> None:
        self._lib = _load_v64_lib()

    def close(self) -> None:
        pass

    def run_trace(
        self,
        packed_ops: bytes,
        n_ops: int,
        est_unique_keys: int,
        n_workers: int = 2,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = config or {}
        bcfg = _GnoV61ConfigC(
            probe_mode=int(c.get("probe_mode", 2)),
            load_factor_pct=int(c.get("load_factor_pct", 70)),
            promote_thresh=int(c.get("promote_thresh", 16)),
            prefetch_k=int(c.get("prefetch_k", 8)),
            tx_tile=int(c.get("tx_tile", 128)),
            l2_gate_kb=int(c.get("l2_gate_kb", 1024)),
            reuse_thresh_pct=int(c.get("reuse_thresh_pct", 65)),
            table_buckets=int(c.get("table_buckets", 0)),
        )
        cfg = _GnoV64ConfigC(base=bcfg, n_workers=int(n_workers))
        out = _GnoV61ResultC()
        buf = ctypes.create_string_buffer(packed_ops, len(packed_ops))
        rc = self._lib.gno_v64_run_trace(
            1,
            ctypes.cast(buf, ctypes.c_void_p),
            int(n_ops),
            int(est_unique_keys),
            ctypes.byref(cfg),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v64_run_trace failed with code {rc}")
        b = out.base
        return {
            "mode": f"gno_v64_shard_{n_workers}w",
            "n_workers": int(n_workers),
            "n_ops": int(b.n_ops),
            "table_buckets": int(b.table_buckets),
            "prefetch_k_used": int(b.prefetch_k_used),
            "elapsed_us": float(b.elapsed_us),
            "exec_us": float(b.exec_us),
            "ckpt_us": float(b.ckpt_us),
            "recover_us": float(b.recover_us),
            "m_ops_per_sec": float(b.m_ops_per_sec),
            "ns_per_op": float(b.ns_per_op),
            "kv_hash": int(b.kv_hash),
            "ipc_hash": int(b.ipc_hash),
            "out_hash": int(b.out_hash),
            "final_hash": int(b.final_hash),
            "dirty_slots_flushed": int(b.dirty_slots_flushed),
            "last_ckpt_dirty_slots": int(b.last_ckpt_dirty_slots),
            "tombstones_reclaimed": int(b.tombstones_reclaimed),
            "cas_ok": int(b.cas_ok),
            "cas_fail": int(b.cas_fail),
            "tx_commits": int(b.tx_commits),
            "tx_aborts": int(b.tx_aborts),
            "ipc_pushed": int(b.ipc_pushed),
            "ipc_dropped": int(b.ipc_dropped),
            "prefetch_batches": int(b.prefetch_batches),
            "snapshots_taken": int(b.snapshots_taken),
            "recoveries_done": int(b.recoveries_done),
            "sampled_unique_pct": int(out.sampled_unique_pct),
        }
