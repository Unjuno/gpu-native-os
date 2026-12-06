"""GPU-Native OS v6.1 Runtime (`GNO-ADAPT-L1`): Slot-0 Fast-Path, Deferred 4-Bit Dirty-List, and Online Locality-Gated Prefetch."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

from experiments.v60.runtime import _GnoV60ResultC


class _GnoV61ConfigC(ctypes.Structure):
    _fields_ = [
        ("probe_mode", ctypes.c_uint32),
        ("load_factor_pct", ctypes.c_uint32),
        ("promote_thresh", ctypes.c_uint32),
        ("prefetch_k", ctypes.c_uint32),
        ("tx_tile", ctypes.c_uint32),
        ("l2_gate_kb", ctypes.c_uint32),
        ("reuse_thresh_pct", ctypes.c_uint32),
        ("table_buckets", ctypes.c_uint32),
    ]


class _GnoV61ResultC(ctypes.Structure):
    _fields_ = [
        ("base", _GnoV60ResultC),
        ("sampled_unique_pct", ctypes.c_uint32),
        ("slot0_fast_hits", ctypes.c_uint32),
        ("dirty_list_peak", ctypes.c_uint32),
    ]


_LIB61_CACHE: Optional[ctypes.CDLL] = None
_BUILD61_DIR: Optional[tempfile.TemporaryDirectory] = None


def _load_v61_lib() -> ctypes.CDLL:
    global _LIB61_CACHE, _BUILD61_DIR
    if _LIB61_CACHE is not None:
        return _LIB61_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v61_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v61.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD61_DIR is None:
        _BUILD61_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD61_DIR.name, f"libgno_v61_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v61_run_trace.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV61ConfigC),
        ctypes.POINTER(_GnoV61ResultC),
    ]
    lib.gno_v61_run_trace.restype = ctypes.c_int
    _LIB61_CACHE = lib
    return lib


class GnoV61NativeKernel:
    """Native C11/AVX2 v6.1 Runtime (`GNO-ADAPT-L1`)."""

    def __init__(self) -> None:
        self._lib = _load_v61_lib()

    def close(self) -> None:
        pass

    def run_trace(
        self,
        packed_ops: bytes,
        n_ops: int,
        est_unique_keys: int,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        c = config or {}
        cfg = _GnoV61ConfigC(
            probe_mode=int(c.get("probe_mode", 2)),
            load_factor_pct=int(c.get("load_factor_pct", 70)),
            promote_thresh=int(c.get("promote_thresh", 16)),
            prefetch_k=int(c.get("prefetch_k", 8)),
            tx_tile=int(c.get("tx_tile", 128)),
            l2_gate_kb=int(c.get("l2_gate_kb", 1024)),
            reuse_thresh_pct=int(c.get("reuse_thresh_pct", 65)),
            table_buckets=int(c.get("table_buckets", 0)),
        )
        out = _GnoV61ResultC()
        buf = ctypes.create_string_buffer(packed_ops, len(packed_ops))
        rc = self._lib.gno_v61_run_trace(
            1,
            ctypes.cast(buf, ctypes.c_void_p),
            int(n_ops),
            int(est_unique_keys),
            ctypes.byref(cfg),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v61_run_trace failed with code {rc}")
        b = out.base
        return {
            "mode": "gno_v61_adapt_l1",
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
            "hazard_reprobes": int(b.hazard_reprobes),
            "prefetch_batches": int(b.prefetch_batches),
            "snapshots_taken": int(b.snapshots_taken),
            "recoveries_done": int(b.recoveries_done),
            "overflow_probes": int(b.overflow_probes),
            "sampled_unique_pct": int(out.sampled_unique_pct),
            "slot0_fast_hits": int(out.slot0_fast_hits),
            "dirty_list_peak": int(out.dirty_list_peak),
        }
