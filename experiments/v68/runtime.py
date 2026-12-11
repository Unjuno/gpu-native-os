"""GPU-Native OS v6.8 Runtime (`GNO-ZERO-BARRIER-68`): Zero-Barrier Asynchronous Per-Shard Epoch Streams."""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

from experiments.v61.runtime import _GnoV61ConfigC
from experiments.v67.runtime import _GnoEpoch67C, _GnoV67ConfigC, _GnoV67ResultC

_LIB68_CACHE: Optional[ctypes.CDLL] = None
_BUILD68_DIR: Optional[tempfile.TemporaryDirectory] = None


def _shutdown_v68_pool() -> None:
    if _LIB68_CACHE is not None:
        try:
            _LIB68_CACHE.gno_v68_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v68_pool)


def _load_v68_lib() -> ctypes.CDLL:
    global _LIB68_CACHE, _BUILD68_DIR
    if _LIB68_CACHE is not None:
        return _LIB68_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v68_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v68.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD68_DIR is None:
        _BUILD68_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD68_DIR.name, f"libgno_v68_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v68_run_epochs_async.argtypes = [
        ctypes.POINTER(_GnoEpoch67C),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV67ConfigC),
        ctypes.POINTER(_GnoV67ResultC),
    ]
    lib.gno_v68_run_epochs_async.restype = ctypes.c_int
    lib.gno_v68_pool_shutdown.argtypes = []
    lib.gno_v68_pool_shutdown.restype = None
    _LIB68_CACHE = lib
    return lib


class GnoV68NativeKernel:
    """Native C11/AVX2/pthread v6.8 Zero-Barrier Asynchronous Epoch OS Runtime."""

    def __init__(self) -> None:
        self._lib = _load_v68_lib()

    def close(self) -> None:
        pass

    def run_compiled(
        self,
        compiled: Dict[str, Any],
        est_unique_keys: int,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        n_shards = int(compiled["n_shards"])
        epochs = compiled["epochs"]
        n_epochs = len(epochs)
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
        cfg = _GnoV67ConfigC(
            base=bcfg,
            n_workers=n_shards,
            has_barriers=1 if compiled["has_barriers"] else 0,
            has_tx=1 if compiled["has_tx"] else 0,
        )
        out = _GnoV67ResultC()

        keepalive: List[Any] = []
        ep_arr = (_GnoEpoch67C * n_epochs)()
        for i, ep in enumerate(epochs):
            op_bufs = [ctypes.create_string_buffer(b, max(len(b), 1)) for b in ep["shard_ops"]]
            idx_bufs = [ctypes.create_string_buffer(b, max(len(b), 1)) for b in ep["shard_idx"]]
            op_ptrs = (ctypes.c_void_p * n_shards)(*(ctypes.cast(b, ctypes.c_void_p) for b in op_bufs))
            idx_ptrs = (ctypes.c_void_p * n_shards)(*(ctypes.cast(b, ctypes.c_void_p) for b in idx_bufs))
            cnt_arr = (ctypes.c_uint32 * n_shards)(*(int(x) for x in ep["shard_counts"]))
            keepalive.extend([op_bufs, idx_bufs, op_ptrs, idx_ptrs, cnt_arr])
            ep_arr[i] = _GnoEpoch67C(
                shard_ops=op_ptrs,
                shard_orig_idx=idx_ptrs,
                shard_counts=cnt_arr,
                barrier_type=int(ep["barrier_type"]),
                barrier_orig_idx=int(ep["barrier_orig_idx"]),
            )

        rc = self._lib.gno_v68_run_epochs_async(
            ep_arr, n_epochs, n_shards, int(est_unique_keys),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v68_run_epochs_async failed with code {rc}")
        return {
            "n_workers": int(out.n_workers),
            "n_ops": int(out.n_ops),
            "n_epochs": int(out.n_epochs),
            "prefetch_k_used": int(out.prefetch_k_used),
            "sampled_unique_pct": int(out.sampled_unique_pct),
            "elapsed_us": float(out.elapsed_us),
            "ckpt_us": float(out.ckpt_us),
            "recover_us": float(out.recover_us),
            "m_ops_per_sec": float(out.m_ops_per_sec),
            "ns_per_op": float(out.ns_per_op),
            "kv_hash": int(out.kv_hash),
            "out_xor": int(out.out_xor),
            "ipc_xor": int(out.ipc_xor),
            "final_uni_hash": int(out.final_uni_hash),
        }
