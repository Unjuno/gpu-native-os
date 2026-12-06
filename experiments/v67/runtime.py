"""GPU-Native OS v6.7 Runtime (`GNO-UNI-SHARD-67`): Epoch-Segmented Zero-Scatter Multi-Shard Universal OS Engine."""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import struct
import subprocess
import tempfile
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.v60.oracle_v60 import (
    OP_CRASH_RECOVER,
    OP_SNAPSHOT,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    OpTuple,
    pack_ops,
    splitmix64,
)
from experiments.v61.runtime import _GnoV61ConfigC
from experiments.v66.runtime import HeavyHitterLPTRouter

BARRIER_NONE = 0
BARRIER_SNAP = 1
BARRIER_RECOVER = 2


class _GnoEpoch67C(ctypes.Structure):
    _fields_ = [
        ("shard_ops", ctypes.POINTER(ctypes.c_void_p)),
        ("shard_orig_idx", ctypes.POINTER(ctypes.c_void_p)),
        ("shard_counts", ctypes.POINTER(ctypes.c_uint32)),
        ("barrier_type", ctypes.c_uint32),
        ("barrier_orig_idx", ctypes.c_uint32),
    ]


class _GnoV67ConfigC(ctypes.Structure):
    _fields_ = [
        ("base", _GnoV61ConfigC),
        ("n_workers", ctypes.c_uint32),
        ("has_barriers", ctypes.c_uint32),
        ("has_tx", ctypes.c_uint32),
    ]


class _GnoV67ResultC(ctypes.Structure):
    _fields_ = [
        ("n_workers", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("n_epochs", ctypes.c_uint32),
        ("prefetch_k_used", ctypes.c_uint32),
        ("sampled_unique_pct", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("ns_per_op", ctypes.c_double),
        ("kv_hash", ctypes.c_uint64),
        ("out_xor", ctypes.c_uint64),
        ("ipc_xor", ctypes.c_uint64),
        ("final_uni_hash", ctypes.c_uint64),
    ]


_LIB67_CACHE: Optional[ctypes.CDLL] = None
_BUILD67_DIR: Optional[tempfile.TemporaryDirectory] = None


def _shutdown_v67_pool() -> None:
    if _LIB67_CACHE is not None:
        try:
            _LIB67_CACHE.gno_v67_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v67_pool)


def _load_v67_lib() -> ctypes.CDLL:
    global _LIB67_CACHE, _BUILD67_DIR
    if _LIB67_CACHE is not None:
        return _LIB67_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v67_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v67.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD67_DIR is None:
        _BUILD67_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD67_DIR.name, f"libgno_v67_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v67_run_epochs.argtypes = [
        ctypes.POINTER(_GnoEpoch67C),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV67ConfigC),
        ctypes.POINTER(_GnoV67ResultC),
    ]
    lib.gno_v67_run_epochs.restype = ctypes.c_int
    lib.gno_v67_pool_shutdown.argtypes = []
    lib.gno_v67_pool_shutdown.restype = None
    _LIB67_CACHE = lib
    return lib


def calibrate_asid_lpt_map(train_ops: Sequence[OpTuple], n_shards: int) -> Dict[int, int]:
    """Calibrate deterministic ASID -> shard_id mapping via LPT on a disjoint calibration trace."""
    if n_shards <= 1:
        return {}
    counts = Counter(
        op[1] for op in train_ops if op[0] not in (OP_SNAPSHOT, OP_CRASH_RECOVER)
    )
    loads = [0] * n_shards
    asid_map: Dict[int, int] = {}
    for asid, cnt in counts.most_common():
        best_s = min(range(n_shards), key=lambda s: (loads[s], s))
        asid_map[asid] = best_s
        loads[best_s] += cnt
    return asid_map


def compile_v67_epochs(
    ops: Sequence[OpTuple],
    n_shards: int,
    routing_mode: str = "key_lpt",
    key_router: Optional[HeavyHitterLPTRouter] = None,
    asid_map: Optional[Dict[int, int]] = None,
) -> Dict[str, Any]:
    """Split trace into barrier-delimited epochs and route each epoch into disjoint per-shard rings."""
    has_barriers = False
    has_tx = False
    epochs_out: List[Dict[str, Any]] = []
    cur_ops: List[List[OpTuple]] = [[] for _ in range(n_shards)]
    cur_idx: List[List[int]] = [[] for _ in range(n_shards)]
    shard_totals = [0] * n_shards
    mask = n_shards - 1

    def _flush(b_type: int, b_idx: int) -> None:
        packed_ops = [pack_ops(lst) for lst in cur_ops]
        packed_idx = [struct.pack(f"<{len(lst)}I", *lst) if lst else b"" for lst in cur_idx]
        counts = [len(lst) for lst in cur_ops]
        epochs_out.append({
            "shard_ops": packed_ops,
            "shard_idx": packed_idx,
            "shard_counts": counts,
            "barrier_type": b_type,
            "barrier_orig_idx": b_idx,
        })
        for s in range(n_shards):
            cur_ops[s].clear()
            cur_idx[s].clear()

    hmap = key_router.heavy_map if key_router is not None else {}
    amap = asid_map or {}

    for idx, op in enumerate(ops):
        oc = op[0]
        if oc == OP_SNAPSHOT:
            has_barriers = True
            _flush(BARRIER_SNAP, idx)
            continue
        if oc == OP_CRASH_RECOVER:
            has_barriers = True
            _flush(BARRIER_RECOVER, idx)
            continue
        if oc in (OP_TX_BEGIN, OP_TX_COMMIT, OP_TX_ABORT):
            has_tx = True

        if n_shards == 1:
            sid = 0
        elif routing_mode == "asid_lpt":
            sid = amap.get(op[1], op[1] & mask)
        else:
            k = op[4]
            sid = hmap.get(k)
            if sid is None:
                sid = (splitmix64(k) >> 56) & mask

        cur_ops[sid].append(op)
        cur_idx[sid].append(idx)
        shard_totals[sid] += 1

    if any(cur_ops) or not epochs_out:
        _flush(BARRIER_NONE, 0)

    return {
        "epochs": epochs_out,
        "n_shards": n_shards,
        "has_barriers": has_barriers,
        "has_tx": has_tx,
        "shard_totals": shard_totals,
    }


class GnoV67NativeKernel:
    """Native C11/AVX2/pthread v6.7 Unified 11-Opcode Multi-Shard OS Runtime."""

    def __init__(self) -> None:
        self._lib = _load_v67_lib()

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

        rc = self._lib.gno_v67_run_epochs(
            ep_arr, n_epochs, n_shards, int(est_unique_keys),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v67_run_epochs failed with code {rc}")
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
