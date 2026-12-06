"""GPU-Native OS v6.6 Runtime (`GNO-HEAVY-LPT-66`): Disjoint Heavy-Hitter LPT Shard Placement + O(K_dirty) KV-Hash."""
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

from experiments.v60.oracle_v60 import OpTuple, pack_ops, splitmix64
from experiments.v61.runtime import _GnoV61ConfigC
from experiments.v65.runtime import _GnoV65ResultC


class _GnoV66ConfigC(ctypes.Structure):
    _fields_ = [
        ("base", _GnoV61ConfigC),
        ("n_workers", ctypes.c_uint32),
        ("spin_iters", ctypes.c_uint32),
    ]


_LIB66_CACHE: Optional[ctypes.CDLL] = None
_BUILD66_DIR: Optional[tempfile.TemporaryDirectory] = None


def _shutdown_v66_pool() -> None:
    if _LIB66_CACHE is not None:
        try:
            _LIB66_CACHE.gno_v66_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v66_pool)


def _load_v66_lib() -> ctypes.CDLL:
    global _LIB66_CACHE, _BUILD66_DIR
    if _LIB66_CACHE is not None:
        return _LIB66_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v66_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v66.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD66_DIR is None:
        _BUILD66_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD66_DIR.name, f"libgno_v66_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v66_run_presharded.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV66ConfigC),
        ctypes.POINTER(_GnoV65ResultC),
    ]
    lib.gno_v66_run_presharded.restype = ctypes.c_int
    lib.gno_v66_pool_shutdown.argtypes = []
    lib.gno_v66_pool_shutdown.restype = None
    _LIB66_CACHE = lib
    return lib


class HeavyHitterLPTRouter:
    """Deterministic single-owner shard router using LPT bin-packing for top-H heavy keys.

    Every key maps to a unique shard ID in `[0, n_shards)` (heavy keys via LPT table,
    all remaining keys via `(splitmix64(key) >> 56) & (n_shards - 1)`), preserving
    zero-lock disjoint ownership and 0/N bit-exactness with the sequential oracle.
    """

    def __init__(self, n_shards: int, heavy_map: Dict[int, int]) -> None:
        self.n_shards = n_shards
        self.mask = n_shards - 1
        self.heavy_map = dict(heavy_map)

    def route(self, key: int) -> int:
        sid = self.heavy_map.get(key)
        if sid is not None:
            return sid
        return (splitmix64(key) >> 56) & self.mask


def calibrate_heavy_hitter_router(
    train_ops: Sequence[OpTuple],
    n_shards: int,
    top_h: int = 32,
    min_heavy_share: float = 0.005,
) -> HeavyHitterLPTRouter:
    """Calibrate an LPT heavy-hitter shard table strictly from a disjoint calibration trace."""
    if n_shards <= 1 or not train_ops:
        return HeavyHitterLPTRouter(n_shards, {})

    counts = Counter(op[4] for op in train_ops)
    total = len(train_ops)
    min_cnt = max(2, int(total * min_heavy_share))
    heavy_items = [(k, cnt) for k, cnt in counts.most_common(top_h) if cnt >= min_cnt]

    loads = [0] * n_shards
    heavy_map: Dict[int, int] = {}
    for k, cnt in heavy_items:
        best_s = min(range(n_shards), key=lambda s: (loads[s], s))
        heavy_map[k] = best_s
        loads[best_s] += cnt

    return HeavyHitterLPTRouter(n_shards, heavy_map)


def preshard_ops_lpt(
    ops: Sequence[OpTuple],
    router: HeavyHitterLPTRouter,
) -> Tuple[List[bytes], List[bytes], List[int]]:
    """Route ops into disjoint per-shard submission rings using a HeavyHitterLPTRouter."""
    n_shards = router.n_shards
    per_ops: List[List[OpTuple]] = [[] for _ in range(n_shards)]
    per_idx: List[List[int]] = [[] for _ in range(n_shards)]
    hmap = router.heavy_map
    mask = router.mask
    for idx, op in enumerate(ops):
        k = op[4]
        sid = hmap.get(k)
        if sid is None:
            sid = (splitmix64(k) >> 56) & mask
        per_ops[sid].append(op)
        per_idx[sid].append(idx)
    packed_ops = [pack_ops(lst) for lst in per_ops]
    packed_idx = [struct.pack(f"<{len(lst)}I", *lst) if lst else b"" for lst in per_idx]
    counts = [len(lst) for lst in per_ops]
    return packed_ops, packed_idx, counts


class GnoV66NativeKernel:
    """Native C11/AVX2/pthread v6.6 Runtime (`GNO-HEAVY-LPT-66`)."""

    def __init__(self) -> None:
        self._lib = _load_v66_lib()

    def close(self) -> None:
        pass

    def run_presharded(
        self,
        shard_ops_bytes: Sequence[bytes],
        shard_idx_bytes: Sequence[bytes],
        shard_counts: Sequence[int],
        est_unique_keys: int,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        n_shards = len(shard_counts)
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
        cfg = _GnoV66ConfigC(
            base=bcfg,
            n_workers=n_shards,
            spin_iters=int(c.get("spin_iters", 4000)),
        )
        out = _GnoV65ResultC()

        op_bufs = [ctypes.create_string_buffer(b, max(len(b), 1)) for b in shard_ops_bytes]
        idx_bufs = [ctypes.create_string_buffer(b, max(len(b), 1)) for b in shard_idx_bytes]
        op_ptrs = (ctypes.c_void_p * n_shards)(*(ctypes.cast(b, ctypes.c_void_p) for b in op_bufs))
        idx_ptrs = (ctypes.c_void_p * n_shards)(*(ctypes.cast(b, ctypes.c_void_p) for b in idx_bufs))
        cnt_arr = (ctypes.c_uint32 * n_shards)(*(int(x) for x in shard_counts))

        rc = self._lib.gno_v66_run_presharded(
            op_ptrs, idx_ptrs, cnt_arr, n_shards, int(est_unique_keys),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v66_run_presharded failed with code {rc}")
        return {
            "n_workers": int(out.n_workers),
            "n_ops": int(out.n_ops),
            "prefetch_k_used": int(out.prefetch_k_used),
            "sampled_unique_pct": int(out.sampled_unique_pct),
            "elapsed_us": float(out.elapsed_us),
            "m_ops_per_sec": float(out.m_ops_per_sec),
            "ns_per_op": float(out.ns_per_op),
            "kv_hash": int(out.kv_hash),
            "out_xor": int(out.out_xor),
            "final_xor_hash": int(out.final_xor_hash),
        }
