"""GPU-Native OS v6.5 Runtime (`GNO-ZEROSCATTER-65`): Direct Per-Shard Rings + Associative XOR Digest + Independent Pure-Python XOR Oracle."""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import struct
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.v60.oracle_v60 import (
    MASK64,
    OP_ADD,
    OP_CAS,
    OP_DEL,
    OP_GET,
    OP_PUT,
    OpTuple,
    pack_ops,
    rotl64,
    splitmix64,
)
from experiments.v61.runtime import _GnoV61ConfigC


class _GnoV65ConfigC(ctypes.Structure):
    _fields_ = [
        ("base", _GnoV61ConfigC),
        ("n_workers", ctypes.c_uint32),
    ]


class _GnoV65ResultC(ctypes.Structure):
    _fields_ = [
        ("n_workers", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("prefetch_k_used", ctypes.c_uint32),
        ("sampled_unique_pct", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("ns_per_op", ctypes.c_double),
        ("kv_hash", ctypes.c_uint64),
        ("out_xor", ctypes.c_uint64),
        ("final_xor_hash", ctypes.c_uint64),
    ]


_LIB65_CACHE: Optional[ctypes.CDLL] = None
_BUILD65_DIR: Optional[tempfile.TemporaryDirectory] = None


def _shutdown_v65_pool() -> None:
    if _LIB65_CACHE is not None:
        try:
            _LIB65_CACHE.gno_v65_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v65_pool)


def _load_v65_lib() -> ctypes.CDLL:
    global _LIB65_CACHE, _BUILD65_DIR
    if _LIB65_CACHE is not None:
        return _LIB65_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v65_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v65.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD65_DIR is None:
        _BUILD65_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD65_DIR.name, f"libgno_v65_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v65_run_presharded.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV65ConfigC),
        ctypes.POINTER(_GnoV65ResultC),
    ]
    lib.gno_v65_run_presharded.restype = ctypes.c_int
    lib.gno_v65_pool_shutdown.argtypes = []
    lib.gno_v65_pool_shutdown.restype = None
    _LIB65_CACHE = lib
    return lib


def eval_v65_xor_oracle(ops: Sequence[OpTuple]) -> Dict[str, int]:
    """Independent Pure-Python oracle computing exact (kv_hash, out_xor, final_xor_hash) for pure-KV traces."""
    kv: Dict[int, int] = {}
    out_xor = 0
    for idx, (opcode, _asid, _flags, _tx_id, key, val, aux) in enumerate(ops):
        st = 0
        rv = 0
        val &= MASK64
        aux &= MASK64
        if opcode == OP_PUT:
            kv[key] = val
            st, rv = 1, 0
        elif opcode == OP_GET:
            if key in kv:
                st, rv = 1, kv[key]
        elif opcode == OP_ADD:
            nv = (kv.get(key, 0) + val) & MASK64
            kv[key] = nv
            st, rv = 1, nv
        elif opcode == OP_CAS:
            if key in kv and kv[key] == aux:
                kv[key] = val
                st, rv = 1, aux
            else:
                st, rv = 0, kv.get(key, 0)
        elif opcode == OP_DEL:
            if key in kv:
                del kv[key]
                st, rv = 1, 1
        out_xor ^= splitmix64(((idx << 8) | st) & MASK64) ^ rotl64(rv, 13)

    kv_hash = 0
    for k, v in kv.items():
        kv_hash ^= splitmix64(k ^ rotl64(v, 17))
    final_xor_hash = splitmix64(kv_hash ^ rotl64(out_xor, 29))
    return {"kv_hash": kv_hash, "out_xor": out_xor, "final_xor_hash": final_xor_hash}


def preshard_ops(ops: Sequence[OpTuple], n_shards: int) -> Tuple[List[bytes], List[bytes], List[int]]:
    """Pre-routes ops into disjoint per-shard submission rings (producer-side enqueue, zero runtime scatter)."""
    mask = n_shards - 1
    per_ops: List[List[OpTuple]] = [[] for _ in range(n_shards)]
    per_idx: List[List[int]] = [[] for _ in range(n_shards)]
    for idx, op in enumerate(ops):
        sid = (splitmix64(op[4]) >> 56) & mask
        per_ops[sid].append(op)
        per_idx[sid].append(idx)
    packed_ops = [pack_ops(lst) for lst in per_ops]
    packed_idx = [struct.pack(f"<{len(lst)}I", *lst) if lst else b"" for lst in per_idx]
    counts = [len(lst) for lst in per_ops]
    return packed_ops, packed_idx, counts


class GnoV65NativeKernel:
    """Native C11/AVX2/pthread v6.5 Runtime (`GNO-ZEROSCATTER-65`)."""

    def __init__(self) -> None:
        self._lib = _load_v65_lib()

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
        cfg = _GnoV65ConfigC(base=bcfg, n_workers=n_shards)
        out = _GnoV65ResultC()

        op_bufs = [ctypes.create_string_buffer(b, max(len(b), 1)) for b in shard_ops_bytes]
        idx_bufs = [ctypes.create_string_buffer(b, max(len(b), 1)) for b in shard_idx_bytes]
        op_ptrs = (ctypes.c_void_p * n_shards)(*(ctypes.cast(b, ctypes.c_void_p) for b in op_bufs))
        idx_ptrs = (ctypes.c_void_p * n_shards)(*(ctypes.cast(b, ctypes.c_void_p) for b in idx_bufs))
        cnt_arr = (ctypes.c_uint32 * n_shards)(*(int(x) for x in shard_counts))

        rc = self._lib.gno_v65_run_presharded(
            op_ptrs, idx_ptrs, cnt_arr, n_shards, int(est_unique_keys),
            ctypes.byref(cfg), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v65_run_presharded failed with code {rc}")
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
