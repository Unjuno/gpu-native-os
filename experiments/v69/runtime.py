"""GPU-Native OS v6.9 Runtime (`GNO-DRIFT-REBAL-69`): Online Space-Saving Top-H Sketch + O(|Delta H|) Bit-Exact Key Migration."""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import random
import struct
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.v60.oracle_v60 import (
    OP_ADD,
    OP_GET,
    OP_PUT,
    OpTuple,
    pack_ops,
    splitmix64,
)
from experiments.v61.runtime import _GnoV61ConfigC


class _GnoMigEntry69C(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_uint64),
        ("src_shard", ctypes.c_uint32),
        ("dst_shard", ctypes.c_uint32),
    ]


class _GnoMigEpoch69C(ctypes.Structure):
    _fields_ = [
        ("shard_ops", ctypes.POINTER(ctypes.c_void_p)),
        ("shard_orig_idx", ctypes.POINTER(ctypes.c_void_p)),
        ("shard_counts", ctypes.POINTER(ctypes.c_uint32)),
        ("migrations", ctypes.POINTER(_GnoMigEntry69C)),
        ("n_migrations", ctypes.c_uint32),
    ]


class _GnoV69ResultC(ctypes.Structure):
    _fields_ = [
        ("n_workers", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("n_epochs", ctypes.c_uint32),
        ("total_migrations", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("migration_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("ns_per_op", ctypes.c_double),
        ("kv_hash", ctypes.c_uint64),
        ("out_xor", ctypes.c_uint64),
        ("final_uni_hash", ctypes.c_uint64),
    ]


_LIB69_CACHE: Optional[ctypes.CDLL] = None
_BUILD69_DIR: Optional[tempfile.TemporaryDirectory] = None


def _shutdown_v69_pool() -> None:
    if _LIB69_CACHE is not None:
        try:
            _LIB69_CACHE.gno_v69_pool_shutdown()
        except Exception:
            pass


atexit.register(_shutdown_v69_pool)


def _load_v69_lib() -> ctypes.CDLL:
    global _LIB69_CACHE, _BUILD69_DIR
    if _LIB69_CACHE is not None:
        return _LIB69_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v69_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v69.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD69_DIR is None:
        _BUILD69_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD69_DIR.name, f"libgno_v69_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v69_run_mig_epochs.argtypes = [
        ctypes.POINTER(_GnoMigEpoch69C),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV61ConfigC),
        ctypes.POINTER(_GnoV69ResultC),
    ]
    lib.gno_v69_run_mig_epochs.restype = ctypes.c_int
    lib.gno_v69_pool_shutdown.argtypes = []
    lib.gno_v69_pool_shutdown.restype = None
    _LIB69_CACHE = lib
    return lib


class SpaceSavingSketch:
    """Bounded-memory O(H) Space-Saving Heavy-Hitter detector (Metwally et al.)."""

    def __init__(self, capacity: int = 32) -> None:
        self.capacity = capacity
        self.counts: Dict[int, int] = {}

    def observe(self, key: int) -> None:
        if key in self.counts:
            self.counts[key] += 1
        elif len(self.counts) < self.capacity:
            self.counts[key] = 1
        else:
            min_k = min(self.counts, key=lambda k: self.counts[k])
            min_v = self.counts.pop(min_k)
            self.counts[key] = min_v + 1

    def top_k(self, k: int = 32) -> List[Tuple[int, int]]:
        return sorted(self.counts.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


def generate_drift_skew_trace(
    n_ops: int = 184_320,
    n_phases: int = 4,
    seed: int = 9001,
) -> Tuple[List[OpTuple], bytes, int]:
    """Generates a non-stationary 4-phase concept-drift workload where Zipfian hot keys shift abruptly
    each phase AND adversarially collide onto a single hash shard under static `splitmix64(key) >> 56`."""
    rng = random.Random(seed)
    phase_len = n_ops // n_phases
    ops: List[OpTuple] = []

    phase_hot_keys: List[List[int]] = []
    for p in range(n_phases):
        target_shard = p % 2
        base = (p + 1) * 100_000
        hot: List[int] = []
        cand = base + 1
        while len(hot) < 32:
            if ((splitmix64(cand) >> 56) & 1) == target_shard:
                hot.append(cand)
            cand += 1
        phase_hot_keys.append(hot)

    weights = [1.0 / ((i + 1) ** 1.15) for i in range(32)]
    w_sum = sum(weights)
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / w_sum
        cdf.append(acc)

    for p in range(n_phases):
        hot = phase_hot_keys[p]
        cold_base = (p + 1) * 100_000 + 2000
        p_ops = phase_len if p < n_phases - 1 else (n_ops - len(ops))
        for j in range(p_ops):
            r = rng.random()
            if r < 0.85:
                u = rng.random()
                k = hot[-1]
                for idx_w, cw in enumerate(cdf):
                    if u <= cw:
                        k = hot[idx_w]
                        break
            else:
                k = cold_base + (rng.randrange(512))
            roll = rng.randrange(10)
            if roll < 5:
                ops.append((OP_PUT, 0, 0, 0, k, (p * 1000000 + j + 1), 0))
            elif roll < 8:
                ops.append((OP_ADD, 0, 0, 0, k, 3, 0))
            else:
                ops.append((OP_GET, 0, 0, 0, k, 0, 0))

    return ops, pack_ops(ops), 4096


def compile_v69_adaptive_epochs(
    ops: Sequence[OpTuple],
    n_shards: int,
    epoch_size: int = 46_080,
    probe_window: int = 1_024,
    top_h: int = 32,
    adaptive: bool = True,
) -> Dict[str, Any]:
    """Splits a non-stationary stream into epochs. When `adaptive=True`, runs an online Space-Saving
    sketch on the first `probe_window` ops of each epoch, computes a balanced LPT table, and emits
    exact O(|Delta H|) migration entries for any key whose shard ownership changed."""
    mask = n_shards - 1
    current_map: Dict[int, int] = {}
    epochs_out: List[Dict[str, Any]] = []
    phase_imbalances: List[float] = []
    total_planned_migs = 0

    def _owner(k: int, mp: Dict[int, int]) -> int:
        s = mp.get(k)
        if s is not None:
            return s
        return (splitmix64(k) >> 56) & mask

    n = len(ops)
    for start in range(0, n, epoch_size):
        end = min(start + epoch_size, n)
        ep_slice = ops[start:end]
        migrations: List[Tuple[int, int, int]] = []

        if adaptive and n_shards > 1:
            sk = SpaceSavingSketch(capacity=top_h)
            for op in ep_slice[:probe_window]:
                sk.observe(op[4])
            heavy = [(k, cnt) for k, cnt in sk.top_k(top_h) if cnt >= max(2, int(probe_window * 0.005))]
            loads = [0] * n_shards
            new_map: Dict[int, int] = {}
            for k, cnt in heavy:
                best_s = min(range(n_shards), key=lambda s: (loads[s], s))
                new_map[k] = best_s
                loads[best_s] += cnt

            all_special = set(current_map.keys()) | set(new_map.keys())
            for k in sorted(all_special):
                old_s = _owner(k, current_map)
                new_s = _owner(k, new_map)
                if old_s != new_s:
                    migrations.append((k, old_s, new_s))
            current_map = new_map
            total_planned_migs += len(migrations)

        per_ops: List[List[OpTuple]] = [[] for _ in range(n_shards)]
        per_idx: List[List[int]] = [[] for _ in range(n_shards)]
        for local_i, op in enumerate(ep_slice):
            sid = 0 if n_shards == 1 else _owner(op[4], current_map)
            per_ops[sid].append(op)
            per_idx[sid].append(start + local_i)

        counts = [len(lst) for lst in per_ops]
        phase_imbalances.append(round(max(counts) / max(sum(counts), 1), 4))
        epochs_out.append({
            "shard_ops": [pack_ops(lst) for lst in per_ops],
            "shard_idx": [struct.pack(f"<{len(lst)}I", *lst) if lst else b"" for lst in per_idx],
            "shard_counts": counts,
            "migrations": migrations,
        })

    return {
        "epochs": epochs_out,
        "n_shards": n_shards,
        "phase_imbalances": phase_imbalances,
        "total_planned_migs": total_planned_migs,
    }


class GnoV69NativeKernel:
    """Native C11/AVX2/pthread v6.9 Online Drift-Rebalancing Kernel."""

    def __init__(self) -> None:
        self._lib = _load_v69_lib()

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
            prefetch_k=int(c.get("prefetch_k", 1)),
            tx_tile=int(c.get("tx_tile", 128)),
            l2_gate_kb=int(c.get("l2_gate_kb", 1024)),
            reuse_thresh_pct=int(c.get("reuse_thresh_pct", 65)),
            table_buckets=int(c.get("table_buckets", 0)),
        )
        out = _GnoV69ResultC()

        keepalive: List[Any] = []
        ep_arr = (_GnoMigEpoch69C * n_epochs)()
        for i, ep in enumerate(epochs):
            op_bufs = [ctypes.create_string_buffer(b, max(len(b), 1)) for b in ep["shard_ops"]]
            idx_bufs = [ctypes.create_string_buffer(b, max(len(b), 1)) for b in ep["shard_idx"]]
            op_ptrs = (ctypes.c_void_p * n_shards)(*(ctypes.cast(b, ctypes.c_void_p) for b in op_bufs))
            idx_ptrs = (ctypes.c_void_p * n_shards)(*(ctypes.cast(b, ctypes.c_void_p) for b in idx_bufs))
            cnt_arr = (ctypes.c_uint32 * n_shards)(*(int(x) for x in ep["shard_counts"]))
            migs = ep["migrations"]
            if migs:
                mig_arr = (_GnoMigEntry69C * len(migs))(*(_GnoMigEntry69C(k, s, d) for (k, s, d) in migs))
                keepalive.append(mig_arr)
                mig_ptr = mig_arr
            else:
                mig_ptr = None
            keepalive.extend([op_bufs, idx_bufs, op_ptrs, idx_ptrs, cnt_arr])
            ep_arr[i] = _GnoMigEpoch69C(
                shard_ops=op_ptrs,
                shard_orig_idx=idx_ptrs,
                shard_counts=cnt_arr,
                migrations=mig_ptr,
                n_migrations=len(migs),
            )

        rc = self._lib.gno_v69_run_mig_epochs(
            ep_arr, n_epochs, n_shards, int(est_unique_keys),
            ctypes.byref(bcfg), ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v69_run_mig_epochs failed with code {rc}")
        return {
            "n_workers": int(out.n_workers),
            "n_ops": int(out.n_ops),
            "n_epochs": int(out.n_epochs),
            "total_migrations": int(out.total_migrations),
            "elapsed_us": float(out.elapsed_us),
            "migration_us": float(out.migration_us),
            "m_ops_per_sec": float(out.m_ops_per_sec),
            "ns_per_op": float(out.ns_per_op),
            "kv_hash": int(out.kv_hash),
            "out_xor": int(out.out_xor),
            "final_uni_hash": int(out.final_uni_hash),
        }
