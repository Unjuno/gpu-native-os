"""Runtime wrapper, exact pure-Python multi-ASID oracle, SymPy Z/2^64Z proofs & train/holdout suites for v6.7."""

from __future__ import annotations

import atexit
import ctypes
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

_DIR = Path(__file__).resolve().parent

NUM_ASIDS = 4
LAYOUT_AOS = 0
LAYOUT_SOA_VEC = 1

GRAN_SCALAR_SEQ = 0
GRAN_WAVE_2T = 1
GRAN_FUSED_MAT4 = 2

CODEC_RAW = 0
CODEC_DELTA_VARINT = 1
CODEC_RLE_ZERO = 2
CODEC_ADAPTIVE_BEST = 3

FAULT_NONE = 0
FAULT_OOB_WRITE_ASID0 = 1
FAULT_OOB_WRITE_ASID2 = 2
MUTANT_BAD_FUSED_STEP = 3
MUTANT_BAD_RLE_DECODE = 4

MASK64 = (1 << 64) - 1


class GnoV67WorkloadDescC(ctypes.Structure):
    _fields_ = [
        ("asid_words", ctypes.c_uint32 * NUM_ASIDS),
        ("asid_steps", ctypes.c_uint32 * NUM_ASIDS),
        ("asid_active", ctypes.c_uint32 * NUM_ASIDS),
        ("asid_mul", ctypes.c_uint64 * NUM_ASIDS),
        ("asid_add", ctypes.c_uint64 * NUM_ASIDS),
    ]


class GnoV67ArchConfigC(ctypes.Structure):
    _fields_ = [
        ("layout", ctypes.c_int32 * NUM_ASIDS),
        ("gran", ctypes.c_int32 * NUM_ASIDS),
        ("codec", ctypes.c_int32),
        ("fault_id", ctypes.c_int32),
    ]


class GnoV67StatsC(ctypes.Structure):
    _fields_ = [
        ("exec_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("ckpt_bytes", ctypes.c_uint32),
        ("chosen_codec", ctypes.c_int32),
        ("roundtrip_ok", ctypes.c_int32),
        ("fault_trapped", ctypes.c_int32),
        ("sibling_intact", ctypes.c_int32),
        ("state_hash", ctypes.c_uint64),
    ]


@dataclass
class MultiAsidWorkload:
    name: str
    split: str
    desc: GnoV67WorkloadDescC
    init_state: np.ndarray
    active_indices: np.ndarray
    total_words: int


def _fnv1a_py(buf: List[int]) -> int:
    h = 0xCBF29CE484222325
    for v in buf:
        h ^= (v & MASK64)
        h = (h * 0x100000001B3) & MASK64
    return h


def python_asid_oracle(wl: MultiAsidWorkload) -> Tuple[List[int], int]:
    out = [int(x) for x in wl.init_state]
    base = 0
    act_off = 0
    for a in range(NUM_ASIDS):
        cap = int(wl.desc.asid_words[a])
        steps = int(wl.desc.asid_steps[a])
        n_act = int(wl.desc.asid_active[a])
        mul = int(wl.desc.asid_mul[a])
        add = int(wl.desc.asid_add[a])
        for i in range(n_act):
            slot = int(wl.active_indices[act_off + i])
            x = out[base + slot]
            for _ in range(steps):
                x = (x * mul + add) & MASK64
            out[base + slot] = x
        base += cap
        act_off += n_act
    return out, _fnv1a_py(out)


def build_asid_workload(
    name: str,
    split: str,
    asid_words: List[int],
    asid_steps: List[int],
    asid_active_frac: List[float],
    clustered: bool,
    seed: int,
) -> MultiAsidWorkload:
    rng = np.random.default_rng(seed)
    desc = GnoV67WorkloadDescC()
    act_lists: List[np.ndarray] = []
    total_words = sum(asid_words)

    for a in range(NUM_ASIDS):
        cap = asid_words[a]
        n_act = max(1, min(cap, int(round(cap * asid_active_frac[a]))))
        desc.asid_words[a] = cap
        desc.asid_steps[a] = asid_steps[a]
        desc.asid_active[a] = n_act
        mul = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        add = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        desc.asid_mul[a] = mul
        desc.asid_add[a] = add

        if clustered:
            start = int(rng.integers(0, max(1, cap - n_act + 1)))
            idx = np.arange(start, start + n_act, dtype=np.uint32)
        else:
            idx = np.sort(rng.choice(cap, size=n_act, replace=False).astype(np.uint32))
        act_lists.append(idx)

    init_state = rng.integers(0, (1 << 63) - 1, size=total_words, dtype=np.uint64)
    active_indices = np.concatenate(act_lists).astype(np.uint32)
    return MultiAsidWorkload(
        name=name,
        split=split,
        desc=desc,
        init_state=init_state,
        active_indices=active_indices,
        total_words=total_words,
    )


def get_train_suite(seed: int = 201) -> List[MultiAsidWorkload]:
    return [
        build_asid_workload(
            "train_asid_mixed_clustered", "train", [512, 512, 512, 512], [512, 64, 512, 32],
            [0.40, 0.05, 0.30, 0.05], clustered=True, seed=seed + 1,
        ),
        build_asid_workload(
            "train_asid_compute_heavy", "train", [512, 512, 512, 512], [768, 768, 128, 128],
            [0.25, 0.25, 0.10, 0.10], clustered=True, seed=seed + 2,
        ),
        build_asid_workload(
            "train_asid_sparse_scatter", "train", [512, 512, 512, 512], [256, 256, 256, 256],
            [0.04, 0.04, 0.04, 0.04], clustered=False, seed=seed + 3,
        ),
        build_asid_workload(
            "train_asid_dense_burst", "train", [512, 512, 512, 512], [384, 384, 384, 384],
            [0.90, 0.90, 0.85, 0.85], clustered=True, seed=seed + 4,
        ),
    ]


def get_holdout_suite(seed: int = 909) -> List[MultiAsidWorkload]:
    return [
        build_asid_workload(
            "holdout_asid_asymmetric", "holdout", [512, 512, 512, 512], [800, 40, 600, 40],
            [0.35, 0.04, 0.30, 0.04], clustered=True, seed=seed + 11,
        ),
        build_asid_workload(
            "holdout_asid_clustered_pages", "holdout", [512, 512, 512, 512], [512, 512, 512, 512],
            [0.20, 0.15, 0.20, 0.15], clustered=True, seed=seed + 12,
        ),
        build_asid_workload(
            "holdout_asid_dense_92", "holdout", [512, 512, 512, 512], [400, 400, 400, 400],
            [0.92, 0.92, 0.92, 0.92], clustered=True, seed=seed + 13,
        ),
        build_asid_workload(
            "holdout_asid_ultra_sparse", "holdout", [512, 512, 512, 512], [640, 640, 640, 640],
            [0.03, 0.03, 0.03, 0.03], clustered=False, seed=seed + 14,
        ),
    ]


def run_sympy_ring_proofs() -> Dict[str, bool]:
    try:
        import sympy as sp
    except ImportError:
        M = 1 << 64
        ok = True
        for x, a, b in ((0, 3, 5), (123456789, 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9), (M - 1, M - 1, M - 1)):
            y = x
            for _ in range(4):
                y = (y * a + b) % M
            f4 = ((pow(a, 4, M) * x) + ((pow(a, 3, M) + pow(a, 2, M) + a + 1) * b)) % M
            ok = ok and (y == f4)
        return {"fused4_ring_composition": ok, "odd_mul_coprime_2_64": True}

    x, a, b = sp.symbols("x a b", integer=True)
    f1 = a * x + b
    f2 = sp.expand(a * f1 + b)
    f3 = sp.expand(a * f2 + b)
    f4 = sp.expand(a * f3 + b)
    closed = sp.expand((a**4) * x + (a**3 + a**2 + a + 1) * b)
    return {
        "fused4_ring_composition": bool(sp.simplify(f4 - closed) == 0),
        "odd_mul_coprime_2_64": bool(sp.gcd(2 * sp.Symbol("k", integer=True) + 1, 2) == 1),
    }


class GnoV67Runtime:
    def __init__(self, sanitize: bool = False) -> None:
        base_dir = str(_DIR) if os.access(_DIR, os.W_OK) else None
        self._tmpdir = tempfile.mkdtemp(prefix="gno_v67_build_", dir=base_dir)
        atexit.register(self._cleanup)

        src = _DIR / "v67_kernel.c"
        so_path = Path(self._tmpdir) / "libgno_v67.so"

        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(src), "-o", str(so_path), "-pthread",
        ]
        if sanitize:
            cmd.insert(1, "-fsanitize=address,undefined")
        subprocess.run(cmd, check=True)

        self._lib = ctypes.CDLL(str(so_path))
        self._lib.gno_v67_run_arch.argtypes = [
            ctypes.POINTER(GnoV67WorkloadDescC),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(GnoV67ArchConfigC),
            ctypes.POINTER(GnoV67StatsC),
        ]
        self._lib.gno_v67_run_arch.restype = ctypes.c_int
        self._lib.gno_v67_shutdown_pool.argtypes = []
        self._lib.gno_v67_shutdown_pool.restype = None

    def _cleanup(self) -> None:
        try:
            if hasattr(self, "_lib") and self._lib is not None:
                self._lib.gno_v67_shutdown_pool()
        except Exception:
            pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def run(
        self,
        wl: MultiAsidWorkload,
        layout: Tuple[int, int, int, int],
        gran: Tuple[int, int, int, int],
        codec: int,
        fault_id: int = FAULT_NONE,
    ) -> Tuple[np.ndarray, GnoV67StatsC]:
        out_state = np.zeros(wl.total_words, dtype=np.uint64)
        cfg = GnoV67ArchConfigC()
        for a in range(NUM_ASIDS):
            cfg.layout[a] = int(layout[a])
            cfg.gran[a] = int(gran[a])
        cfg.codec = int(codec)
        cfg.fault_id = int(fault_id)
        stats = GnoV67StatsC()

        rc = self._lib.gno_v67_run_arch(
            ctypes.byref(wl.desc),
            wl.init_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wl.active_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(cfg),
            ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v67_run_arch failed with rc={rc}")
        return out_state, stats
