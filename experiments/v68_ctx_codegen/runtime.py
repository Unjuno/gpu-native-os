"""Runtime wrapper, exact pure-Python scalar oracle, SymPy binary-squaring proofs & suites for v6.8."""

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
EXEC_SCALAR_1T = 0
EXEC_FUSED_1T = 1
EXEC_FUSED_2T = 2
EXEC_CTX_ADAPT = 3

MUTANT_NONE = 0
MUTANT_BAD_POW_STEP = 1
MUTANT_BAD_CTX_SPLIT = 2
MUTANT_BAD_RLE_HDR = 3

MASK64 = (1 << 64) - 1


class GnoV68WorkloadDescC(ctypes.Structure):
    _fields_ = [
        ("asid_words", ctypes.c_uint32 * NUM_ASIDS),
        ("asid_steps", ctypes.c_uint32 * NUM_ASIDS),
        ("asid_active", ctypes.c_uint32 * NUM_ASIDS),
        ("asid_mul", ctypes.c_uint64 * NUM_ASIDS),
        ("asid_add", ctypes.c_uint64 * NUM_ASIDS),
    ]


class GnoV68PolicyC(ctypes.Structure):
    _fields_ = [
        ("exec_mode", ctypes.c_int32),
        ("fusion_k", ctypes.c_uint32),
        ("tau_work", ctypes.c_uint64),
        ("use_adaptive_rle", ctypes.c_int32),
        ("mutant_id", ctypes.c_int32),
    ]


class GnoV68StatsC(ctypes.Structure):
    _fields_ = [
        ("exec_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("ckpt_bytes", ctypes.c_uint32),
        ("parallel_asids", ctypes.c_uint32),
        ("inline_asids", ctypes.c_uint32),
        ("chosen_codec", ctypes.c_int32),
        ("roundtrip_ok", ctypes.c_int32),
        ("state_hash", ctypes.c_uint64),
    ]


@dataclass
class MultiAsidWorkload:
    name: str
    split: str
    desc: GnoV68WorkloadDescC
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
    name: str, split: str, asid_words: List[int], asid_steps: List[int],
    asid_active_frac: List[float], clustered: bool, seed: int,
) -> MultiAsidWorkload:
    rng = np.random.default_rng(seed)
    desc = GnoV68WorkloadDescC()
    act_lists: List[np.ndarray] = []
    total_words = sum(asid_words)
    for a in range(NUM_ASIDS):
        cap = asid_words[a]
        n_act = max(1, min(cap, int(round(cap * asid_active_frac[a]))))
        desc.asid_words[a] = cap
        desc.asid_steps[a] = asid_steps[a]
        desc.asid_active[a] = n_act
        desc.asid_mul[a] = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        desc.asid_add[a] = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        if clustered:
            start = int(rng.integers(0, max(1, cap - n_act + 1)))
            idx = np.arange(start, start + n_act, dtype=np.uint32)
        else:
            idx = np.sort(rng.choice(cap, size=n_act, replace=False).astype(np.uint32))
        act_lists.append(idx)
    init_state = rng.integers(0, (1 << 63) - 1, size=total_words, dtype=np.uint64)
    return MultiAsidWorkload(name, split, desc, init_state, np.concatenate(act_lists).astype(np.uint32), total_words)


def get_train_suite(seed: int = 301) -> List[MultiAsidWorkload]:
    return [
        build_asid_workload("train_dense_heavy", "train", [512] * 4, [1024, 1024, 512, 512], [0.85, 0.85, 0.40, 0.40], True, seed + 1),
        build_asid_workload("train_mixed_bimodal", "train", [512] * 4, [1024, 16, 1024, 16], [0.50, 0.03, 0.50, 0.03], True, seed + 2),
        build_asid_workload("train_ultra_sparse", "train", [512] * 4, [128, 128, 128, 128], [0.03, 0.03, 0.03, 0.03], False, seed + 3),
        build_asid_workload("train_short_steps", "train", [512] * 4, [12, 12, 24, 24], [0.20, 0.20, 0.20, 0.20], True, seed + 4),
    ]


def get_holdout_suite(seed: int = 1101) -> List[MultiAsidWorkload]:
    return [
        build_asid_workload("holdout_massive_dense", "holdout", [512] * 4, [1024, 1024, 1024, 1024], [0.92, 0.92, 0.92, 0.92], True, seed + 11),
        build_asid_workload("holdout_extreme_bimodal", "holdout", [512] * 4, [1200, 12, 1200, 12], [0.60, 0.02, 0.60, 0.02], True, seed + 12),
        build_asid_workload("holdout_ultra_sparse_3p", "holdout", [512] * 4, [256, 256, 256, 256], [0.03, 0.03, 0.03, 0.03], False, seed + 13),
        build_asid_workload("holdout_short_burst", "holdout", [512] * 4, [14, 14, 14, 14], [0.15, 0.15, 0.15, 0.15], True, seed + 14),
    ]


def run_sympy_power_proofs() -> Dict[str, bool]:
    try:
        import sympy as sp
    except ImportError:
        M = 1 << 64
        ok8, ok16 = True, True
        for x, a, b in ((7, 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9), (M - 1, M - 1, 3)):
            y8 = x
            for _ in range(8):
                y8 = (y8 * a + b) % M
            ok8 = ok8 and (y8 == (pow(a, 8, M) * x + sum(pow(a, i, M) for i in range(8)) * b) % M)
            y16 = x
            for _ in range(16):
                y16 = (y16 * a + b) % M
            ok16 = ok16 and (y16 == (pow(a, 16, M) * x + sum(pow(a, i, M) for i in range(16)) * b) % M)
        return {"matrix_pow8_exact": ok8, "matrix_pow16_exact": ok16}

    x, a, b = sp.symbols("x a b", integer=True)
    M_mat = sp.Matrix([[a, b], [0, 1]])
    v = sp.Matrix([x, 1])

    def _iter_f(expr, n):
        cur = expr
        for _ in range(n):
            cur = a * cur + b
        return sp.expand(cur)

    return {
        "matrix_pow8_exact": bool(sp.simplify(sp.expand((M_mat**8 * v)[0]) - _iter_f(x, 8)) == 0),
        "matrix_pow16_exact": bool(sp.simplify(sp.expand((M_mat**16 * v)[0]) - _iter_f(x, 16)) == 0),
    }


class GnoV68Runtime:
    def __init__(self, sanitize: bool = False) -> None:
        base_dir = str(_DIR) if os.access(_DIR, os.W_OK) else None
        self._tmpdir = tempfile.mkdtemp(prefix="gno_v68_build_", dir=base_dir)
        atexit.register(self._cleanup)

        src = _DIR / "v68_kernel.c"
        so_path = Path(self._tmpdir) / "libgno_v68.so"

        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(src), "-o", str(so_path), "-pthread",
        ]
        if sanitize:
            cmd.insert(1, "-fsanitize=address,undefined")
        subprocess.run(cmd, check=True)

        self._lib = ctypes.CDLL(str(so_path))
        self._lib.gno_v68_run_ctx.argtypes = [
            ctypes.POINTER(GnoV68WorkloadDescC),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(GnoV68PolicyC),
            ctypes.POINTER(GnoV68StatsC),
        ]
        self._lib.gno_v68_run_ctx.restype = ctypes.c_int
        self._lib.gno_v68_shutdown_pool.argtypes = []
        self._lib.gno_v68_shutdown_pool.restype = None

    def _cleanup(self) -> None:
        try:
            if hasattr(self, "_lib") and self._lib is not None:
                self._lib.gno_v68_shutdown_pool()
        except Exception:
            pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def run(
        self, wl: MultiAsidWorkload, exec_mode: int, fusion_k: int = 16,
        tau_work: int = 32768, use_adaptive_rle: int = 1, mutant_id: int = MUTANT_NONE,
    ) -> Tuple[np.ndarray, GnoV68StatsC]:
        out_state = np.zeros(wl.total_words, dtype=np.uint64)
        pol = GnoV68PolicyC(exec_mode, fusion_k, tau_work, use_adaptive_rle, mutant_id)
        stats = GnoV68StatsC()
        rc = self._lib.gno_v68_run_ctx(
            ctypes.byref(wl.desc),
            wl.init_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wl.active_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.byref(pol),
            ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v68_run_ctx failed with rc={rc}")
        return out_state, stats
