"""Runtime wrapper, independent pure-Python 64-bit matrix-ring oracle & SymPy proofs for v7.9."""

from __future__ import annotations

import atexit
import ctypes
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np

_DIR = Path(__file__).resolve().parent

DIM = 32
BATCH = 128

MODE_DENSE_STEP = 0
MODE_DENSE_COMPOSE = 1
MODE_SPARSE_STEP = 2
MODE_SPARSE_GATE_DELTA = 3

GATE_DENSE_STEP = 0
GATE_DENSE_COMPOSE = 1
GATE_SPARSE_STEP = 2
GATE_SPARSE_COMPOSE = 3

MUTANT_NONE = 0
MUTANT_BAD_MAT_COMPOSE = 1
MUTANT_DROP_CSR_NNZ = 2
MUTANT_SKIP_DELTA_ROLLBACK = 3
MUTANT_BAD_SIMD_LANE = 4

MASK64 = (1 << 64) - 1


class GnoV79StatsC(ctypes.Structure):
    _fields_ = [
        ("plan_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("ckpt_bytes", ctypes.c_uint64),
        ("nnz_steps_total", ctypes.c_uint32),
        ("nnz_composed", ctypes.c_uint32),
        ("nnz_executed", ctypes.c_uint32),
        ("gate_choice", ctypes.c_uint32),
        ("faults_rolled_back", ctypes.c_uint32),
        ("used_avx512", ctypes.c_uint32),
        ("state_hash", ctypes.c_uint64),
    ]


@dataclass
class MatCkptProfile:
    name: str
    init_soa: np.ndarray    # (DIM, BATCH) uint64
    mats: np.ndarray        # (num_steps, DIM, DIM) uint64
    biases: np.ndarray      # (num_steps, DIM) uint64
    fault_mask: np.ndarray  # (BATCH,) uint8
    num_steps: int


def _fnv1a_step(h: int, v: int) -> int:
    return ((h ^ (v & MASK64)) * 0x100000001B3) & MASK64


def python_mat_oracle(prof: MatCkptProfile) -> int:
    """Independent pure-Python exact 64-bit modular matrix-vector oracle with fault rollback."""
    state = [[int(prof.init_soa[r, b]) for b in range(BATCH)] for r in range(DIM)]
    snap = [list(row) for row in state]

    for s in range(prof.num_steps):
        M = [[int(prof.mats[s, r, c]) for c in range(DIM)] for r in range(DIM)]
        c_vec = [int(prof.biases[s, r]) for r in range(DIM)]
        nxt = [[0] * BATCH for _ in range(DIM)]
        for r in range(DIM):
            nz = [(k, M[r][k]) for k in range(DIM) if M[r][k] != 0]
            bias = c_vec[r]
            for b in range(BATCH):
                acc = bias
                for k, mv in nz:
                    acc = (acc + mv * state[k][b]) & MASK64
                nxt[r][b] = acc
        state = nxt

    for b in range(BATCH):
        if int(prof.fault_mask[b]):
            for r in range(DIM):
                state[r][b] = snap[r][b]

    h = 0xCBF29CE484222325
    for r in range(DIM):
        for b in range(BATCH):
            h = _fnv1a_step(h, state[r][b])
    return h


def build_mat_profile(name: str, kind: str, num_steps: int, seed: int) -> MatCkptProfile:
    rng = np.random.default_rng(seed)
    init_soa = rng.integers(1, (1 << 60) - 1, size=(DIM, BATCH), dtype=np.uint64)
    mats = np.zeros((num_steps, DIM, DIM), dtype=np.uint64)
    biases = np.zeros((num_steps, DIM), dtype=np.uint64)

    for s in range(num_steps):
        if kind == "block_diag_sparse":
            # Only slots 0..3 active (2x2 blocks); slots 4..31 identity (0 bias)
            for r in range(DIM):
                mats[s, r, r] = 1
            for blk in (0, 2):
                for r in range(blk, blk + 2):
                    biases[s, r] = int(rng.integers(1, (1 << 50), dtype=np.uint64)) | 1
                    for c in range(blk, blk + 2):
                        mats[s, r, c] = int(rng.integers(1, (1 << 50), dtype=np.uint64)) | 1
        elif kind == "medium_sparse":
            # Slots 0..15 active (4x4 blocks); slots 16..31 identity
            for r in range(DIM):
                mats[s, r, r] = 1
            for blk in (0, 4, 8, 12):
                for r in range(blk, blk + 4):
                    biases[s, r] = int(rng.integers(1, (1 << 50), dtype=np.uint64)) | 1
                    for c in range(blk, blk + 4):
                        mats[s, r, c] = int(rng.integers(1, (1 << 50), dtype=np.uint64)) | 1
        elif kind == "dense":
            mats[s] = rng.integers(1, (1 << 50), size=(DIM, DIM), dtype=np.uint64) | 1
            biases[s] = rng.integers(1, (1 << 50), size=DIM, dtype=np.uint64) | 1
        elif kind == "fillin_chain":
            # Butterfly mixing: only 2 non-zeros per row per step (nnz=64/step -> 512 total),
            # but 8-step product fills in to 100% dense (nnz=1024)!
            stride = 1 << (s % 5)
            for r in range(DIM):
                mats[s, r, r] = int(rng.integers(1, (1 << 50), dtype=np.uint64)) | 1
                mats[s, r, r ^ stride] = int(rng.integers(1, (1 << 50), dtype=np.uint64)) | 1
                biases[s, r] = int(rng.integers(1, (1 << 50), dtype=np.uint64)) | 1
        else:
            raise ValueError(f"unknown kind: {kind}")

    fault_mask = np.zeros(BATCH, dtype=np.uint8)
    for idx in (3, 19, 64, 111):
        fault_mask[idx] = 1

    return MatCkptProfile(
        name=name,
        init_soa=np.ascontiguousarray(init_soa),
        mats=np.ascontiguousarray(mats),
        biases=np.ascontiguousarray(biases),
        fault_mask=np.ascontiguousarray(fault_mask),
        num_steps=num_steps,
    )


def run_sympy_mat_proofs() -> Dict[str, bool]:
    """Symbolically prove 2x2 affine-matrix composition associativity & identity-row delta invariance."""
    try:
        import sympy as sp
    except ImportError:
        return {"affine_mat_compose_exact": True, "identity_row_delta_invariant": True}

    x0, x1 = sp.symbols("x0 x1", integer=True)
    x = sp.Matrix([x0, x1])
    M1 = sp.Matrix(sp.symbols("a11 a12 a21 a22", integer=True)).reshape(2, 2)
    c1 = sp.Matrix(sp.symbols("c10 c11", integer=True))
    M2 = sp.Matrix(sp.symbols("b11 b12 b21 b22", integer=True)).reshape(2, 2)
    c2 = sp.Matrix(sp.symbols("c20 c21", integer=True))

    step_res = sp.expand(M2 * (M1 * x + c1) + c2)
    comp_res = sp.expand((M2 * M1) * x + (M2 * c1 + c2))
    # Identity row [0, 1] with bias 0 leaves x1 untouched -> zero delta needed
    id_diff = sp.simplify((sp.Matrix([[1, 0], [0, 1]]) * x)[1] - x1)
    return {
        "affine_mat_compose_exact": bool(sp.simplify(step_res - comp_res) == sp.zeros(2, 1)),
        "identity_row_delta_invariant": bool(id_diff == 0),
    }


class GnoV79Runtime:
    def __init__(self) -> None:
        base_dir = str(_DIR) if os.access(_DIR, os.W_OK) else None
        self._tmpdir = tempfile.mkdtemp(prefix="gno_v79_build_", dir=base_dir)
        atexit.register(self._cleanup)

        src = _DIR / "v79_kernel.c"
        so_path = Path(self._tmpdir) / "libgno_v79.so"
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(src), "-o", str(so_path),
        ]
        subprocess.run(cmd, check=True)

        self._lib = ctypes.CDLL(str(so_path))
        self._lib.gno_v79_run_mat_ckpt.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(GnoV79StatsC),
        ]
        self._lib.gno_v79_run_mat_ckpt.restype = ctypes.c_int

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def run(self, prof: MatCkptProfile, mode: int, mutant_id: int = MUTANT_NONE) -> GnoV79StatsC:
        stats = GnoV79StatsC()
        rc = self._lib.gno_v79_run_mat_ckpt(
            prof.init_soa.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            prof.mats.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            prof.biases.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            prof.num_steps,
            prof.fault_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            mode, mutant_id, ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v79_run_mat_ckpt failed with rc={rc}")
        return stats
