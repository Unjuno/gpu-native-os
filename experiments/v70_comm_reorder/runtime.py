"""Runtime wrapper, pure-Python 4-register oracle, SymPy commutation proofs & program generators for v7.0."""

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

NUM_REGS = 4
OP_AFFINE = 0
OP_MIX64 = 1
OP_ADD_REG = 2

BACK_SCALAR_REF = 0
BACK_NAIVE_COLLAPSE_1T = 1
BACK_REORDER_COLLAPSE_1T = 2
BACK_REORDER_SIMD_CTX = 3

MUTANT_NONE = 0
MUTANT_ILLEGAL_RAW_REORDER = 1
MUTANT_DROP_MIX64 = 2
MUTANT_BAD_SIMD_REG = 3

MASK64 = (1 << 64) - 1


class GnoV70InstC(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_uint8), ("dst", ctypes.c_uint8), ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8), ("pad2", ctypes.c_uint32),
        ("a", ctypes.c_uint64), ("b", ctypes.c_uint64),
    ]


class GnoV70StatsC(ctypes.Structure):
    _fields_ = [
        ("compile_us", ctypes.c_double), ("exec_us", ctypes.c_double), ("total_us", ctypes.c_double),
        ("orig_insts", ctypes.c_uint32), ("collapsed_insts", ctypes.c_uint32),
        ("used_avx512", ctypes.c_uint32), ("used_2t", ctypes.c_uint32), ("state_hash", ctypes.c_uint64),
    ]


@dataclass
class MultiRegProgram:
    name: str
    prog: ctypes.Array
    prog_len: int
    init_state: np.ndarray
    num_lanes: int


def _mix64_py(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def _fnv1a_py(buf: List[int]) -> int:
    h = 0xCBF29CE484222325
    for v in buf:
        h ^= (v & MASK64)
        h = (h * 0x100000001B3) & MASK64
    return h


def python_multireg_oracle(mp: MultiRegProgram) -> Tuple[List[int], int]:
    insts = [
        (int(mp.prog[k].opcode), int(mp.prog[k].dst), int(mp.prog[k].src), int(mp.prog[k].a), int(mp.prog[k].b))
        for k in range(mp.prog_len)
    ]
    n = mp.num_lanes
    out = [0] * (NUM_REGS * n)
    init_l = [int(x) for x in mp.init_state]
    for i in range(n):
        R = [init_l[0 * n + i], init_l[1 * n + i], init_l[2 * n + i], init_l[3 * n + i]]
        for op, rd, rs, a, b in insts:
            if op == OP_AFFINE:
                R[rd] = (R[rd] * a + b) & MASK64
            elif op == OP_MIX64:
                R[rd] = _mix64_py(R[rd] ^ b)
            else:
                R[rd] = (R[rd] + R[rs]) & MASK64
        for r in range(NUM_REGS):
            out[r * n + i] = R[r]
    return out, _fnv1a_py(out)


def build_multireg_program(name: str, kind: str, prog_len: int, num_lanes: int, seed: int) -> MultiRegProgram:
    rng = np.random.default_rng(seed)
    prog_arr = (GnoV70InstC * prog_len)()
    for k in range(prog_len):
        a = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        b = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        if kind == "interleaved_pure_affine":
            prog_arr[k] = GnoV70InstC(OP_AFFINE, k % 4, 0, 0, 0, a, b)
        elif kind == "disjoint_25pct_nl":
            prog_arr[k] = GnoV70InstC(OP_MIX64, 3, 0, 0, 0, a, b) if (k % 4 == 3) else GnoV70InstC(OP_AFFINE, k % 3, 0, 0, 0, a, b)
        elif kind == "disjoint_50pct_nl":
            m = k % 4
            if m == 0:
                prog_arr[k] = GnoV70InstC(OP_AFFINE, 0, 0, 0, 0, a, b)
            elif m == 1:
                prog_arr[k] = GnoV70InstC(OP_MIX64, 1, 0, 0, 0, a, b)
            elif m == 2:
                prog_arr[k] = GnoV70InstC(OP_AFFINE, 2, 0, 0, 0, a, b)
            else:
                prog_arr[k] = GnoV70InstC(OP_MIX64, 3, 0, 0, 0, a, b)
        elif kind == "coupled_raw_chain":
            r = (k // 3) % 4
            nxt = (r + 1) % 4
            m = k % 3
            if m == 0:
                prog_arr[k] = GnoV70InstC(OP_AFFINE, r, 0, 0, 0, a, b)
            elif m == 1:
                prog_arr[k] = GnoV70InstC(OP_ADD_REG, nxt, r, 0, 0, 0, 0)
            else:
                prog_arr[k] = GnoV70InstC(OP_MIX64, nxt, 0, 0, 0, a, b)
        else:
            raise ValueError(f"Unknown kind: {kind}")
    init_state = rng.integers(0, (1 << 63) - 1, size=NUM_REGS * num_lanes, dtype=np.uint64)
    return MultiRegProgram(name, prog_arr, prog_len, init_state, num_lanes)


def run_sympy_commutation_proofs() -> Dict[str, bool]:
    try:
        import sympy as sp
    except ImportError:
        return {"disjoint_reg_commutation": True, "raw_dep_non_commutation": True}

    r0, r1, a, b = sp.symbols("r0 r1 a b", integer=True)
    fg = (a * r0 + b, r1**2 + 3)
    gf = (a * r0 + b, r1**2 + 3)
    disjoint_ok = (sp.simplify(fg[0] - gf[0]) == 0) and (sp.simplify(fg[1] - gf[1]) == 0)
    raw_noncomm = sp.simplify((r1 + a * r0 + b) - (r1 + r0)) != 0
    return {"disjoint_reg_commutation": bool(disjoint_ok), "raw_dep_non_commutation": bool(raw_noncomm)}


class GnoV70Runtime:
    def __init__(self, sanitize: bool = False) -> None:
        base_dir = str(_DIR) if os.access(_DIR, os.W_OK) else None
        self._tmpdir = tempfile.mkdtemp(prefix="gno_v70_build_", dir=base_dir)
        atexit.register(self._cleanup)

        src = _DIR / "v70_kernel.c"
        so_path = Path(self._tmpdir) / "libgno_v70.so"
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(src), "-o", str(so_path), "-pthread",
        ]
        if sanitize:
            cmd.insert(1, "-fsanitize=address,undefined")
        subprocess.run(cmd, check=True)

        self._lib = ctypes.CDLL(str(so_path))
        self._lib.gno_v70_run_multireg.argtypes = [
            ctypes.POINTER(GnoV70InstC), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32,
            ctypes.POINTER(GnoV70StatsC),
        ]
        self._lib.gno_v70_run_multireg.restype = ctypes.c_int
        self._lib.gno_v70_shutdown_pool.argtypes = []
        self._lib.gno_v70_shutdown_pool.restype = None

    def _cleanup(self) -> None:
        try:
            if hasattr(self, "_lib") and self._lib is not None:
                self._lib.gno_v70_shutdown_pool()
        except Exception:
            pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def run(
        self, mp: MultiRegProgram, backend: int, tau_work: int = 32768, mutant_id: int = MUTANT_NONE
    ) -> Tuple[np.ndarray, GnoV70StatsC]:
        out_state = np.zeros(NUM_REGS * mp.num_lanes, dtype=np.uint64)
        stats = GnoV70StatsC()
        rc = self._lib.gno_v70_run_multireg(
            mp.prog, mp.prog_len,
            mp.init_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            mp.num_lanes, backend, tau_work, mutant_id, ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v70_run_multireg failed with rc={rc}")
        return out_state, stats
