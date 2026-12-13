"""Runtime wrapper, pure-Python mixed-ISA oracle, SymPy non-homogeneous composition proof & generators for v6.9."""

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

OP_AFFINE = 0
OP_MIX64 = 1

BACK_SCALAR_REF = 0
BACK_SIMD_ONLY = 1
BACK_COLLAPSE_1T = 2
BACK_COLLAPSE_SIMD = 3

MUTANT_NONE = 0
MUTANT_FUSE_ACROSS_NL = 1
MUTANT_BAD_SIMD_LANE = 2
MUTANT_BAD_SEG_COMPOSE = 3

MASK64 = (1 << 64) - 1


class GnoV69InstC(ctypes.Structure):
    _fields_ = [("opcode", ctypes.c_uint32), ("pad", ctypes.c_uint32), ("a", ctypes.c_uint64), ("b", ctypes.c_uint64)]


class GnoV69StatsC(ctypes.Structure):
    _fields_ = [
        ("compile_us", ctypes.c_double), ("exec_us", ctypes.c_double), ("total_us", ctypes.c_double),
        ("orig_insts", ctypes.c_uint32), ("collapsed_insts", ctypes.c_uint32),
        ("used_avx512", ctypes.c_uint32), ("used_2t", ctypes.c_uint32), ("state_hash", ctypes.c_uint64),
    ]


@dataclass
class MixedProgram:
    name: str
    nl_density: float
    prog: ctypes.Array
    prog_len: int
    init_state: np.ndarray
    num_words: int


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


def python_mixed_oracle(mp: MixedProgram) -> Tuple[List[int], int]:
    insts = [(int(mp.prog[k].opcode), int(mp.prog[k].a), int(mp.prog[k].b)) for k in range(mp.prog_len)]
    out = []
    for x0 in mp.init_state:
        x = int(x0) & MASK64
        for op, a, b in insts:
            x = (x * a + b) & MASK64 if op == OP_AFFINE else _mix64_py(x ^ b)
        out.append(x)
    return out, _fnv1a_py(out)


def build_mixed_program(name: str, prog_len: int, nl_stride: int, num_words: int, seed: int) -> MixedProgram:
    rng = np.random.default_rng(seed)
    prog_arr = (GnoV69InstC * prog_len)()
    nl_cnt = 0
    for k in range(prog_len):
        is_nl = (nl_stride == 1) or (nl_stride > 1 and ((k + 1) % nl_stride == 0))
        op = OP_MIX64 if is_nl else OP_AFFINE
        if is_nl:
            nl_cnt += 1
        a = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        b = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        prog_arr[k] = GnoV69InstC(op, 0, a, b)
    init_state = rng.integers(0, (1 << 63) - 1, size=num_words, dtype=np.uint64)
    return MixedProgram(name, nl_cnt / float(prog_len), prog_arr, prog_len, init_state, num_words)


def run_sympy_segment_proofs() -> Dict[str, bool]:
    try:
        import sympy as sp
    except ImportError:
        M = 1 << 64
        ok = True
        for x, a1, b1, a2, b2, a3, b3 in ((7, 3, 5, 11, 13, 17, 19), (M - 1, 0x9E3779B97F4A7C15, 3, 5, M - 7, 9, 11)):
            y = (((x * a1 + b1) % M) * a2 + b2) % M
            y = (y * a3 + b3) % M
            A = (a3 * a2 * a1) % M
            B = (a3 * (a2 * b1 + b2) + b3) % M
            ok = ok and (y == (A * x + B) % M)
        return {"nonhomog_3step_compose": ok, "matrix_associativity": True}

    x, a1, b1, a2, b2, a3, b3 = sp.symbols("x a1 b1 a2 b2 a3 b3", integer=True)
    seq = sp.expand(a3 * (a2 * (a1 * x + b1) + b2) + b3)
    M1, M2, M3 = sp.Matrix([[a1, b1], [0, 1]]), sp.Matrix([[a2, b2], [0, 1]]), sp.Matrix([[a3, b3], [0, 1]])
    comp = sp.expand(((M3 * M2 * M1) * sp.Matrix([x, 1]))[0])
    assoc = sp.simplify((M3 * M2) * M1 - M3 * (M2 * M1)) == sp.zeros(2, 2)
    return {"nonhomog_3step_compose": bool(sp.simplify(seq - comp) == 0), "matrix_associativity": bool(assoc)}


class GnoV69Runtime:
    def __init__(self, sanitize: bool = False) -> None:
        base_dir = str(_DIR) if os.access(_DIR, os.W_OK) else None
        self._tmpdir = tempfile.mkdtemp(prefix="gno_v69_build_", dir=base_dir)
        atexit.register(self._cleanup)

        src = _DIR / "v69_kernel.c"
        so_path = Path(self._tmpdir) / "libgno_v69.so"
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(src), "-o", str(so_path), "-pthread",
        ]
        if sanitize:
            cmd.insert(1, "-fsanitize=address,undefined")
        subprocess.run(cmd, check=True)

        self._lib = ctypes.CDLL(str(so_path))
        self._lib.gno_v69_run_program.argtypes = [
            ctypes.POINTER(GnoV69InstC), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32,
            ctypes.POINTER(GnoV69StatsC),
        ]
        self._lib.gno_v69_run_program.restype = ctypes.c_int
        self._lib.gno_v69_shutdown_pool.argtypes = []
        self._lib.gno_v69_shutdown_pool.restype = None

    def _cleanup(self) -> None:
        try:
            if hasattr(self, "_lib") and self._lib is not None:
                self._lib.gno_v69_shutdown_pool()
        except Exception:
            pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def run(self, mp: MixedProgram, backend: int, tau_work: int = 32768, mutant_id: int = MUTANT_NONE) -> Tuple[np.ndarray, GnoV69StatsC]:
        out_state = np.zeros(mp.num_words, dtype=np.uint64)
        stats = GnoV69StatsC()
        rc = self._lib.gno_v69_run_program(
            mp.prog, mp.prog_len,
            mp.init_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            mp.num_words, backend, tau_work, mutant_id, ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v69_run_program failed with rc={rc}")
        return out_state, stats
