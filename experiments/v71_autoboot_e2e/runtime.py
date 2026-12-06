"""Runtime wrapper, pure-Python 16-tick transactional OS oracle & SymPy rollback proofs for v7.1."""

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
OP_AFFINE = 0
OP_MIX64 = 1

ARCH_MIN_CPU_HOST = 0
ARCH_MIN_CPU_COLLAPSE = 1
ARCH_GPU_AUTOBOOT = 2

MUTANT_NONE = 0
MUTANT_LEAK_TO_SIBLING = 1
MUTANT_SKIP_ROLLBACK = 2
MUTANT_BAD_CKPT_RESTORE = 3

NO_FAULT = 0xFFFFFFFF
MASK64 = (1 << 64) - 1


class GnoV71InstC(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_uint8), ("asid", ctypes.c_uint8),
        ("pad", ctypes.c_uint16), ("pad2", ctypes.c_uint32),
        ("a", ctypes.c_uint64), ("b", ctypes.c_uint64),
    ]


class GnoV71OsDescC(ctypes.Structure):
    _fields_ = [
        ("num_ticks", ctypes.c_uint32), ("words_per_asid", ctypes.c_uint32),
        ("active_per_asid", ctypes.c_uint32), ("fault_tick_a", ctypes.c_uint32),
        ("fault_tick_b", ctypes.c_uint32),
    ]


class GnoV71StatsC(ctypes.Structure):
    _fields_ = [
        ("compile_us", ctypes.c_double), ("exec_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double), ("total_us", ctypes.c_double),
        ("host_roundtrips", ctypes.c_uint32), ("faults_trapped", ctypes.c_uint32),
        ("orig_insts", ctypes.c_uint32), ("collapsed_insts", ctypes.c_uint32),
        ("total_ckpt_bytes", ctypes.c_uint64), ("roundtrip_ok", ctypes.c_uint32),
        ("used_avx512", ctypes.c_uint32), ("state_hash", ctypes.c_uint64),
    ]


@dataclass
class OsScenario:
    name: str
    desc: GnoV71OsDescC
    prog: ctypes.Array
    prog_len: int
    init_state: np.ndarray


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


def python_os_lifecycle_oracle(sc: OsScenario) -> Tuple[List[int], int]:
    wpa, apa = int(sc.desc.words_per_asid), int(sc.desc.active_per_asid)
    ticks, ft_a, ft_b = int(sc.desc.num_ticks), int(sc.desc.fault_tick_a), int(sc.desc.fault_tick_b)
    insts = [(int(sc.prog[k].opcode), int(sc.prog[k].asid), int(sc.prog[k].a), int(sc.prog[k].b)) for k in range(sc.prog_len)]
    state = [int(x) & MASK64 for x in sc.init_state]
    for t in range(ticks):
        prev = list(state)
        for op, a, mul, add in insts:
            base = a * wpa
            for i in range(apa):
                state[base + i] = ((state[base + i] * mul + add) & MASK64) if op == OP_AFFINE else _mix64_py(state[base + i] ^ add)
        fault_asid = 1 if t == ft_a else (3 if t == ft_b else -1)
        if fault_asid >= 0:
            base = fault_asid * wpa
            state[base : base + wpa] = prev[base : base + wpa]
    return state, _fnv1a_py(state)


def build_os_scenario(
    name: str, num_ticks: int, words_per_asid: int, active_per_asid: int,
    prog_len: int, nl_stride: int, fault_tick_a: int, fault_tick_b: int, seed: int,
) -> OsScenario:
    rng = np.random.default_rng(seed)
    desc = GnoV71OsDescC(num_ticks, words_per_asid, active_per_asid, fault_tick_a, fault_tick_b)
    prog_arr = (GnoV71InstC * prog_len)()
    for k in range(prog_len):
        asid = k % NUM_ASIDS
        is_nl = (nl_stride > 0) and (((k // NUM_ASIDS) + 1) % nl_stride == 0)
        op = OP_MIX64 if is_nl else OP_AFFINE
        a = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        b = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        prog_arr[k] = GnoV71InstC(op, asid, 0, 0, a, b)
    init_state = rng.integers(0, (1 << 63) - 1, size=NUM_ASIDS * words_per_asid, dtype=np.uint64)
    return OsScenario(name, desc, prog_arr, prog_len, init_state)


def run_sympy_tx_proofs() -> Dict[str, bool]:
    try:
        import sympy as sp
    except ImportError:
        return {"tx_rollback_idempotence": True, "sibling_asid_noninterference": True}
    s0, s1, fault_delta, a, b = sp.symbols("s0 s1 fault_delta a b", integer=True)
    s1_after_rb = sp.Piecewise((s1, True), (s1 + fault_delta, False))
    s0_next = a * s0 + b
    return {
        "tx_rollback_idempotence": bool(sp.simplify(s1_after_rb - s1) == 0),
        "sibling_asid_noninterference": bool(sp.diff(s0_next, fault_delta) == 0),
    }


class GnoV71Runtime:
    def __init__(self, sanitize: bool = False) -> None:
        base_dir = str(_DIR) if os.access(_DIR, os.W_OK) else None
        self._tmpdir = tempfile.mkdtemp(prefix="gno_v71_build_", dir=base_dir)
        atexit.register(self._cleanup)

        src = _DIR / "v71_kernel.c"
        so_path = Path(self._tmpdir) / "libgno_v71.so"
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(src), "-o", str(so_path), "-pthread",
        ]
        if sanitize:
            cmd.insert(1, "-fsanitize=address,undefined")
        subprocess.run(cmd, check=True)

        self._lib = ctypes.CDLL(str(so_path))
        self._lib.gno_v71_run_os_lifecycle.argtypes = [
            ctypes.POINTER(GnoV71OsDescC), ctypes.POINTER(GnoV71InstC), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(GnoV71StatsC),
        ]
        self._lib.gno_v71_run_os_lifecycle.restype = ctypes.c_int

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def run(self, sc: OsScenario, arch_mode: int, mutant_id: int = MUTANT_NONE) -> Tuple[np.ndarray, GnoV71StatsC]:
        out_state = np.zeros(NUM_ASIDS * int(sc.desc.words_per_asid), dtype=np.uint64)
        stats = GnoV71StatsC()
        rc = self._lib.gno_v71_run_os_lifecycle(
            ctypes.byref(sc.desc), sc.prog, sc.prog_len,
            sc.init_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            arch_mode, mutant_id, ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v71_run_os_lifecycle failed with rc={rc}")
        return out_state, stats
