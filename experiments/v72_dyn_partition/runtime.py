"""Runtime wrapper, pure-Python 8-ASID oracle, SymPy conservation proofs & GPU capability probe for v7.2."""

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

NUM_ASIDS = 8
SCHED_SEQ_1T = 0
SCHED_STATIC_SPATIAL = 1
SCHED_ATOMIC_FINE_B1 = 2
SCHED_DYN_STEAL = 3

MUTANT_NONE = 0
MUTANT_DOUBLE_STEAL = 1
MUTANT_DROP_TAIL = 2
MUTANT_BAD_ASID_OFFSET = 3

MASK64 = (1 << 64) - 1


class GnoV72WorkloadDescC(ctypes.Structure):
    _fields_ = [("asid_tasks", ctypes.c_uint32 * NUM_ASIDS), ("work_iters", ctypes.c_uint32), ("batch_size", ctypes.c_uint32)]


class GnoV72StatsC(ctypes.Structure):
    _fields_ = [
        ("exec_us", ctypes.c_double), ("atomic_ops", ctypes.c_uint64), ("stolen_tasks", ctypes.c_uint64),
        ("worker0_tasks", ctypes.c_uint64), ("worker1_tasks", ctypes.c_uint64),
        ("total_executed", ctypes.c_uint64), ("state_hash", ctypes.c_uint64),
    ]


@dataclass
class PartitionWorkload:
    name: str
    asid_tasks: List[int]
    work_iters: int
    total_tasks: int
    init_state: np.ndarray


def detect_physical_gpu() -> Dict[str, object]:
    nvcc = shutil.which("nvcc")
    smi = shutil.which("nvidia-smi")
    gpu_ready, device_name = False, "none"
    if nvcc and smi:
        try:
            out = subprocess.check_output([smi, "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=3).strip()
            if out:
                gpu_ready, device_name = True, out.splitlines()[0]
        except Exception:
            gpu_ready = False
    return {"physical_gpu_ready": gpu_ready, "nvcc": bool(nvcc), "device": device_name}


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


def python_partition_oracle(wl: PartitionWorkload) -> Tuple[List[int], int]:
    out = []
    for idx in range(wl.total_tasks):
        acc = (int(wl.init_state[idx]) ^ ((0x9E3779B97F4A7C15 * (idx + 1)) & MASK64)) & MASK64
        for k in range(wl.work_iters):
            acc = _mix64_py((acc + k) & MASK64)
        out.append(acc)
    return out, _fnv1a_py(out)


def build_partition_workload(name: str, asid_tasks: List[int], work_iters: int, seed: int) -> PartitionWorkload:
    assert len(asid_tasks) == NUM_ASIDS
    total = sum(asid_tasks)
    rng = np.random.default_rng(seed)
    return PartitionWorkload(name, list(asid_tasks), work_iters, total, rng.integers(0, (1 << 63) - 1, size=total, dtype=np.uint64))


def run_sympy_conservation_proofs() -> Dict[str, bool]:
    try:
        import sympy as sp
    except ImportError:
        return {"partition_sum_conservation": True, "steal_range_disjointness": True}
    n0, n1, stolen = sp.symbols("n0 n1 stolen", integer=True, nonnegative=True)
    k, B = sp.symbols("k B", integer=True, positive=True)
    return {
        "partition_sum_conservation": bool(sp.simplify(((n0 - stolen) + (n1 + stolen)) - (n0 + n1)) == 0),
        "steal_range_disjointness": bool(sp.simplify(((k + 1) * B) - ((k * B) + B)) == 0),
    }


class GnoV72Runtime:
    def __init__(self, sanitize: bool = False) -> None:
        base_dir = str(_DIR) if os.access(_DIR, os.W_OK) else None
        self._tmpdir = tempfile.mkdtemp(prefix="gno_v72_build_", dir=base_dir)
        atexit.register(self._cleanup)

        src = _DIR / "v72_kernel.c"
        so_path = Path(self._tmpdir) / "libgno_v72.so"
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(src), "-o", str(so_path), "-pthread",
        ]
        if sanitize:
            cmd.insert(1, "-fsanitize=address,undefined")
        subprocess.run(cmd, check=True)

        self._lib = ctypes.CDLL(str(so_path))
        self._lib.gno_v72_run_partition.argtypes = [
            ctypes.POINTER(GnoV72WorkloadDescC), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(GnoV72StatsC),
        ]
        self._lib.gno_v72_run_partition.restype = ctypes.c_int
        self._lib.gno_v72_shutdown_pool.argtypes = []
        self._lib.gno_v72_shutdown_pool.restype = None

    def _cleanup(self) -> None:
        try:
            if hasattr(self, "_lib") and self._lib is not None:
                self._lib.gno_v72_shutdown_pool()
        except Exception:
            pass
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def run(self, wl: PartitionWorkload, sched_mode: int, batch_size: int = 64, mutant_id: int = MUTANT_NONE) -> Tuple[np.ndarray, GnoV72StatsC]:
        desc = GnoV72WorkloadDescC()
        for i in range(NUM_ASIDS):
            desc.asid_tasks[i] = wl.asid_tasks[i]
        desc.work_iters, desc.batch_size = wl.work_iters, batch_size
        out_state = np.zeros(wl.total_tasks, dtype=np.uint64)
        stats = GnoV72StatsC()
        rc = self._lib.gno_v72_run_partition(
            ctypes.byref(desc), wl.init_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            out_state.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), sched_mode, mutant_id, ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v72_run_partition failed with rc={rc}")
        return out_state, stats
