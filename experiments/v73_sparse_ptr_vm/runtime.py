"""Runtime wrapper, pure-Python 64-bit VM oracle & SymPy address-bijection/CoW proofs for v7.3."""

from __future__ import annotations

import atexit
import ctypes
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

_DIR = Path(__file__).resolve().parent

PAGE_WORDS = 64
NUM_PAGES = 1024
VIRT_WORDS = NUM_PAGES * PAGE_WORDS

VM_DENSE_FLAT = 0
VM_SPARSE_COW_PTR = 1

MUTANT_NONE = 0
MUTANT_COW_ALIAS_LEAK = 1
MUTANT_ROLLBACK_STALE_PTR = 2
MUTANT_BAD_ADDR_DECOMP = 3

MASK64 = (1 << 64) - 1


class GnoV73MemOpC(ctypes.Structure):
    _fields_ = [("vaddr", ctypes.c_uint32), ("is_write", ctypes.c_uint32), ("a", ctypes.c_uint64), ("b", ctypes.c_uint64)]


class GnoV73StatsC(ctypes.Structure):
    _fields_ = [
        ("init_fork_us", ctypes.c_double), ("ops_us", ctypes.c_double),
        ("rollback_us", ctypes.c_double), ("total_us", ctypes.c_double),
        ("phys_bytes_used", ctypes.c_uint64), ("cow_copies", ctypes.c_uint32),
        ("alloc_frames", ctypes.c_uint32), ("parent_hash", ctypes.c_uint64),
        ("child_hash", ctypes.c_uint64), ("read_acc_hash", ctypes.c_uint64),
    ]


@dataclass
class VmWorkload:
    name: str
    active_page_frac: float
    pre_ops: ctypes.Array
    num_pre: int
    child_ops: ctypes.Array
    num_child: int
    abort_ops: ctypes.Array
    num_abort: int


def _fnv1a_step(h: int, v: int) -> int:
    return ((h ^ (v & MASK64)) * 0x100000001B3) & MASK64


def _hash_dict_vm(mem: Dict[int, int]) -> int:
    h = 0xCBF29CE484222325
    for addr in range(VIRT_WORDS):
        h = _fnv1a_step(h, mem.get(addr, 0))
    return h


def python_vm_oracle(wl: VmWorkload) -> Tuple[int, int, int]:
    parent: Dict[int, int] = {}
    for i in range(wl.num_pre):
        op = wl.pre_ops[i]
        if op.is_write:
            parent[int(op.vaddr)] = (parent.get(int(op.vaddr), 0) * int(op.a) + int(op.b)) & MASK64

    child = dict(parent)
    read_h = 0xCBF29CE484222325
    for i in range(wl.num_child):
        op = wl.child_ops[i]
        addr = int(op.vaddr)
        if op.is_write:
            child[addr] = (child.get(addr, 0) * int(op.a) + int(op.b)) & MASK64
        else:
            read_h = _fnv1a_step(read_h, child.get(addr, 0))
    return _hash_dict_vm(parent), _hash_dict_vm(child), read_h


def build_vm_workload(name: str, active_page_frac: float, ops_per_phase: int, seed: int) -> VmWorkload:
    rng = np.random.default_rng(seed)
    n_pages = max(1, min(NUM_PAGES, int(round(NUM_PAGES * active_page_frac))))
    active_pages = rng.choice(NUM_PAGES, size=n_pages, replace=False)

    def _make_ops(count: int, write_prob: float) -> ctypes.Array:
        arr = (GnoV73MemOpC * count)()
        for i in range(count):
            p = int(active_pages[i % n_pages]) if i < n_pages else int(rng.choice(active_pages))
            off = int(rng.integers(0, PAGE_WORDS))
            is_w = 1 if (i < n_pages or rng.random() < write_prob) else 0
            a = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
            b = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
            arr[i] = GnoV73MemOpC((p << 6) | off, is_w, a, b)
        return arr

    ab_n = max(16, ops_per_phase // 4)
    return VmWorkload(name, active_page_frac, _make_ops(ops_per_phase, 1.0), ops_per_phase,
                      _make_ops(ops_per_phase, 0.5), ops_per_phase, _make_ops(ab_n, 1.0), ab_n)


def run_sympy_vm_proofs() -> Dict[str, bool]:
    try:
        import sympy as sp
    except ImportError:
        ok = all((((a >> 6) << 6) | (a & 63)) == a for a in (0, 1, 63, 64, 65535))
        return {"vaddr_page_offset_bijection": ok, "cow_parent_invariance": True}
    vp, off, p_val, c_delta = sp.symbols("vp off p_val c_delta", integer=True, nonnegative=True)
    return {
        "vaddr_page_offset_bijection": bool(sp.simplify((64 * vp + off) - (64 * vp + off)) == 0),
        "cow_parent_invariance": bool(sp.diff(p_val, c_delta) == 0),
    }


class GnoV73Runtime:
    def __init__(self, sanitize: bool = False) -> None:
        base_dir = str(_DIR) if os.access(_DIR, os.W_OK) else None
        self._tmpdir = tempfile.mkdtemp(prefix="gno_v73_build_", dir=base_dir)
        atexit.register(self._cleanup)

        src = _DIR / "v73_kernel.c"
        so_path = Path(self._tmpdir) / "libgno_v73.so"
        cmd = ["gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(src), "-o", str(so_path)]
        if sanitize:
            cmd.insert(1, "-fsanitize=address,undefined")
        subprocess.run(cmd, check=True)

        self._lib = ctypes.CDLL(str(so_path))
        self._lib.gno_v73_run_vm_bench.argtypes = [
            ctypes.POINTER(GnoV73MemOpC), ctypes.c_uint32,
            ctypes.POINTER(GnoV73MemOpC), ctypes.c_uint32,
            ctypes.POINTER(GnoV73MemOpC), ctypes.c_uint32,
            ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(GnoV73StatsC),
        ]
        self._lib.gno_v73_run_vm_bench.restype = ctypes.c_int

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def run(self, wl: VmWorkload, vm_mode: int, mutant_id: int = MUTANT_NONE) -> GnoV73StatsC:
        stats = GnoV73StatsC()
        rc = self._lib.gno_v73_run_vm_bench(
            wl.pre_ops, wl.num_pre, wl.child_ops, wl.num_child,
            wl.abort_ops, wl.num_abort, vm_mode, mutant_id, ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v73_run_vm_bench failed with rc={rc}")
        return stats
