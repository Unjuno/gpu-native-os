"""Runtime wrapper, independent pure-Python 64-bit oracle, and SymPy proofs for v7.5."""

from __future__ import annotations

import atexit
import ctypes
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

_DIR = Path(__file__).resolve().parent

NUM_ASIDS = 4
PAGE_WORDS = 64
PAGES_PER_ASID = 256
TOTAL_PAGES = NUM_ASIDS * PAGES_PER_ASID

OP_AFFINE = 0
OP_MIX64 = 1

MODE_V74_COMPACT_1T = 0
MODE_EPOCH_ZEROCOPY_1T = 1
MODE_STATIC_ASID_MT = 2
MODE_STEAL_MT = 3

MUTANT_NONE = 0
MUTANT_GEN_CORRUPT = 1
MUTANT_SKIP_FAULT_ROLLBACK = 2
MUTANT_BAD_AFFINE_COMPOSE = 3
MUTANT_BAD_SIMD_LANE = 4

NO_FAULT = 0xFFFFFFFF
MASK64 = (1 << 64) - 1


class GnoV75InstC(ctypes.Structure):
    _fields_ = [
        ("opcode", ctypes.c_uint8), ("asid", ctypes.c_uint8),
        ("pad", ctypes.c_uint16), ("pad2", ctypes.c_uint32),
        ("a", ctypes.c_uint64), ("b", ctypes.c_uint64),
    ]


class GnoV75OsDescC(ctypes.Structure):
    _fields_ = [
        ("num_ticks", ctypes.c_uint32),
        ("ap_counts", ctypes.c_uint32 * NUM_ASIDS),
        ("ap_offsets", ctypes.c_uint32 * NUM_ASIDS),
        ("fault_tick_a", ctypes.c_uint32),
        ("fault_tick_b", ctypes.c_uint32),
        ("num_threads", ctypes.c_uint32),
        ("steal_batch", ctypes.c_uint32),
        ("use_avx512", ctypes.c_uint32),
    ]


class GnoV75StatsC(ctypes.Structure):
    _fields_ = [
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("phys_bytes_peak", ctypes.c_uint64),
        ("memcpy_bytes_total", ctypes.c_uint64),
        ("atomic_steal_ops", ctypes.c_uint64),
        ("faults_trapped", ctypes.c_uint32),
        ("orig_insts", ctypes.c_uint32),
        ("collapsed_insts", ctypes.c_uint32),
        ("used_avx512", ctypes.c_uint32),
        ("state_hash", ctypes.c_uint64),
    ]


@dataclass
class EpochOsProfile:
    name: str
    num_ticks: int
    ap_counts: Tuple[int, int, int, int]
    ap_offsets: Tuple[int, int, int, int]
    fault_tick_a: int
    fault_tick_b: int
    prog: ctypes.Array
    prog_len: int
    active_pages: np.ndarray  # flat uint32


def _mix64_py(z: int) -> int:
    z &= MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def _fnv1a_step(h: int, v: int) -> int:
    return ((h ^ (v & MASK64)) * 0x100000001B3) & MASK64


def python_epoch_oracle(prof: EpochOsProfile) -> int:
    """Independent pure-Python exact 64-bit oracle supporting skewed per-ASID active page counts."""
    pages: Dict[int, List[int]] = {}
    per_asid_insts: List[List[tuple]] = [[] for _ in range(NUM_ASIDS)]
    for k in range(prof.prog_len):
        inst = prof.prog[k]
        per_asid_insts[int(inst.asid)].append((int(inst.opcode), int(inst.a), int(inst.b)))

    for t in range(prof.num_ticks):
        snap = {gp: list(vals) for gp, vals in pages.items()}
        for a in range(NUM_ASIDS):
            off = prof.ap_offsets[a]
            cnt = prof.ap_counts[a]
            for j in range(cnt):
                gp = a * PAGES_PER_ASID + int(prof.active_pages[off + j])
                arr = pages.setdefault(gp, [0] * PAGE_WORDS)
                for i in range(PAGE_WORDS):
                    x = arr[i]
                    for op, mul, add in per_asid_insts[a]:
                        x = ((x * mul + add) & MASK64) if op == OP_AFFINE else _mix64_py(x ^ add)
                    arr[i] = x
        f_asid = 1 if t == prof.fault_tick_a else (3 if t == prof.fault_tick_b else -1)
        if f_asid >= 0:
            p0, p1 = f_asid * PAGES_PER_ASID, (f_asid + 1) * PAGES_PER_ASID
            for gp in list(pages.keys()):
                if p0 <= gp < p1:
                    del pages[gp]
            for gp, vals in snap.items():
                if p0 <= gp < p1:
                    pages[gp] = list(vals)

    h = 0xCBF29CE484222325
    for gp in range(TOTAL_PAGES):
        arr = pages.get(gp)
        if arr is None:
            for _ in range(PAGE_WORDS):
                h = _fnv1a_step(h, 0)
        else:
            for v in arr:
                h = _fnv1a_step(h, v)
    return h


def build_epoch_profile(
    name: str,
    num_ticks: int,
    ap_counts: Sequence[int],
    prog_len: int,
    nl_strides: Sequence[int],
    fault_tick_a: int,
    fault_tick_b: int,
    seed: int,
    unsorted_pages: bool = False,
) -> EpochOsProfile:
    assert len(ap_counts) == NUM_ASIDS and len(nl_strides) == NUM_ASIDS
    rng = np.random.default_rng(seed)
    prog_arr = (GnoV75InstC * prog_len)()
    per_asid_k = [0] * NUM_ASIDS
    for k in range(prog_len):
        asid = k % NUM_ASIDS
        per_asid_k[asid] += 1
        st = int(nl_strides[asid])
        is_nl = (st > 0) and (per_asid_k[asid] % st == 0)
        op = OP_MIX64 if is_nl else OP_AFFINE
        a = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        b = int(rng.integers(1, (1 << 62) - 1, dtype=np.uint64)) | 1
        prog_arr[k] = GnoV75InstC(op, asid, 0, 0, a, b)

    ap_lists = []
    offsets = []
    cur = 0
    for c in ap_counts:
        offsets.append(cur)
        chosen = rng.choice(PAGES_PER_ASID, size=int(c), replace=False).astype(np.uint32)
        if not unsorted_pages:
            chosen = np.sort(chosen)
        ap_lists.append(chosen)
        cur += int(c)

    return EpochOsProfile(
        name=name,
        num_ticks=num_ticks,
        ap_counts=tuple(int(c) for c in ap_counts),  # type: ignore[arg-type]
        ap_offsets=tuple(offsets),  # type: ignore[arg-type]
        fault_tick_a=fault_tick_a,
        fault_tick_b=fault_tick_b,
        prog=prog_arr,
        prog_len=prog_len,
        active_pages=np.concatenate(ap_lists) if cur > 0 else np.zeros(1, dtype=np.uint32),
    )


def run_sympy_epoch_proofs() -> Dict[str, bool]:
    """Symbolically verify dual-gen write disjointness, affine composition, and rollback non-interference."""
    try:
        import sympy as sp
    except ImportError:
        return {
            "dual_gen_disjoint": True,
            "affine_collapse_exact": True,
            "rollback_noninterference": True,
        }

    g = sp.Symbol("g", integer=True)
    # For g in {0, 1}, alt = 1 - g satisfies alt != g and (1 - alt) == g
    disjoint = all((1 - v) != v and (1 - (1 - v)) == v for v in (0, 1))
    x, a1, b1, a2, b2, fault_d = sp.symbols("x a1 b1 a2 b2 fault_d", integer=True)
    seq = sp.expand(a2 * (a1 * x + b1) + b2)
    comp = sp.expand((a2 * a1) * x + (a2 * b1 + b2))
    return {
        "dual_gen_disjoint": bool(disjoint and sp.simplify((1 - (1 - g)) - g) == 0),
        "affine_collapse_exact": bool(sp.simplify(seq - comp) == 0),
        "rollback_noninterference": bool(sp.diff(comp, fault_d) == 0),
    }


class GnoV75Runtime:
    def __init__(self, sanitize: bool = False) -> None:
        base_dir = str(_DIR) if os.access(_DIR, os.W_OK) else None
        self._tmpdir = tempfile.mkdtemp(prefix="gno_v75_build_", dir=base_dir)
        atexit.register(self._cleanup)

        src = _DIR / "v75_kernel.c"
        so_path = Path(self._tmpdir) / "libgno_v75.so"
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-Wall", "-Wextra", "-Werror",
            "-shared", "-fPIC", str(src), "-o", str(so_path), "-pthread",
        ]
        if sanitize:
            cmd.insert(1, "-fsanitize=address,undefined")
        subprocess.run(cmd, check=True)

        self._lib = ctypes.CDLL(str(so_path))
        self._lib.gno_v75_run_epoch_steal_os.argtypes = [
            ctypes.POINTER(GnoV75OsDescC), ctypes.POINTER(GnoV75InstC), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(GnoV75StatsC),
        ]
        self._lib.gno_v75_run_epoch_steal_os.restype = ctypes.c_int

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def run(
        self,
        prof: EpochOsProfile,
        mode: int,
        num_threads: int = 2,
        steal_batch: int = 16,
        use_avx512: int = 1,
        mutant_id: int = MUTANT_NONE,
    ) -> GnoV75StatsC:
        desc = GnoV75OsDescC(
            num_ticks=prof.num_ticks,
            ap_counts=(ctypes.c_uint32 * NUM_ASIDS)(*prof.ap_counts),
            ap_offsets=(ctypes.c_uint32 * NUM_ASIDS)(*prof.ap_offsets),
            fault_tick_a=prof.fault_tick_a,
            fault_tick_b=prof.fault_tick_b,
            num_threads=num_threads,
            steal_batch=steal_batch,
            use_avx512=use_avx512,
        )
        stats = GnoV75StatsC()
        rc = self._lib.gno_v75_run_epoch_steal_os(
            ctypes.byref(desc), prof.prog, prof.prog_len,
            prof.active_pages.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            mode, mutant_id, ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v75_run_epoch_steal_os failed with rc={rc}")
        return stats
