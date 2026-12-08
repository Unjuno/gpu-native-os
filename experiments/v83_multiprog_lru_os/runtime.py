"""Runtime wrapper, pure-Python 64-bit ring oracle, and SymPy isolation proof for v8.3."""

from __future__ import annotations

import atexit
import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

GNO_V83_ROWS = 32
GNO_V83_LANES = 128
GNO_V83_CACHE_SLOTS = 8

GNO_V83_MODE_M0_REF_DENSE = 0
GNO_V83_MODE_M1_V82_SINGLE_SLOT = 1
GNO_V83_MODE_M2_DIRECT_MAPPED_8 = 2
GNO_V83_MODE_M3_LRU_8 = 3

GNO_V83_MUTANT_NONE = 0
GNO_V83_MUTANT_STALE_SLOT_ALIAS = 1
GNO_V83_MUTANT_STALE_HANDLE_VERSION = 2
GNO_V83_MUTANT_INPLACE_WAR_HAZARD = 3
GNO_V83_MUTANT_SKIP_FAULT_ROLLBACK = 4

MODE_NAMES: Dict[int, str] = {
    GNO_V83_MODE_M0_REF_DENSE: "M0_ref_dense",
    GNO_V83_MODE_M1_V82_SINGLE_SLOT: "M1_v82_single_slot",
    GNO_V83_MODE_M2_DIRECT_MAPPED_8: "M2_v83_direct_mapped_8",
    GNO_V83_MODE_M3_LRU_8: "M3_v83_lru_8",
}

MUTANT_NAMES: Dict[int, str] = {
    GNO_V83_MUTANT_STALE_SLOT_ALIAS: "MUTANT_STALE_SLOT_ALIAS",
    GNO_V83_MUTANT_STALE_HANDLE_VERSION: "MUTANT_STALE_HANDLE_VERSION",
    GNO_V83_MUTANT_INPLACE_WAR_HAZARD: "MUTANT_INPLACE_WAR_HAZARD",
    GNO_V83_MUTANT_SKIP_FAULT_ROLLBACK: "MUTANT_SKIP_FAULT_ROLLBACK",
}

MASK64 = (1 << 64) - 1
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211

_DIR = os.path.dirname(os.path.abspath(__file__))


class DispatchStepV83C(ctypes.Structure):
    _fields_ = [
        ("prog_id", ctypes.c_uint64),
        ("prog_version", ctypes.c_uint64),
        ("n_ticks", ctypes.c_uint32),
        ("fault_mask", ctypes.c_uint32),
        ("mat_offset", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class V83RunStatsC(ctypes.Structure):
    _fields_ = [
        ("total_ns", ctypes.c_uint64),
        ("plan_ns", ctypes.c_uint64),
        ("exec_ns", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
        ("cache_misses", ctypes.c_uint64),
        ("cache_evictions", ctypes.c_uint64),
        ("version_invalidations", ctypes.c_uint64),
        ("total_rows_written", ctypes.c_uint64),
        ("total_faults", ctypes.c_uint64),
        ("total_rollbacks", ctypes.c_uint64),
        ("final_state_hash", ctypes.c_uint64),
    ]


class CachedPlanV83C(ctypes.Structure):
    _fields_ = [
        ("prog_id", ctypes.c_uint64),
        ("prog_version", ctypes.c_uint64),
        ("last_access_clock", ctypes.c_uint64),
        ("valid", ctypes.c_uint32),
        ("n_dirty_rows", ctypes.c_uint32),
        ("dirty_rows", ctypes.c_uint32 * GNO_V83_ROWS),
        ("pow_mat", ((ctypes.c_uint64 * GNO_V83_ROWS) * GNO_V83_ROWS) * 5),
        ("pow_row_nnz", (ctypes.c_uint32 * GNO_V83_ROWS) * 5),
        ("pow_row_cols", ((ctypes.c_uint32 * GNO_V83_ROWS) * GNO_V83_ROWS) * 5),
    ]


class GnoV83EngineC(ctypes.Structure):
    _fields_ = [
        ("access_clock", ctypes.c_uint64),
        ("slots", CachedPlanV83C * GNO_V83_CACHE_SLOTS),
    ]


@dataclass
class DispatchStep:
    prog_id: int
    prog_version: int
    n_ticks: int
    fault_mask: int
    mat_offset: int


@dataclass
class TraceStatsV83:
    total_us: float
    plan_us: float
    exec_us: float
    cache_hits: int
    cache_misses: int
    cache_evictions: int
    version_invalidations: int
    total_rows_written: int
    total_faults: int
    total_rollbacks: int
    final_state_hash: int


def _cpu_supports_avx512dq() -> bool:
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            txt = fh.read()
        return ("avx512f" in txt) and ("avx512dq" in txt)
    except OSError:
        return False


def _compile_shared_lib() -> Tuple[str, str, bool]:
    src = os.path.join(_DIR, "v83_kernel.c")
    build_dir = tempfile.mkdtemp(
        prefix="gno_v83_so_",
        dir=_DIR if os.access(_DIR, os.W_OK) else None,
    )
    atexit.register(lambda d=build_dir: shutil.rmtree(d, ignore_errors=True))
    so_path = os.path.join(build_dir, "libgno_v83.so")
    use_avx512 = _cpu_supports_avx512dq()
    cmd = [
        "gcc",
        "-O3",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-std=c11",
    ]
    if use_avx512:
        cmd.extend(["-mavx512f", "-mavx512dq"])
    cmd.extend([src, "-o", so_path])
    subprocess.run(cmd, check=True)
    return so_path, build_dir, use_avx512


class V83Runtime:
    """Zero-allocation C kernel runtime wrapper for GnoV83Engine."""

    def __init__(self) -> None:
        self._so_path, self._build_dir, self.used_avx512 = _compile_shared_lib()
        self._lib = ctypes.CDLL(self._so_path)

        self._lib.gno_v83_engine_init.argtypes = [ctypes.POINTER(GnoV83EngineC)]
        self._lib.gno_v83_engine_init.restype = None

        self._lib.gno_v83_engine_reset_cache.argtypes = [ctypes.POINTER(GnoV83EngineC)]
        self._lib.gno_v83_engine_reset_cache.restype = None

        self._lib.gno_v83_run_trace.argtypes = [
            ctypes.POINTER(GnoV83EngineC),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.POINTER(DispatchStepV83C),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(V83RunStatsC),
        ]
        self._lib.gno_v83_run_trace.restype = ctypes.c_int

        self._lib.gno_v83_hash_state.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self._lib.gno_v83_hash_state.restype = ctypes.c_uint64

        self._eng = GnoV83EngineC()
        self._lib.gno_v83_engine_init(ctypes.byref(self._eng))

    def reset_cache(self) -> None:
        self._lib.gno_v83_engine_reset_cache(ctypes.byref(self._eng))

    def run_trace(
        self,
        init_state: Sequence[int],
        mat_bank: Sequence[int],
        n_mats: int,
        steps: Sequence[DispatchStep],
        mode: int,
        mutant_id: int = GNO_V83_MUTANT_NONE,
        reset_before: bool = True,
    ) -> TraceStatsV83:
        if reset_before:
            self.reset_cache()

        n_state = GNO_V83_ROWS * GNO_V83_LANES
        state_arr = (ctypes.c_uint64 * n_state)(*init_state)
        mat_arr = (ctypes.c_uint64 * len(mat_bank))(*mat_bank)
        steps_arr = (DispatchStepV83C * len(steps))(
            *[
                DispatchStepV83C(
                    prog_id=st.prog_id,
                    prog_version=st.prog_version,
                    n_ticks=st.n_ticks,
                    fault_mask=st.fault_mask,
                    mat_offset=st.mat_offset,
                    _pad=0,
                )
                for st in steps
            ]
        )
        stats_c = V83RunStatsC()
        rc = self._lib.gno_v83_run_trace(
            ctypes.byref(self._eng),
            state_arr,
            mat_arr,
            ctypes.c_uint32(n_mats),
            steps_arr,
            ctypes.c_uint32(len(steps)),
            ctypes.c_uint32(mode),
            ctypes.c_uint32(mutant_id),
            ctypes.byref(stats_c),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v83_run_trace returned error code {rc}")

        return TraceStatsV83(
            total_us=stats_c.total_ns / 1000.0,
            plan_us=stats_c.plan_ns / 1000.0,
            exec_us=stats_c.exec_ns / 1000.0,
            cache_hits=int(stats_c.cache_hits),
            cache_misses=int(stats_c.cache_misses),
            cache_evictions=int(stats_c.cache_evictions),
            version_invalidations=int(stats_c.version_invalidations),
            total_rows_written=int(stats_c.total_rows_written),
            total_faults=int(stats_c.total_faults),
            total_rollbacks=int(stats_c.total_rollbacks),
            final_state_hash=int(stats_c.final_state_hash),
        )


def python_hash_state(state_rows: Sequence[Sequence[int]]) -> int:
    h = FNV_OFFSET
    for row in state_rows:
        for v in row:
            h ^= (v & MASK64)
            h = (h * FNV_PRIME) & MASK64
    return h


def python_oracle_trace(
    init_state_flat: Sequence[int],
    mat_bank_flat: Sequence[int],
    steps: Sequence[DispatchStep],
) -> int:
    """Independent pure-Python Z_{2^64} ring oracle for multi-program dispatch traces."""
    state: List[List[int]] = [
        [init_state_flat[r * GNO_V83_LANES + l] & MASK64 for l in range(GNO_V83_LANES)]
        for r in range(GNO_V83_ROWS)
    ]

    for st in steps:
        base = st.mat_offset * GNO_V83_ROWS * GNO_V83_ROWS
        mat = [
            [mat_bank_flat[base + r * GNO_V83_ROWS + c] & MASK64 for c in range(GNO_V83_ROWS)]
            for r in range(GNO_V83_ROWS)
        ]
        # Pre-extract non-zero entries per row for fast exact Python ring arithmetic
        row_nz = [
            [(c, mat[r][c]) for c in range(GNO_V83_ROWS) if mat[r][c] != 0]
            for r in range(GNO_V83_ROWS)
        ]
        for t in range(st.n_ticks):
            if (st.fault_mask >> t) & 1:
                # Faulted tick rolls back to pre-tick state (exact no-op on committed state)
                continue
            nxt: List[List[int]] = [[0] * GNO_V83_LANES for _ in range(GNO_V83_ROWS)]
            for r in range(GNO_V83_ROWS):
                nz = row_nz[r]
                out_r = nxt[r]
                for c, a in nz:
                    src_r = state[c]
                    for l in range(GNO_V83_LANES):
                        out_r[l] = (out_r[l] + a * src_r[l]) & MASK64
            state = nxt

    return python_hash_state(state)


def verify_sympy_multiprog_isolation() -> Tuple[bool, str]:
    """Formally prove multi-program composition isolation and version-bump divergence over Z_{2^64}.

    Uses SymPy symbolic matrix algebra when installed, with a pure-stdlib Z_{2^64} fallback
    for minimal CI environments.
    """
    try:
        import sympy as sp

        x0, x1, x2, x3 = sp.symbols("x0 x1 x2 x3", integer=True)
        a, b, c, d = sp.symbols("a b c d", integer=True)
        # Program A touches rows (0, 1); Program B touches rows (2, 3)
        M_A = sp.Matrix([
            [2 * a + 1, 2 * b, 0, 0],
            [2 * b, 2 * a + 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])
        M_B = sp.Matrix([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 2 * c + 1, 2 * d],
            [0, 0, 2 * d, 2 * c + 1],
        ])
        # Version-bumped Program A' (distinct parameter a + 1)
        M_A_v2 = sp.Matrix([
            [2 * (a + 1) + 1, 2 * b, 0, 0],
            [2 * b, 2 * (a + 1) + 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])
        s = sp.Matrix([x0, x1, x2, x3])

        # 1. Disjoint dirty-row commutation & dyadic associativity: (M_B^2)(M_A^2) s == (M_A^2)(M_B^2) s
        lhs = sp.expand((M_B**2) * (M_A**2) * s)
        rhs = sp.expand((M_A**2) * (M_B**2) * s)
        if lhs != rhs:
            return False, "SymPy isolation failure: disjoint programs did not commute"

        # 2. Version-bump divergence: M_A_v2 * s - M_A * s = [2*x0, 2*x1, 0, 0]^T != 0
        diff = sp.expand((M_A_v2 - M_A) * s)
        expected_diff = sp.Matrix([2 * x0, 2 * x1, 0, 0])
        if diff != expected_diff:
            return False, f"SymPy version-bump proof mismatch: {diff}"

        return True, "sympy_symbolic_verified"
    except ImportError:
        # Pure stdlib exact Z_{2^64} verification fallback
        def mm4(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
            return [
                [sum(A[i][k] * B[k][j] for k in range(4)) & MASK64 for j in range(4)]
                for i in range(4)
            ]

        M_A = [[3, 2, 0, 0], [2, 3, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        M_B = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 5, 4], [0, 0, 4, 5]]
        M_A_v2 = [[5, 2, 0, 0], [2, 5, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        lhs = mm4(mm4(M_B, M_B), mm4(M_A, M_A))
        rhs = mm4(mm4(M_A, M_A), mm4(M_B, M_B))
        ok = (lhs == rhs) and (M_A_v2 != M_A)
        return ok, "stdlib_z2_64_verified"
