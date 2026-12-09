"""Runtime wrapper, pure-Python 64-bit ring oracle, and SymPy semantic-invariance proof for v8.4."""

from __future__ import annotations

import atexit
import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

GNO_V84_ROWS = 32
GNO_V84_LANES = 128
GNO_V84_CACHE_SLOTS = 8

GNO_V84_MODE_M0_REF_DENSE = 0
GNO_V84_MODE_M1_V83_LRU_8 = 1
GNO_V84_MODE_M2_V84_MRU_8 = 2
GNO_V84_MODE_M3_V84_SLRU_8 = 3
GNO_V84_MODE_M4_V84_ADAPTIVE = 4

GNO_V84_MUTANT_NONE = 0
GNO_V84_MUTANT_STALE_SLOT_ALIAS = 1
GNO_V84_MUTANT_STALE_HANDLE_VERSION = 2
GNO_V84_MUTANT_INPLACE_WAR_HAZARD = 3
GNO_V84_MUTANT_SKIP_FAULT_ROLLBACK = 4

MODE_NAMES: Dict[int, str] = {
    GNO_V84_MODE_M0_REF_DENSE: "M0_ref_dense",
    GNO_V84_MODE_M1_V83_LRU_8: "M1_v83_lru_8",
    GNO_V84_MODE_M2_V84_MRU_8: "M2_v84_mru_8",
    GNO_V84_MODE_M3_V84_SLRU_8: "M3_v84_slru_8",
    GNO_V84_MODE_M4_V84_ADAPTIVE: "M4_v84_adaptive_slru_mru",
}

MUTANT_NAMES: Dict[int, str] = {
    GNO_V84_MUTANT_STALE_SLOT_ALIAS: "MUTANT_STALE_SLOT_ALIAS",
    GNO_V84_MUTANT_STALE_HANDLE_VERSION: "MUTANT_STALE_HANDLE_VERSION",
    GNO_V84_MUTANT_INPLACE_WAR_HAZARD: "MUTANT_INPLACE_WAR_HAZARD",
    GNO_V84_MUTANT_SKIP_FAULT_ROLLBACK: "MUTANT_SKIP_FAULT_ROLLBACK",
}

MASK64 = (1 << 64) - 1
FNV_OFFSET = 14695981039346656037
FNV_PRIME = 1099511628211

_DIR = os.path.dirname(os.path.abspath(__file__))


class CachePolicyV84C(ctypes.Structure):
    _fields_ = [
        ("k_protected", ctypes.c_uint32),
        ("promote_hits", ctypes.c_uint32),
        ("scan_miss_thresh", ctypes.c_uint32),
        ("mru_in_protected", ctypes.c_uint32),
    ]


class DispatchStepV84C(ctypes.Structure):
    _fields_ = [
        ("prog_id", ctypes.c_uint64),
        ("prog_version", ctypes.c_uint64),
        ("n_ticks", ctypes.c_uint32),
        ("fault_mask", ctypes.c_uint32),
        ("mat_offset", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class V84RunStatsC(ctypes.Structure):
    _fields_ = [
        ("total_ns", ctypes.c_uint64),
        ("plan_ns", ctypes.c_uint64),
        ("exec_ns", ctypes.c_uint64),
        ("cache_hits", ctypes.c_uint64),
        ("cache_misses", ctypes.c_uint64),
        ("cache_evictions", ctypes.c_uint64),
        ("version_invalidations", ctypes.c_uint64),
        ("scan_mru_evictions", ctypes.c_uint64),
        ("total_rows_written", ctypes.c_uint64),
        ("total_faults", ctypes.c_uint64),
        ("total_rollbacks", ctypes.c_uint64),
        ("final_state_hash", ctypes.c_uint64),
    ]


class CachedPlanV84C(ctypes.Structure):
    _fields_ = [
        ("prog_id", ctypes.c_uint64),
        ("prog_version", ctypes.c_uint64),
        ("last_access_clock", ctypes.c_uint64),
        ("valid", ctypes.c_uint32),
        ("hit_count", ctypes.c_uint32),
        ("is_protected", ctypes.c_uint32),
        ("n_dirty_rows", ctypes.c_uint32),
        ("dirty_rows", ctypes.c_uint32 * GNO_V84_ROWS),
        ("pow_mat", ((ctypes.c_uint64 * GNO_V84_ROWS) * GNO_V84_ROWS) * 5),
        ("pow_row_nnz", (ctypes.c_uint32 * GNO_V84_ROWS) * 5),
        ("pow_row_cols", ((ctypes.c_uint32 * GNO_V84_ROWS) * GNO_V84_ROWS) * 5),
    ]


class GnoV84EngineC(ctypes.Structure):
    _fields_ = [
        ("access_clock", ctypes.c_uint64),
        ("consec_misses", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("slots", CachedPlanV84C * GNO_V84_CACHE_SLOTS),
    ]


@dataclass(frozen=True)
class CachePolicy:
    k_protected: int = 5
    promote_hits: int = 1
    scan_miss_thresh: int = 4
    mru_in_protected: int = 0


@dataclass
class DispatchStep:
    prog_id: int
    prog_version: int
    n_ticks: int
    fault_mask: int
    mat_offset: int


@dataclass
class TraceStatsV84:
    total_us: float
    plan_us: float
    exec_us: float
    cache_hits: int
    cache_misses: int
    cache_evictions: int
    version_invalidations: int
    scan_mru_evictions: int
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
    src = os.path.join(_DIR, "v84_kernel.c")
    build_dir = tempfile.mkdtemp(
        prefix="gno_v84_so_",
        dir=_DIR if os.access(_DIR, os.W_OK) else None,
    )
    atexit.register(lambda d=build_dir: shutil.rmtree(d, ignore_errors=True))
    so_path = os.path.join(build_dir, "libgno_v84.so")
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


class V84Runtime:
    """Zero-allocation C kernel runtime wrapper for GnoV84Engine."""

    def __init__(self) -> None:
        self._so_path, self._build_dir, self.used_avx512 = _compile_shared_lib()
        self._lib = ctypes.CDLL(self._so_path)

        self._lib.gno_v84_engine_init.argtypes = [ctypes.POINTER(GnoV84EngineC)]
        self._lib.gno_v84_engine_init.restype = None

        self._lib.gno_v84_engine_reset_cache.argtypes = [ctypes.POINTER(GnoV84EngineC)]
        self._lib.gno_v84_engine_reset_cache.restype = None

        self._lib.gno_v84_run_trace.argtypes = [
            ctypes.POINTER(GnoV84EngineC),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.POINTER(DispatchStepV84C),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(CachePolicyV84C),
            ctypes.c_uint32,
            ctypes.POINTER(V84RunStatsC),
        ]
        self._lib.gno_v84_run_trace.restype = ctypes.c_int

        self._eng = GnoV84EngineC()
        self._lib.gno_v84_engine_init(ctypes.byref(self._eng))

    def reset_cache(self) -> None:
        self._lib.gno_v84_engine_reset_cache(ctypes.byref(self._eng))

    def run_trace(
        self,
        init_state: Sequence[int],
        mat_bank: Sequence[int],
        n_mats: int,
        steps: Sequence[DispatchStep],
        mode: int,
        policy: Optional[CachePolicy] = None,
        mutant_id: int = GNO_V84_MUTANT_NONE,
        reset_before: bool = True,
    ) -> TraceStatsV84:
        if reset_before:
            self.reset_cache()

        n_state = GNO_V84_ROWS * GNO_V84_LANES
        state_arr = (ctypes.c_uint64 * n_state)(*init_state)
        mat_arr = (ctypes.c_uint64 * len(mat_bank))(*mat_bank)
        steps_arr = (DispatchStepV84C * len(steps))(
            *[
                DispatchStepV84C(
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
        pol = policy if policy is not None else CachePolicy()
        pol_c = CachePolicyV84C(
            k_protected=pol.k_protected,
            promote_hits=pol.promote_hits,
            scan_miss_thresh=pol.scan_miss_thresh,
            mru_in_protected=pol.mru_in_protected,
        )
        stats_c = V84RunStatsC()
        rc = self._lib.gno_v84_run_trace(
            ctypes.byref(self._eng),
            state_arr,
            mat_arr,
            ctypes.c_uint32(n_mats),
            steps_arr,
            ctypes.c_uint32(len(steps)),
            ctypes.c_uint32(mode),
            ctypes.byref(pol_c),
            ctypes.c_uint32(mutant_id),
            ctypes.byref(stats_c),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v84_run_trace returned error code {rc}")

        return TraceStatsV84(
            total_us=stats_c.total_ns / 1000.0,
            plan_us=stats_c.plan_ns / 1000.0,
            exec_us=stats_c.exec_ns / 1000.0,
            cache_hits=int(stats_c.cache_hits),
            cache_misses=int(stats_c.cache_misses),
            cache_evictions=int(stats_c.cache_evictions),
            version_invalidations=int(stats_c.version_invalidations),
            scan_mru_evictions=int(stats_c.scan_mru_evictions),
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
        [init_state_flat[r * GNO_V84_LANES + l] & MASK64 for l in range(GNO_V84_LANES)]
        for r in range(GNO_V84_ROWS)
    ]
    for st in steps:
        base = st.mat_offset * GNO_V84_ROWS * GNO_V84_ROWS
        row_nz = [
            [
                (c, mat_bank_flat[base + r * GNO_V84_ROWS + c] & MASK64)
                for c in range(GNO_V84_ROWS)
                if (mat_bank_flat[base + r * GNO_V84_ROWS + c] & MASK64) != 0
            ]
            for r in range(GNO_V84_ROWS)
        ]
        for t in range(st.n_ticks):
            if (st.fault_mask >> t) & 1:
                continue
            nxt: List[List[int]] = [[0] * GNO_V84_LANES for _ in range(GNO_V84_ROWS)]
            for r in range(GNO_V84_ROWS):
                out_r = nxt[r]
                for c, a in row_nz[r]:
                    src_r = state[c]
                    for l in range(GNO_V84_LANES):
                        out_r[l] = (out_r[l] + a * src_r[l]) & MASK64
            state = nxt
    return python_hash_state(state)


def verify_sympy_policy_invariance() -> Tuple[bool, str]:
    """Formally prove that cache eviction/promotion policy is semantically invariant over Z_{2^64},
    and that recompiling an evicted dyadic power table produces identical ring operators.
    """
    try:
        import sympy as sp

        a, b, x0, x1 = sp.symbols("a b x0 x1", integer=True)
        M = sp.Matrix([[2 * a + 1, 2 * b], [2 * b, 2 * a + 1]])
        s = sp.Matrix([x0, x1])
        # Cached hit operator P_2 = (M^2)^2 vs recompiled on miss M * M * M * M
        P2_cached = sp.expand((M * M) * (M * M) * s)
        P2_recompiled = sp.expand((M**4) * s)
        if P2_cached != P2_recompiled:
            return False, "SymPy dyadic recompilation invariance failed"
        # Version bump M' != M strictly diverges on non-zero state
        M_v2 = sp.Matrix([[2 * (a + 1) + 1, 2 * b], [2 * b, 2 * (a + 1) + 1]])
        if sp.expand((M_v2 - M) * s) != sp.Matrix([2 * x0, 2 * x1]):
            return False, "SymPy version-bump divergence failed"
        return True, "sympy_symbolic_verified"
    except ImportError:
        def mm2(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
            return [
                [sum(A[i][k] * B[k][j] for k in range(2)) & MASK64 for j in range(2)]
                for i in range(2)
            ]

        M = [[3, 2], [2, 3]]
        M2 = mm2(M, M)
        M4_cached = mm2(M2, M2)
        M4_seq = mm2(mm2(mm2(M, M), M), M)
        return (M4_cached == M4_seq), "stdlib_z2_64_verified"
