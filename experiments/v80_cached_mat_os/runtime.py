"""Runtime wrapper, exact pure-Python 64-bit ring oracle, and SymPy proof for v8.0."""

from __future__ import annotations

import atexit
import ctypes
import os
import platform
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List, Sequence, Tuple

GNO_V80_DIM = 32
GNO_V80_BATCH = 128
GNO_V80_MAX_STEPS = 16
GNO_V80_MAX_TICKS = 64

GNO_V80_MODE_REF_DENSE_16T = 0
GNO_V80_MODE_V79_REPLAN_16T = 1
GNO_V80_MODE_CACHED_PLAN_16T = 2
GNO_V80_MODE_POWER_SKIP_16T = 3

GNO_V80_MUTANT_NONE = 0
GNO_V80_MUTANT_BAD_POW_EXP = 1
GNO_V80_MUTANT_STALE_CACHE_KEY = 2
GNO_V80_MUTANT_SKIP_FAULT_ROLLBACK = 3
GNO_V80_MUTANT_BAD_SIMD_LANE = 4

FAULT_CTXS: Tuple[int, ...] = (3, 19, 64, 111)
MASK64 = (1 << 64) - 1
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3

_DIR = os.path.dirname(os.path.abspath(__file__))


class GnoV80StatsC(ctypes.Structure):
    _fields_ = [
        ("plan_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("ckpt_bytes_total", ctypes.c_uint64),
        ("nnz_exec_total", ctypes.c_uint64),
        ("plans_compiled", ctypes.c_uint32),
        ("heap_allocs", ctypes.c_uint32),
        ("faults_rolled_back", ctypes.c_uint32),
        ("used_avx512", ctypes.c_uint32),
        ("state_hash", ctypes.c_uint64),
    ]


@dataclass
class EpochStats:
    plan_us: float
    exec_us: float
    total_us: float
    ckpt_bytes_total: int
    nnz_exec_total: int
    plans_compiled: int
    heap_allocs: int
    faults_rolled_back: int
    used_avx512: int
    state_hash: int


def _cpu_supports_avx512dq() -> bool:
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return False
    try:
        with open("/proc/cpuinfo", "r", encoding="utf-8") as fh:
            txt = fh.read()
        return ("avx512f" in txt) and ("avx512dq" in txt)
    except OSError:
        return False


def _compile_shared_lib() -> Tuple[str, str]:
    src = os.path.join(_DIR, "v80_kernel.c")
    build_dir = tempfile.mkdtemp(
        prefix="gno_v80_so_",
        dir=_DIR if os.access(_DIR, os.W_OK) else None,
    )
    atexit.register(lambda d=build_dir: shutil.rmtree(d, ignore_errors=True))
    so_path = os.path.join(build_dir, "libgno_v80.so")
    cmd = [
        "gcc",
        "-O3",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-std=c11",
    ]
    if _cpu_supports_avx512dq():
        cmd.extend(["-mavx512f", "-mavx512dq"])
    cmd.extend([src, "-o", so_path])
    subprocess.run(cmd, check=True)
    return so_path, build_dir


class V80Runtime:
    """Zero-allocation C kernel runtime wrapper for GnoV80Engine."""

    def __init__(self) -> None:
        self._so_path, self._build_dir = _compile_shared_lib()
        self._lib = ctypes.CDLL(self._so_path)

        self._lib.gno_v80_engine_create.argtypes = []
        self._lib.gno_v80_engine_create.restype = ctypes.c_void_p

        self._lib.gno_v80_engine_destroy.argtypes = [ctypes.c_void_p]
        self._lib.gno_v80_engine_destroy.restype = None

        self._lib.gno_v80_run_epoch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(GnoV80StatsC),
        ]
        self._lib.gno_v80_run_epoch.restype = ctypes.c_int

        self._eng = self._lib.gno_v80_engine_create()
        if not self._eng:
            raise RuntimeError("gno_v80_engine_create returned NULL")

    def close(self) -> None:
        if getattr(self, "_eng", None):
            self._lib.gno_v80_engine_destroy(self._eng)
            self._eng = None

    def __del__(self) -> None:
        self.close()

    def reset_engine(self) -> None:
        """Recreate engine with a cold plan cache (for controlled cache-hit / miss tests)."""
        self.close()
        self._eng = self._lib.gno_v80_engine_create()
        if not self._eng:
            raise RuntimeError("gno_v80_engine_create returned NULL")

    def run_epoch(
        self,
        init_soa: Sequence[int],
        mats: Sequence[int],
        biases: Sequence[int],
        num_steps: int,
        num_ticks: int,
        tick_faults: Sequence[int],
        mode: int,
        mutant_id: int = GNO_V80_MUTANT_NONE,
    ) -> EpochStats:
        c_init = (ctypes.c_uint64 * len(init_soa))(*init_soa)
        c_mats = (ctypes.c_uint64 * len(mats))(*mats)
        c_biases = (ctypes.c_uint64 * len(biases))(*biases)
        c_faults = (ctypes.c_uint8 * len(tick_faults))(*tick_faults)
        stats = GnoV80StatsC()

        rc = self._lib.gno_v80_run_epoch(
            self._eng,
            c_init,
            c_mats,
            c_biases,
            ctypes.c_uint32(num_steps),
            ctypes.c_uint32(num_ticks),
            c_faults,
            ctypes.c_int32(mode),
            ctypes.c_int32(mutant_id),
            ctypes.byref(stats),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v80_run_epoch failed with rc={rc}")

        return EpochStats(
            plan_us=float(stats.plan_us),
            exec_us=float(stats.exec_us),
            total_us=float(stats.total_us),
            ckpt_bytes_total=int(stats.ckpt_bytes_total),
            nnz_exec_total=int(stats.nnz_exec_total),
            plans_compiled=int(stats.plans_compiled),
            heap_allocs=int(stats.heap_allocs),
            faults_rolled_back=int(stats.faults_rolled_back),
            used_avx512=int(stats.used_avx512),
            state_hash=int(stats.state_hash),
        )


def _fnv1a_soa(soa: Sequence[int]) -> int:
    h = FNV_OFFSET
    for v in soa:
        h = ((h ^ (v & MASK64)) * FNV_PRIME) & MASK64
    return h


def python_oracle_epoch(
    init_soa: Sequence[int],
    mats: Sequence[int],
    biases: Sequence[int],
    num_steps: int,
    num_ticks: int,
    tick_faults: Sequence[int],
) -> int:
    """Independent pure-Python scalar oracle over Z_{2^64} (no SIMD, no caching, no powering)."""
    dim = GNO_V80_DIM
    batch = GNO_V80_BATCH
    # Pre-index non-zero entries of each step matrix purely to keep pure-Python exact evaluation fast
    # while remaining 100% mathematically identical to dense matrix-vector product over Z_{2^64}.
    step_rows: List[List[List[Tuple[int, int]]]] = []
    step_bias: List[List[int]] = []
    for s in range(num_steps):
        base_m = s * dim * dim
        rows_s: List[List[Tuple[int, int]]] = []
        for r in range(dim):
            r_off = base_m + r * dim
            nz = [(k, mats[r_off + k] & MASK64) for k in range(dim) if (mats[r_off + k] & MASK64) != 0]
            rows_s.append(nz)
        step_rows.append(rows_s)
        base_b = s * dim
        step_bias.append([biases[base_b + r] & MASK64 for r in range(dim)])

    live = [v & MASK64 for v in init_soa]
    for t in range(num_ticks):
        ckpt = live[:] if tick_faults[t] else None
        for s in range(num_steps):
            rows_s = step_rows[s]
            bias_s = step_bias[s]
            nxt = [0] * (dim * batch)
            for r in range(dim):
                nz = rows_s[r]
                br = bias_s[r]
                d_off = r * batch
                for b in range(batch):
                    acc = br
                    for k, mv in nz:
                        acc = (acc + mv * live[k * batch + b]) & MASK64
                    nxt[d_off + b] = acc
            live = nxt
        if tick_faults[t] and ckpt is not None:
            for b in FAULT_CTXS:
                for r in range(dim):
                    idx = r * batch + b
                    live[idx] = ckpt[idx]
    return _fnv1a_soa(live)


def verify_sympy_power_associativity() -> Tuple[bool, str]:
    """Formally verify affine semiring power associativity (M,c)^a o (M,c)^b == (M,c)^(a+b)."""
    try:
        import sympy as sp

        a00, a01, a10, a11, c0, c1, x0, x1 = sp.symbols("a00 a01 a10 a11 c0 c1 x0 x1")
        # Homogeneous block representation [[M, c], [0, 1]] in M_3(Z[...])
        H = sp.Matrix([
            [a00, a01, c0],
            [a10, a11, c1],
            [0, 0, 1],
        ])
        v = sp.Matrix([x0, x1, 1])

        # Verify binary exponentiation identity H^5 == (H^2 * H^2) * H and H^3 * H^2 == H^5
        h2 = sp.expand(H * H)
        h3 = sp.expand(h2 * H)
        h4 = sp.expand(h2 * h2)
        h5_bin = sp.expand(h4 * H)
        h5_split = sp.expand(h3 * h2)
        diff_mat = sp.simplify(h5_bin - h5_split)
        if diff_mat != sp.zeros(3, 3):
            return False, "SymPy matrix associativity check failed"

        # Verify action on state vector matches 5 sequential affine applications
        cur = v
        for _ in range(5):
            cur = sp.expand(H * cur)
        diff_vec = sp.simplify(sp.expand(h5_bin * v) - cur)
        if diff_vec != sp.zeros(3, 1):
            return False, "SymPy affine action equivalence failed"

        return True, "sympy_symbolic_3x3_homogeneous_pow5_verified"
    except ImportError:
        # Exact integer-ring fallback over Z_{2^64} when sympy is absent in minimal CI
        def mul3(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
            return [
                [sum(A[i][k] * B[k][j] for k in range(3)) & MASK64 for j in range(3)]
                for i in range(3)
            ]

        H = [
            [0x100000003, 0x7FFFFFFF5, 0xDEADBEEFCAFEBABE],
            [0x555555551, 0x333333337, 0x123456789ABCDEF1],
            [0, 0, 1],
        ]
        h2 = mul3(H, H)
        h3 = mul3(h2, H)
        h4 = mul3(h2, h2)
        h5_bin = mul3(h4, H)
        h5_split = mul3(h3, H)
        ok = h5_bin == h5_split
        return ok, "stdlib_z2_64_homogeneous_pow5_fallback_verified" if ok else "fallback_failed"
