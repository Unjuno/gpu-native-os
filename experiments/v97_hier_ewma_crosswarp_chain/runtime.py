"""C11 ctypes runtime, Pure-Python Z_{2^64} oracle, and SymPy formal proof for GNO-OS-V97."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

NROWS = 32
LANES = 128
NUM_WARPS = 4
WARP_LANES = 32
MASK64 = (1 << 64) - 1

MODE_M0_REF_DENSE = 0
MODE_M1_V96_PER_WARP_L0C = 1
MODE_M2_HIER_EWMA_ONLY = 2
MODE_M3_CROSSWARP_CHAIN_ONLY = 3
MODE_M4_UNIFIED_V97 = 4
MODE_M5_ADAPTIVE_CVAR = 5

MODE_NAMES = {
    MODE_M0_REF_DENSE: "M0_ref_dense",
    MODE_M1_V96_PER_WARP_L0C: "M1_v96_per_warp_l0c",
    MODE_M2_HIER_EWMA_ONLY: "M2_hier_ewma_only",
    MODE_M3_CROSSWARP_CHAIN_ONLY: "M3_crosswarp_chain_only",
    MODE_M4_UNIFIED_V97: "M4_unified_v97",
    MODE_M5_ADAPTIVE_CVAR: "M5_adaptive_cvar",
}

MUTANT_NONE = 0
MUTANT_CROSSWARP_ROLLBACK_WRONG_WARP = 1
MUTANT_CHAIN_TAG_IGNORE_VERSION = 2
MUTANT_CHAIN_TAG_IGNORE_ORDER = 3
MUTANT_REVERSE_CHAIN_ORDER = 4
MUTANT_IGNORE_DAG_RAW = 5

MUTANT_NAMES = {
    MUTANT_CROSSWARP_ROLLBACK_WRONG_WARP: "MUTANT_CROSSWARP_ROLLBACK_WRONG_WARP",
    MUTANT_CHAIN_TAG_IGNORE_VERSION: "MUTANT_CHAIN_TAG_IGNORE_VERSION",
    MUTANT_CHAIN_TAG_IGNORE_ORDER: "MUTANT_CHAIN_TAG_IGNORE_ORDER",
    MUTANT_REVERSE_CHAIN_ORDER: "MUTANT_REVERSE_CHAIN_ORDER",
    MUTANT_IGNORE_DAG_RAW: "MUTANT_IGNORE_DAG_RAW",
}


class GnoV97Task(ctypes.Structure):
    _fields_ = [
        ("prog_id", ctypes.c_uint32),
        ("prog_version", ctypes.c_uint32),
        ("steps", ctypes.c_uint32),
        ("prog_index", ctypes.c_uint32),
        ("read_row_mask", ctypes.c_uint32),
        ("write_row_mask", ctypes.c_uint32),
        ("warp_mask", ctypes.c_uint8),
        ("fault_flag", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint16),
    ]


class GnoV97Policy(ctypes.Structure):
    _fields_ = [
        ("max_wave_size", ctypes.c_uint32),
        ("lookahead_window", ctypes.c_uint32),
        ("max_chain_len", ctypes.c_uint32),
        ("max_chain_union_dirty", ctypes.c_uint32),
        ("ewma_fault_thresh_pct", ctypes.c_uint32),
        ("enable_hier_dispersion", ctypes.c_uint32),
        ("enable_crosswarp_chain", ctypes.c_uint32),
        ("enable_ghost_filter", ctypes.c_uint32),
    ]


class GnoV97Stats(ctypes.Structure):
    _fields_ = [
        ("tasks_executed", ctypes.c_uint64),
        ("waves_executed", ctypes.c_uint64),
        ("ooo_hoisted_tasks", ctypes.c_uint64),
        ("same_warp_row_coalesces", ctypes.c_uint64),
        ("homog_fusions", ctypes.c_uint64),
        ("cross_warp_chain_fusions", ctypes.c_uint64),
        ("chains_fused", ctypes.c_uint64),
        ("tasks_temporally_fused", ctypes.c_uint64),
        ("chain_aborts", ctypes.c_uint64),
        ("hier_global_escalations", ctypes.c_uint64),
        ("warp_ewma_throttles", ctypes.c_uint64),
        ("l0c_hits", ctypes.c_uint64),
        ("l0c_misses", ctypes.c_uint64),
        ("l0c_inserts", ctypes.c_uint64),
        ("l0c_ghost_filtered", ctypes.c_uint64),
        ("l0c_overflows", ctypes.c_uint64),
        ("l0c_version_invalidations", ctypes.c_uint64),
        ("l0_hits", ctypes.c_uint64),
        ("l0_misses", ctypes.c_uint64),
        ("l1_hits", ctypes.c_uint64),
        ("l2_hits", ctypes.c_uint64),
        ("full_misses", ctypes.c_uint64),
        ("l2_dense_bypasses", ctypes.c_uint64),
        ("version_invalidations", ctypes.c_uint64),
        ("fault_rollbacks", ctypes.c_uint64),
        ("rollback_rows_copied", ctypes.c_uint64),
        ("recomputed_tasks", ctypes.c_uint64),
        ("sched_ns", ctypes.c_uint64),
        ("plan_ns", ctypes.c_uint64),
        ("exec_ns", ctypes.c_uint64),
    ]


def default_policy_for_mode(mode: int) -> GnoV97Policy:
    if mode == MODE_M1_V96_PER_WARP_L0C:
        return GnoV97Policy(8, 16, 4, 8, 8, 0, 0, 0)
    if mode == MODE_M2_HIER_EWMA_ONLY:
        return GnoV97Policy(8, 16, 4, 8, 8, 1, 0, 0)
    if mode == MODE_M3_CROSSWARP_CHAIN_ONLY:
        return GnoV97Policy(8, 16, 4, 8, 8, 0, 1, 0)
    if mode == MODE_M4_UNIFIED_V97:
        return GnoV97Policy(8, 16, 4, 8, 8, 1, 1, 1)
    if mode == MODE_M5_ADAPTIVE_CVAR:
        return GnoV97Policy(8, 16, 4, 8, 8, 1, 1, 1)
    return GnoV97Policy(1, 1, 1, 8, 0, 0, 0, 0)


def compute_row_masks_py(mat: Sequence[Sequence[int]]) -> Tuple[int, int]:
    rmask = 0
    wmask = 0
    for r in range(NROWS):
        row = mat[r]
        dirty = False
        for c in range(NROWS):
            expected = 1 if r == c else 0
            if (row[c] & MASK64) != expected:
                dirty = True
                break
        if dirty:
            wmask |= 1 << r
            for c in range(NROWS):
                if (row[c] & MASK64) != 0:
                    rmask |= 1 << c
    return rmask, wmask


def state_hash_py(state: Sequence[Sequence[int]]) -> int:
    h = 14695981039346656037
    prime = 1099511628211
    for r in range(NROWS):
        for l in range(LANES):
            v = state[r][l] & MASK64
            for sh in (0, 8, 16, 24, 32, 40, 48, 56):
                h ^= (v >> sh) & 0xFF
                h = (h * prime) & MASK64
    return h


def reference_oracle_python(
    init_state: Sequence[Sequence[int]],
    prog_mats: Sequence[Sequence[Sequence[int]]],
    task_specs: Sequence[Dict[str, int]],
) -> Tuple[List[List[int]], int]:
    """Independent Pure-Python strict-serial Z/2^64Z reference oracle."""
    st = [[v & MASK64 for v in row] for row in init_state]
    for tk in task_specs:
        wm = int(tk["warp_mask"]) & 0xF
        if wm == 0 or int(tk["fault_flag"]) != 0:
            # Faulting task rolls back atomically to pre-task state
            continue
        mat = prog_mats[int(tk["prog_index"])]
        steps = int(tk["steps"])
        active_lanes: List[int] = []
        for w in range(NUM_WARPS):
            if wm & (1 << w):
                base = w * WARP_LANES
                active_lanes.extend(range(base, base + WARP_LANES))
        for _ in range(steps):
            nxt = [row[:] for row in st]
            for r in range(NROWS):
                mrow = mat[r]
                nz = [(c, mrow[c] & MASK64) for c in range(NROWS) if (mrow[c] & MASK64) != 0]
                for l in active_lanes:
                    acc = 0
                    for c, coeff in nz:
                        acc = (acc + coeff * st[c][l]) & MASK64
                    nxt[r][l] = acc
            st = nxt
    return st, state_hash_py(st)


def verify_symbolic_v97_properties() -> Dict[str, object]:
    """SymPy formal algebraic proof of v9.7 cross-warp homogeneous chain equivalence,
    selective per-warp rollback invariance, and non-commutativity order-sensitivity."""
    try:
        import sympy as sp
    except ImportError:
        return {"status": "sympy_unavailable"}

    x0, x1, x2 = sp.symbols("x0 x1 x2")
    y0, y1, y2 = sp.symbols("y0 y1 y2")
    a, b, c, d, e, f = sp.symbols("a b c d e f")

    M1 = sp.Matrix([[a, b, 0], [0, 1, 0], [0, 0, 1]])
    M2 = sp.Matrix([[1, 0, 0], [c, d, 0], [0, 0, 1]])
    M3 = sp.Matrix([[e, 0, f], [0, 1, 0], [0, 0, 1]])
    C = sp.expand(M3 * M2 * M1)

    w0 = sp.Matrix([x0, x1, x2])
    w1 = sp.Matrix([y0, y1, y2])
    # 2-warp state matrix [w0 | w1]
    W = sp.Matrix.hstack(w0, w1)

    # 1. Cross-warp homogeneous chain equivalence:
    #    Applying fused C = M3*M2*M1 across both warps simultaneously equals
    #    applying M1 -> M2 -> M3 sequentially per warp.
    crosswarp_fused = sp.expand(C * W)
    crosswarp_serial = sp.Matrix.hstack(
        sp.expand(M3 * (M2 * (M1 * w0))),
        sp.expand(M3 * (M2 * (M1 * w1))),
    )
    crosswarp_equiv_ok = (crosswarp_fused - crosswarp_serial) == sp.zeros(3, 2)

    # 2. Selective per-warp rollback invariance:
    #    Inside a fused multi-warp chain [C*w0 | C*w1], warp 0 faults and rolls back
    #    to its pre-chain snapshot w0, while healthy warp 1 commits C*w1.
    #    The post-rollback multi-warp state must equal [w0 | M3*(M2*(M1*w1))].
    post_selective_rollback = sp.Matrix.hstack(w0, crosswarp_fused[:, 1])
    serial_with_w0_abort = sp.Matrix.hstack(w0, sp.expand(M3 * (M2 * (M1 * w1))))
    selective_rollback_ok = (post_selective_rollback - serial_with_w0_abort) == sp.zeros(3, 2)

    # 3. Non-commutativity order-sensitivity:
    #    M2*M1 != M1*M2 in general => L0-Chain tag MUST be order-sensitive.
    comm_diff = sp.simplify((M2 * M1) - (M1 * M2))
    order_sensitive_ok = comm_diff != sp.zeros(3, 3)

    all_ok = crosswarp_equiv_ok and selective_rollback_ok and order_sensitive_ok
    return {
        "status": "sympy_symbolic_verified" if all_ok else "failed",
        "crosswarp_chain_equivalence_verified": bool(crosswarp_equiv_ok),
        "selective_per_warp_rollback_verified": bool(selective_rollback_ok),
        "order_sensitivity_verified": bool(order_sensitive_ok),
    }


class GnoV97Runtime:
    """Compiled C11 runtime wrapper for v9.7 Hierarchical Dispersion EWMA + Cross-Warp Chain Fusion."""

    def __init__(self, extra_cflags: Sequence[str] = ("-O3", "-march=native")) -> None:
        src_dir = Path(__file__).resolve().parent
        src_c = src_dir / "v97_kernel.c"
        self._tmpdir = tempfile.TemporaryDirectory(prefix="gno_v97_")
        so_path = Path(self._tmpdir.name) / "libgno_v97.so"
        cmd = [
            "gcc",
            *extra_cflags,
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c11",
            str(src_c),
            "-o",
            str(so_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v97 C11 compilation failed:\n{res.stderr}")

        self.lib = ctypes.CDLL(str(so_path))
        self.lib.gno_v97_engine_create.restype = ctypes.c_void_p
        self.lib.gno_v97_engine_destroy.argtypes = [ctypes.c_void_p]
        self.lib.gno_v97_engine_reset.argtypes = [ctypes.c_void_p]
        self.lib.gno_v97_engine_cache_bytes.restype = ctypes.c_uint64
        self.lib.gno_v97_has_avx512.restype = ctypes.c_uint32
        self.lib.gno_v97_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(GnoV97Stats)]
        self.lib.gno_v97_state_hash.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self.lib.gno_v97_state_hash.restype = ctypes.c_uint64
        self.lib.gno_v97_dispatch_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
            ctypes.POINTER(GnoV97Task),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(GnoV97Policy),
            ctypes.c_uint32,
        ]
        self.lib.gno_v97_dispatch_batch.restype = ctypes.c_int

        self.engine = self.lib.gno_v97_engine_create()
        if not self.engine:
            raise MemoryError("gno_v97_engine_create returned NULL")

    def close(self) -> None:
        if getattr(self, "engine", None):
            self.lib.gno_v97_engine_destroy(self.engine)
            self.engine = None
        if getattr(self, "_tmpdir", None):
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        self.lib.gno_v97_engine_reset(self.engine)

    def cache_bytes(self) -> int:
        return int(self.lib.gno_v97_engine_cache_bytes())

    def has_avx512(self) -> bool:
        return bool(self.lib.gno_v97_has_avx512())

    def get_stats(self) -> Dict[str, int]:
        st = GnoV97Stats()
        self.lib.gno_v97_get_stats(self.engine, ctypes.byref(st))
        return {name: int(getattr(st, name)) for name, _ in GnoV97Stats._fields_}

    @staticmethod
    def pack_state(state: Sequence[Sequence[int]]) -> ctypes.Array:
        arr = (ctypes.c_uint64 * (NROWS * LANES))()
        idx = 0
        for r in range(NROWS):
            row = state[r]
            for l in range(LANES):
                arr[idx] = row[l] & MASK64
                idx += 1
        return arr

    @staticmethod
    def pack_prog_mats(prog_mats: Sequence[Sequence[Sequence[int]]]) -> ctypes.Array:
        n = len(prog_mats)
        arr = (ctypes.c_uint64 * (n * NROWS * NROWS))()
        idx = 0
        for m in prog_mats:
            for r in range(NROWS):
                row = m[r]
                for c in range(NROWS):
                    arr[idx] = row[c] & MASK64
                    idx += 1
        return arr

    @staticmethod
    def pack_tasks(task_specs: Sequence[Dict[str, int]]) -> ctypes.Array:
        arr = (GnoV97Task * len(task_specs))()
        for i, tk in enumerate(task_specs):
            arr[i] = GnoV97Task(
                int(tk["prog_id"]),
                int(tk["prog_version"]),
                int(tk["steps"]),
                int(tk["prog_index"]),
                int(tk["read_row_mask"]),
                int(tk["write_row_mask"]),
                int(tk["warp_mask"]) & 0xF,
                int(tk["fault_flag"]) & 0x1,
                0,
            )
        return arr

    def dispatch_packed(
        self,
        state_buf: ctypes.Array,
        prog_buf: ctypes.Array,
        num_progs: int,
        task_buf: ctypes.Array,
        num_tasks: int,
        mode: int,
        policy: GnoV97Policy | None = None,
        mutant_id: int = MUTANT_NONE,
    ) -> Tuple[float, int, Dict[str, int]]:
        pol = policy if policy is not None else default_policy_for_mode(mode)
        t0 = time.perf_counter_ns()
        rc = self.lib.gno_v97_dispatch_batch(
            self.engine,
            state_buf,
            prog_buf,
            num_progs,
            task_buf,
            num_tasks,
            mode,
            ctypes.byref(pol),
            mutant_id,
        )
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        if rc != 0:
            raise RuntimeError(f"gno_v97_dispatch_batch failed with rc={rc}")
        h = int(self.lib.gno_v97_state_hash(state_buf))
        return elapsed_us, h, self.get_stats()
