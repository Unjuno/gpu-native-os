"""C11 ctypes runtime, Pure-Python Z/2^64Z strict-serial oracle, and SymPy proof for GNO-OS-V98."""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

# =============================================================================
# EXACT LOCKED C11 ABI CONSTANTS (must match kernel_abi_v98.h byte-for-byte)
# =============================================================================

DIM = 256
N_WARPS = 4
MAX_NNZ = 2048
MAX_POWS = 4          # ALL workload steps MUST be strictly in 1..15
MAX_CHAIN = 8
MAX_OPS = 128
L0C_SETS = 16
L0C_WAYS = 2
L0C_CAP = 32
GHOST_CAP = 64
MAX_MATS = 64

MASK64 = (1 << 64) - 1

# Op flags
OP_IS_FENCE = 1
OP_INJECT_FAULT = 2
OP_VERSION_BUMP = 4

# Ablation modes (6 Modes)
MODE_M0_NO_CHAIN = 0
MODE_M1_V96_BASELINE = 1
MODE_M2_V97_UNIFIED = 2
MODE_M3_WEIGHTED_ADMIT = 3
MODE_M4_UNIFIED_V98 = 4
MODE_M5_EVOLVED_V98 = 5

ALL_MODES: Tuple[int, ...] = (
    MODE_M0_NO_CHAIN,
    MODE_M1_V96_BASELINE,
    MODE_M2_V97_UNIFIED,
    MODE_M3_WEIGHTED_ADMIT,
    MODE_M4_UNIFIED_V98,
    MODE_M5_EVOLVED_V98,
)

MODE_NAMES: Dict[int, str] = {
    MODE_M0_NO_CHAIN: "M0_NO_CHAIN",
    MODE_M1_V96_BASELINE: "M1_V96_BASELINE",
    MODE_M2_V97_UNIFIED: "M2_V97_UNIFIED",
    MODE_M3_WEIGHTED_ADMIT: "M3_WEIGHTED_ADMIT",
    MODE_M4_UNIFIED_V98: "M4_UNIFIED_V98",
    MODE_M5_EVOLVED_V98: "M5_EVOLVED_V98",
}

# Controlled fault-injection mutants (5 targeted C-source mutants)
MUTANT_NONE = 0
MUTANT_CORRUPT_WEIGHTED_ADMISSION = 1
MUTANT_CORRUPT_UTILITY_EVICTION = 2
MUTANT_CORRUPT_FAST_DECAY = 3
MUTANT_CORRUPT_4WARP_PASS = 4
MUTANT_CORRUPT_ROLLBACK = 5

MUTANT_NAMES: Dict[int, str] = {
    MUTANT_CORRUPT_WEIGHTED_ADMISSION: "MUTANT_CORRUPT_WEIGHTED_ADMISSION",
    MUTANT_CORRUPT_UTILITY_EVICTION: "MUTANT_CORRUPT_UTILITY_EVICTION",
    MUTANT_CORRUPT_FAST_DECAY: "MUTANT_CORRUPT_FAST_DECAY",
    MUTANT_CORRUPT_4WARP_PASS: "MUTANT_CORRUPT_4WARP_PASS",
    MUTANT_CORRUPT_ROLLBACK: "MUTANT_CORRUPT_ROLLBACK",
}

MUTANT_PATCHES: Dict[int, Tuple[str, str]] = {
    MUTANT_CORRUPT_WEIGHTED_ADMISSION: (
        "if (policy->enable_weighted_admission && m_count >= 2u) {",
        "if (0 && policy->enable_weighted_admission && m_count >= 2u) {",
    ),
    MUTANT_CORRUPT_UTILITY_EVICTION: (
        "if (policy->enable_utility_eviction) {",
        "if (0 && policy->enable_utility_eviction) {",
    ),
    MUTANT_CORRUPT_FAST_DECAY: (
        "if (policy->enable_fast_decay && g_healthy_streak >= 2u && any_nonzero) {",
        "if (0 && policy->enable_fast_decay && g_healthy_streak >= 2u && any_nonzero) {",
    ),
    MUTANT_CORRUPT_4WARP_PASS: (
        "d3[r] = tmp3[di];",
        "d3[r] = tmp3[di] ^ 1ULL;",
    ),
    MUTANT_CORRUPT_ROLLBACK: (
        "memcpy(state + w * GNO_V98_DIM, pre_state[w], sizeof(uint64_t) * GNO_V98_DIM);",
        "(void)pre_state;",
    ),
}


# =============================================================================
# EXACT LOCKED C11 ABI CTYPES STRUCTURES
# =============================================================================

class PolicyV98(ctypes.Structure):
    """10-knob C11 policy struct (10 uint32_t fields, exact order)."""

    _fields_ = [
        ("max_chain_len", ctypes.c_uint32),
        ("warp_throttle_thresh", ctypes.c_uint32),
        ("warp_ewma_shift", ctypes.c_uint32),
        ("global_esc_thresh", ctypes.c_uint32),
        ("global_ewma_shift", ctypes.c_uint32),
        ("enable_crosswarp_fusion", ctypes.c_uint32),
        ("enable_weighted_admission", ctypes.c_uint32),
        ("enable_utility_eviction", ctypes.c_uint32),
        ("enable_fast_decay", ctypes.c_uint32),
        ("enable_ghost_filter", ctypes.c_uint32),
    ]


class OpV98(ctypes.Structure):
    """Single operation descriptor (exact order matching kernel_abi_v98.h)."""

    _fields_ = [
        ("warp_id", ctypes.c_uint32),
        ("mat_id", ctypes.c_uint32),
        ("steps", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("expected_version", ctypes.c_uint64),
    ]


class StatsV98(ctypes.Structure):
    """Execution telemetry and verification counters (exact order matching kernel_abi_v98.h)."""

    _fields_ = [
        ("total_ops_committed", ctypes.c_uint64),
        ("chains_executed", ctypes.c_uint64),
        ("chains_aborted", ctypes.c_uint64),
        ("rollback_replays", ctypes.c_uint64),
        ("l0c_hits", ctypes.c_uint64),
        ("l0c_misses", ctypes.c_uint64),
        ("l0c_inserts", ctypes.c_uint64),
        ("l0c_ghost_filtered", ctypes.c_uint64),
        ("l0c_weighted_admits", ctypes.c_uint64),
        ("l0c_utility_evictions", ctypes.c_uint64),
        ("crosswarp_fusions", ctypes.c_uint64),
        ("avx512_4warp_passes", ctypes.c_uint64),
        ("warp_throttles", ctypes.c_uint64),
        ("hier_escalations", ctypes.c_uint64),
        ("fast_decay_triggers", ctypes.c_uint64),
        ("ring_events", ctypes.c_uint64),
        ("state_hash", ctypes.c_uint64),
        ("total_ns", ctypes.c_uint64),
        ("final_warp_ewma", ctypes.c_uint32 * 4),
        ("final_global_ewma", ctypes.c_uint32),
        ("has_avx512", ctypes.c_uint32),
        ("cache_bytes", ctypes.c_uint32),
    ]


def policy_to_list(pol: PolicyV98) -> List[int]:
    return [int(getattr(pol, name)) for name, _ in PolicyV98._fields_]


def policy_from_list(vec: Sequence[int]) -> PolicyV98:
    if len(vec) != 10:
        raise ValueError(f"PolicyV98 requires 10 knobs, got {len(vec)}")
    return PolicyV98(*(int(v) for v in vec))


def default_policy_for_mode(mode: int) -> PolicyV98:
    """Return canonical PolicyV98 for each of the 6 ablation modes."""
    if mode == MODE_M0_NO_CHAIN:
        return PolicyV98(1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    if mode == MODE_M1_V96_BASELINE:
        return PolicyV98(4, 12, 3, 256, 3, 0, 0, 0, 0, 0)
    if mode == MODE_M2_V97_UNIFIED:
        return PolicyV98(4, 12, 3, 16, 3, 1, 0, 0, 0, 1)
    if mode == MODE_M3_WEIGHTED_ADMIT:
        return PolicyV98(4, 12, 3, 16, 3, 1, 1, 0, 0, 1)
    if mode == MODE_M4_UNIFIED_V98:
        return PolicyV98(4, 12, 3, 16, 3, 1, 1, 1, 1, 1)
    if mode == MODE_M5_EVOLVED_V98:
        return PolicyV98(4, 12, 3, 16, 3, 1, 1, 1, 1, 1)
    raise ValueError(f"Unknown mode: {mode}")


def stats_to_dict(st: StatsV98) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for name, _ in StatsV98._fields_:
        val = getattr(st, name)
        if name == "final_warp_ewma":
            out[name] = [int(val[i]) for i in range(N_WARPS)]
        else:
            out[name] = int(val)
    return out


# =============================================================================
# SPARSE CSR MATRIX & INDEPENDENT PURE-PYTHON Z/2^64Z STRICT-SERIAL ORACLE
# =============================================================================

@dataclass(frozen=True)
class CsrMatrixV98:
    """Sparse DIM x DIM matrix over Z/2^64Z in CSR format."""

    mat_id: int
    row_ptr: Tuple[int, ...]
    col_idx: Tuple[int, ...]
    vals: Tuple[int, ...]
    version: int = 1

    @property
    def nnz(self) -> int:
        return len(self.vals)


def state_hash_py(state: Sequence[Sequence[int]]) -> int:
    """Byte-wise 64-bit FNV-1a hash over state[N_WARPS][DIM] in row-major order."""
    h = 14695981039346656037
    prime = 1099511628211
    for w in range(N_WARPS):
        row = state[w]
        for i in range(DIM):
            v = row[i] & MASK64
            for sh in (0, 8, 16, 24, 32, 40, 48, 56):
                h ^= (v >> sh) & 0xFF
                h = (h * prime) & MASK64
    return h


def csr_spmv_py(mat: CsrMatrixV98, vec: Sequence[int]) -> List[int]:
    """Compute y = A * x (mod 2^64) for a single warp state vector of length DIM."""
    out = [0] * DIM
    rp = mat.row_ptr
    ci = mat.col_idx
    vl = mat.vals
    for r in range(DIM):
        acc = 0
        for k in range(rp[r], rp[r + 1]):
            acc = (acc + vl[k] * vec[ci[k]]) & MASK64
        out[r] = acc
    return out


def reference_oracle_python(
    init_state: Sequence[Sequence[int]],
    matrices: Mapping[int, CsrMatrixV98] | Sequence[CsrMatrixV98],
    ops: Sequence[Mapping[str, int]],
) -> Tuple[List[List[int]], int]:
    """Independent Pure-Python strict-serial Z/2^64Z reference oracle.

    Matches v98_kernel.c strict-serial semantics:
    - OP_IS_FENCE: barrier (no state mutation).
    - OP_VERSION_BUMP: increments active version of mat_id before checking fault.
    - Fault occurs if (flags & OP_INJECT_FAULT) or (expected_version != current_version):
      faulting op rolls back atomically (no state mutation).
    - Otherwise: applies A^{steps} * state[warp_id] (mod 2^64), validating 1 <= steps <= 15.
    """
    if isinstance(matrices, Mapping):
        mat_map: Dict[int, CsrMatrixV98] = dict(matrices)
    else:
        mat_map = {m.mat_id: m for m in matrices}

    versions: Dict[int, int] = {mid: int(m.version) for mid, m in mat_map.items()}
    st: List[List[int]] = [[int(v) & MASK64 for v in row] for row in init_state]

    for op in ops:
        flags = int(op.get("flags", 0))
        mat_id = int(op["mat_id"])
        warp_id = int(op["warp_id"])
        steps = int(op["steps"])
        expected_version = int(op.get("expected_version", 1))

        if flags & OP_VERSION_BUMP:
            versions[mat_id] = versions.get(mat_id, 1) + 1

        fault = bool(flags & OP_INJECT_FAULT) or (expected_version != versions.get(mat_id, 1))
        if fault:
            continue

        if not (1 <= steps <= 15):
            raise ValueError(f"steps must be strictly in 1..15 (MAX_POWS=4), got {steps}")
        if not (0 <= warp_id < N_WARPS):
            raise ValueError(f"warp_id out of range 0..{N_WARPS - 1}: {warp_id}")

        mat = mat_map[mat_id]
        vec = st[warp_id]
        for _ in range(steps):
            vec = csr_spmv_py(mat, vec)
        st[warp_id] = vec

    return st, state_hash_py(st)


# =============================================================================
# SYMPY SYMBOLIC ALGEBRAIC VERIFICATION (3 PROPERTIES)
# =============================================================================

def verify_symbolic_v98_properties() -> Dict[str, object]:
    """SymPy formal verification of 3 v9.8 algebraic properties:
    1. Dyadic chain associativity (and cross-warp matrix-block equivalence).
    2. Weighted admission threshold invariance (k >= 2 admits on 1st hit; k = 1 filtered on 1st hit, admitted on 2nd).
    3. Asymmetric fast-decay monotonicity (0 <= E_fast < E_norm < E_t for E_t > 0, 1 <= s_fast < s_norm).
    """
    try:
        import sympy as sp
    except ImportError:
        return {"status": "sympy_unavailable"}

    # 1. Dyadic chain associativity
    a, b, c, d, e, f = sp.symbols("a b c d e f")
    A = sp.Matrix([[a, b, 0], [0, 1, 0], [0, 0, 1]])
    B = sp.Matrix([[1, 0, 0], [c, d, 0], [0, 0, 1]])
    C = sp.Matrix([[e, 0, f], [0, 1, 0], [0, 0, 1]])

    A2 = sp.expand(A * A)
    B3 = sp.expand(B * B * B)
    left_assoc = sp.expand((C * B3) * A2)
    right_assoc = sp.expand(C * (B3 * A2))

    x = sp.Matrix(sp.symbols("x0 x1 x2"))
    y = sp.Matrix(sp.symbols("y0 y1 y2"))
    W = sp.Matrix.hstack(x, y)
    serial_W = sp.Matrix.hstack(
        sp.expand(C * (B3 * (A2 * x))),
        sp.expand(C * (B3 * (A2 * y))),
    )
    fused_W = sp.expand(left_assoc * W)
    dyadic_assoc_ok = (
        (left_assoc - right_assoc) == sp.zeros(3, 3)
        and (fused_W - serial_W) == sp.zeros(3, 2)
    )

    # 2. Weighted admission threshold invariance
    T = sp.Integer(2)
    m = sp.Symbol("m", integer=True, nonnegative=True)
    k_expr = m + 2
    single_first_filtered = bool(sp.simplify(sp.Integer(1) < T))
    single_second_admitted = bool(sp.simplify(sp.Integer(2) >= T))
    multi_first_admitted = bool(sp.simplify(k_expr - T >= 0))
    weighted_admit_ok = (
        single_first_filtered and single_second_admitted and multi_first_admitted
    )

    # 3. Asymmetric fast-decay monotonicity:
    #    For E > 0, integer s_fast >= 1, delta >= 1 (s_norm = s_fast + delta):
    #    E_fast = E * (1 - 2^(-s_fast)), E_norm = E * (1 - 2^(-s_norm)).
    #    Prove 0 < E_fast < E_norm < E via exact algebraic identities and
    #    strict positivity of exponential excess terms (2^k - 1 >= 1 for k >= 1).
    E = sp.Symbol("E", positive=True)
    s_fast = sp.Symbol("s_fast", integer=True, positive=True)
    delta = sp.Symbol("delta", integer=True, positive=True)
    s_norm = s_fast + delta

    E_fast = E * (1 - sp.Integer(2) ** (-s_fast))
    E_norm = E * (1 - sp.Integer(2) ** (-s_norm))

    # Algebraic identities:
    #   E_fast          == E * (2^s_fast - 1) / 2^s_fast
    #   E_norm - E_fast == E * (2^delta - 1) / 2^(s_fast + delta)
    #   E - E_norm      == E / 2^(s_fast + delta)
    id_fast = sp.simplify(E_fast - E * (sp.Integer(2) ** s_fast - 1) / (sp.Integer(2) ** s_fast)) == 0
    id_diff = sp.simplify(
        (E_norm - E_fast) - E * (sp.Integer(2) ** delta - 1) / (sp.Integer(2) ** s_norm)
    ) == 0
    id_orig = sp.simplify((E - E_norm) - E / (sp.Integer(2) ** s_norm)) == 0

    # Strict positivity of 2^k - 1 for all real k > 0 via SymPy solveset over R
    k_real = sp.Symbol("k_real", real=True)
    pos_domain = sp.solveset(sp.Integer(2) ** k_real - 1 > 0, k_real, sp.S.Reals)
    pow2_gt_1 = bool(sp.Interval.open(0, sp.oo).is_subset(pos_domain))
    denom_pos = bool((E / (sp.Integer(2) ** s_norm)).is_positive)
    fast_decay_mono_ok = id_fast and id_diff and id_orig and pow2_gt_1 and denom_pos

    all_ok = dyadic_assoc_ok and weighted_admit_ok and fast_decay_mono_ok
    return {
        "status": "sympy_symbolic_verified" if all_ok else "failed",
        "dyadic_chain_associativity_verified": bool(dyadic_assoc_ok),
        "weighted_admission_threshold_invariance_verified": bool(weighted_admit_ok),
        "asymmetric_fast_decay_monotonicity_verified": bool(fast_decay_mono_ok),
    }


# =============================================================================
# C11 SHARED LIBRARY BUILD & CTYPES RUNTIME WRAPPER
# =============================================================================

def build_shared_library(
    src_dir: Optional[Path] = None,
    extra_cflags: Sequence[str] = ("-O3", "-march=native"),
    force_rebuild: bool = False,
) -> Path:
    """Compile v98_kernel.c into libv98_kernel.so with strict C11 flags."""
    base_dir = src_dir if src_dir is not None else Path(__file__).resolve().parent
    src_c = base_dir / "v98_kernel.c"
    hdr_h = base_dir / "kernel_abi_v98.h"
    so_path = base_dir / "libv98_kernel.so"

    if not src_c.exists():
        raise FileNotFoundError(f"v98 C11 source not found: {src_c}")

    needs_build = force_rebuild or not so_path.exists()
    if not needs_build:
        so_mtime = so_path.stat().st_mtime
        if src_c.stat().st_mtime > so_mtime:
            needs_build = True
        elif hdr_h.exists() and hdr_h.stat().st_mtime > so_mtime:
            needs_build = True

    if needs_build:
        cmd = [
            "gcc",
            *extra_cflags,
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c11",
            "-shared",
            "-fPIC",
            str(src_c),
            "-o",
            str(so_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"v98 C11 compilation failed:\n{res.stderr}")

    return so_path


class GnoV98Runtime:
    """Compiled C11 ctypes runtime wrapper for GNO-OS-V98."""

    def __init__(
        self,
        so_path: Optional[Path] = None,
        extra_cflags: Sequence[str] = ("-O3", "-march=native"),
        force_rebuild: bool = False,
    ) -> None:
        self._tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None
        if so_path is not None:
            self.so_path = Path(so_path)
        else:
            self.so_path = build_shared_library(
                extra_cflags=extra_cflags,
                force_rebuild=force_rebuild,
            )
        self.lib = ctypes.CDLL(str(self.so_path))
        self._bind_symbols()

    @classmethod
    def from_mutant(
        cls,
        mutant_id: int,
        extra_cflags: Sequence[str] = ("-O3", "-march=native"),
    ) -> "GnoV98Runtime":
        """Compile a surgical C-source mutant of v98_kernel.c in a temporary directory."""
        if mutant_id not in MUTANT_PATCHES:
            raise ValueError(f"Unknown mutant_id={mutant_id}")
        base_dir = Path(__file__).resolve().parent
        src_c = base_dir / "v98_kernel.c"
        if not src_c.exists():
            raise FileNotFoundError(f"v98 C11 source not found: {src_c}")

        old_snip, new_snip = MUTANT_PATCHES[mutant_id]
        src_text = src_c.read_text()
        if old_snip not in src_text:
            raise RuntimeError(
                f"Mutant patch target not found in v98_kernel.c for {MUTANT_NAMES[mutant_id]}"
            )
        patched_text = src_text.replace(old_snip, new_snip, 1)

        tmpdir = tempfile.TemporaryDirectory(prefix=f"gno_v98_mut{mutant_id}_")
        mut_c = Path(tmpdir.name) / f"v98_kernel_mut{mutant_id}.c"
        mut_so = Path(tmpdir.name) / f"libv98_kernel_mut{mutant_id}.so"
        mut_c.write_text(patched_text)

        cmd = [
            "gcc",
            *extra_cflags,
            "-I",
            str(base_dir),
            "-Wall",
            "-Wextra",
            "-Werror",
            "-std=c11",
            "-shared",
            "-fPIC",
            str(mut_c),
            "-o",
            str(mut_so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            tmpdir.cleanup()
            raise RuntimeError(
                f"Mutant {MUTANT_NAMES[mutant_id]} compilation failed:\n{res.stderr}"
            )
        inst = cls(so_path=mut_so)
        inst._tmpdir = tmpdir
        return inst

    def _bind_symbols(self) -> None:
        self.lib.gno_v98_init_state.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
        ]
        self.lib.gno_v98_init_state.restype = None

        self.lib.gno_v98_register_matrix.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
        ]
        self.lib.gno_v98_register_matrix.restype = ctypes.c_int

        self.lib.gno_v98_reset_caches.argtypes = []
        self.lib.gno_v98_reset_caches.restype = None

        self.lib.gno_v98_execute_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(OpV98),
            ctypes.c_uint32,
            ctypes.POINTER(PolicyV98),
            ctypes.POINTER(StatsV98),
        ]
        self.lib.gno_v98_execute_batch.restype = ctypes.c_int

        self.lib.gno_v98_hash_state.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self.lib.gno_v98_hash_state.restype = ctypes.c_uint64

        self.lib.gno_v98_get_cache_bytes.argtypes = []
        self.lib.gno_v98_get_cache_bytes.restype = ctypes.c_uint32

        self.lib.gno_v98_has_avx512.argtypes = []
        self.lib.gno_v98_has_avx512.restype = ctypes.c_uint32

    def close(self) -> None:
        if getattr(self, "_tmpdir", None) is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        self.lib.gno_v98_reset_caches()

    def has_avx512(self) -> bool:
        return bool(self.lib.gno_v98_has_avx512())

    def cache_bytes(self) -> int:
        return int(self.lib.gno_v98_get_cache_bytes())

    def hash_state(self, state_buf: ctypes.Array) -> int:
        return int(self.lib.gno_v98_hash_state(state_buf))

    @staticmethod
    def pack_state(state: Sequence[Sequence[int]]) -> ctypes.Array:
        arr = (ctypes.c_uint64 * (N_WARPS * DIM))()
        idx = 0
        for w in range(N_WARPS):
            row = state[w]
            for i in range(DIM):
                arr[idx] = int(row[i]) & MASK64
                idx += 1
        return arr

    @staticmethod
    def unpack_state(buf: ctypes.Array) -> List[List[int]]:
        return [
            [int(buf[w * DIM + i]) & MASK64 for i in range(DIM)]
            for w in range(N_WARPS)
        ]

    @staticmethod
    def pack_ops(ops: Sequence[Mapping[str, int]]) -> ctypes.Array:
        if len(ops) > MAX_OPS:
            raise ValueError(f"Number of ops ({len(ops)}) exceeds MAX_OPS={MAX_OPS}")
        arr = (OpV98 * len(ops))()
        for i, op in enumerate(ops):
            steps = int(op["steps"])
            flags = int(op.get("flags", 0))
            if not (flags & OP_IS_FENCE) and not (1 <= steps <= 15):
                raise ValueError(f"Op {i} steps={steps} must be strictly in 1..15")
            arr[i] = OpV98(
                int(op["warp_id"]),
                int(op["mat_id"]),
                steps,
                flags,
                int(op.get("expected_version", 1)),
            )
        return arr

    def register_matrix(self, mat: CsrMatrixV98) -> None:
        if mat.nnz > MAX_NNZ:
            raise ValueError(f"Matrix {mat.mat_id} nnz={mat.nnz} exceeds MAX_NNZ={MAX_NNZ}")
        rp = (ctypes.c_uint32 * (DIM + 1))(*mat.row_ptr)
        ci = (
            (ctypes.c_uint32 * max(1, mat.nnz))(*mat.col_idx)
            if mat.nnz > 0
            else (ctypes.c_uint32 * 1)(0)
        )
        vl = (
            (ctypes.c_uint64 * max(1, mat.nnz))(*(v & MASK64 for v in mat.vals))
            if mat.nnz > 0
            else (ctypes.c_uint64 * 1)(0)
        )
        rc = self.lib.gno_v98_register_matrix(
            int(mat.mat_id),
            int(mat.nnz),
            rp,
            ci,
            vl,
            int(mat.version),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v98_register_matrix(mat_id={mat.mat_id}) failed with rc={rc}")

    def register_matrices(self, matrices: Sequence[CsrMatrixV98]) -> None:
        for mat in matrices:
            self.register_matrix(mat)

    def run_packed(
        self,
        state_buf: ctypes.Array,
        op_buf: ctypes.Array,
        num_ops: int,
        policy: PolicyV98,
    ) -> Tuple[float, int, Dict[str, object]]:
        stats = StatsV98()
        t0 = time.perf_counter_ns()
        rc = self.lib.gno_v98_execute_batch(
            state_buf,
            op_buf,
            int(num_ops),
            ctypes.byref(policy),
            ctypes.byref(stats),
        )
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        if rc != 0:
            raise RuntimeError(f"gno_v98_execute_batch failed with rc={rc}")

        st_dict = stats_to_dict(stats)
        h = int(self.lib.gno_v98_hash_state(state_buf))
        return elapsed_us, h, st_dict
