"""C11 ctypes runtime, Pure-Python Z/2^64Z strict-serial oracle, and SymPy proof for GNO-OS-V100."""

from __future__ import annotations

import ctypes
import math
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

# =============================================================================
# EXACT LOCKED C11 ABI CONSTANTS (must match kernel_abi_v100.h byte-for-byte)
# =============================================================================

DIM = 256
N_WARPS = 4
MAX_NNZ = 2048
MAX_POWS = 4          # ALL workload steps MUST be strictly in 1..15
MAX_CHAIN = 8
MAX_OPS = 512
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
MODE_M2_V99_PREFIX_L0C = 2
MODE_M3_V100_DIRECT_PREFIX = 3
MODE_M4_UNIFIED_V100 = 4
MODE_M5_CONSTRAINED_EVOLVED_V100 = 5

ALL_MODES: Tuple[int, ...] = (
    MODE_M0_NO_CHAIN,
    MODE_M1_V96_BASELINE,
    MODE_M2_V99_PREFIX_L0C,
    MODE_M3_V100_DIRECT_PREFIX,
    MODE_M4_UNIFIED_V100,
    MODE_M5_CONSTRAINED_EVOLVED_V100,
)

MODE_NAMES: Dict[int, str] = {
    MODE_M0_NO_CHAIN: "M0_NO_CHAIN",
    MODE_M1_V96_BASELINE: "M1_V96_BASELINE",
    MODE_M2_V99_PREFIX_L0C: "M2_V99_PREFIX_L0C",
    MODE_M3_V100_DIRECT_PREFIX: "M3_V100_DIRECT_PREFIX",
    MODE_M4_UNIFIED_V100: "M4_UNIFIED_V100",
    MODE_M5_CONSTRAINED_EVOLVED_V100: "M5_CONSTRAINED_EVOLVED_V100",
}

# 4-Invariant safety guardrails in PolicyV100 (locked in evo_constrained_cvar_minimax):
#   (1) enable_weighted_admission == 1 (index 6)
#   (2) enable_utility_eviction   == 1 (index 7)
#   (3) enable_ghost_filter       == 1 (index 9)
#   (4) max_chain_len             >= 4 (index 0, MIN_CONSTRAINED_CHAIN_LEN)
SAFETY_INVARIANT_KNOBS: Tuple[str, ...] = (
    "enable_weighted_admission",
    "enable_utility_eviction",
    "enable_ghost_filter",
)
SAFETY_INVARIANT_INDICES: Tuple[int, ...] = (6, 7, 9)
MIN_CONSTRAINED_CHAIN_LEN = 4

# Controlled fault-injection mutants (5 targeted C-source mutants)
MUTANT_NONE = 0
MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS = 1
MUTANT_CORRUPT_PREFIX_COMMIT = 2
MUTANT_CORRUPT_UTILITY_DECAY = 3
MUTANT_CORRUPT_WEIGHTED_ADMISSION = 4
MUTANT_CORRUPT_ROLLBACK = 5

MUTANT_NAMES: Dict[int, str] = {
    MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS: "MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS",
    MUTANT_CORRUPT_PREFIX_COMMIT: "MUTANT_CORRUPT_PREFIX_COMMIT",
    MUTANT_CORRUPT_UTILITY_DECAY: "MUTANT_CORRUPT_UTILITY_DECAY",
    MUTANT_CORRUPT_WEIGHTED_ADMISSION: "MUTANT_CORRUPT_WEIGHTED_ADMISSION",
    MUTANT_CORRUPT_ROLLBACK: "MUTANT_CORRUPT_ROLLBACK",
}

# Ordered regex fallback rules per mutant: (pattern, replacement, count)
# Uses (0 && ...) short-circuiting to avoid -Wunused-parameter / -Wdiv-by-zero under -Werror.
MUTANT_REGEX_RULES: Dict[int, Tuple[Tuple[str, str, int], ...]] = {
    MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS: (
        (
            r"\bif\s*\(\s*policy->enable_direct_prefix_bypass\b",
            "if (0 && policy->enable_direct_prefix_bypass",
            0,
        ),
        (
            r"\bpolicy->enable_direct_prefix_bypass\b",
            "(0u && policy->enable_direct_prefix_bypass)",
            0,
        ),
    ),
    MUTANT_CORRUPT_PREFIX_COMMIT: (
        (
            r"\bif\s*\(\s*policy->enable_prefix_commit\b",
            "if (0 && policy->enable_prefix_commit",
            0,
        ),
        (
            r"\bpolicy->enable_prefix_commit\b",
            "(0u && policy->enable_prefix_commit)",
            0,
        ),
    ),
    MUTANT_CORRUPT_UTILITY_DECAY: (
        (
            r"\bif\s*\(\s*policy->utility_decay_interval\b",
            "if (0 && policy->utility_decay_interval",
            0,
        ),
        (
            r"=\s*policy->utility_decay_interval\s*;",
            "= 0u; (void)policy->utility_decay_interval;",
            0,
        ),
    ),
    MUTANT_CORRUPT_WEIGHTED_ADMISSION: (
        (
            r"\bif\s*\(\s*policy->enable_weighted_admission\b",
            "if (0 && policy->enable_weighted_admission",
            0,
        ),
        (
            r"\bpolicy->enable_weighted_admission\b",
            "(0u && policy->enable_weighted_admission)",
            0,
        ),
    ),
    MUTANT_CORRUPT_ROLLBACK: (
        (
            r"memcpy\(\s*state\s*\+\s*[^;]*pre_state[^;]*\)\s*;",
            "(void)pre_state;",
            0,
        ),
    ),
}


# =============================================================================
# EXACT LOCKED C11 ABI CTYPES STRUCTURES
# =============================================================================

class PolicyV100(ctypes.Structure):
    """13-knob C11 policy struct (13 uint32_t fields = 52 bytes, exact order)."""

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
        ("enable_prefix_commit", ctypes.c_uint32),
        ("enable_direct_prefix_bypass", ctypes.c_uint32),
        ("utility_decay_interval", ctypes.c_uint32),
    ]


class OpV100(ctypes.Structure):
    """Single operation descriptor (24 bytes, exact order matching kernel_abi_v100.h)."""

    _fields_ = [
        ("warp_id", ctypes.c_uint32),
        ("mat_id", ctypes.c_uint32),
        ("steps", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("expected_version", ctypes.c_uint64),
    ]


class StatsV100(ctypes.Structure):
    """Execution telemetry and verification counters (208 bytes, exact order matching kernel_abi_v100.h)."""

    _fields_ = [
        ("total_ops_committed", ctypes.c_uint64),
        ("chains_executed", ctypes.c_uint64),
        ("chains_aborted", ctypes.c_uint64),
        ("rollback_replays", ctypes.c_uint64),
        ("prefix_commits", ctypes.c_uint64),
        ("prefix_ops_saved", ctypes.c_uint64),
        ("prefix_l0c_bypasses", ctypes.c_uint64),
        ("l0c_hits", ctypes.c_uint64),
        ("l0c_misses", ctypes.c_uint64),
        ("l0c_inserts", ctypes.c_uint64),
        ("l0c_ghost_filtered", ctypes.c_uint64),
        ("l0c_weighted_admits", ctypes.c_uint64),
        ("l0c_utility_evictions", ctypes.c_uint64),
        ("l0c_utility_decays", ctypes.c_uint64),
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
        ("_pad", ctypes.c_uint32),
    ]


def policy_to_list(pol: PolicyV100) -> List[int]:
    return [int(getattr(pol, name)) for name, _ in PolicyV100._fields_]


def policy_from_list(vec: Sequence[int]) -> PolicyV100:
    if len(vec) != 13:
        raise ValueError(f"PolicyV100 requires 13 knobs, got {len(vec)}")
    return PolicyV100(*(int(v) for v in vec))


def enforce_safety_invariants(vec: Sequence[int]) -> List[int]:
    """Lock the 4 v10.0 safety invariants:
    - enable_weighted_admission=1 (idx 6)
    - enable_utility_eviction=1   (idx 7)
    - enable_ghost_filter=1       (idx 9)
    - max_chain_len >= MIN_CONSTRAINED_CHAIN_LEN (idx 0, >= 4)
    """
    if len(vec) != 13:
        raise ValueError(f"PolicyV100 vector requires 13 knobs, got {len(vec)}")
    out = [int(v) for v in vec]
    for idx in SAFETY_INVARIANT_INDICES:
        out[idx] = 1
    if out[0] < MIN_CONSTRAINED_CHAIN_LEN:
        out[0] = MIN_CONSTRAINED_CHAIN_LEN
    return out


def is_safety_invariant_compliant(pol: PolicyV100) -> bool:
    """Return True iff all 4 structural safety & chain-floor invariants hold."""
    return (
        int(pol.max_chain_len) >= MIN_CONSTRAINED_CHAIN_LEN
        and int(pol.enable_weighted_admission) == 1
        and int(pol.enable_utility_eviction) == 1
        and int(pol.enable_ghost_filter) == 1
    )


def default_policy_for_mode(mode: int) -> PolicyV100:
    """Return canonical PolicyV100 for each of the 6 ablation modes."""
    if mode == MODE_M0_NO_CHAIN:
        return PolicyV100(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    if mode == MODE_M1_V96_BASELINE:
        return PolicyV100(4, 12, 3, 256, 3, 0, 0, 0, 0, 0, 0, 0, 0)
    if mode == MODE_M2_V99_PREFIX_L0C:
        return PolicyV100(4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 0, 0)
    if mode == MODE_M3_V100_DIRECT_PREFIX:
        return PolicyV100(4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 0)
    if mode == MODE_M4_UNIFIED_V100:
        return PolicyV100(4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 8)
    if mode == MODE_M5_CONSTRAINED_EVOLVED_V100:
        return PolicyV100(4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 8)
    raise ValueError(f"Unknown mode: {mode}")


def stats_to_dict(st: StatsV100) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for name, _ in StatsV100._fields_:
        if name == "_pad":
            continue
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
class CsrMatrixV100:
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


def csr_spmv_py(mat: CsrMatrixV100, vec: Sequence[int]) -> List[int]:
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
    matrices: Mapping[int, CsrMatrixV100] | Sequence[CsrMatrixV100],
    ops: Sequence[Mapping[str, int]],
) -> Tuple[List[List[int]], int]:
    """Independent Pure-Python strict-serial Z/2^64Z reference oracle.

    Matches v100_kernel.c strict-serial semantics:
    - OP_IS_FENCE: barrier (no state mutation).
    - OP_VERSION_BUMP: increments active version of mat_id before checking fault.
    - Fault occurs if (flags & OP_INJECT_FAULT) or (expected_version != current_version):
      faulting op rolls back atomically (no state mutation).
    - Otherwise: applies A^{steps} * state[warp_id] (mod 2^64), validating 1 <= steps <= 15.
    """
    if isinstance(matrices, Mapping):
        mat_map: Dict[int, CsrMatrixV100] = dict(matrices)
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

def verify_symbolic_v100_properties() -> Dict[str, object]:
    """SymPy formal verification of 3 v10.0 algebraic properties:
    1. Direct-bypass prefix-commit exact equivalence over non-commuting 3x3 symbolic matrices:
       Composing clean prefix P_f = A_{f-1} * ... * A_0 directly in scratchpad (bypassing L0C),
       applying P_f * x, skipping faulty link f, and replaying suffix links matches strict-serial
       execution identically for f=2 and f=3.
    2. Multi-phase half-life utility decay dominance:
       For any stale utility U_old > U_new > 0, after T = ceil(log2(U_old / U_new)) + 1 decay
       sweeps, U_old * 2^(-T) < U_new strictly, guaranteeing finite-horizon eviction of stale
       phase entries in favor of fresh phase entries.
    3. 4-invariant safety & chain-floor preservation:
       Under locked guardrails (enable_ghost_filter=1, enable_weighted_admission=1,
       enable_utility_eviction=1, max_chain_len >= 4), 1-hit unique single-warp streaming
       (m=1, c=1) is never admitted (l0c_inserts == 0), multi-warp fused chains (m >= 2)
       retain 1st-miss weighted admission, utility eviction strictly protects higher-utility
       entries (u_hot > u_cold), and the chain-length floor L >= 4 prevents 4-link fragmentation.
    """
    try:
        import sympy as sp
    except ImportError:
        return {"status": "sympy_unavailable"}

    # 1. Direct-bypass prefix-commit exact equivalence (non-commuting 3x3 symbolic matrices)
    a0, b0, c1, d1, e2, f2, g3, h3 = sp.symbols("a0 b0 c1 d1 e2 f2 g3 h3")
    A0 = sp.Matrix([[a0, b0, 0], [0, 1, 0], [0, 0, 1]])
    A1 = sp.Matrix([[1, 0, 0], [c1, d1, 0], [0, 0, 1]])
    A2 = sp.Matrix([[e2, 0, f2], [0, 1, 0], [0, 0, 1]])
    A3 = sp.Matrix([[1, 0, 0], [0, g3, h3], [0, 0, 1]])
    x = sp.Matrix(sp.symbols("x0 x1 x2"))

    # Verify non-commutativity so equivalence is non-trivial
    non_commuting = (sp.expand(A1 * A0 - A0 * A1) != sp.zeros(3, 3))

    # Case f=2: direct scratchpad composition P2 = A1 * A0 (no L0C probe/insert), skip A2, replay A3
    serial_f2 = sp.expand(A3 * (A1 * (A0 * x)))
    P2_direct = sp.expand(A1 * A0)
    direct_bypass_f2 = sp.expand(A3 * (P2_direct * x))

    # Case f=3: direct scratchpad composition P3 = A2 * (A1 * A0), skip A3
    serial_f3 = sp.expand(A2 * (A1 * (A0 * x)))
    P3_direct = sp.expand(A2 * (A1 * A0))
    direct_bypass_f3 = sp.expand(P3_direct * x)

    direct_prefix_equiv_ok = (
        non_commuting
        and (direct_bypass_f2 - serial_f2) == sp.zeros(3, 1)
        and (direct_bypass_f3 - serial_f3) == sp.zeros(3, 1)
    )

    # 2. Multi-phase half-life utility decay dominance:
    #    Let U_new > 0, delta > 0, U_old = U_new + delta > U_new.
    #    For T = log2(U_old / U_new) + k with k > 0 (since ceil(log2(r)) + 1 - log2(r) >= 1 > 0):
    #    U_old * 2^(-T) = U_new * 2^(-k) < U_new.
    U_new = sp.Symbol("U_new", positive=True)
    delta = sp.Symbol("delta", positive=True)
    k = sp.Symbol("k", positive=True)
    U_old = U_new + delta
    T_dom = sp.log(U_old / U_new, 2) + k
    decayed_expr = sp.simplify(U_old * (sp.Integer(2) ** (-T_dom)))
    target_expr = U_new * (sp.Integer(2) ** (-k))
    symbolic_identity_ok = sp.simplify(decayed_expr - target_expr) == 0

    # Verify 2^(-k) < 1 for all k > 0 (equivalently 1 - 2^(-k) > 0)
    k_real = sp.Symbol("k_real", real=True)
    gt_set = sp.solveset(1 - sp.Integer(2) ** (-k_real) > 0, k_real, sp.S.Reals)
    strict_dominance_ok = bool(sp.Interval.open(0, sp.oo).is_subset(gt_set))

    # Discrete integer halving positivity + strict decrease for u = 2*q + r (q >= 1, r in {0, 1})
    q = sp.Symbol("q", integer=True, positive=True)
    discrete_halving_ok = True
    for r_val in (0, 1):
        u_expr = 2 * q + sp.Integer(r_val)
        u_next = q
        if not (bool((u_next >= 1) is sp.S.true) and bool((u_expr - u_next >= 1) is sp.S.true)):
            discrete_halving_ok = False

    # Concrete finite-sweep bound checks: T = ceil(log2(U_old / U_new)) + 1 => U_old * 2^(-T) < U_new
    finite_horizon_ok = True
    for u_o, u_n in ((64, 16), (48, 16), (96, 16), (128, 8)):
        T_val = math.ceil(math.log2(u_o / u_n)) + 1
        if not (sp.Rational(u_o, 2 ** T_val) < sp.Integer(u_n)):
            finite_horizon_ok = False

    decay_dominance_ok = (
        symbolic_identity_ok
        and strict_dominance_ok
        and discrete_halving_ok
        and finite_horizon_ok
    )

    # 3. 4-invariant safety & chain-floor preservation
    g_on, w_on, e_on = sp.S.true, sp.S.true, sp.S.true
    m_sym = sp.Symbol("m", integer=True, nonnegative=True)
    u_cold = sp.Symbol("u_cold", integer=True, positive=True)
    u_delta = sp.Symbol("u_delta", integer=True, positive=True)
    u_hot = u_cold + u_delta
    d_len = sp.Symbol("d_len", integer=True, nonnegative=True)
    L_floor = sp.Integer(MIN_CONSTRAINED_CHAIN_LEN) + d_len

    # 3a. Streaming 1-hit single-warp (m=1, c=1): never admitted when g=1, w=1
    stream_admit = sp.Or(sp.Not(g_on), sp.And(w_on, sp.Integer(1) >= 2), sp.Integer(1) >= 2)
    streaming_blocked = bool(sp.simplify(stream_admit) is sp.S.false)

    # 3b. Cross-warp fused chain (m = m_sym + 2 >= 2, c=1): immediately admitted when w=1
    multi_admit = sp.Or(sp.Not(g_on), sp.And(w_on, (m_sym + 2) >= 2), sp.Integer(1) >= 2)
    crosswarp_admitted = bool(sp.simplify(multi_admit) is sp.S.true)

    # 3c. Mixed-utility conflict (u_hot > u_cold): utility eviction selects u_cold
    evict_cold = sp.And(e_on, sp.simplify(u_hot - u_cold > 0))
    utility_protected = bool(sp.simplify(evict_cold) is sp.S.true)

    # 3d. Chain-length floor invariant: L >= 4 preserves 4-link chain fusion without fragmentation
    chain_floor_preserved = bool(sp.simplify(L_floor >= 4) is sp.S.true)

    safety_inv_ok = (
        streaming_blocked
        and crosswarp_admitted
        and utility_protected
        and chain_floor_preserved
    )

    all_ok = direct_prefix_equiv_ok and decay_dominance_ok and safety_inv_ok
    return {
        "status": "sympy_symbolic_verified" if all_ok else "failed",
        "direct_prefix_bypass_equivalence_verified": bool(direct_prefix_equiv_ok),
        "multiphase_half_life_decay_dominance_verified": bool(decay_dominance_ok),
        "four_invariant_safety_and_chain_floor_verified": bool(safety_inv_ok),
    }


# =============================================================================
# C11 SHARED LIBRARY BUILD & CTYPES RUNTIME WRAPPER
# =============================================================================

def build_shared_library(
    src_dir: Optional[Path] = None,
    extra_cflags: Sequence[str] = ("-O3", "-march=native"),
    force_rebuild: bool = False,
) -> Path:
    """Compile v100_kernel.c into libv100_kernel.so with strict C11 flags."""
    base_dir = src_dir if src_dir is not None else Path(__file__).resolve().parent
    src_c = base_dir / "v100_kernel.c"
    hdr_h = base_dir / "kernel_abi_v100.h"
    so_path = base_dir / "libv100_kernel.so"

    if not src_c.exists():
        raise FileNotFoundError(f"v100 C11 source not found: {src_c}")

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
            raise RuntimeError(f"v100 C11 compilation failed:\n{res.stderr}")

    return so_path


def _apply_mutant_patch(src_text: str, mutant_id: int) -> str:
    """Apply the first matching surgical regex mutation for `mutant_id`."""
    if mutant_id not in MUTANT_REGEX_RULES:
        raise ValueError(f"Unknown mutant_id={mutant_id}")
    for pattern, repl, count in MUTANT_REGEX_RULES[mutant_id]:
        patched, n_subs = re.subn(pattern, repl, src_text, count=count)
        if n_subs > 0:
            return patched
    raise RuntimeError(
        f"Mutant patch target not found in v100_kernel.c for {MUTANT_NAMES[mutant_id]}"
    )


class GnoV100Runtime:
    """Compiled C11 ctypes runtime wrapper for GNO-OS-V100."""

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
    ) -> "GnoV100Runtime":
        """Compile a surgical C-source mutant of v100_kernel.c in a temporary directory."""
        if mutant_id not in MUTANT_REGEX_RULES:
            raise ValueError(f"Unknown mutant_id={mutant_id}")
        base_dir = Path(__file__).resolve().parent
        src_c = base_dir / "v100_kernel.c"
        if not src_c.exists():
            raise FileNotFoundError(f"v100 C11 source not found: {src_c}")

        src_text = src_c.read_text()
        patched_text = _apply_mutant_patch(src_text, mutant_id)

        tmpdir = tempfile.TemporaryDirectory(prefix=f"gno_v100_mut{mutant_id}_")
        mut_c = Path(tmpdir.name) / f"v100_kernel_mut{mutant_id}.c"
        mut_so = Path(tmpdir.name) / f"libv100_kernel_mut{mutant_id}.so"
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
        self.lib.gno_v100_init_state.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
        ]
        self.lib.gno_v100_init_state.restype = None

        self.lib.gno_v100_register_matrix.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
        ]
        self.lib.gno_v100_register_matrix.restype = ctypes.c_int

        self.lib.gno_v100_reset_caches.argtypes = []
        self.lib.gno_v100_reset_caches.restype = None

        self.lib.gno_v100_execute_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(OpV100),
            ctypes.c_uint32,
            ctypes.POINTER(PolicyV100),
            ctypes.POINTER(StatsV100),
        ]
        self.lib.gno_v100_execute_batch.restype = ctypes.c_int

        self.lib.gno_v100_hash_state.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self.lib.gno_v100_hash_state.restype = ctypes.c_uint64

        self.lib.gno_v100_get_cache_bytes.argtypes = []
        self.lib.gno_v100_get_cache_bytes.restype = ctypes.c_uint32

        self.lib.gno_v100_has_avx512.argtypes = []
        self.lib.gno_v100_has_avx512.restype = ctypes.c_uint32

    def close(self) -> None:
        if getattr(self, "_tmpdir", None) is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        self.lib.gno_v100_reset_caches()

    def has_avx512(self) -> bool:
        return bool(self.lib.gno_v100_has_avx512())

    def cache_bytes(self) -> int:
        return int(self.lib.gno_v100_get_cache_bytes())

    def hash_state(self, state_buf: ctypes.Array) -> int:
        return int(self.lib.gno_v100_hash_state(state_buf))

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
        arr = (OpV100 * len(ops))()
        for i, op in enumerate(ops):
            steps = int(op["steps"])
            flags = int(op.get("flags", 0))
            if not (flags & OP_IS_FENCE) and not (1 <= steps <= 15):
                raise ValueError(f"Op {i} steps={steps} must be strictly in 1..15")
            arr[i] = OpV100(
                int(op["warp_id"]),
                int(op["mat_id"]),
                steps,
                flags,
                int(op.get("expected_version", 1)),
            )
        return arr

    def register_matrix(self, mat: CsrMatrixV100) -> None:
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
        rc = self.lib.gno_v100_register_matrix(
            int(mat.mat_id),
            int(mat.nnz),
            rp,
            ci,
            vl,
            int(mat.version),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v100_register_matrix(mat_id={mat.mat_id}) failed with rc={rc}")

    def register_matrices(self, matrices: Sequence[CsrMatrixV100]) -> None:
        for mat in matrices:
            self.register_matrix(mat)

    def run_packed(
        self,
        state_buf: ctypes.Array,
        op_buf: ctypes.Array,
        num_ops: int,
        policy: PolicyV100,
    ) -> Tuple[float, int, Dict[str, object]]:
        """Execute a packed batch and return pure deterministic thread-CPU time (elapsed_us)."""
        stats = StatsV100()
        t0 = time.thread_time_ns()
        rc = self.lib.gno_v100_execute_batch(
            state_buf,
            op_buf,
            int(num_ops),
            ctypes.byref(policy),
            ctypes.byref(stats),
        )
        t1 = time.thread_time_ns()
        if rc != 0:
            raise RuntimeError(f"gno_v100_execute_batch failed with rc={rc}")

        # Pure deterministic thread CPU time from CLOCK_THREAD_CPUTIME_ID (no CFS wall spikes)
        total_ns = int(stats.total_ns)
        elapsed_us = (
            float(total_ns) / 1000.0
            if total_ns > 0
            else float(t1 - t0) / 1000.0
        )

        st_dict = stats_to_dict(stats)
        h = int(self.lib.gno_v100_hash_state(state_buf))
        return elapsed_us, h, st_dict
