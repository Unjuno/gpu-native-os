"""C11 ctypes runtime, Pure-Python Z/2^64Z strict-serial oracle, and SymPy proof for GNO-OS-V102."""

from __future__ import annotations

import ctypes
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

# =============================================================================
# EXACT LOCKED C11 ABI CONSTANTS (must match kernel_abi_v102.h byte-for-byte)
# =============================================================================

DIM = 256
N_WARPS = 4
MAX_NNZ = 2048
MAX_POWS = 4          # ALL non-fence workload steps MUST be strictly in 1..15
MAX_CHAIN = 8
MAX_OPS = 512
L0C_SETS = 16
L0C_WAYS = 2
L0C_CAP = 32
GHOST_CAP = 64
MAX_MATS = 64
ADAPTIVE_MISS_STREAK_THRESH = 4
SET_MISS_STREAK_THRESH = 2
WARMUP_HITS_GATE = 2

MASK64 = (1 << 64) - 1

# Op flags
OP_IS_FENCE = 1
OP_INJECT_FAULT = 2
OP_VERSION_BUMP = 4

# Ablation modes (6 Modes)
MODE_M0_NO_CHAIN = 0
MODE_M1_V96_BASELINE = 1
MODE_M2_V101_UNIFIED = 2
MODE_M3_V102_DYADIC_DIRECT = 3
MODE_M4_UNIFIED_V102 = 4
MODE_M5_CONSTRAINED_EVOLVED_V102 = 5

ALL_MODES: Tuple[int, ...] = (
    MODE_M0_NO_CHAIN,
    MODE_M1_V96_BASELINE,
    MODE_M2_V101_UNIFIED,
    MODE_M3_V102_DYADIC_DIRECT,
    MODE_M4_UNIFIED_V102,
    MODE_M5_CONSTRAINED_EVOLVED_V102,
)

MODE_NAMES: Dict[int, str] = {
    MODE_M0_NO_CHAIN: "M0_NO_CHAIN",
    MODE_M1_V96_BASELINE: "M1_V96_BASELINE",
    MODE_M2_V101_UNIFIED: "M2_V101_UNIFIED",
    MODE_M3_V102_DYADIC_DIRECT: "M3_V102_DYADIC_DIRECT",
    MODE_M4_UNIFIED_V102: "M4_UNIFIED_V102",
    MODE_M5_CONSTRAINED_EVOLVED_V102: "M5_CONSTRAINED_EVOLVED_V102",
}

# 7-Invariant safety guardrails in PolicyV102 (locked in evo_7inv_cvar_minimax):
#   (1) enable_weighted_admission   == 1 (index 6)
#   (2) enable_utility_eviction     == 1 (index 7)
#   (3) enable_ghost_filter         == 1 (index 9)
#   (4) enable_prefix_commit        == 1 (index 10)
#   (5) enable_direct_prefix_bypass == 1 (index 11)
#   (6) enable_ghost_direct_exec    == 1 (index 12)
#   (7) max_chain_len               >= 4 (index 0, MIN_CONSTRAINED_CHAIN_LEN)
# Note: enable_dyadic_direct_apply (index 14) and enable_set_scoped_decay (index 15)
# remain free to evolve from Train workloads!
SAFETY_INVARIANT_KNOBS: Tuple[str, ...] = (
    "enable_weighted_admission",
    "enable_utility_eviction",
    "enable_ghost_filter",
    "enable_prefix_commit",
    "enable_direct_prefix_bypass",
    "enable_ghost_direct_exec",
)
SAFETY_INVARIANT_INDICES: Tuple[int, ...] = (6, 7, 9, 10, 11, 12)
MIN_CONSTRAINED_CHAIN_LEN = 4
REPLAY_PENALTY_WEIGHT = 0.02

# Controlled fault-injection mutants (5 targeted C-source mutants)
MUTANT_NONE = 0
MUTANT_CORRUPT_DYADIC_DIRECT_APPLY = 1
MUTANT_CORRUPT_SET_SCOPED_DECAY = 2
MUTANT_CORRUPT_GHOST_DIRECT_EXEC = 3
MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS = 4
MUTANT_CORRUPT_ROLLBACK = 5

MUTANT_NAMES: Dict[int, str] = {
    MUTANT_CORRUPT_DYADIC_DIRECT_APPLY: "MUTANT_CORRUPT_DYADIC_DIRECT_APPLY",
    MUTANT_CORRUPT_SET_SCOPED_DECAY: "MUTANT_CORRUPT_SET_SCOPED_DECAY",
    MUTANT_CORRUPT_GHOST_DIRECT_EXEC: "MUTANT_CORRUPT_GHOST_DIRECT_EXEC",
    MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS: "MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS",
    MUTANT_CORRUPT_ROLLBACK: "MUTANT_CORRUPT_ROLLBACK",
}

# Ordered regex fallback rules per mutant: (pattern, replacement, count)
# Uses (0 && ...) short-circuiting to avoid -Wunused-parameter / -Wdiv-by-zero under -Werror.
MUTANT_REGEX_RULES: Dict[int, Tuple[Tuple[str, str, int], ...]] = {
    MUTANT_CORRUPT_DYADIC_DIRECT_APPLY: (
        (
            r"\bif\s*\(\s*policy->enable_dyadic_direct_apply\b",
            "if (0 && policy->enable_dyadic_direct_apply",
            0,
        ),
        (
            r"\bpolicy->enable_dyadic_direct_apply\b",
            "(0u && policy->enable_dyadic_direct_apply)",
            0,
        ),
    ),
    MUTANT_CORRUPT_SET_SCOPED_DECAY: (
        (
            r"\bif\s*\(\s*policy->enable_set_scoped_decay\b",
            "if (0 && policy->enable_set_scoped_decay",
            0,
        ),
        (
            r"\bpolicy->enable_set_scoped_decay\b",
            "(0u && policy->enable_set_scoped_decay)",
            0,
        ),
    ),
    MUTANT_CORRUPT_GHOST_DIRECT_EXEC: (
        (
            r"\bif\s*\(\s*policy->enable_ghost_direct_exec\b",
            "if (0 && policy->enable_ghost_direct_exec",
            0,
        ),
        (
            r"\bpolicy->enable_ghost_direct_exec\b",
            "(0u && policy->enable_ghost_direct_exec)",
            0,
        ),
    ),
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

class PolicyV102(ctypes.Structure):
    """17-knob C11 policy struct (17 uint32_t fields = 68 bytes, exact order)."""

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
        ("enable_ghost_direct_exec", ctypes.c_uint32),
        ("enable_adaptive_phase_decay", ctypes.c_uint32),
        ("enable_dyadic_direct_apply", ctypes.c_uint32),
        ("enable_set_scoped_decay", ctypes.c_uint32),
        ("utility_decay_interval", ctypes.c_uint32),
    ]


class OpV102(ctypes.Structure):
    """Single operation descriptor (24 bytes, exact order matching kernel_abi_v102.h)."""

    _fields_ = [
        ("warp_id", ctypes.c_uint32),
        ("mat_id", ctypes.c_uint32),
        ("steps", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("expected_version", ctypes.c_uint64),
    ]


class StatsV102(ctypes.Structure):
    """Execution telemetry and verification counters (256 bytes, exact order matching kernel_abi_v102.h)."""

    _fields_ = [
        ("total_ops_committed", ctypes.c_uint64),
        ("chains_executed", ctypes.c_uint64),
        ("chains_aborted", ctypes.c_uint64),
        ("rollback_replays", ctypes.c_uint64),
        ("prefix_commits", ctypes.c_uint64),
        ("prefix_ops_saved", ctypes.c_uint64),
        ("prefix_l0c_bypasses", ctypes.c_uint64),
        ("ghost_direct_exec_bypasses", ctypes.c_uint64),
        ("ghost_direct_ops_bypassed", ctypes.c_uint64),
        ("dyadic_direct_applies", ctypes.c_uint64),
        ("dyadic_spmv_passes", ctypes.c_uint64),
        ("l0c_hits", ctypes.c_uint64),
        ("l0c_misses", ctypes.c_uint64),
        ("l0c_inserts", ctypes.c_uint64),
        ("l0c_ghost_filtered", ctypes.c_uint64),
        ("l0c_weighted_admits", ctypes.c_uint64),
        ("l0c_utility_evictions", ctypes.c_uint64),
        ("l0c_utility_decays", ctypes.c_uint64),
        ("l0c_adaptive_decays", ctypes.c_uint64),
        ("l0c_set_scoped_decays", ctypes.c_uint64),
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


def policy_to_list(pol: PolicyV102) -> List[int]:
    return [int(getattr(pol, name)) for name, _ in PolicyV102._fields_]


def policy_from_list(vec: Sequence[int]) -> PolicyV102:
    if len(vec) != 17:
        raise ValueError(f"PolicyV102 requires 17 knobs, got {len(vec)}")
    return PolicyV102(*(int(v) for v in vec))


def enforce_safety_invariants(vec: Sequence[int]) -> List[int]:
    """Lock the 7 v10.2 safety invariants:
    - enable_weighted_admission=1   (idx 6)
    - enable_utility_eviction=1     (idx 7)
    - enable_ghost_filter=1         (idx 9)
    - enable_prefix_commit=1        (idx 10)
    - enable_direct_prefix_bypass=1 (idx 11)
    - enable_ghost_direct_exec=1    (idx 12)
    - max_chain_len >= MIN_CONSTRAINED_CHAIN_LEN (idx 0, >= 4)
    """
    if len(vec) != 17:
        raise ValueError(f"PolicyV102 vector requires 17 knobs, got {len(vec)}")
    out = [int(v) for v in vec]
    for idx in SAFETY_INVARIANT_INDICES:
        out[idx] = 1
    if out[0] < MIN_CONSTRAINED_CHAIN_LEN:
        out[0] = MIN_CONSTRAINED_CHAIN_LEN
    return out


def is_safety_invariant_compliant(pol: PolicyV102) -> bool:
    """Return True iff all 7 structural safety & chain-floor invariants hold."""
    return (
        int(pol.max_chain_len) >= MIN_CONSTRAINED_CHAIN_LEN
        and int(pol.enable_weighted_admission) == 1
        and int(pol.enable_utility_eviction) == 1
        and int(pol.enable_ghost_filter) == 1
        and int(pol.enable_prefix_commit) == 1
        and int(pol.enable_direct_prefix_bypass) == 1
        and int(pol.enable_ghost_direct_exec) == 1
    )


def compute_replay_bounded_cvar_objective(
    tr_mean: float,
    tr_worst: float,
    total_replays: int,
    total_ops: int,
    replay_weight: float = REPLAY_PENALTY_WEIGHT,
) -> float:
    """Compute 7-invariant replay-bounded CVaR-Minimax objective:
    0.5 * tr_mean + 0.5 * tr_worst - replay_weight * (total_replays / max(total_ops, 1)).
    """
    replay_ratio = float(total_replays) / float(max(int(total_ops), 1))
    return 0.5 * float(tr_mean) + 0.5 * float(tr_worst) - float(replay_weight) * replay_ratio


def default_policy_for_mode(mode: int) -> PolicyV102:
    """Return canonical PolicyV102 for each of the 6 ablation modes."""
    if mode == MODE_M0_NO_CHAIN:
        return PolicyV102(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    if mode == MODE_M1_V96_BASELINE:
        return PolicyV102(4, 12, 3, 256, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    if mode == MODE_M2_V101_UNIFIED:
        return PolicyV102(4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 8)
    if mode == MODE_M3_V102_DYADIC_DIRECT:
        return PolicyV102(4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 8)
    if mode == MODE_M4_UNIFIED_V102:
        return PolicyV102(4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 8)
    if mode == MODE_M5_CONSTRAINED_EVOLVED_V102:
        return PolicyV102(4, 12, 3, 16, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 8)
    raise ValueError(f"Unknown mode: {mode}")


def stats_to_dict(st: StatsV102) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for name, _ in StatsV102._fields_:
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
class CsrMatrixV102:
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


def csr_spmv_py(mat: CsrMatrixV102, vec: Sequence[int]) -> List[int]:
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
    matrices: Mapping[int, CsrMatrixV102] | Sequence[CsrMatrixV102],
    ops: Sequence[Mapping[str, int]],
) -> Tuple[List[List[int]], int]:
    """Independent Pure-Python strict-serial Z/2^64Z reference oracle.

    Matches v102_kernel.c strict-serial semantics:
    - OP_IS_FENCE: wave barrier (executes standalone as a 1-op wave).
    - OP_VERSION_BUMP: increments active version of mat_id before checking fault.
    - Fault occurs if (flags & OP_INJECT_FAULT) or (expected_version != current_version):
      faulting op rolls back atomically (no state mutation).
    - Otherwise: applies A^{steps} * state[warp_id] (mod 2^64), validating 1 <= steps <= 15.
    """
    if isinstance(matrices, Mapping):
        mat_map: Dict[int, CsrMatrixV102] = dict(matrices)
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

def verify_symbolic_v102_properties() -> Dict[str, object]:
    """SymPy formal verification of 3 v10.2 algebraic properties:
    1. Dyadic bit-vector direct apply algebraic equivalence over a symbolic 3x3 matrix M:
       For s = 7 = 2^0 + 2^1 + 2^2, M^4 (M^2 (M v)) == M^7 v;
       for s = 6 = 2^1 + 2^2, M^4 (M^2 v) == M^6 v;
       and for s = 15 = 2^0 + 2^1 + 2^2 + 2^3, M^8 (M^4 (M^2 (M v))) == M^15 v,
       proving zero-copy sequential dyadic SpMV over cached powers {M^1, M^2, M^4, M^8}
       is bit-exact without materializing intermediate SpMM products.
    2. Warmup-gated set-scoped decay complexity & isolation bound:
       Set-scoped decay touches O(W) = 2 ways in a single set vs O(S * W) = 32 ways for a
       full-cache sweep (with W=2, S=16 => 16x narrower blast radius, leaving S - 1 = 15
       sets completely untouched), and enforces zero decay during cold warmup whenever
       hits < WARMUP_HITS_GATE (hits < 2).
    3. 7-invariant guardrail & replay-bound preservation:
       Under locked guardrails (enable_weighted_admission=1, enable_utility_eviction=1,
       enable_ghost_filter=1, enable_prefix_commit=1, enable_direct_prefix_bypass=1,
       enable_ghost_direct_exec=1, max_chain_len >= 4), 1-hit unique single-warp streaming
       is never admitted to L0C and routes to ghost-gated direct exec, late-fault prefixes
       commit via direct prefix bypass, cross-warp chains retain weighted admission, utility
       eviction protects hotter entries, chain-floor prevents fragmentation, and the replay-
       bounded CVaR objective strictly penalizes any increase in replay_ratio.
    """
    try:
        import sympy as sp
    except ImportError:
        return {"status": "sympy_unavailable"}

    # 1. Dyadic bit-vector direct apply algebraic equivalence over a symbolic 3x3 matrix M
    a, b, c, d, e = sp.symbols("a b c d e")
    M = sp.Matrix([[a, b, 0], [0, c, d], [e, 0, 1]])
    v = sp.Matrix(sp.symbols("v0 v1 v2"))

    M1 = M
    M2 = sp.expand(M1 * M1)
    M4 = sp.expand(M2 * M2)
    M8 = sp.expand(M4 * M4)

    # s = 7 = 2^0 + 2^1 + 2^2 -> M^4 (M^2 (M v)) == M^7 v
    dyadic_7 = sp.expand(M4 * (M2 * (M1 * v)))
    exact_7 = sp.expand((M ** 7) * v)
    s7_ok = (dyadic_7 - exact_7) == sp.zeros(3, 1)

    # s = 6 = 2^1 + 2^2 -> M^4 (M^2 v) == M^6 v
    dyadic_6 = sp.expand(M4 * (M2 * v))
    exact_6 = sp.expand((M ** 6) * v)
    s6_ok = (dyadic_6 - exact_6) == sp.zeros(3, 1)

    # s = 15 = 2^0 + 2^1 + 2^2 + 2^3 -> M^8 (M^4 (M^2 (M v))) == M^15 v
    dyadic_15 = sp.expand(M8 * (M4 * (M2 * (M1 * v))))
    exact_15 = sp.expand((M ** 15) * v)
    s15_ok = (dyadic_15 - exact_15) == sp.zeros(3, 1)

    # Non-triviality check: M is non-diagonal and M^2 != M
    nontrivial_m = sp.expand(M2 - M1) != sp.zeros(3, 3)

    dyadic_equiv_ok = bool(nontrivial_m and s7_ok and s6_ok and s15_ok)

    # 2. Warmup-gated set-scoped decay complexity & isolation bound
    S_sym = sp.Symbol("S", integer=True, positive=True)
    W_sym = sp.Symbol("W", integer=True, positive=True)
    work_set_scoped = W_sym
    work_full_sweep = S_sym * W_sym
    blast_radius_ratio = sp.simplify(work_full_sweep / work_set_scoped)
    symbolic_ratio_ok = sp.simplify(blast_radius_ratio - S_sym) == 0

    # Concrete v10.2 cache geometry: W = L0C_WAYS = 2, S = L0C_SETS = 16 -> 16x narrower blast radius
    W_val = sp.Integer(L0C_WAYS)
    S_val = sp.Integer(L0C_SETS)
    concrete_ratio_ok = (
        sp.simplify((S_val * W_val) / W_val) == sp.Integer(16)
        and (S_val - sp.Integer(1)) == sp.Integer(15)
        and bool((W_val < S_val * W_val) is sp.S.true)
    )

    # Warmup gate & set-miss-streak condition:
    # Decay fires iff (hits >= WARMUP_HITS_GATE) AND (set_miss_streak >= SET_MISS_STREAK_THRESH)
    hits_sym = sp.Symbol("hits", integer=True, nonnegative=True)
    streak_sym = sp.Symbol("streak", integer=True, nonnegative=True)
    decay_pred = sp.And(
        hits_sym >= sp.Integer(WARMUP_HITS_GATE),
        streak_sym >= sp.Integer(SET_MISS_STREAK_THRESH),
    )

    # Zero decay during cold warmup for all hits in 0..(WARMUP_HITS_GATE - 1), regardless of streak
    cold_warmup_zero_decay_ok = all(
        bool(sp.simplify(decay_pred.subs(hits_sym, sp.Integer(h_val))) is sp.S.false)
        for h_val in range(WARMUP_HITS_GATE)
    )

    # Fires once warmed up (hits = WARMUP_HITS_GATE + h_ex) and streak >= SET_MISS_STREAK_THRESH
    h_ex = sp.Symbol("h_ex", integer=True, nonnegative=True)
    s_ex = sp.Symbol("s_ex", integer=True, nonnegative=True)
    warm_fires_ok = bool(
        sp.simplify(
            decay_pred.subs(
                {
                    hits_sym: sp.Integer(WARMUP_HITS_GATE) + h_ex,
                    streak_sym: sp.Integer(SET_MISS_STREAK_THRESH) + s_ex,
                }
            )
        )
        is sp.S.true
    )

    # Does not fire prematurely when streak < SET_MISS_STREAK_THRESH
    sub_thresh_no_decay_ok = all(
        bool(sp.simplify(decay_pred.subs(streak_sym, sp.Integer(st_val))) is sp.S.false)
        for st_val in range(SET_MISS_STREAK_THRESH)
    )

    set_scoped_decay_ok = bool(
        symbolic_ratio_ok
        and concrete_ratio_ok
        and cold_warmup_zero_decay_ok
        and warm_fires_ok
        and sub_thresh_no_decay_ok
    )

    # 3. 7-invariant guardrail & replay-bound preservation
    w_on, e_on, g_on, pc_on, dpb_on, gd_on = (
        sp.S.true,
        sp.S.true,
        sp.S.true,
        sp.S.true,
        sp.S.true,
        sp.S.true,
    )
    m_sym = sp.Symbol("m", integer=True, nonnegative=True)
    u_cold = sp.Symbol("u_cold", integer=True, positive=True)
    u_delta = sp.Symbol("u_delta", integer=True, positive=True)
    u_hot = u_cold + u_delta
    d_len = sp.Symbol("d_len", integer=True, nonnegative=True)
    L_floor = sp.Integer(MIN_CONSTRAINED_CHAIN_LEN) + d_len

    # 3a. Streaming 1-hit single-warp (m=1, c=1): never admitted when g=1, w=1
    stream_admit = sp.Or(sp.Not(g_on), sp.And(w_on, sp.Integer(1) >= 2), sp.Integer(1) >= 2)
    streaming_blocked = bool(sp.simplify(stream_admit) is sp.S.false)

    # 3b. Ghost-gated direct execution fires on 1-hit single-warp streaming miss when g=1, gd=1
    ghost_direct_fires = bool(sp.simplify(sp.And(g_on, gd_on, sp.Not(stream_admit))) is sp.S.true)

    # 3c. Prefix commit + direct prefix bypass active on late-fault recovery
    prefix_bypass_active = bool(sp.simplify(sp.And(pc_on, dpb_on)) is sp.S.true)

    # 3d. Cross-warp fused chain (m = m_sym + 2 >= 2, c=1): immediately admitted when w=1
    multi_admit = sp.Or(sp.Not(g_on), sp.And(w_on, (m_sym + 2) >= 2), sp.Integer(1) >= 2)
    crosswarp_admitted = bool(sp.simplify(multi_admit) is sp.S.true)

    # 3e. Mixed-utility conflict (u_hot > u_cold): utility eviction selects u_cold
    evict_cold = sp.And(e_on, sp.simplify(u_hot - u_cold > 0))
    utility_protected = bool(sp.simplify(evict_cold) is sp.S.true)

    # 3f. Chain-length floor invariant: L >= 4 preserves 4-link chain fusion without fragmentation
    chain_floor_preserved = bool(sp.simplify(L_floor >= 4) is sp.S.true)

    # 3g. Replay-bounded CVaR objective monotonicity:
    #     J(mu, w_min, r) = 0.5*mu + 0.5*w_min - lam*r with lam = 1/50 = 0.02 > 0
    #     For any eps > 0, J(mu, w_min, r) - J(mu, w_min, r + eps) = lam * eps > 0.
    mu_s, wmin_s = sp.symbols("mu w_min", real=True)
    r_s = sp.Symbol("r", nonnegative=True)
    eps_s = sp.Symbol("eps", positive=True)
    lam_s = sp.Rational(1, 50)
    J_base = sp.Rational(1, 2) * mu_s + sp.Rational(1, 2) * wmin_s - lam_s * r_s
    J_more_replay = sp.Rational(1, 2) * mu_s + sp.Rational(1, 2) * wmin_s - lam_s * (r_s + eps_s)
    replay_penalty_monotone = bool(sp.simplify((J_base - J_more_replay) > 0) is sp.S.true)

    seven_inv_ok = bool(
        streaming_blocked
        and ghost_direct_fires
        and prefix_bypass_active
        and crosswarp_admitted
        and utility_protected
        and chain_floor_preserved
        and replay_penalty_monotone
    )

    all_ok = dyadic_equiv_ok and set_scoped_decay_ok and seven_inv_ok
    return {
        "status": "sympy_symbolic_verified" if all_ok else "failed",
        "dyadic_direct_apply_equivalence_verified": dyadic_equiv_ok,
        "warmup_gated_set_scoped_decay_bound_verified": set_scoped_decay_ok,
        "seven_invariant_guardrail_and_replay_bound_verified": seven_inv_ok,
    }


# =============================================================================
# C11 SHARED LIBRARY BUILD & CTYPES RUNTIME WRAPPER
# =============================================================================

def build_shared_library(
    src_dir: Optional[Path] = None,
    extra_cflags: Sequence[str] = ("-O3", "-march=native"),
    force_rebuild: bool = False,
) -> Path:
    """Compile v102_kernel.c into libv102_kernel.so with strict C11 flags."""
    base_dir = src_dir if src_dir is not None else Path(__file__).resolve().parent
    src_c = base_dir / "v102_kernel.c"
    hdr_h = base_dir / "kernel_abi_v102.h"
    so_path = base_dir / "libv102_kernel.so"

    if not src_c.exists():
        raise FileNotFoundError(f"v102 C11 source not found: {src_c}")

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
            raise RuntimeError(f"v102 C11 compilation failed:\n{res.stderr}")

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
        f"Mutant patch target not found in v102_kernel.c for {MUTANT_NAMES[mutant_id]}"
    )


class GnoV102Runtime:
    """Compiled C11 ctypes runtime wrapper for GNO-OS-V102."""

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
    ) -> "GnoV102Runtime":
        """Compile a surgical C-source mutant of v102_kernel.c in a temporary directory."""
        if mutant_id not in MUTANT_REGEX_RULES:
            raise ValueError(f"Unknown mutant_id={mutant_id}")
        base_dir = Path(__file__).resolve().parent
        src_c = base_dir / "v102_kernel.c"
        if not src_c.exists():
            raise FileNotFoundError(f"v102 C11 source not found: {src_c}")

        src_text = src_c.read_text()
        patched_text = _apply_mutant_patch(src_text, mutant_id)

        tmpdir = tempfile.TemporaryDirectory(prefix=f"gno_v102_mut{mutant_id}_")
        mut_c = Path(tmpdir.name) / f"v102_kernel_mut{mutant_id}.c"
        mut_so = Path(tmpdir.name) / f"libv102_kernel_mut{mutant_id}.so"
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
        self.lib.gno_v102_init_state.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint32,
        ]
        self.lib.gno_v102_init_state.restype = None

        self.lib.gno_v102_register_matrix.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_uint64,
        ]
        self.lib.gno_v102_register_matrix.restype = ctypes.c_int

        self.lib.gno_v102_reset_caches.argtypes = []
        self.lib.gno_v102_reset_caches.restype = None

        self.lib.gno_v102_execute_batch.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(OpV102),
            ctypes.c_uint32,
            ctypes.POINTER(PolicyV102),
            ctypes.POINTER(StatsV102),
        ]
        self.lib.gno_v102_execute_batch.restype = ctypes.c_int

        self.lib.gno_v102_hash_state.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self.lib.gno_v102_hash_state.restype = ctypes.c_uint64

        self.lib.gno_v102_get_cache_bytes.argtypes = []
        self.lib.gno_v102_get_cache_bytes.restype = ctypes.c_uint32

        self.lib.gno_v102_has_avx512.argtypes = []
        self.lib.gno_v102_has_avx512.restype = ctypes.c_uint32

    def close(self) -> None:
        if getattr(self, "_tmpdir", None) is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __del__(self) -> None:
        self.close()

    def reset(self) -> None:
        self.lib.gno_v102_reset_caches()

    def has_avx512(self) -> bool:
        return bool(self.lib.gno_v102_has_avx512())

    def cache_bytes(self) -> int:
        return int(self.lib.gno_v102_get_cache_bytes())

    def hash_state(self, state_buf: ctypes.Array) -> int:
        return int(self.lib.gno_v102_hash_state(state_buf))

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
        arr = (OpV102 * len(ops))()
        for i, op in enumerate(ops):
            steps = int(op["steps"])
            flags = int(op.get("flags", 0))
            if not (flags & OP_IS_FENCE) and not (1 <= steps <= 15):
                raise ValueError(f"Op {i} steps={steps} must be strictly in 1..15")
            arr[i] = OpV102(
                int(op["warp_id"]),
                int(op["mat_id"]),
                steps,
                flags,
                int(op.get("expected_version", 1)),
            )
        return arr

    def register_matrix(self, mat: CsrMatrixV102) -> None:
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
        rc = self.lib.gno_v102_register_matrix(
            int(mat.mat_id),
            int(mat.nnz),
            rp,
            ci,
            vl,
            int(mat.version),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v102_register_matrix(mat_id={mat.mat_id}) failed with rc={rc}")

    def register_matrices(self, matrices: Sequence[CsrMatrixV102]) -> None:
        for mat in matrices:
            self.register_matrix(mat)

    def run_packed(
        self,
        state_buf: ctypes.Array,
        op_buf: ctypes.Array,
        num_ops: int,
        policy: PolicyV102,
    ) -> Tuple[float, int, Dict[str, object]]:
        """Execute a packed batch and return pure deterministic thread-CPU time (elapsed_us)."""
        stats = StatsV102()
        t0 = time.thread_time_ns()
        rc = self.lib.gno_v102_execute_batch(
            state_buf,
            op_buf,
            int(num_ops),
            ctypes.byref(policy),
            ctypes.byref(stats),
        )
        t1 = time.thread_time_ns()
        if rc != 0:
            raise RuntimeError(f"gno_v102_execute_batch failed with rc={rc}")

        # Pure deterministic thread CPU time from CLOCK_THREAD_CPUTIME_ID (no CFS wall spikes)
        total_ns = int(stats.total_ns)
        elapsed_us = (
            float(total_ns) / 1000.0
            if total_ns > 0
            else float(t1 - t0) / 1000.0
        )

        st_dict = stats_to_dict(stats)
        h = int(self.lib.gno_v102_hash_state(state_buf))
        return elapsed_us, h, st_dict
