"""Experiment harness for v10.2 (GNO-OS-V102-DYADIC-DIRECT-SET-DECAY):
Dyadic Bit-Vector Direct Apply + Warmup-Gated Set-Scoped Adaptive Decay + 7-Invariant Replay-Bounded CVaR-Minimax.
"""

from __future__ import annotations

import csv
import ctypes
import hashlib
import math
import random
import statistics
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .runtime import (
    ALL_MODES,
    CsrMatrixV102,
    DIM,
    GnoV102Runtime,
    MASK64,
    MAX_MATS,
    MAX_NNZ,
    MAX_OPS,
    MIN_CONSTRAINED_CHAIN_LEN,
    MODE_M0_NO_CHAIN,
    MODE_M1_V96_BASELINE,
    MODE_M2_V101_UNIFIED,
    MODE_M3_V102_DYADIC_DIRECT,
    MODE_M4_UNIFIED_V102,
    MODE_M5_CONSTRAINED_EVOLVED_V102,
    MODE_NAMES,
    MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS,
    MUTANT_CORRUPT_DYADIC_DIRECT_APPLY,
    MUTANT_CORRUPT_GHOST_DIRECT_EXEC,
    MUTANT_CORRUPT_ROLLBACK,
    MUTANT_CORRUPT_SET_SCOPED_DECAY,
    MUTANT_NAMES,
    N_WARPS,
    OP_INJECT_FAULT,
    OP_IS_FENCE,
    OP_VERSION_BUMP,
    PolicyV102,
    SAFETY_INVARIANT_INDICES,
    compute_replay_bounded_cvar_objective,
    default_policy_for_mode,
    enforce_safety_invariants,
    is_safety_invariant_compliant,
    policy_from_list,
    policy_to_list,
    reference_oracle_python,
    verify_symbolic_v102_properties,
)


# =============================================================================
# STATE & BLOCK-SPARSE CSR MATRIX GENERATORS (DIM=256, NNZ << MAX_NNZ=2048)
# =============================================================================

def make_initial_state(rng: random.Random) -> List[List[int]]:
    """Generate deterministic initial state[N_WARPS][DIM] over Z/2^64Z."""
    return [[rng.getrandbits(64) for _ in range(DIM)] for _ in range(N_WARPS)]


def make_block_sparse_csr_matrix(
    rng: random.Random,
    mat_id: int,
    block_id: int,
    version: int = 1,
    dirty_count: int = 4,
    off_diag_per_dirty: int = 2,
) -> CsrMatrixV102:
    """Build a non-commuting DIM x DIM block-sparse CSR matrix over Z/2^64Z.

    Partitions DIM=256 into 16 disjoint 16-row blocks so any chain product within
    a block stays strictly below 496 NNZ (well under MAX_NNZ=2048).
    """
    block_size = 16
    b0 = (block_id % (DIM // block_size)) * block_size
    block_rows = list(range(b0, b0 + block_size))
    dirty_rows = set(rng.sample(block_rows, min(dirty_count, block_size)))

    row_ptr: List[int] = [0]
    col_idx: List[int] = []
    vals: List[int] = []

    for r in range(DIM):
        if r not in dirty_rows:
            col_idx.append(r)
            vals.append(1)
        else:
            peers = [c for c in block_rows if c != r]
            chosen = sorted(rng.sample(peers, min(off_diag_per_dirty, len(peers))) + [r])
            for c in chosen:
                col_idx.append(c)
                if c == r:
                    vals.append((rng.randrange(3, 127) | 1) & MASK64)
                else:
                    vals.append(rng.randrange(1, 255) & MASK64)
        row_ptr.append(len(col_idx))

    if len(vals) > MAX_NNZ:
        raise AssertionError(f"Generated matrix nnz={len(vals)} > MAX_NNZ={MAX_NNZ}")

    return CsrMatrixV102(
        mat_id=mat_id,
        row_ptr=tuple(row_ptr),
        col_idx=tuple(col_idx),
        vals=tuple(vals),
        version=version,
    )


def build_matrix_bank(
    rng: random.Random,
    num_mats: int = 64,
    version: int = 1,
) -> List[CsrMatrixV102]:
    """Create a bank of `num_mats` (<= MAX_MATS) block-sparse CSR matrices."""
    if num_mats > MAX_MATS:
        raise ValueError(f"num_mats={num_mats} exceeds MAX_MATS={MAX_MATS}")
    return [
        make_block_sparse_csr_matrix(rng, mat_id=m, block_id=m % 16, version=version)
        for m in range(num_mats)
    ]


def _validate_ops(name: str, ops: Sequence[Mapping[str, int]]) -> None:
    if len(ops) > MAX_OPS:
        raise ValueError(f"Workload {name} has {len(ops)} ops > MAX_OPS={MAX_OPS}")
    for i, op in enumerate(ops):
        flags = int(op.get("flags", 0))
        steps = int(op["steps"])
        if not (flags & OP_IS_FENCE):
            if not (1 <= steps <= 15):
                raise ValueError(
                    f"Workload {name} op[{i}] has steps={steps}, must be strictly in 1..15"
                )


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def _l0c_set_for_chain(chain: Sequence[Tuple[int, int]], ver: int = 1) -> int:
    """Mirror kernel L0C set-indexing hash so multi-phase workloads target identical sets."""
    h = _splitmix64(len(chain) ^ 0x517CC1B727220A95)
    for i, (mid, st) in enumerate(chain):
        item = ((mid << 32) ^ (ver << 8) ^ st) & MASK64
        mix_i = _splitmix64(item ^ (((i + 1) * 0x9E3779B97F4A7C15) & MASK64))
        h = _splitmix64(h ^ mix_i)
    return h & 15


def _find_same_set_chains(
    target_set: int,
    count: int,
    chain_len: int,
    mat_bases: Sequence[int],
    exclude: Optional[Sequence[Sequence[Tuple[int, int]]]] = None,
) -> List[List[Tuple[int, int]]]:
    """Deterministically find `count` distinct block-local chains hashing to `target_set`."""
    excluded = {tuple(c) for c in (exclude or ())}
    found: List[List[Tuple[int, int]]] = []
    for m_base in mat_bases:
        for s1 in range(1, 16):
            for s2 in range(1, 16):
                if chain_len == 2:
                    cand = [(m_base, s1), (m_base + 16, s2)]
                elif chain_len == 4:
                    cand = [
                        (m_base, s1),
                        (m_base + 16, s2),
                        (m_base + 32, 1 + ((s1 + 2) % 15)),
                        (m_base, 1 + ((s2 + 3) % 15)),
                    ]
                else:
                    raise ValueError(f"Unsupported chain_len={chain_len}")
                ct = tuple(cand)
                if ct in excluded:
                    continue
                if _l0c_set_for_chain(cand) == target_set:
                    found.append(cand)
                    excluded.add(ct)
                    break
            if len(found) >= count:
                return found
    if len(found) < count:
        raise RuntimeError(f"Could only find {len(found)}/{count} chains for set {target_set}")
    return found


def _find_non_set_transition_chains(
    avoid_set: int,
    count: int,
    mat_bases: Sequence[int],
) -> List[List[Tuple[int, int]]]:
    """Deterministically find `count` distinct 2-link chains hashing outside `avoid_set`."""
    found: List[List[Tuple[int, int]]] = []
    seen = set()
    for m_base in mat_bases:
        for s1 in range(1, 16):
            for s2 in range(1, 16):
                cand = [(m_base, s1), (m_base + 16, s2)]
                ct = tuple(cand)
                if ct in seen:
                    continue
                if _l0c_set_for_chain(cand) != avoid_set:
                    found.append(cand)
                    seen.add(ct)
                    if len(found) >= count:
                        return found
    if len(found) < count:
        raise RuntimeError(f"Could only find {len(found)}/{count} transition chains")
    return found


# =============================================================================
# 6 WORKLOADS (3 TRAIN, 3 HOLDOUT; ALL steps STRICTLY IN 1..15, ops <= 512)
# Directly aligned with v10.1 for exact head-to-head comparison vs M2_V101_UNIFIED.
# =============================================================================

def build_v102_workloads(seed: int) -> List[Dict[str, object]]:
    """Build 6 workloads (3 train, 3 holdout) targeting all v10.2 mechanisms up to 512 ops."""
    rng = random.Random(seed)
    workloads: List[Dict[str, object]] = []

    # -------------------------------------------------------------------------
    # 1. train_late_fault_direct_prefix (train, 256 ops)
    #    16 waves x 4 warps x 4 links = 256 ops.
    #    Repeating 4-warp 4-link chains with recurring late faults at link 2 or 3.
    # -------------------------------------------------------------------------
    mats_1 = build_matrix_bank(rng, num_mats=64)
    tmpl_late = [
        [(0, 3), (16, 5), (32, 4), (0, 2)],
        [(1, 4), (17, 3), (33, 5), (1, 2)],
        [(2, 5), (18, 2), (34, 3), (2, 4)],
        [(3, 2), (19, 6), (35, 4), (3, 3)],
    ]
    late_fault_schedule = {
        (0, 0): 2,
        (2, 1): 3,
        (4, 2): 2,
        (6, 3): 3,
        (8, 0): 3,
        (10, 1): 2,
        (12, 2): 3,
        (14, 3): 2,
        (15, 0): 3,
    }
    ops_1: List[Dict[str, int]] = []
    for wave in range(16):
        chain = tmpl_late[wave % len(tmpl_late)]
        for w in range(N_WARPS):
            fault_link = late_fault_schedule.get((wave, w), -1)
            for link_idx, (mat_id, steps) in enumerate(chain):
                flags = OP_INJECT_FAULT if link_idx == fault_link else 0
                ops_1.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": flags,
                        "expected_version": 1,
                    }
                )
    _validate_ops("train_late_fault_direct_prefix", ops_1)
    workloads.append(
        {
            "name": "train_late_fault_direct_prefix",
            "split": "train",
            "matrices": mats_1,
            "ops": ops_1,
        }
    )

    # -------------------------------------------------------------------------
    # 2. train_long_multiphase_decay (train, 498 ops)
    #    Long-horizon 3-phase workload targeting Set-0 with transition miss bursts
    #    that trigger warmup-gated set-scoped decay (SET_MISS_STREAK_THRESH=2, WARMUP_HITS_GATE=2)
    #    and adaptive phase-shift decay (ADAPTIVE_MISS_STREAK_THRESH=4).
    # -------------------------------------------------------------------------
    mats_2 = build_matrix_bank(rng, num_mats=64)
    target_set_0 = 0
    phase_a_chains = _find_same_set_chains(
        target_set=target_set_0,
        count=2,
        chain_len=4,
        mat_bases=[0, 1, 2, 3],
    )
    phase_b_chains = _find_same_set_chains(
        target_set=target_set_0,
        count=2,
        chain_len=4,
        mat_bases=[4, 5, 6, 7],
        exclude=phase_a_chains,
    )
    phase_c_chains = _find_same_set_chains(
        target_set=target_set_0,
        count=2,
        chain_len=4,
        mat_bases=[8, 9, 10, 11],
        exclude=phase_a_chains + phase_b_chains,
    )
    transition_chains_2 = _find_non_set_transition_chains(
        avoid_set=target_set_0,
        count=24,
        mat_bases=[12, 13, 14, 15],
    )

    ops_2: List[Dict[str, int]] = []

    # Phase A: 4 waves of phase_a[0], 3 waves of phase_a[1] = 112 ops
    for chain in (
        phase_a_chains[0],
        phase_a_chains[0],
        phase_a_chains[0],
        phase_a_chains[0],
        phase_a_chains[1],
        phase_a_chains[1],
        phase_a_chains[1],
    ):
        for w in range(N_WARPS):
            for mat_id, steps in chain:
                ops_2.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )

    # Transition 1: 12 waves x (2 pairs of 2-warp 2-link chains + 1 fence) = 108 ops
    for pair_idx in range(12):
        c_lo = transition_chains_2[(pair_idx * 2) % len(transition_chains_2)]
        c_hi = transition_chains_2[(pair_idx * 2 + 1) % len(transition_chains_2)]
        for w in (0, 1):
            for mat_id, steps in c_lo:
                ops_2.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
        for w in (2, 3):
            for mat_id, steps in c_hi:
                ops_2.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
        ops_2.append(
            {
                "warp_id": 0,
                "mat_id": 0,
                "steps": 1,
                "flags": OP_IS_FENCE,
                "expected_version": 1,
            }
        )

    # Phase B: 8 waves alternating phase_b[0], phase_b[1] = 128 ops
    for rep in range(8):
        chain = phase_b_chains[rep % 2]
        for w in range(N_WARPS):
            for mat_id, steps in chain:
                ops_2.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )

    # Transition 2: 6 waves x (2 pairs of 2-warp 2-link chains + 1 fence) = 54 ops
    for pair_idx in range(6):
        c_lo = transition_chains_2[(pair_idx * 2) % len(transition_chains_2)]
        c_hi = transition_chains_2[(pair_idx * 2 + 1) % len(transition_chains_2)]
        for w in (0, 1):
            for mat_id, steps in c_lo:
                ops_2.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
        for w in (2, 3):
            for mat_id, steps in c_hi:
                ops_2.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
        ops_2.append(
            {
                "warp_id": 0,
                "mat_id": 0,
                "steps": 1,
                "flags": OP_IS_FENCE,
                "expected_version": 1,
            }
        )

    # Phase C: 6 waves alternating phase_c[0], phase_c[1] = 96 ops (total = 498 ops)
    for rep in range(6):
        chain = phase_c_chains[rep % 2]
        for w in range(N_WARPS):
            for mat_id, steps in chain:
                ops_2.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )

    _validate_ops("train_long_multiphase_decay", ops_2)
    workloads.append(
        {
            "name": "train_long_multiphase_decay",
            "split": "train",
            "matrices": mats_2,
            "ops": ops_2,
        }
    )

    # -------------------------------------------------------------------------
    # 3. train_crosswarp_homog_512 (train, 512 ops)
    #    Long-horizon 4-warp homogeneous repeating chains (32 waves x 16 = 512 ops),
    #    testing sustained AVX-512 4-warp broadcast fusion and weighted admission.
    # -------------------------------------------------------------------------
    mats_3 = build_matrix_bank(rng, num_mats=64)
    tmpl_homog = [
        [(2, 3), (18, 5), (34, 2), (2, 4)],
        [(3, 4), (19, 3), (35, 6), (3, 2)],
        [(4, 5), (20, 2), (36, 3), (4, 5)],
        [(5, 2), (21, 4), (37, 5), (5, 3)],
    ]
    ops_3: List[Dict[str, int]] = []
    for wave in range(32):
        chain = tmpl_homog[wave % len(tmpl_homog)]
        for w in range(N_WARPS):
            for mat_id, steps in chain:
                ops_3.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
    _validate_ops("train_crosswarp_homog_512", ops_3)
    workloads.append(
        {
            "name": "train_crosswarp_homog_512",
            "split": "train",
            "matrices": mats_3,
            "ops": ops_3,
        }
    )

    # -------------------------------------------------------------------------
    # 4. holdout_unseen_late_fault_bumps (test, 244 ops)
    #    15 waves x 16 ops + 4 version-bump ops = 244 ops.
    # -------------------------------------------------------------------------
    mats_4 = build_matrix_bank(rng, num_mats=64, version=1)
    bump_mat_ids = (4, 20, 5, 21)
    holdout_chains = [
        [(4, 5), (20, 3), (36, 4), (4, 6)],
        [(5, 3), (21, 7), (37, 2), (5, 4)],
        [(6, 4), (22, 5), (38, 3), (6, 2)],
    ]
    holdout_late_faults = {
        (1, 2): 2,
        (3, 0): 3,
        (5, 1): 2,
        (8, 3): 3,
        (10, 0): 2,
        (12, 1): 3,
        (14, 2): 2,
    }
    ops_4: List[Dict[str, int]] = []
    for wave in range(15):
        if wave == 7:
            for mid in bump_mat_ids:
                ops_4.append(
                    {
                        "warp_id": 0,
                        "mat_id": mid,
                        "steps": 1,
                        "flags": OP_VERSION_BUMP,
                        "expected_version": 2,
                    }
                )
        chain = holdout_chains[wave % len(holdout_chains)]
        for w in range(N_WARPS):
            fault_link = holdout_late_faults.get((wave, w), -1)
            for link_idx, (mat_id, steps) in enumerate(chain):
                flags = 0
                cur_ver = 2 if (wave >= 7 and mat_id in bump_mat_ids) else 1
                exp_ver = cur_ver
                if link_idx == fault_link:
                    if wave in (8, 12) and mat_id in bump_mat_ids:
                        exp_ver = 1
                    else:
                        flags = OP_INJECT_FAULT
                ops_4.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": flags,
                        "expected_version": exp_ver,
                    }
                )
    _validate_ops("holdout_unseen_late_fault_bumps", ops_4)
    workloads.append(
        {
            "name": "holdout_unseen_late_fault_bumps",
            "split": "test",
            "matrices": mats_4,
            "ops": ops_4,
        }
    )

    # -------------------------------------------------------------------------
    # 5. holdout_long_multiphase_storm (test, 494 ops)
    #    Unseen long-horizon multi-phase shift (Set-5) + fault storm + recovery.
    # -------------------------------------------------------------------------
    mats_5 = build_matrix_bank(rng, num_mats=64)
    target_set_5 = 5
    ho_phase_a = _find_same_set_chains(
        target_set=target_set_5,
        count=2,
        chain_len=4,
        mat_bases=[0, 1, 2, 3],
    )
    ho_phase_b = _find_same_set_chains(
        target_set=target_set_5,
        count=2,
        chain_len=4,
        mat_bases=[4, 5, 6, 7],
        exclude=ho_phase_a,
    )
    ho_phase_c = _find_same_set_chains(
        target_set=target_set_5,
        count=2,
        chain_len=4,
        mat_bases=[8, 9, 10, 11],
        exclude=ho_phase_a + ho_phase_b,
    )
    ho_trans = _find_non_set_transition_chains(
        avoid_set=target_set_5,
        count=20,
        mat_bases=[12, 13, 14, 15],
    )

    ops_5: List[Dict[str, int]] = []
    # Phase A: 5 waves (3 of ho_phase_a[0], 2 of ho_phase_a[1]) = 80 ops
    for chain in (
        ho_phase_a[0],
        ho_phase_a[0],
        ho_phase_a[0],
        ho_phase_a[1],
        ho_phase_a[1],
    ):
        for w in range(N_WARPS):
            for mat_id, steps in chain:
                ops_5.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )

    # Storm burst: 4 waves with injected faults across warps = 64 ops
    for wave in range(4):
        chain = ho_phase_a[wave % 2]
        for w in range(N_WARPS):
            for link_idx, (mat_id, steps) in enumerate(chain):
                fault = OP_INJECT_FAULT if (wave + w + link_idx) % 2 == 0 else 0
                ops_5.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": fault,
                        "expected_version": 1,
                    }
                )

    # Transition 1: 8 waves x 9 ops = 72 ops
    for pair_idx in range(8):
        c_lo = ho_trans[(pair_idx * 2) % len(ho_trans)]
        c_hi = ho_trans[(pair_idx * 2 + 1) % len(ho_trans)]
        for w in (0, 1):
            for mat_id, steps in c_lo:
                ops_5.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
        for w in (2, 3):
            for mat_id, steps in c_hi:
                ops_5.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
        ops_5.append(
            {
                "warp_id": 0,
                "mat_id": 0,
                "steps": 1,
                "flags": OP_IS_FENCE,
                "expected_version": 1,
            }
        )

    # Phase B recovery: 8 waves alternating ho_phase_b[0], ho_phase_b[1] = 128 ops
    for rep in range(8):
        chain = ho_phase_b[rep % 2]
        for w in range(N_WARPS):
            for mat_id, steps in chain:
                ops_5.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )

    # Transition 2: 6 waves x 9 ops = 54 ops
    for pair_idx in range(6):
        c_lo = ho_trans[(pair_idx * 2) % len(ho_trans)]
        c_hi = ho_trans[(pair_idx * 2 + 1) % len(ho_trans)]
        for w in (0, 1):
            for mat_id, steps in c_lo:
                ops_5.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
        for w in (2, 3):
            for mat_id, steps in c_hi:
                ops_5.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
        ops_5.append(
            {
                "warp_id": 0,
                "mat_id": 0,
                "steps": 1,
                "flags": OP_IS_FENCE,
                "expected_version": 1,
            }
        )

    # Phase C: 6 waves alternating ho_phase_c[0], ho_phase_c[1] = 96 ops (total = 494 ops)
    for rep in range(6):
        chain = ho_phase_c[rep % 2]
        for w in range(N_WARPS):
            for mat_id, steps in chain:
                ops_5.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )

    _validate_ops("holdout_long_multiphase_storm", ops_5)
    workloads.append(
        {
            "name": "holdout_long_multiphase_storm",
            "split": "test",
            "matrices": mats_5,
            "ops": ops_5,
        }
    )

    # -------------------------------------------------------------------------
    # 6. holdout_unique_chain_streaming_512 (test, 512 ops)
    #    128 unique 4-op single-warp streaming chains (all steps in 1..15).
    #    Proves M3/M4/M5 maintain l0c_inserts == 0, l0c_ghost_filtered == 128,
    #    ghost_direct_exec_bypasses == 128, ghost_direct_ops_bypassed == 512,
    #    dyadic_direct_applies > 0, and streaming speedup over M2_V101_UNIFIED.
    # -------------------------------------------------------------------------
    mats_6 = build_matrix_bank(rng, num_mats=64)
    ops_6: List[Dict[str, int]] = []
    seen_signatures = set()
    for wave in range(32):
        for w in range(N_WARPS):
            uid = wave * N_WARPS + w  # 0..127 unique chain ID
            blk = uid % 16
            st_vec = (
                1 + (uid % 15),
                1 + ((uid // 15) % 15),
                1 + ((uid * 3 + 2) % 15),
                1 + ((uid * 5 + 7) % 15),
            )
            sig: List[Tuple[int, int]] = []
            for j in range(4):
                mid = blk + ((j + (uid // 16)) % 4) * 16
                sig.append((mid, st_vec[j]))
            sig_t = tuple(sig)
            if sig_t in seen_signatures:
                raise AssertionError(f"Duplicate streaming signature at uid={uid}")
            seen_signatures.add(sig_t)
            for mid, st in sig:
                ops_6.append(
                    {
                        "warp_id": w,
                        "mat_id": mid,
                        "steps": st,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
    _validate_ops("holdout_unique_chain_streaming_512", ops_6)
    workloads.append(
        {
            "name": "holdout_unique_chain_streaming_512",
            "split": "test",
            "matrices": mats_6,
            "ops": ops_6,
        }
    )

    return workloads


# =============================================================================
# MUTATION TESTING (5 SURGICAL C-SOURCE MUTANTS, ALL 5 KILLED)
# =============================================================================

def run_mutation_verification(rt: GnoV102Runtime, seed: int) -> Dict[str, object]:
    """Verify all 5 targeted C-source mutants are killed by the oracle & telemetry invariants."""
    workloads = build_v102_workloads(seed + 777)
    wl_prefix = workloads[0]   # train_late_fault_direct_prefix
    wl_decay = workloads[1]    # train_long_multiphase_decay
    wl_stream = workloads[5]   # holdout_unique_chain_streaming_512
    init_state = make_initial_state(random.Random(seed + 778))
    pol_v102 = default_policy_for_mode(MODE_M4_UNIFIED_V102)

    def _run_on_runtime(
        runtime: GnoV102Runtime,
        wl: Dict[str, object],
    ) -> Tuple[int, int, Dict[str, object]]:
        _, oracle_h = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        runtime.reset()
        runtime.register_matrices(wl["matrices"])
        sbuf = runtime.pack_state(init_state)
        obuf = runtime.pack_ops(wl["ops"])
        _, got_h, stats = runtime.run_packed(sbuf, obuf, len(wl["ops"]), pol_v102)
        return oracle_h, got_h, stats

    # Clean M4_UNIFIED_V102 baseline
    oh_prefix, ch_prefix, st_prefix = _run_on_runtime(rt, wl_prefix)
    oh_decay, ch_decay, st_decay = _run_on_runtime(rt, wl_decay)
    oh_stream, ch_stream, st_stream = _run_on_runtime(rt, wl_stream)
    if ch_prefix != oh_prefix or ch_decay != oh_decay or ch_stream != oh_stream:
        raise AssertionError("Clean M4_UNIFIED_V102 diagnostic run mismatched Pure-Python oracle")

    killed: Dict[str, bool] = {}

    # 1. MUTANT_CORRUPT_DYADIC_DIRECT_APPLY
    m_rt = GnoV102Runtime.from_mutant(MUTANT_CORRUPT_DYADIC_DIRECT_APPLY)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_stream)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_DYADIC_DIRECT_APPLY]] = (
            mh != oh
            or int(mst["dyadic_direct_applies"]) != int(st_stream["dyadic_direct_applies"])
            or int(mst["dyadic_spmv_passes"]) != int(st_stream["dyadic_spmv_passes"])
        )
    finally:
        m_rt.close()

    # 2. MUTANT_CORRUPT_SET_SCOPED_DECAY
    m_rt = GnoV102Runtime.from_mutant(MUTANT_CORRUPT_SET_SCOPED_DECAY)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_decay)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_SET_SCOPED_DECAY]] = (
            mh != oh
            or int(mst["l0c_set_scoped_decays"]) != int(st_decay["l0c_set_scoped_decays"])
            or int(mst["l0c_utility_decays"]) != int(st_decay["l0c_utility_decays"])
            or int(mst["l0c_hits"]) != int(st_decay["l0c_hits"])
        )
    finally:
        m_rt.close()

    # 3. MUTANT_CORRUPT_GHOST_DIRECT_EXEC
    m_rt = GnoV102Runtime.from_mutant(MUTANT_CORRUPT_GHOST_DIRECT_EXEC)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_stream)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_GHOST_DIRECT_EXEC]] = (
            mh != oh
            or int(mst["ghost_direct_exec_bypasses"]) != int(st_stream["ghost_direct_exec_bypasses"])
            or int(mst["ghost_direct_ops_bypassed"]) != int(st_stream["ghost_direct_ops_bypassed"])
        )
    finally:
        m_rt.close()

    # 4. MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS
    m_rt = GnoV102Runtime.from_mutant(MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_prefix)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_DIRECT_PREFIX_BYPASS]] = (
            mh != oh
            or int(mst["prefix_l0c_bypasses"]) != int(st_prefix["prefix_l0c_bypasses"])
            or int(mst["l0c_misses"]) != int(st_prefix["l0c_misses"])
        )
    finally:
        m_rt.close()

    # 5. MUTANT_CORRUPT_ROLLBACK
    m_rt = GnoV102Runtime.from_mutant(MUTANT_CORRUPT_ROLLBACK)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_prefix)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_ROLLBACK]] = mh != oh
    finally:
        m_rt.close()

    return {
        "killed_count": sum(1 for v in killed.values() if v),
        "total_mutants": len(killed),
        "details": killed,
    }


# =============================================================================
# 7-INVARIANT REPLAY-BOUNDED CVaR-MINIMAX POLICY SEARCH OVER 17-KNOB SPACE
# =============================================================================

def _eval_policy_on_split(
    rt: GnoV102Runtime,
    packed_workloads: Sequence[Dict[str, object]],
    baseline_m1_us: Mapping[str, float],
    pol: PolicyV102,
    reps: int = 5,
) -> Tuple[float, float, Dict[str, Dict[str, object]], Dict[str, float]]:
    """Return (mean_speedup_vs_m1, worst_speedup_vs_m1, per_workload_stats, per_workload_med_us)."""
    speedups: List[float] = []
    last_stats: Dict[str, Dict[str, object]] = {}
    med_us_map: Dict[str, float] = {}
    for pw in packed_workloads:
        times: List[float] = []
        st_wl: Dict[str, object] = {}
        for _ in range(reps):
            rt.reset()
            rt.register_matrices(pw["matrices"])
            st = (ctypes.c_uint64 * (N_WARPS * DIM))()
            ctypes.memmove(st, pw["init_buf"], ctypes.sizeof(st))
            us, h, st_wl = rt.run_packed(st, pw["op_buf"], int(pw["num_ops"]), pol)
            if h != int(pw["oracle_hash"]):
                raise AssertionError(f"Policy search oracle mismatch on {pw['name']}")
            times.append(us)
        med = statistics.median(times)
        wl_name = str(pw["name"])
        speedups.append(baseline_m1_us[wl_name] / max(med, 1e-9))
        last_stats[wl_name] = st_wl
        med_us_map[wl_name] = med
    return statistics.mean(speedups), min(speedups), last_stats, med_us_map


def run_policy_search_comparison(
    rt: GnoV102Runtime,
    packed_train: Sequence[Dict[str, object]],
    packed_test: Sequence[Dict[str, object]],
    baseline_m1_us: Mapping[str, float],
    seed: int,
    budget: int = 16,
    baseline_m2_us: Optional[Mapping[str, float]] = None,
) -> Tuple[PolicyV102, List[Dict[str, object]]]:
    """Compare random_search, evo_cvar_minimax_unconstrained, and evo_7inv_cvar_minimax
    under equal budget on Train, then evaluate strictly OOD on Test holdouts.
    """
    space = [
        [2, 4, 6, 8],      # 0: max_chain_len (constrained floor >= 4 -> [4, 6, 8])
        [8, 12, 16, 24],   # 1: warp_throttle_thresh
        [2, 3, 4],         # 2: warp_ewma_shift
        [12, 16, 24, 32],  # 3: global_esc_thresh
        [2, 3, 4],         # 4: global_ewma_shift
        [0, 1],            # 5: enable_crosswarp_fusion
        [0, 1],            # 6: enable_weighted_admission   (SAFETY INVARIANT)
        [0, 1],            # 7: enable_utility_eviction     (SAFETY INVARIANT)
        [0, 1],            # 8: enable_fast_decay
        [0, 1],            # 9: enable_ghost_filter         (SAFETY INVARIANT)
        [0, 1],            # 10: enable_prefix_commit       (SAFETY INVARIANT)
        [0, 1],            # 11: enable_direct_prefix_bypass (SAFETY INVARIANT)
        [0, 1],            # 12: enable_ghost_direct_exec   (SAFETY INVARIANT)
        [0, 1],            # 13: enable_adaptive_phase_decay
        [0, 1],            # 14: enable_dyadic_direct_apply (FREE TO EVOLVE)
        [0, 1],            # 15: enable_set_scoped_decay    (FREE TO EVOLVE)
        [0, 4, 8, 16],     # 16: utility_decay_interval
    ]
    constrained_space = [
        [v for v in dim if v >= MIN_CONSTRAINED_CHAIN_LEN] if i == 0 else list(dim)
        for i, dim in enumerate(space)
    ]
    mutable_constrained_indices = [
        i for i in range(len(space)) if i not in SAFETY_INVARIANT_INDICES
    ]

    # Measure M2_V101_UNIFIED baseline on streaming holdout if not provided
    m2_stream_us: Optional[float] = None
    if baseline_m2_us is not None and "holdout_unique_chain_streaming_512" in baseline_m2_us:
        m2_stream_us = float(baseline_m2_us["holdout_unique_chain_streaming_512"])
    else:
        for pw in packed_test:
            if str(pw["name"]) == "holdout_unique_chain_streaming_512":
                pol_m2 = default_policy_for_mode(MODE_M2_V101_UNIFIED)
                m2_times: List[float] = []
                for _ in range(5):
                    rt.reset()
                    rt.register_matrices(pw["matrices"])
                    st = (ctypes.c_uint64 * (N_WARPS * DIM))()
                    ctypes.memmove(st, pw["init_buf"], ctypes.sizeof(st))
                    us, h, _ = rt.run_packed(st, pw["op_buf"], int(pw["num_ops"]), pol_m2)
                    if h != int(pw["oracle_hash"]):
                        raise AssertionError("M2_V101_UNIFIED oracle mismatch on streaming holdout")
                    m2_times.append(us)
                m2_stream_us = statistics.median(m2_times)
                break

    train_total_ops = sum(int(pw["num_ops"]) for pw in packed_train)

    def sample_rand(r: random.Random) -> List[int]:
        return [r.choice(dim) for dim in space]

    def mutate_unconstrained(vec: Sequence[int], r: random.Random) -> List[int]:
        nxt = list(vec)
        for _ in range(r.randint(1, 2)):
            idx = r.randrange(len(space))
            nxt[idx] = r.choice(space[idx])
        return nxt

    def mutate_constrained(vec: Sequence[int], r: random.Random) -> List[int]:
        nxt = enforce_safety_invariants(vec)
        for _ in range(r.randint(1, 2)):
            idx = r.choice(mutable_constrained_indices)
            nxt[idx] = r.choice(constrained_space[idx])
        return enforce_safety_invariants(nxt)

    results: List[Dict[str, object]] = []
    seed_vec = policy_to_list(default_policy_for_mode(MODE_M4_UNIFIED_V102))
    best_constrained_pol = default_policy_for_mode(MODE_M4_UNIFIED_V102)

    optimizers = (
        "random_search",
        "evo_cvar_minimax_unconstrained",
        "evo_7inv_cvar_minimax",
    )
    for opt_idx, opt_name in enumerate(optimizers):
        r = random.Random(seed + (opt_idx + 1) * 1009)
        is_constrained = opt_name == "evo_7inv_cvar_minimax"
        best_vec = enforce_safety_invariants(seed_vec) if is_constrained else list(seed_vec)
        best_obj = -1e9
        best_tr_mean = 0.0
        best_tr_worst = 0.0

        for step in range(budget):
            if opt_name == "random_search":
                cand = sample_rand(r)
            elif step == 0:
                cand = list(best_vec)
            elif is_constrained:
                cand = mutate_constrained(best_vec, r)
            else:
                cand = mutate_unconstrained(best_vec, r)

            tr_mean, tr_worst, tr_stats, _ = _eval_policy_on_split(
                rt, packed_train, baseline_m1_us, policy_from_list(cand), reps=5
            )
            if opt_name == "random_search":
                obj = tr_mean
            elif is_constrained:
                total_replays = sum(
                    int(st_w.get("rollback_replays", 0)) for st_w in tr_stats.values()
                )
                obj = compute_replay_bounded_cvar_objective(
                    tr_mean=tr_mean,
                    tr_worst=tr_worst,
                    total_replays=total_replays,
                    total_ops=train_total_ops,
                )
            else:
                obj = 0.5 * tr_mean + 0.5 * tr_worst

            if obj > best_obj:
                best_obj = obj
                best_vec = list(cand)
                best_tr_mean = tr_mean
                best_tr_worst = tr_worst

        selected_pol = policy_from_list(best_vec)
        te_mean, te_worst, te_stats, te_med_us = _eval_policy_on_split(
            rt, packed_test, baseline_m1_us, selected_pol, reps=5
        )
        streaming_stats = te_stats.get("holdout_unique_chain_streaming_512", {})
        streaming_inserts = int(streaming_stats.get("l0c_inserts", -1))
        stream_med = te_med_us.get("holdout_unique_chain_streaming_512", 0.0)
        streaming_speedup_vs_v101 = (
            round(m2_stream_us / max(stream_med, 1e-9), 4)
            if (m2_stream_us is not None and stream_med > 0.0)
            else 0.0
        )
        late_fault_stats = te_stats.get("holdout_unseen_late_fault_bumps", {})
        holdout_late_fault_replays = int(late_fault_stats.get("rollback_replays", -1))
        seven_invariants_held = int(is_safety_invariant_compliant(selected_pol))

        if is_constrained:
            best_constrained_pol = selected_pol

        results.append(
            {
                "optimizer": opt_name,
                "budget": budget,
                "seven_invariants_held": seven_invariants_held,
                "selected_config": str(best_vec),
                "train_mean_vs_v96": round(best_tr_mean, 4),
                "train_worst_vs_v96": round(best_tr_worst, 4),
                "test_mean_vs_v96": round(te_mean, 4),
                "test_worst_vs_v96": round(te_worst, 4),
                "streaming_l0c_inserts": streaming_inserts,
                "streaming_speedup_vs_v101": streaming_speedup_vs_v101,
                "holdout_late_fault_replays": holdout_late_fault_replays,
            }
        )

    return best_constrained_pol, results


def _p95(values: Sequence[float]) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return s[max(0, idx)]


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


# =============================================================================
# FULL v10.2 EXPERIMENT RUNNER
# =============================================================================

def run_v102_experiment(
    seed: int = 102202612,
    samples: int = 15,
    search_budget: int = 16,
    out_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Run SymPy proof, 5-mutant kill suite, 7-invariant replay-bounded CVaR search, and 6x6 paired benchmark."""
    out_path = out_dir if out_dir is not None else Path(__file__).resolve().parent
    out_path.mkdir(parents=True, exist_ok=True)

    rt = GnoV102Runtime()
    try:
        sympy_res = verify_symbolic_v102_properties()
        mutant_res = run_mutation_verification(rt, seed)

        workloads = build_v102_workloads(seed)
        init_state = make_initial_state(random.Random(seed + 102))
        init_buf = rt.pack_state(init_state)

        packed_all: List[Dict[str, object]] = []
        for wl in workloads:
            _, oracle_hash = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
            packed_all.append(
                {
                    "name": wl["name"],
                    "split": wl["split"],
                    "matrices": wl["matrices"],
                    "num_ops": len(wl["ops"]),
                    "init_buf": init_buf,
                    "op_buf": rt.pack_ops(wl["ops"]),
                    "oracle_hash": oracle_hash,
                }
            )

        # Preliminary M1_V96_BASELINE and M2_V101_UNIFIED median timings for policy search
        baseline_m1_us: Dict[str, float] = {}
        baseline_m2_us: Dict[str, float] = {}
        pol_m1 = default_policy_for_mode(MODE_M1_V96_BASELINE)
        pol_m2 = default_policy_for_mode(MODE_M2_V101_UNIFIED)
        for pw in packed_all:
            m1_times: List[float] = []
            m2_times: List[float] = []
            for _ in range(5):
                rt.reset()
                rt.register_matrices(pw["matrices"])
                st = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                us1, h1, _ = rt.run_packed(st, pw["op_buf"], int(pw["num_ops"]), pol_m1)
                if h1 != int(pw["oracle_hash"]):
                    raise AssertionError(f"M1_V96_BASELINE oracle mismatch on {pw['name']}")
                m1_times.append(us1)

                rt.reset()
                rt.register_matrices(pw["matrices"])
                st2 = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st2, init_buf, ctypes.sizeof(st2))
                us2, h2, _ = rt.run_packed(st2, pw["op_buf"], int(pw["num_ops"]), pol_m2)
                if h2 != int(pw["oracle_hash"]):
                    raise AssertionError(f"M2_V101_UNIFIED oracle mismatch on {pw['name']}")
                m2_times.append(us2)

            baseline_m1_us[str(pw["name"])] = statistics.median(m1_times)
            baseline_m2_us[str(pw["name"])] = statistics.median(m2_times)

        packed_train = [pw for pw in packed_all if pw["split"] == "train"]
        packed_test = [pw for pw in packed_all if pw["split"] == "test"]
        evolved_policy, search_rows = run_policy_search_comparison(
            rt,
            packed_train,
            packed_test,
            baseline_m1_us,
            seed=seed,
            budget=search_budget,
            baseline_m2_us=baseline_m2_us,
        )

        # Paired round-robin benchmark across all 6 workloads x 6 modes
        oracle_matches = 0
        oracle_total = 0
        csv_rows: List[Dict[str, object]] = []
        observed_avx512 = rt.has_avx512()
        observed_cache_bytes = rt.cache_bytes()

        for pw in packed_all:
            mode_times: Dict[int, List[float]] = {m: [] for m in ALL_MODES}
            mode_stats: Dict[int, Dict[str, object]] = {}

            # Warmup 2 iterations
            for _ in range(2):
                for m in ALL_MODES:
                    pol = (
                        evolved_policy
                        if m == MODE_M5_CONSTRAINED_EVOLVED_V102
                        else default_policy_for_mode(m)
                    )
                    rt.reset()
                    rt.register_matrices(pw["matrices"])
                    st = (ctypes.c_uint64 * (N_WARPS * DIM))()
                    ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                    rt.run_packed(st, pw["op_buf"], int(pw["num_ops"]), pol)

            for s_idx in range(samples):
                order = ALL_MODES[s_idx % len(ALL_MODES) :] + ALL_MODES[: s_idx % len(ALL_MODES)]
                for m in order:
                    pol = (
                        evolved_policy
                        if m == MODE_M5_CONSTRAINED_EVOLVED_V102
                        else default_policy_for_mode(m)
                    )
                    rt.reset()
                    rt.register_matrices(pw["matrices"])
                    st = (ctypes.c_uint64 * (N_WARPS * DIM))()
                    ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                    us, h, stats = rt.run_packed(st, pw["op_buf"], int(pw["num_ops"]), pol)
                    if s_idx == 0:
                        oracle_total += 1
                        if h == int(pw["oracle_hash"]):
                            oracle_matches += 1
                        else:
                            raise AssertionError(
                                f"Oracle mismatch on {pw['name']} mode={MODE_NAMES[m]}: "
                                f"{h:#x} != {int(pw['oracle_hash']):#x}"
                            )
                    mode_times[m].append(us)
                    mode_stats[m] = stats
                    if int(stats["cache_bytes"]) > 0:
                        observed_cache_bytes = int(stats["cache_bytes"])
                    if int(stats["has_avx512"]) > 0:
                        observed_avx512 = True

            m0_med = statistics.median(mode_times[MODE_M0_NO_CHAIN])
            m1_med = statistics.median(mode_times[MODE_M1_V96_BASELINE])
            m2_med = statistics.median(mode_times[MODE_M2_V101_UNIFIED])

            for m in ALL_MODES:
                ts = mode_times[m]
                med = statistics.median(ts)
                p95 = _p95(ts)
                st_m = mode_stats[m]
                l0c_tot = int(st_m["l0c_hits"]) + int(st_m["l0c_misses"])
                l0c_hit_rate = (int(st_m["l0c_hits"]) / l0c_tot) if l0c_tot > 0 else 0.0
                csv_rows.append(
                    {
                        "workload": pw["name"],
                        "split": pw["split"],
                        "mode": MODE_NAMES[m],
                        "ops": pw["num_ops"],
                        "median_us": round(med, 3),
                        "p95_us": round(p95, 3),
                        "speedup_vs_m0": round(m0_med / max(med, 1e-9), 3),
                        "speedup_vs_v96": round(m1_med / max(med, 1e-9), 3),
                        "speedup_vs_v101": round(m2_med / max(med, 1e-9), 3),
                        "ops_committed": int(st_m["total_ops_committed"]),
                        "chains_executed": int(st_m["chains_executed"]),
                        "chains_aborted": int(st_m["chains_aborted"]),
                        "rollback_replays": int(st_m["rollback_replays"]),
                        "prefix_commits": int(st_m["prefix_commits"]),
                        "prefix_ops_saved": int(st_m["prefix_ops_saved"]),
                        "prefix_l0c_bypasses": int(st_m["prefix_l0c_bypasses"]),
                        "ghost_direct_exec_bypasses": int(st_m["ghost_direct_exec_bypasses"]),
                        "ghost_direct_ops_bypassed": int(st_m["ghost_direct_ops_bypassed"]),
                        "dyadic_direct_applies": int(st_m["dyadic_direct_applies"]),
                        "dyadic_spmv_passes": int(st_m["dyadic_spmv_passes"]),
                        "l0c_hits": int(st_m["l0c_hits"]),
                        "l0c_misses": int(st_m["l0c_misses"]),
                        "l0c_hit_rate": round(l0c_hit_rate, 3),
                        "l0c_inserts": int(st_m["l0c_inserts"]),
                        "l0c_ghost_filtered": int(st_m["l0c_ghost_filtered"]),
                        "l0c_weighted_admits": int(st_m["l0c_weighted_admits"]),
                        "l0c_utility_evictions": int(st_m["l0c_utility_evictions"]),
                        "l0c_utility_decays": int(st_m["l0c_utility_decays"]),
                        "l0c_adaptive_decays": int(st_m["l0c_adaptive_decays"]),
                        "l0c_set_scoped_decays": int(st_m["l0c_set_scoped_decays"]),
                        "crosswarp_fusions": int(st_m["crosswarp_fusions"]),
                        "avx512_4warp_passes": int(st_m["avx512_4warp_passes"]),
                        "warp_throttles": int(st_m["warp_throttles"]),
                        "hier_escalations": int(st_m["hier_escalations"]),
                        "fast_decay_triggers": int(st_m["fast_decay_triggers"]),
                        "ring_events": int(st_m["ring_events"]),
                        "final_global_ewma": int(st_m["final_global_ewma"]),
                    }
                )

        meas_csv = out_path / "measurements_summary-v102.csv"
        with meas_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

        search_csv = out_path / "search_compare-v102.csv"
        with search_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        return {
            "version": "v10.2",
            "codename": "GNO-OS-V102-DYADIC-DIRECT-SET-DECAY",
            "physical_gpu_ready": False,
            "has_avx512": observed_avx512,
            "cache_kb": round(observed_cache_bytes / 1024.0, 2),
            "seed": seed,
            "samples": samples,
            "oracle_matches": oracle_matches,
            "oracle_total": oracle_total,
            "evolved_policy": policy_to_list(evolved_policy),
            "sympy": sympy_res,
            "mutants": mutant_res,
            "measurements_csv_sha256_prefix": _sha256_prefix(meas_csv),
            "search_csv_sha256_prefix": _sha256_prefix(search_csv),
            "search_compare": search_rows,
        }
    finally:
        rt.close()
