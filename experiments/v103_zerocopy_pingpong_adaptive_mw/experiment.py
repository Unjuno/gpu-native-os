"""Experiment harness for v10.3 (GNO-OS-V103-ZEROCOPY-PINGPONG-ADAPTIVE-MW):
Zero-Copy Live-NNZ CSR Ping-Pong + Adaptive Multi-Warp Direct Bypass + 1/2-Warp SIMD SpMV
+ 9-Invariant Replay-Bounded CVaR-Minimax Policy Search.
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
    CsrMatrixV103,
    DIM,
    GnoV103Policy,
    MASK64,
    MAX_MATS,
    MAX_NNZ,
    MAX_OPS,
    MIN_CONSTRAINED_CHAIN_LEN,
    MODE_M0_SERIAL,
    MODE_M1_V96,
    MODE_M2_V101,
    MODE_M3_V102,
    MODE_M4_V103_FIXED,
    MODE_M5_V103_EVO9INV,
    MODE_NAMES,
    MW_STREAM_THRESH,
    N_WARPS,
    OP_INJECT_FAULT,
    OP_IS_FENCE,
    OP_VERSION_BUMP,
    SAFETY_INVARIANT_INDICES,
    V103KernelRuntime,
    compute_replay_bounded_cvar_objective,
    default_policy_for_mode,
    enforce_safety_invariants,
    is_safety_invariant_compliant,
    oracle_execute_batch,
    policy_from_list,
    policy_to_list,
    run_mutation_tests,
    run_sympy_formal_proofs,
    verify_all_4_tiers,
)


# =============================================================================
# STATE & BLOCK-SPARSE CSR MATRIX GENERATORS (DIM=64, NNZ << MAX_NNZ=2048)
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
) -> CsrMatrixV103:
    """Build a non-commuting DIM x DIM (64 x 64) block-sparse CSR matrix over Z/2^64Z.

    Partitions DIM=64 into 8 disjoint 8-row blocks so any chain product within
    a block stays strictly below 120 NNZ (well under MAX_NNZ=2048).
    """
    block_size = 8
    num_blocks = DIM // block_size  # 8
    b0 = (block_id % num_blocks) * block_size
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

    return CsrMatrixV103(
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
) -> List[CsrMatrixV103]:
    """Create a bank of `num_mats` (<= MAX_MATS) block-sparse CSR matrices.

    Uses block_id = m % 8 so m, m+8, m+16, m+32 all share the same 8-row block.
    """
    if num_mats > MAX_MATS:
        raise ValueError(f"num_mats={num_mats} exceeds MAX_MATS={MAX_MATS}")
    return [
        make_block_sparse_csr_matrix(rng, mat_id=m, block_id=m % 8, version=version)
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
# 7 WORKLOADS (3 TRAIN, 4 HOLDOUT TEST; ALL steps IN 1..15, ops <= 512)
# =============================================================================

def build_v103_workloads(seed: int) -> List[Dict[str, object]]:
    """Build 7 workloads (3 Train + 4 Holdout Test) targeting all v10.3 mechanisms."""
    rng = random.Random(seed)
    workloads: List[Dict[str, object]] = []

    # -------------------------------------------------------------------------
    # 1. train_late_fault_direct_prefix (train, 256 ops)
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
    # -------------------------------------------------------------------------
    mats_6 = build_matrix_bank(rng, num_mats=64)
    ops_6: List[Dict[str, int]] = []
    seen_signatures = set()
    for wave in range(32):
        for w in range(N_WARPS):
            uid = wave * N_WARPS + w  # 0..127 unique chain ID
            blk = uid % 8
            st_vec = (
                1 + (uid % 15),
                1 + ((uid // 15) % 15),
                1 + ((uid * 3 + 2) % 15),
                1 + ((uid * 5 + 7) % 15),
            )
            sig: List[Tuple[int, int]] = []
            for j in range(4):
                mid = blk + ((j + (uid // 8)) % 8) * 8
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

    # -------------------------------------------------------------------------
    # 7. holdout_multiwarp_streaming_512 (NEW test, 512 ops)
    #    128 waves x 4 warps homogeneous unique multi-step streaming chains
    #    with steps strictly in 2..15. Every consecutive 4-wave (or 2/6/8-wave)
    #    window stays within one 8-row block so CSR products stay << MAX_NNZ,
    #    and every wave emits the exact same (mat_id, steps) to all 4 warps.
    #    Exercises v10.3 adaptive_mw_direct: bounds l0c_inserts <= MW_STREAM_THRESH (2)
    #    while bypassing O(nnz^2) CSR-CSR chain composition into dyadic direct apply.
    # -------------------------------------------------------------------------
    mats_7 = build_matrix_bank(rng, num_mats=64)
    ops_7: List[Dict[str, int]] = []
    seen_mw_wave_pairs = set()
    mw_wave_pairs: List[Tuple[int, int]] = []
    for wave in range(128):
        blk = (wave // 16) % 8
        mat_id = blk + ((wave % 8) * 8)
        steps = 2 + ((wave * 5 + (wave // 8) * 3) % 14)  # strictly in 2..15
        pair = (mat_id, steps)
        if pair in seen_mw_wave_pairs:
            raise AssertionError(f"Duplicate multiwarp streaming pair at wave={wave}: {pair}")
        seen_mw_wave_pairs.add(pair)
        mw_wave_pairs.append(pair)
        for w in range(N_WARPS):
            ops_7.append(
                {
                    "warp_id": w,
                    "mat_id": mat_id,
                    "steps": steps,
                    "flags": 0,
                    "expected_version": 1,
                }
            )
    # Verify all 32 4-link chains are also unique
    seen_mw_chains4 = {tuple(mw_wave_pairs[i : i + 4]) for i in range(0, 128, 4)}
    if len(seen_mw_chains4) != 32:
        raise AssertionError(f"Expected 32 unique 4-link MW chains, got {len(seen_mw_chains4)}")
    _validate_ops("holdout_multiwarp_streaming_512", ops_7)
    workloads.append(
        {
            "name": "holdout_multiwarp_streaming_512",
            "split": "test",
            "matrices": mats_7,
            "ops": ops_7,
        }
    )

    return workloads


# =============================================================================
# 9-INVARIANT REPLAY-BOUNDED CVaR-MINIMAX POLICY SEARCH OVER 20-KNOB SPACE
# =============================================================================

def _eval_policy_on_split(
    rt: V103KernelRuntime,
    packed_workloads: Sequence[Dict[str, object]],
    baseline_us: Mapping[str, float],
    pol: GnoV103Policy,
    reps: int = 5,
) -> Tuple[float, float, Dict[str, Dict[str, object]], Dict[str, float]]:
    """Return (mean_speedup_vs_base, worst_speedup_vs_base, per_workload_stats, per_workload_med_us)."""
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
        speedups.append(baseline_us[wl_name] / max(med, 1e-9))
        last_stats[wl_name] = st_wl
        med_us_map[wl_name] = med
    return statistics.mean(speedups), min(speedups), last_stats, med_us_map


def run_policy_search_comparison(
    rt: V103KernelRuntime,
    packed_train: Sequence[Dict[str, object]],
    packed_test: Sequence[Dict[str, object]],
    baseline_m1_us: Mapping[str, float],
    seed: int,
    budget: int = 16,
    baseline_m3_us: Optional[Mapping[str, float]] = None,
) -> Tuple[GnoV103Policy, List[Dict[str, object]]]:
    """Compare random_search, evo_cvar_minimax_unconstrained, and evo_9inv_cvar_minimax
    under equal budget on Train only, then evaluate strictly OOD on all 4 Holdout Test workloads.
    """
    space = [
        [2, 4, 6, 8],      # 0: max_chain_len (constrained floor >= 4 -> [4, 6, 8])
        [8, 12, 16, 24],   # 1: warp_throttle_thresh
        [2, 3, 4],         # 2: warp_ewma_shift
        [12, 16, 24, 32],  # 3: global_esc_thresh
        [2, 3, 4],         # 4: global_ewma_shift
        [0, 1],            # 5: enable_crosswarp_fusion
        [0, 1],            # 6: enable_weighted_admission     (SAFETY INVARIANT)
        [0, 1],            # 7: enable_utility_eviction       (SAFETY INVARIANT)
        [0, 1],            # 8: enable_fast_decay
        [0, 1],            # 9: enable_ghost_filter           (SAFETY INVARIANT)
        [0, 1],            # 10: enable_prefix_commit         (SAFETY INVARIANT)
        [0, 1],            # 11: enable_direct_prefix_bypass  (SAFETY INVARIANT)
        [0, 1],            # 12: enable_ghost_direct_exec     (SAFETY INVARIANT)
        [0, 1],            # 13: enable_adaptive_phase_decay
        [0, 1],            # 14: enable_dyadic_direct_apply   (SAFETY INVARIANT)
        [0, 1],            # 15: enable_set_scoped_decay      (SAFETY INVARIANT)
        [0, 1],            # 16: enable_live_csr_copy_pingpong (FREE TO EVOLVE)
        [0, 1],            # 17: enable_adaptive_mw_direct     (FREE TO EVOLVE)
        [0, 1],            # 18: enable_simd_12warp_spmv       (FREE TO EVOLVE)
        [0, 4, 8, 16],     # 19: utility_decay_interval
    ]
    constrained_space = [
        [v for v in dim if v >= MIN_CONSTRAINED_CHAIN_LEN] if i == 0 else list(dim)
        for i, dim in enumerate(space)
    ]
    mutable_constrained_indices = [
        i for i in range(len(space)) if i not in SAFETY_INVARIANT_INDICES
    ]

    # Measure M3_V102 baseline on test workloads if not provided
    m3_test_us: Dict[str, float] = {}
    if baseline_m3_us is not None:
        m3_test_us = {str(k): float(v) for k, v in baseline_m3_us.items()}
    else:
        pol_m3 = default_policy_for_mode(MODE_M3_V102)
        for pw in packed_test:
            m3_times: List[float] = []
            for _ in range(5):
                rt.reset()
                rt.register_matrices(pw["matrices"])
                st = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st, pw["init_buf"], ctypes.sizeof(st))
                us, h, _ = rt.run_packed(st, pw["op_buf"], int(pw["num_ops"]), pol_m3)
                if h != int(pw["oracle_hash"]):
                    raise AssertionError(f"M3_V102 oracle mismatch on {pw['name']}")
                m3_times.append(us)
            m3_test_us[str(pw["name"])] = statistics.median(m3_times)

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
    seed_vec = policy_to_list(default_policy_for_mode(MODE_M4_V103_FIXED))
    best_constrained_pol = default_policy_for_mode(MODE_M4_V103_FIXED)

    optimizers = (
        "random_search",
        "evo_cvar_minimax_unconstrained",
        "evo_9inv_cvar_minimax",
    )
    for opt_idx, opt_name in enumerate(optimizers):
        r = random.Random(seed + (opt_idx + 1) * 1009)
        is_constrained = opt_name == "evo_9inv_cvar_minimax"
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

        # Compute holdout speedups vs M3_V102
        v102_speedups = [
            m3_test_us[str(pw["name"])] / max(te_med_us[str(pw["name"])], 1e-9)
            for pw in packed_test
            if str(pw["name"]) in m3_test_us
        ]
        te_mean_vs_v102 = statistics.mean(v102_speedups) if v102_speedups else 0.0
        te_worst_vs_v102 = min(v102_speedups) if v102_speedups else 0.0

        streaming_stats = te_stats.get("holdout_unique_chain_streaming_512", {})
        streaming_inserts = int(streaming_stats.get("l0c_inserts", -1))

        mw_stats = te_stats.get("holdout_multiwarp_streaming_512", {})
        mw_inserts = int(mw_stats.get("l0c_inserts", -1))
        mw_med = te_med_us.get("holdout_multiwarp_streaming_512", 0.0)
        mw_v102_base = m3_test_us.get("holdout_multiwarp_streaming_512", 0.0)
        mw_speedup_vs_v102 = (
            round(mw_v102_base / max(mw_med, 1e-9), 4)
            if (mw_v102_base > 0.0 and mw_med > 0.0)
            else 0.0
        )

        late_fault_stats = te_stats.get("holdout_unseen_late_fault_bumps", {})
        holdout_late_fault_replays = int(late_fault_stats.get("rollback_replays", -1))
        nine_invariants_held = int(is_safety_invariant_compliant(selected_pol))

        if is_constrained:
            best_constrained_pol = selected_pol

        results.append(
            {
                "optimizer": opt_name,
                "budget": budget,
                "nine_invariants_held": nine_invariants_held,
                "selected_config": str(best_vec),
                "train_mean_vs_v96": round(best_tr_mean, 4),
                "train_worst_vs_v96": round(best_tr_worst, 4),
                "test_mean_vs_v96": round(te_mean, 4),
                "test_worst_vs_v96": round(te_worst, 4),
                "test_mean_vs_v102": round(te_mean_vs_v102, 4),
                "test_worst_vs_v102": round(te_worst_vs_v102, 4),
                "streaming_l0c_inserts": streaming_inserts,
                "mw_streaming_l0c_inserts": mw_inserts,
                "mw_streaming_speedup_vs_v102": mw_speedup_vs_v102,
                "holdout_late_fault_replays": holdout_late_fault_replays,
            }
        )

    return best_constrained_pol, results


def _percentile(values: Sequence[float], q: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, int(math.ceil(q * len(s))) - 1)
    return s[max(0, idx)]


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


# =============================================================================
# FULL v10.3 EXPERIMENT RUNNER
# =============================================================================

def run_v103_experiment(
    seed: int = 103202612,
    samples: int = 15,
    search_budget: int = 16,
    out_dir: Optional[Path] = None,
    run_tier_check: bool = True,
) -> Dict[str, object]:
    """Run 4-tier build check, 4 SymPy proofs, 6-mutant kill suite, 9-invariant CVaR search,
    and 7x6 paired round-robin benchmark, writing measurements_summary-v103.csv and search_compare-v103.csv.
    """
    out_path = out_dir if out_dir is not None else Path(__file__).resolve().parent
    out_path.mkdir(parents=True, exist_ok=True)

    tier_res = verify_all_4_tiers() if run_tier_check else {"all_passed": True, "skipped": True}
    sympy_res = run_sympy_formal_proofs()

    rt = V103KernelRuntime()
    try:
        mutant_res = run_mutation_tests(rt=rt, seed=seed + 777)

        workloads = build_v103_workloads(seed)
        init_state = make_initial_state(random.Random(seed + 103))
        init_buf = rt.pack_state(init_state)

        packed_all: List[Dict[str, object]] = []
        for wl in workloads:
            _, oracle_hash = oracle_execute_batch(init_state, wl["matrices"], wl["ops"])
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

        # Preliminary M1_V96 and M3_V102 median timings for policy search
        baseline_m1_us: Dict[str, float] = {}
        baseline_m3_us: Dict[str, float] = {}
        pol_m1 = default_policy_for_mode(MODE_M1_V96)
        pol_m3 = default_policy_for_mode(MODE_M3_V102)
        for pw in packed_all:
            m1_times: List[float] = []
            m3_times: List[float] = []
            for _ in range(5):
                rt.reset()
                rt.register_matrices(pw["matrices"])
                st = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                us1, h1, _ = rt.run_packed(st, pw["op_buf"], int(pw["num_ops"]), pol_m1)
                if h1 != int(pw["oracle_hash"]):
                    raise AssertionError(f"M1_V96 oracle mismatch on {pw['name']}")
                m1_times.append(us1)

                rt.reset()
                rt.register_matrices(pw["matrices"])
                st3 = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st3, init_buf, ctypes.sizeof(st3))
                us3, h3, _ = rt.run_packed(st3, pw["op_buf"], int(pw["num_ops"]), pol_m3)
                if h3 != int(pw["oracle_hash"]):
                    raise AssertionError(f"M3_V102 oracle mismatch on {pw['name']}")
                m3_times.append(us3)

            baseline_m1_us[str(pw["name"])] = statistics.median(m1_times)
            baseline_m3_us[str(pw["name"])] = statistics.median(m3_times)

        packed_train = [pw for pw in packed_all if pw["split"] == "train"]
        packed_test = [pw for pw in packed_all if pw["split"] == "test"]
        evolved_policy, search_rows = run_policy_search_comparison(
            rt,
            packed_train,
            packed_test,
            baseline_m1_us,
            seed=seed,
            budget=search_budget,
            baseline_m3_us=baseline_m3_us,
        )

        # Paired round-robin benchmark across all 7 workloads x 6 modes (42 checks)
        oracle_matches = 0
        oracle_total = 0
        csv_rows: List[Dict[str, object]] = []
        observed_avx512 = rt.has_avx512()
        observed_cache_bytes = rt.cache_bytes()

        for pw in packed_all:
            mode_times: Dict[int, List[float]] = {m: [] for m in ALL_MODES}
            mode_stats: Dict[int, Dict[str, object]] = {}
            mode_oracle_ok: Dict[int, int] = {m: 0 for m in ALL_MODES}

            # Warmup 2 iterations
            for _ in range(2):
                for m in ALL_MODES:
                    pol = (
                        evolved_policy
                        if m == MODE_M5_V103_EVO9INV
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
                        if m == MODE_M5_V103_EVO9INV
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
                            mode_oracle_ok[m] = 1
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

            m0_med = statistics.median(mode_times[MODE_M0_SERIAL])
            m1_med = statistics.median(mode_times[MODE_M1_V96])
            m3_med = statistics.median(mode_times[MODE_M3_V102])

            for m in ALL_MODES:
                ts = mode_times[m]
                med = statistics.median(ts)
                p95 = _percentile(ts, 0.95)
                p99 = _percentile(ts, 0.99)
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
                        "p99_us": round(p99, 3),
                        "speedup_vs_m0": round(m0_med / max(med, 1e-9), 3),
                        "speedup_vs_v96": round(m1_med / max(med, 1e-9), 3),
                        "speedup_vs_m3_v102": round(m3_med / max(med, 1e-9), 3),
                        "oracle_match": mode_oracle_ok[m],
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
                        "live_csr_copies": int(st_m["live_csr_copies"]),
                        "live_csr_bytes_saved": int(st_m["live_csr_bytes_saved"]),
                        "mw_direct_bypasses": int(st_m["mw_direct_bypasses"]),
                        "mw_direct_ops_bypassed": int(st_m["mw_direct_ops_bypassed"]),
                        "simd_12warp_passes": int(st_m["simd_12warp_passes"]),
                        "zero_copy_pow_hits": int(st_m["zero_copy_pow_hits"]),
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

        meas_csv = out_path / "measurements_summary-v103.csv"
        with meas_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

        search_csv = out_path / "search_compare-v103.csv"
        with search_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        meas_sha = _sha256_prefix(meas_csv)
        search_sha = _sha256_prefix(search_csv)
        print(f"[v10.3] measurements_summary-v103.csv sha256={meas_sha}")
        print(f"[v10.3] search_compare-v103.csv       sha256={search_sha}")

        return {
            "version": "v10.3",
            "codename": "GNO-OS-V103-ZEROCOPY-PINGPONG-ADAPTIVE-MW",
            "physical_gpu_ready": False,
            "has_avx512": observed_avx512,
            "cache_kb": round(observed_cache_bytes / 1024.0, 2),
            "seed": seed,
            "samples": samples,
            "oracle_matches": oracle_matches,
            "oracle_total": oracle_total,
            "evolved_policy": policy_to_list(evolved_policy),
            "tiers": tier_res,
            "sympy": sympy_res,
            "mutants": mutant_res,
            "measurements_csv_sha256_prefix": meas_sha,
            "search_csv_sha256_prefix": search_sha,
            "search_compare": search_rows,
        }
    finally:
        rt.close()
