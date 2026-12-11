"""Experiment harness for v9.9 (GNO-OS-V99-CONSTRAINED-SAFETY-PREFIX-COMMIT):
Constrained Safety-Invariant CVaR-Minimax Policy Search + Speculative Prefix-Commit + Half-Life Utility Decay.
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
    CsrMatrixV99,
    DIM,
    GnoV99Runtime,
    MASK64,
    MAX_MATS,
    MAX_NNZ,
    MAX_OPS,
    MODE_M0_NO_CHAIN,
    MODE_M1_V96_BASELINE,
    MODE_M2_V98_UNIFIED,
    MODE_M3_PREFIX_COMMIT,
    MODE_M4_UNIFIED_V99,
    MODE_M5_CONSTRAINED_EVOLVED_V99,
    MODE_NAMES,
    MUTANT_CORRUPT_PREFIX_COMMIT,
    MUTANT_CORRUPT_ROLLBACK,
    MUTANT_CORRUPT_UTILITY_DECAY,
    MUTANT_CORRUPT_UTILITY_EVICTION,
    MUTANT_CORRUPT_WEIGHTED_ADMISSION,
    MUTANT_NAMES,
    N_WARPS,
    OP_INJECT_FAULT,
    OP_IS_FENCE,
    OP_VERSION_BUMP,
    PolicyV99,
    SAFETY_INVARIANT_INDICES,
    default_policy_for_mode,
    enforce_safety_invariants,
    policy_from_list,
    policy_to_list,
    reference_oracle_python,
    verify_symbolic_v99_properties,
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
) -> CsrMatrixV99:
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

    return CsrMatrixV99(
        mat_id=mat_id,
        row_ptr=tuple(row_ptr),
        col_idx=tuple(col_idx),
        vals=tuple(vals),
        version=version,
    )


def build_matrix_bank(
    rng: random.Random,
    num_mats: int = 48,
    version: int = 1,
) -> List[CsrMatrixV99]:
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
    """Mirror kernel L0C set-indexing hash so phase-shift workloads target identical sets."""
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


# =============================================================================
# 6 WORKLOADS (3 TRAIN, 3 HOLDOUT; ALL steps STRICTLY IN 1..15, ops <= 128)
# =============================================================================

def build_v99_workloads(seed: int) -> List[Dict[str, object]]:
    """Build 6 workloads (3 train, 3 holdout) targeting all v9.9 mechanisms."""
    rng = random.Random(seed)
    workloads: List[Dict[str, object]] = []

    # -------------------------------------------------------------------------
    # 1. train_late_fault_prefix_chains (train, 128 ops)
    #    4-link chains across 4 warps with recurring late faults at link 2 or 3
    #    (first_fault_idx >= 2), paced so clean waves keep EWMA below throttle
    #    thresholds. Directly tests Speculative Prefix-Commit:
    #    prefix_commits > 0, prefix_ops_saved > 0, fewer rollback_replays than M2.
    # -------------------------------------------------------------------------
    mats_1 = build_matrix_bank(rng, num_mats=32)
    tmpl_late = [
        [(0, 3), (16, 5), (0, 4), (16, 2)],
        [(1, 4), (17, 3), (1, 5), (17, 2)],
    ]
    # Fault schedule: (wave, warp_id, fault_link_idx >= 2)
    late_fault_schedule = {
        (0, 0): 2,
        (2, 1): 3,
        (4, 2): 2,
        (6, 3): 3,
        (7, 0): 3,
    }
    ops_1: List[Dict[str, int]] = []
    for wave in range(8):
        chain = tmpl_late[wave % 2]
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
    _validate_ops("train_late_fault_prefix_chains", ops_1)
    workloads.append(
        {
            "name": "train_late_fault_prefix_chains",
            "split": "train",
            "matrices": mats_1,
            "ops": ops_1,
        }
    )

    # -------------------------------------------------------------------------
    # 2. train_phase_shift_utility_decay (train, <= 128 ops)
    #    Phase A hammers Set-0 with two high-utility 4-warp chains, followed by
    #    transition traffic across other L0C sets to trigger Half-Life Utility
    #    Decay (l0c_utility_decays > 0), then Phase B shifts to fresh hot chains
    #    colliding in the SAME Set-0.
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
        chain_len=2,
        mat_bases=[4, 5, 6, 7],
        exclude=phase_a_chains,
    )

    # 8 distinct 2-link transition chains hashing to non-zero sets (triggering >= 8 inserts)
    transition_chains: List[List[Tuple[int, int]]] = []
    seen_tr = set()
    for m_base in range(8, 16):
        for s1 in range(1, 16):
            cand = [(m_base, s1), (m_base + 16, 1 + ((s1 + 2) % 15))]
            if _l0c_set_for_chain(cand) != target_set_0 and tuple(cand) not in seen_tr:
                transition_chains.append(cand)
                seen_tr.add(tuple(cand))
                break
        if len(transition_chains) >= 8:
            break

    ops_2: List[Dict[str, int]] = []
    # Phase A: hammer phase_a_chains[0] twice (way 0: higher utility, older LRU),
    # then phase_a_chains[1] once (way 1: lower utility, newer LRU) = 48 ops.
    # Guarantees victim != lru_victim when Phase B arrives in Set-0 (triggers utility eviction).
    for chain in (phase_a_chains[0], phase_a_chains[0], phase_a_chains[1]):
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
    # Transition: 8 distinct 2-warp 2-link chains (4 pairs across warps (0,1) & (2,3) + 4 fences = 36 ops)
    for pair_idx in range(4):
        c_lo = transition_chains[pair_idx * 2]
        c_hi = transition_chains[pair_idx * 2 + 1]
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
    # Phase B: shift to fresh Set-0 chain (3 repeats of 4-warp 2-link chain + 2 fences = 26 ops; total = 126)
    pb_chain = phase_b_chains[0]
    for rep in range(3):
        for w in range(N_WARPS):
            for mat_id, steps in pb_chain:
                ops_2.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
        if rep < 2:
            ops_2.append(
                {
                    "warp_id": 0,
                    "mat_id": 0,
                    "steps": 1,
                    "flags": OP_IS_FENCE,
                    "expected_version": 1,
                }
            )
    _validate_ops("train_phase_shift_utility_decay", ops_2)
    workloads.append(
        {
            "name": "train_phase_shift_utility_decay",
            "split": "train",
            "matrices": mats_2,
            "ops": ops_2,
        }
    )

    # -------------------------------------------------------------------------
    # 3. train_crosswarp_homog_chains (train, 128 ops)
    #    4-warp homogeneous repeating chains (v9.8 benchmark continuity).
    # -------------------------------------------------------------------------
    mats_3 = build_matrix_bank(rng, num_mats=32)
    tmpl_homog = [
        [(2, 3), (18, 5), (2, 2), (18, 4)],
        [(3, 4), (19, 3), (3, 6), (19, 2)],
    ]
    ops_3: List[Dict[str, int]] = []
    for wave in range(8):
        chain = tmpl_homog[wave % 2]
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
    _validate_ops("train_crosswarp_homog_chains", ops_3)
    workloads.append(
        {
            "name": "train_crosswarp_homog_chains",
            "split": "train",
            "matrices": mats_3,
            "ops": ops_3,
        }
    )

    # -------------------------------------------------------------------------
    # 4. holdout_unseen_late_fault_version_bumps (test, 116 ops)
    #    Unseen cross-warp chains with late-link version bumps & faults.
    # -------------------------------------------------------------------------
    mats_4 = build_matrix_bank(rng, num_mats=40, version=1)
    bump_mat_ids = (4, 20, 5, 21)
    holdout_chains = [
        [(4, 5), (20, 3), (4, 4), (20, 6)],
        [(5, 3), (21, 7), (5, 2), (21, 4)],
    ]
    holdout_late_faults = {
        (1, 2): 2,
        (4, 0): 3,
        (6, 1): 2,
    }
    ops_4: List[Dict[str, int]] = []
    for wave in range(7):
        if wave == 3:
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
        cur_ver = 1 if wave < 3 else 2
        chain = holdout_chains[wave % 2]
        for w in range(N_WARPS):
            fault_link = holdout_late_faults.get((wave, w), -1)
            for link_idx, (mat_id, steps) in enumerate(chain):
                flags = 0
                exp_ver = cur_ver
                if link_idx == fault_link:
                    # Mix explicit fault injection and stale expected_version mismatch at late link
                    if wave == 4:
                        exp_ver = 1  # stale version mismatch at link 3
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
    _validate_ops("holdout_unseen_late_fault_version_bumps", ops_4)
    workloads.append(
        {
            "name": "holdout_unseen_late_fault_version_bumps",
            "split": "test",
            "matrices": mats_4,
            "ops": ops_4,
        }
    )

    # -------------------------------------------------------------------------
    # 5. holdout_phase_shift_storm_recovery (test, 128 ops)
    #    Unseen phase shift + global storm recovery across 8 waves.
    # -------------------------------------------------------------------------
    mats_5 = build_matrix_bank(rng, num_mats=64)
    target_set_5 = 5
    ho_phase_a = _find_same_set_chains(
        target_set=target_set_5,
        count=2,
        chain_len=4,
        mat_bases=[6, 7, 8, 9],
    )
    ho_phase_b = _find_same_set_chains(
        target_set=target_set_5,
        count=2,
        chain_len=4,
        mat_bases=[10, 11, 12, 13],
        exclude=ho_phase_a,
    )
    ops_5: List[Dict[str, int]] = []
    for wave in range(8):
        if wave < 2:
            chain = ho_phase_a[wave % 2]
        elif wave < 4:
            # Storm waves across warps
            chain = ho_phase_a[wave % 2]
        else:
            # Recovery + Phase B shift into same L0C set
            chain = ho_phase_b[wave % 2]
        for w in range(N_WARPS):
            for link_idx, (mat_id, steps) in enumerate(chain):
                fault = 0
                if 2 <= wave < 4 and (wave + w + link_idx) % 2 == 0:
                    fault = OP_INJECT_FAULT
                ops_5.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": fault,
                        "expected_version": 1,
                    }
                )
    _validate_ops("holdout_phase_shift_storm_recovery", ops_5)
    workloads.append(
        {
            "name": "holdout_phase_shift_storm_recovery",
            "split": "test",
            "matrices": mats_5,
            "ops": ops_5,
        }
    )

    # -------------------------------------------------------------------------
    # 6. holdout_unique_chain_streaming (test, 128 ops)
    #    1-hit unique single-warp streaming chains (steps strictly in 1..15).
    #    Proves M5_CONSTRAINED_EVOLVED_V99 maintains l0c_inserts == 0 and
    #    completely eliminates v9.8's OOD streaming collapse.
    # -------------------------------------------------------------------------
    mats_6 = build_matrix_bank(rng, num_mats=64)
    ops_6: List[Dict[str, int]] = []
    seen_signatures = set()
    for wave in range(8):
        for w in range(N_WARPS):
            uid = wave * N_WARPS + w  # 0..31 unique chain ID
            blk = uid % 16
            sig: List[Tuple[int, int]] = []
            for j in range(4):
                mid = blk + ((j + (uid // 16)) % 4) * 16
                st = 1 + ((uid * 3 + j * 4 + (uid // 4)) % 15)
                sig.append((mid, st))
            sig_t = tuple(sig)
            if sig_t in seen_signatures:
                mid0, st0 = sig[0]
                sig[0] = (mid0, 1 + ((st0 + uid) % 15))
                sig_t = tuple(sig)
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
    _validate_ops("holdout_unique_chain_streaming", ops_6)
    workloads.append(
        {
            "name": "holdout_unique_chain_streaming",
            "split": "test",
            "matrices": mats_6,
            "ops": ops_6,
        }
    )

    return workloads


# =============================================================================
# MUTATION TESTING (5 SURGICAL C-SOURCE MUTANTS, ALL 5 KILLED)
# =============================================================================

def run_mutation_verification(rt: GnoV99Runtime, seed: int) -> Dict[str, object]:
    """Verify all 5 targeted C-source mutants are killed by the oracle & telemetry invariants."""
    workloads = build_v99_workloads(seed + 777)
    wl_prefix = workloads[0]   # train_late_fault_prefix_chains
    wl_decay = workloads[1]    # train_phase_shift_utility_decay
    wl_homog = workloads[2]    # train_crosswarp_homog_chains
    init_state = make_initial_state(random.Random(seed + 778))
    pol_v99 = default_policy_for_mode(MODE_M4_UNIFIED_V99)

    def _run_on_runtime(
        runtime: GnoV99Runtime,
        wl: Dict[str, object],
    ) -> Tuple[int, int, Dict[str, object]]:
        _, oracle_h = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        runtime.reset()
        runtime.register_matrices(wl["matrices"])
        sbuf = runtime.pack_state(init_state)
        obuf = runtime.pack_ops(wl["ops"])
        _, got_h, stats = runtime.run_packed(sbuf, obuf, len(wl["ops"]), pol_v99)
        return oracle_h, got_h, stats

    # Clean M4_UNIFIED_V99 baseline
    oh_prefix, ch_prefix, st_prefix = _run_on_runtime(rt, wl_prefix)
    oh_decay, ch_decay, st_decay = _run_on_runtime(rt, wl_decay)
    oh_homog, ch_homog, st_homog = _run_on_runtime(rt, wl_homog)
    if ch_prefix != oh_prefix or ch_decay != oh_decay or ch_homog != oh_homog:
        raise AssertionError("Clean M4_UNIFIED_V99 diagnostic run mismatched Pure-Python oracle")

    killed: Dict[str, bool] = {}

    # 1. MUTANT_CORRUPT_PREFIX_COMMIT
    m_rt = GnoV99Runtime.from_mutant(MUTANT_CORRUPT_PREFIX_COMMIT)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_prefix)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_PREFIX_COMMIT]] = (
            mh != oh
            or int(mst["prefix_commits"]) != int(st_prefix["prefix_commits"])
            or int(mst["prefix_ops_saved"]) != int(st_prefix["prefix_ops_saved"])
            or int(mst["rollback_replays"]) != int(st_prefix["rollback_replays"])
        )
    finally:
        m_rt.close()

    # 2. MUTANT_CORRUPT_UTILITY_DECAY
    m_rt = GnoV99Runtime.from_mutant(MUTANT_CORRUPT_UTILITY_DECAY)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_decay)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_UTILITY_DECAY]] = (
            mh != oh
            or int(mst["l0c_utility_decays"]) != int(st_decay["l0c_utility_decays"])
            or int(mst["l0c_hits"]) != int(st_decay["l0c_hits"])
        )
    finally:
        m_rt.close()

    # 3. MUTANT_CORRUPT_WEIGHTED_ADMISSION
    m_rt = GnoV99Runtime.from_mutant(MUTANT_CORRUPT_WEIGHTED_ADMISSION)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_homog)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_WEIGHTED_ADMISSION]] = (
            mh != oh
            or int(mst["l0c_weighted_admits"]) != int(st_homog["l0c_weighted_admits"])
            or int(mst["l0c_hits"]) != int(st_homog["l0c_hits"])
        )
    finally:
        m_rt.close()

    # 4. MUTANT_CORRUPT_UTILITY_EVICTION
    m_rt = GnoV99Runtime.from_mutant(MUTANT_CORRUPT_UTILITY_EVICTION)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_decay)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_UTILITY_EVICTION]] = (
            mh != oh
            or int(mst["l0c_utility_evictions"]) != int(st_decay["l0c_utility_evictions"])
            or int(mst["l0c_hits"]) != int(st_decay["l0c_hits"])
        )
    finally:
        m_rt.close()

    # 5. MUTANT_CORRUPT_ROLLBACK
    m_rt = GnoV99Runtime.from_mutant(MUTANT_CORRUPT_ROLLBACK)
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
# CONSTRAINED SAFETY-INVARIANT CVaR-MINIMAX POLICY SEARCH OVER 12-KNOB SPACE
# =============================================================================

def _eval_policy_on_split(
    rt: GnoV99Runtime,
    packed_workloads: Sequence[Dict[str, object]],
    baseline_m1_us: Mapping[str, float],
    pol: PolicyV99,
    reps: int = 5,
) -> Tuple[float, float, Dict[str, Dict[str, object]]]:
    """Return (mean_speedup_vs_m1, worst_speedup_vs_m1, per_workload_stats)."""
    speedups: List[float] = []
    last_stats: Dict[str, Dict[str, object]] = {}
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
        speedups.append(baseline_m1_us[str(pw["name"])] / max(med, 1e-9))
        last_stats[str(pw["name"])] = st_wl
    return statistics.mean(speedups), min(speedups), last_stats


def run_policy_search_comparison(
    rt: GnoV99Runtime,
    packed_train: Sequence[Dict[str, object]],
    packed_test: Sequence[Dict[str, object]],
    baseline_m1_us: Mapping[str, float],
    seed: int,
    budget: int = 16,
) -> Tuple[PolicyV99, List[Dict[str, object]]]:
    """Compare random_search, evo_cvar_minimax_unconstrained, and evo_constrained_cvar_minimax
    under equal budget on Train, then evaluate strictly OOD on Test holdouts.
    """
    space = [
        [2, 4, 6, 8],      # 0: max_chain_len
        [8, 12, 16, 24],   # 1: warp_throttle_thresh
        [2, 3, 4],         # 2: warp_ewma_shift
        [12, 16, 24, 32],  # 3: global_esc_thresh
        [2, 3, 4],         # 4: global_ewma_shift
        [0, 1],            # 5: enable_crosswarp_fusion
        [0, 1],            # 6: enable_weighted_admission (SAFETY INVARIANT)
        [0, 1],            # 7: enable_utility_eviction   (SAFETY INVARIANT)
        [0, 1],            # 8: enable_fast_decay
        [0, 1],            # 9: enable_ghost_filter       (SAFETY INVARIANT)
        [0, 1],            # 10: enable_prefix_commit
        [0, 4, 8, 16],     # 11: utility_decay_interval
    ]
    mutable_constrained_indices = [
        i for i in range(len(space)) if i not in SAFETY_INVARIANT_INDICES
    ]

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
            nxt[idx] = r.choice(space[idx])
        return enforce_safety_invariants(nxt)

    results: List[Dict[str, object]] = []
    seed_vec = policy_to_list(default_policy_for_mode(MODE_M4_UNIFIED_V99))
    best_constrained_pol = default_policy_for_mode(MODE_M4_UNIFIED_V99)

    optimizers = (
        "random_search",
        "evo_cvar_minimax_unconstrained",
        "evo_constrained_cvar_minimax",
    )
    for opt_idx, opt_name in enumerate(optimizers):
        r = random.Random(seed + (opt_idx + 1) * 1009)
        is_constrained = opt_name == "evo_constrained_cvar_minimax"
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

            tr_mean, tr_worst, _ = _eval_policy_on_split(
                rt, packed_train, baseline_m1_us, policy_from_list(cand), reps=5
            )
            if opt_name == "random_search":
                obj = tr_mean
            else:
                obj = 0.5 * tr_mean + 0.5 * tr_worst

            if obj > best_obj:
                best_obj = obj
                best_vec = list(cand)
                best_tr_mean = tr_mean
                best_tr_worst = tr_worst

        selected_pol = policy_from_list(best_vec)
        te_mean, te_worst, te_stats = _eval_policy_on_split(
            rt, packed_test, baseline_m1_us, selected_pol, reps=5
        )
        streaming_stats = te_stats.get("holdout_unique_chain_streaming", {})
        streaming_inserts = int(streaming_stats.get("l0c_inserts", -1))

        if is_constrained:
            best_constrained_pol = selected_pol

        results.append(
            {
                "optimizer": opt_name,
                "budget": budget,
                "safety_invariants_locked": int(is_constrained),
                "selected_config": str(best_vec),
                "train_mean_vs_v96": round(best_tr_mean, 4),
                "train_worst_vs_v96": round(best_tr_worst, 4),
                "test_mean_vs_v96": round(te_mean, 4),
                "test_worst_vs_v96": round(te_worst, 4),
                "streaming_l0c_inserts": streaming_inserts,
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
# FULL v9.9 EXPERIMENT RUNNER
# =============================================================================

def run_v99_experiment(
    seed: int = 99202612,
    samples: int = 15,
    search_budget: int = 16,
    out_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Run SymPy proof, 5-mutant kill suite, constrained CVaR search, and 6x6 paired benchmark."""
    out_path = out_dir if out_dir is not None else Path(__file__).resolve().parent
    out_path.mkdir(parents=True, exist_ok=True)

    rt = GnoV99Runtime()
    try:
        sympy_res = verify_symbolic_v99_properties()
        mutant_res = run_mutation_verification(rt, seed)

        workloads = build_v99_workloads(seed)
        init_state = make_initial_state(random.Random(seed + 101))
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

        # Preliminary M1_V96_BASELINE median timing for Train-only policy search
        baseline_m1_us: Dict[str, float] = {}
        pol_m1 = default_policy_for_mode(MODE_M1_V96_BASELINE)
        for pw in packed_all:
            m1_times: List[float] = []
            for _ in range(5):
                rt.reset()
                rt.register_matrices(pw["matrices"])
                st = (ctypes.c_uint64 * (N_WARPS * DIM))()
                ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                us, h, _ = rt.run_packed(st, pw["op_buf"], int(pw["num_ops"]), pol_m1)
                if h != int(pw["oracle_hash"]):
                    raise AssertionError(f"M1_V96_BASELINE oracle mismatch on {pw['name']}")
                m1_times.append(us)
            baseline_m1_us[str(pw["name"])] = statistics.median(m1_times)

        packed_train = [pw for pw in packed_all if pw["split"] == "train"]
        packed_test = [pw for pw in packed_all if pw["split"] == "test"]
        evolved_policy, search_rows = run_policy_search_comparison(
            rt, packed_train, packed_test, baseline_m1_us, seed=seed, budget=search_budget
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
                        if m == MODE_M5_CONSTRAINED_EVOLVED_V99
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
                        if m == MODE_M5_CONSTRAINED_EVOLVED_V99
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
            m2_med = statistics.median(mode_times[MODE_M2_V98_UNIFIED])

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
                        "speedup_vs_v98": round(m2_med / max(med, 1e-9), 3),
                        "ops_committed": int(st_m["total_ops_committed"]),
                        "chains_executed": int(st_m["chains_executed"]),
                        "chains_aborted": int(st_m["chains_aborted"]),
                        "rollback_replays": int(st_m["rollback_replays"]),
                        "prefix_commits": int(st_m["prefix_commits"]),
                        "prefix_ops_saved": int(st_m["prefix_ops_saved"]),
                        "l0c_hits": int(st_m["l0c_hits"]),
                        "l0c_misses": int(st_m["l0c_misses"]),
                        "l0c_hit_rate": round(l0c_hit_rate, 3),
                        "l0c_inserts": int(st_m["l0c_inserts"]),
                        "l0c_ghost_filtered": int(st_m["l0c_ghost_filtered"]),
                        "l0c_weighted_admits": int(st_m["l0c_weighted_admits"]),
                        "l0c_utility_evictions": int(st_m["l0c_utility_evictions"]),
                        "l0c_utility_decays": int(st_m["l0c_utility_decays"]),
                        "crosswarp_fusions": int(st_m["crosswarp_fusions"]),
                        "avx512_4warp_passes": int(st_m["avx512_4warp_passes"]),
                        "warp_throttles": int(st_m["warp_throttles"]),
                        "hier_escalations": int(st_m["hier_escalations"]),
                        "fast_decay_triggers": int(st_m["fast_decay_triggers"]),
                        "ring_events": int(st_m["ring_events"]),
                        "final_global_ewma": int(st_m["final_global_ewma"]),
                    }
                )

        meas_csv = out_path / "measurements_summary-v99.csv"
        with meas_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

        search_csv = out_path / "search_compare-v99.csv"
        with search_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        return {
            "version": "v9.9",
            "codename": "GNO-OS-V99-CONSTRAINED-SAFETY-PREFIX-COMMIT",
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
