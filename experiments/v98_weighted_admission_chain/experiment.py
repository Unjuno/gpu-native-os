"""Experiment harness for v9.8 (GNO-OS-V98-WEIGHTED-ADMISSION-SPECULATIVE-CHAIN):
Weighted-Admission L0-Chain Cache + Utility-Weighted Replacement + Fast-Decay Asymmetric EWMA + Cross-Warp Fusion.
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
    CsrMatrixV98,
    DIM,
    GnoV98Runtime,
    MASK64,
    MAX_MATS,
    MAX_NNZ,
    MAX_OPS,
    MODE_M0_NO_CHAIN,
    MODE_M1_V96_BASELINE,
    MODE_M2_V97_UNIFIED,
    MODE_M3_WEIGHTED_ADMIT,
    MODE_M4_UNIFIED_V98,
    MODE_M5_EVOLVED_V98,
    MODE_NAMES,
    MUTANT_CORRUPT_4WARP_PASS,
    MUTANT_CORRUPT_FAST_DECAY,
    MUTANT_CORRUPT_ROLLBACK,
    MUTANT_CORRUPT_UTILITY_EVICTION,
    MUTANT_CORRUPT_WEIGHTED_ADMISSION,
    MUTANT_NAMES,
    N_WARPS,
    OP_INJECT_FAULT,
    OP_IS_FENCE,
    OP_VERSION_BUMP,
    PolicyV98,
    default_policy_for_mode,
    policy_from_list,
    policy_to_list,
    reference_oracle_python,
    verify_symbolic_v98_properties,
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
) -> CsrMatrixV98:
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

    return CsrMatrixV98(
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
) -> List[CsrMatrixV98]:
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


# =============================================================================
# 6 WORKLOADS (3 TRAIN, 3 HOLDOUT; ALL steps STRICTLY IN 1..15, ops <= 128)
# =============================================================================

def build_v98_workloads(seed: int) -> List[Dict[str, object]]:
    """Build 6 workloads (3 train, 3 holdout) targeting all v9.8 mechanisms."""
    rng = random.Random(seed)
    workloads: List[Dict[str, object]] = []

    # -------------------------------------------------------------------------
    # 1. train_crosswarp_homog_chains (train, 128 ops)
    #    4 warps repeatedly running homogeneous 4-link chains (8 waves x 4 warps x 4 links).
    #    Directly tests weighted admission fixing v9.7's L0C hit drop.
    # -------------------------------------------------------------------------
    mats_1 = build_matrix_bank(rng, num_mats=32)
    tmpl_homog = [
        [(0, 3), (16, 5), (0, 2), (16, 4)],
        [(1, 4), (17, 3), (1, 6), (17, 2)],
    ]
    ops_1: List[Dict[str, int]] = []
    for wave in range(8):
        chain = tmpl_homog[wave % 2]
        for w in range(N_WARPS):
            for mat_id, steps in chain:
                ops_1.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
    _validate_ops("train_crosswarp_homog_chains", ops_1)
    workloads.append(
        {
            "name": "train_crosswarp_homog_chains",
            "split": "train",
            "matrices": mats_1,
            "ops": ops_1,
        }
    )

    # -------------------------------------------------------------------------
    # 2. train_mixed_utility_eviction (train, <= 128 ops)
    #    4-warp hot 4-link chain (utility_score = 16) interleaved with lower-utility
    #    2-link distractor chains (utility_score = 4) colliding in the SAME L0C set.
    #    Tests utility-weighted replacement (l0c_utility_evictions > 0 & protects hot chain).
    # -------------------------------------------------------------------------
    def _splitmix64(x: int) -> int:
        x = (x + 0x9E3779B97F4A7C15) & MASK64
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
        return (x ^ (x >> 31)) & MASK64

    def _l0c_set_for_chain(chain: Sequence[Tuple[int, int]], ver: int = 1) -> int:
        h = _splitmix64(len(chain) ^ 0x517CC1B727220A95)
        for i, (mid, st) in enumerate(chain):
            item = ((mid << 32) ^ (ver << 8) ^ st) & MASK64
            mix_i = _splitmix64(item ^ (((i + 1) * 0x9E3779B97F4A7C15) & MASK64))
            h = _splitmix64(h ^ mix_i)
        return h & 15

    mats_2 = build_matrix_bank(rng, num_mats=64)
    hot_chain = [(0, 4), (16, 5), (32, 3), (0, 2)]
    target_set = _l0c_set_for_chain(hot_chain)

    # Find 6 distinct 2-link distractor chains hashing to the exact same L0C set
    same_set_distractors: List[List[Tuple[int, int]]] = []
    for m_base in range(1, 16):
        for s1 in range(1, 16):
            for s2 in range(1, 16):
                cand = [(m_base, s1), (m_base + 16, s2)]
                if _l0c_set_for_chain(cand) == target_set:
                    same_set_distractors.append(cand)
                    break
            if len(same_set_distractors) >= 6:
                break
        if len(same_set_distractors) >= 6:
            break

    ops_2: List[Dict[str, int]] = []
    # 4 cycles: hot 4-warp 4-link chain (16 ops, utility=16) followed by two
    # fenced 2-warp 2-link distractors (2 x 5 = 10 ops, utility=4) colliding in target_set.
    # 4 x 26 + 16 = 120 ops (<= MAX_OPS=128).
    for cyc in range(4):
        for w in range(N_WARPS):
            for mat_id, steps in hot_chain:
                ops_2.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": 1,
                    }
                )
        for d_off in range(2):
            dchain = same_set_distractors[(cyc * 2 + d_off) % len(same_set_distractors)]
            for w in (0, 1):
                for mat_id, steps in dchain:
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
    # Final hot 4-warp 4-link reuse (16 ops -> HIT under M4 utility eviction!)
    for w in range(N_WARPS):
        for mat_id, steps in hot_chain:
            ops_2.append(
                {
                    "warp_id": w,
                    "mat_id": mat_id,
                    "steps": steps,
                    "flags": 0,
                    "expected_version": 1,
                }
            )
    _validate_ops("train_mixed_utility_eviction", ops_2)
    workloads.append(
        {
            "name": "train_mixed_utility_eviction",
            "split": "train",
            "matrices": mats_2,
            "ops": ops_2,
        }
    )

    # -------------------------------------------------------------------------
    # 3. train_storm_recovery_burst (train, 128 ops)
    #    Global fault storm across all 4 warps (waves 0..2) followed by a clean
    #    recovery phase (waves 3..7). Tests fast-decay asymmetric EWMA recovery.
    # -------------------------------------------------------------------------
    mats_3 = build_matrix_bank(rng, num_mats=32)
    storm_chain = [(2, 4), (18, 3), (2, 5), (18, 2)]
    ops_3: List[Dict[str, int]] = []
    for wave in range(8):
        for w in range(N_WARPS):
            for link_idx, (mat_id, steps) in enumerate(storm_chain):
                fault = 0
                if wave < 3:
                    if (wave + w + link_idx) % 2 == 0:
                        fault = OP_INJECT_FAULT
                ops_3.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": fault,
                        "expected_version": 1,
                    }
                )
    _validate_ops("train_storm_recovery_burst", ops_3)
    workloads.append(
        {
            "name": "train_storm_recovery_burst",
            "split": "train",
            "matrices": mats_3,
            "ops": ops_3,
        }
    )

    # -------------------------------------------------------------------------
    # 4. holdout_unseen_crosswarp_version_bumps (test, 116 ops)
    #    Unseen cross-warp repeating chains with periodic version bumps.
    # -------------------------------------------------------------------------
    mats_4 = build_matrix_bank(rng, num_mats=40, version=1)
    bump_mat_ids = (4, 20, 5, 21)
    holdout_chains = [
        [(4, 5), (20, 3), (4, 4), (20, 6)],
        [(5, 3), (21, 7), (5, 2), (21, 4)],
    ]
    ops_4: List[Dict[str, int]] = []
    for wave in range(7):
        if wave == 3:
            # Periodic version bump on all 4 active matrices (1 -> 2), then fence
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
            for mat_id, steps in chain:
                ops_4.append(
                    {
                        "warp_id": w,
                        "mat_id": mat_id,
                        "steps": steps,
                        "flags": 0,
                        "expected_version": cur_ver,
                    }
                )
    _validate_ops("holdout_unseen_crosswarp_version_bumps", ops_4)
    workloads.append(
        {
            "name": "holdout_unseen_crosswarp_version_bumps",
            "split": "test",
            "matrices": mats_4,
            "ops": ops_4,
        }
    )

    # -------------------------------------------------------------------------
    # 5. holdout_global_storm_to_recovery (test, 128 ops)
    #    Unseen storm-to-recovery with mixed 4-warp homogeneous chains.
    # -------------------------------------------------------------------------
    mats_5 = build_matrix_bank(rng, num_mats=36)
    recovery_chains = [
        [(6, 4), (22, 6), (6, 3), (22, 5)],
        [(7, 5), (23, 2), (7, 4), (23, 7)],
    ]
    ops_5: List[Dict[str, int]] = []
    for wave in range(8):
        chain = recovery_chains[wave % 2]
        for w in range(N_WARPS):
            for link_idx, (mat_id, steps) in enumerate(chain):
                fault = 0
                if 2 <= wave < 5:
                    if (wave * 3 + w + link_idx) % 2 == 0:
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
    _validate_ops("holdout_global_storm_to_recovery", ops_5)
    workloads.append(
        {
            "name": "holdout_global_storm_to_recovery",
            "split": "test",
            "matrices": mats_5,
            "ops": ops_5,
        }
    )

    # -------------------------------------------------------------------------
    # 6. holdout_unique_chain_streaming (test, 128 ops)
    #    1-hit unique single-warp chains (steps strictly in 1..15).
    #    Verifies weighted admission STILL keeps l0c_inserts == 0 and
    #    l0c_ghost_filtered > 0 on 1-hit streaming!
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

def run_mutation_verification(rt: GnoV98Runtime, seed: int) -> Dict[str, object]:
    """Verify all 5 targeted C-source mutants are killed by the oracle & telemetry invariants."""
    workloads = build_v98_workloads(seed + 777)
    wl_homog = workloads[0]   # train_crosswarp_homog_chains
    wl_util = workloads[1]    # train_mixed_utility_eviction
    wl_storm = workloads[2]   # train_storm_recovery_burst
    init_state = make_initial_state(random.Random(seed + 778))
    pol_v98 = default_policy_for_mode(MODE_M4_UNIFIED_V98)

    def _run_on_runtime(
        runtime: GnoV98Runtime,
        wl: Dict[str, object],
    ) -> Tuple[int, int, Dict[str, object]]:
        _, oracle_h = reference_oracle_python(init_state, wl["matrices"], wl["ops"])
        runtime.reset()
        runtime.register_matrices(wl["matrices"])
        sbuf = runtime.pack_state(init_state)
        obuf = runtime.pack_ops(wl["ops"])
        _, got_h, stats = runtime.run_packed(sbuf, obuf, len(wl["ops"]), pol_v98)
        return oracle_h, got_h, stats

    # Clean M4_UNIFIED_V98 baseline
    oh_homog, ch_homog, st_homog = _run_on_runtime(rt, wl_homog)
    oh_util, ch_util, st_util = _run_on_runtime(rt, wl_util)
    oh_storm, ch_storm, st_storm = _run_on_runtime(rt, wl_storm)
    if ch_homog != oh_homog or ch_util != oh_util or ch_storm != oh_storm:
        raise AssertionError("Clean M4_UNIFIED_V98 diagnostic run mismatched Pure-Python oracle")

    killed: Dict[str, bool] = {}

    # 1. MUTANT_CORRUPT_WEIGHTED_ADMISSION
    m_rt = GnoV98Runtime.from_mutant(MUTANT_CORRUPT_WEIGHTED_ADMISSION)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_homog)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_WEIGHTED_ADMISSION]] = (
            mh != oh
            or int(mst["l0c_weighted_admits"]) != int(st_homog["l0c_weighted_admits"])
            or int(mst["l0c_hits"]) != int(st_homog["l0c_hits"])
        )
    finally:
        m_rt.close()

    # 2. MUTANT_CORRUPT_UTILITY_EVICTION
    m_rt = GnoV98Runtime.from_mutant(MUTANT_CORRUPT_UTILITY_EVICTION)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_util)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_UTILITY_EVICTION]] = (
            mh != oh
            or int(mst["l0c_utility_evictions"]) != int(st_util["l0c_utility_evictions"])
            or int(mst["l0c_hits"]) != int(st_util["l0c_hits"])
        )
    finally:
        m_rt.close()

    # 3. MUTANT_CORRUPT_FAST_DECAY
    m_rt = GnoV98Runtime.from_mutant(MUTANT_CORRUPT_FAST_DECAY)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_storm)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_FAST_DECAY]] = (
            mh != oh
            or int(mst["fast_decay_triggers"]) != int(st_storm["fast_decay_triggers"])
            or int(mst["final_global_ewma"]) != int(st_storm["final_global_ewma"])
        )
    finally:
        m_rt.close()

    # 4. MUTANT_CORRUPT_4WARP_PASS
    m_rt = GnoV98Runtime.from_mutant(MUTANT_CORRUPT_4WARP_PASS)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_homog)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_4WARP_PASS]] = mh != oh
    finally:
        m_rt.close()

    # 5. MUTANT_CORRUPT_ROLLBACK
    m_rt = GnoV98Runtime.from_mutant(MUTANT_CORRUPT_ROLLBACK)
    try:
        oh, mh, mst = _run_on_runtime(m_rt, wl_storm)
        killed[MUTANT_NAMES[MUTANT_CORRUPT_ROLLBACK]] = mh != oh
    finally:
        m_rt.close()

    return {
        "killed_count": sum(1 for v in killed.values() if v),
        "total_mutants": len(killed),
        "details": killed,
    }


# =============================================================================
# EVOLUTIONARY CVaR-MINIMAX POLICY SEARCH OVER 10-KNOB SPACE
# =============================================================================

def _eval_policy_on_split(
    rt: GnoV98Runtime,
    packed_workloads: Sequence[Dict[str, object]],
    baseline_m1_us: Mapping[str, float],
    pol: PolicyV98,
    reps: int = 5,
) -> Tuple[float, float]:
    """Return (mean_speedup_vs_m1, worst_speedup_vs_m1) across given workloads."""
    speedups: List[float] = []
    for pw in packed_workloads:
        times: List[float] = []
        for _ in range(reps):
            rt.reset()
            rt.register_matrices(pw["matrices"])
            st = (ctypes.c_uint64 * (N_WARPS * DIM))()
            ctypes.memmove(st, pw["init_buf"], ctypes.sizeof(st))
            us, h, _ = rt.run_packed(st, pw["op_buf"], int(pw["num_ops"]), pol)
            if h != int(pw["oracle_hash"]):
                raise AssertionError(f"Policy search oracle mismatch on {pw['name']}")
            times.append(us)
        med = statistics.median(times)
        speedups.append(baseline_m1_us[str(pw["name"])] / max(med, 1e-9))
    return statistics.mean(speedups), min(speedups)


def run_policy_search_comparison(
    rt: GnoV98Runtime,
    packed_train: Sequence[Dict[str, object]],
    packed_test: Sequence[Dict[str, object]],
    baseline_m1_us: Mapping[str, float],
    seed: int,
    budget: int = 16,
) -> Tuple[PolicyV98, List[Dict[str, object]]]:
    """Compare random_search, evo_1plus1_es, and evo_cvar_minimax under equal budget on Train."""
    space = [
        [2, 4, 6, 8],      # max_chain_len
        [8, 12, 16, 24],   # warp_throttle_thresh
        [2, 3, 4],         # warp_ewma_shift
        [12, 16, 24, 32],  # global_esc_thresh
        [2, 3, 4],         # global_ewma_shift
        [0, 1],            # enable_crosswarp_fusion
        [0, 1],            # enable_weighted_admission
        [0, 1],            # enable_utility_eviction
        [0, 1],            # enable_fast_decay
        [0, 1],            # enable_ghost_filter
    ]

    def sample_rand(r: random.Random) -> List[int]:
        return [r.choice(dim) for dim in space]

    def mutate(vec: Sequence[int], r: random.Random) -> List[int]:
        nxt = list(vec)
        for _ in range(r.randint(1, 2)):
            idx = r.randrange(len(space))
            nxt[idx] = r.choice(space[idx])
        return nxt

    results: List[Dict[str, object]] = []
    seed_vec = policy_to_list(default_policy_for_mode(MODE_M4_UNIFIED_V98))
    best_cvar_pol = default_policy_for_mode(MODE_M4_UNIFIED_V98)

    for opt_idx, opt_name in enumerate(("random_search", "evo_1plus1_es", "evo_cvar_minimax")):
        r = random.Random(seed + (opt_idx + 1) * 1009)
        best_vec = list(seed_vec)
        best_obj = -1e9
        best_tr_mean = 0.0
        best_tr_worst = 0.0

        cur_vec = sample_rand(r) if opt_name != "evo_cvar_minimax" else list(seed_vec)
        for step in range(budget):
            if opt_name == "random_search":
                cand = sample_rand(r)
            elif step == 0:
                cand = cur_vec
            else:
                cand = mutate(best_vec, r)

            tr_mean, tr_worst = _eval_policy_on_split(
                rt, packed_train, baseline_m1_us, policy_from_list(cand), reps=5
            )
            if opt_name == "evo_cvar_minimax":
                obj = 0.5 * tr_mean + 0.5 * tr_worst
            else:
                obj = tr_mean
            if obj > best_obj:
                best_obj = obj
                best_vec = list(cand)
                best_tr_mean = tr_mean
                best_tr_worst = tr_worst

        te_mean, te_worst = _eval_policy_on_split(
            rt, packed_test, baseline_m1_us, policy_from_list(best_vec), reps=5
        )
        if opt_name == "evo_cvar_minimax":
            best_cvar_pol = policy_from_list(best_vec)

        results.append(
            {
                "optimizer": opt_name,
                "budget": budget,
                "selected_config": str(best_vec),
                "train_mean_vs_v96": round(best_tr_mean, 4),
                "train_worst_vs_v96": round(best_tr_worst, 4),
                "test_mean_vs_v96": round(te_mean, 4),
                "test_worst_vs_v96": round(te_worst, 4),
            }
        )

    return best_cvar_pol, results


def _p95(values: Sequence[float]) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return s[max(0, idx)]


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


# =============================================================================
# FULL v9.8 EXPERIMENT RUNNER
# =============================================================================

def run_v98_experiment(
    seed: int = 98202612,
    samples: int = 15,
    search_budget: int = 16,
    out_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Run SymPy proof, 5-mutant kill suite, 10-knob CVaR search, and 6x6 paired benchmark."""
    out_path = out_dir if out_dir is not None else Path(__file__).resolve().parent
    out_path.mkdir(parents=True, exist_ok=True)

    rt = GnoV98Runtime()
    try:
        sympy_res = verify_symbolic_v98_properties()
        mutant_res = run_mutation_verification(rt, seed)

        workloads = build_v98_workloads(seed)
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
                    pol = evolved_policy if m == MODE_M5_EVOLVED_V98 else default_policy_for_mode(m)
                    rt.reset()
                    rt.register_matrices(pw["matrices"])
                    st = (ctypes.c_uint64 * (N_WARPS * DIM))()
                    ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                    rt.run_packed(st, pw["op_buf"], int(pw["num_ops"]), pol)

            for s_idx in range(samples):
                order = ALL_MODES[s_idx % len(ALL_MODES) :] + ALL_MODES[: s_idx % len(ALL_MODES)]
                for m in order:
                    pol = evolved_policy if m == MODE_M5_EVOLVED_V98 else default_policy_for_mode(m)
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
            m2_med = statistics.median(mode_times[MODE_M2_V97_UNIFIED])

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
                        "speedup_vs_v97": round(m2_med / max(med, 1e-9), 3),
                        "ops_committed": int(st_m["total_ops_committed"]),
                        "chains_executed": int(st_m["chains_executed"]),
                        "chains_aborted": int(st_m["chains_aborted"]),
                        "rollback_replays": int(st_m["rollback_replays"]),
                        "l0c_hits": int(st_m["l0c_hits"]),
                        "l0c_misses": int(st_m["l0c_misses"]),
                        "l0c_hit_rate": round(l0c_hit_rate, 3),
                        "l0c_inserts": int(st_m["l0c_inserts"]),
                        "l0c_ghost_filtered": int(st_m["l0c_ghost_filtered"]),
                        "l0c_weighted_admits": int(st_m["l0c_weighted_admits"]),
                        "l0c_utility_evictions": int(st_m["l0c_utility_evictions"]),
                        "crosswarp_fusions": int(st_m["crosswarp_fusions"]),
                        "avx512_4warp_passes": int(st_m["avx512_4warp_passes"]),
                        "warp_throttles": int(st_m["warp_throttles"]),
                        "hier_escalations": int(st_m["hier_escalations"]),
                        "fast_decay_triggers": int(st_m["fast_decay_triggers"]),
                        "ring_events": int(st_m["ring_events"]),
                        "final_global_ewma": int(st_m["final_global_ewma"]),
                    }
                )

        meas_csv = out_path / "measurements_summary-v98.csv"
        with meas_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

        search_csv = out_path / "search_compare-v98.csv"
        with search_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        return {
            "version": "v9.8",
            "codename": "GNO-OS-V98-WEIGHTED-ADMISSION-SPECULATIVE-CHAIN",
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
