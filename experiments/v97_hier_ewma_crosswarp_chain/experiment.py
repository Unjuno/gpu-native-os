"""Experiment harness for v9.7 (GNO-OS-V97-HIERARCHICAL-EWMA-CROSSWARP-CHAIN):
Hierarchical Dispersion EWMA + Cross-Warp Homogeneous Chain Fusion + 2-Hit Ghost-Filtered L0-Chain Cache.
"""

from __future__ import annotations

import csv
import ctypes
import hashlib
import math
import random
import statistics
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .runtime import (
    GnoV97Policy,
    GnoV97Runtime,
    LANES,
    MASK64,
    MODE_M0_REF_DENSE,
    MODE_M1_V96_PER_WARP_L0C,
    MODE_M2_HIER_EWMA_ONLY,
    MODE_M3_CROSSWARP_CHAIN_ONLY,
    MODE_M4_UNIFIED_V97,
    MODE_M5_ADAPTIVE_CVAR,
    MODE_NAMES,
    MUTANT_CHAIN_TAG_IGNORE_ORDER,
    MUTANT_CHAIN_TAG_IGNORE_VERSION,
    MUTANT_CROSSWARP_ROLLBACK_WRONG_WARP,
    MUTANT_IGNORE_DAG_RAW,
    MUTANT_NAMES,
    MUTANT_NONE,
    MUTANT_REVERSE_CHAIN_ORDER,
    NROWS,
    compute_row_masks_py,
    default_policy_for_mode,
    reference_oracle_python,
    verify_symbolic_v97_properties,
)


def make_initial_state(rng: random.Random) -> List[List[int]]:
    return [[rng.getrandbits(64) for _ in range(LANES)] for _ in range(NROWS)]


def make_sparse_row_program(
    rng: random.Random,
    dirty_rows: Sequence[int],
    read_pool: Sequence[int],
) -> List[List[int]]:
    """Build a 32x32 Z/2^64Z matrix modifying only `dirty_rows` using `read_pool`."""
    mat = [[1 if r == c else 0 for c in range(NROWS)] for r in range(NROWS)]
    pool = list(read_pool)
    for r in dirty_rows:
        mat[r][r] = (rng.randrange(3, 97) | 1) & MASK64
        k_deps = min(len(pool), rng.randint(1, 3))
        cols = rng.sample(pool, k_deps)
        for c in cols:
            if c != r:
                mat[r][c] = rng.randrange(1, 255) & MASK64
    return mat


def _build_chain_workload(
    name: str,
    split: str,
    rng: random.Random,
    num_chains_per_warp: int,
    chain_len: int,
    num_unique_progs: int,
    fault_fn,
    version_bump_fn=None,
    homogeneous_across_warps: bool = False,
    unique_chains: bool = False,
) -> Dict[str, object]:
    """Generate a multi-warp temporal-chain workload with exact row masks."""
    clusters = [
        [0, 1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10, 11],
        [12, 13, 14, 15, 16, 17],
        [18, 19, 20, 21, 22, 23],
    ]

    prog_mats: List[List[List[int]]] = []
    prog_masks: List[Tuple[int, int]] = []
    prog_id_to_ver_idx: Dict[Tuple[int, int], int] = {}

    base_progs = []
    for p in range(num_unique_progs):
        cl = clusters[p % len(clusters)]
        drows = [cl[(p * 2) % len(cl)], cl[(p * 2 + 1) % len(cl)]]
        mat = make_sparse_row_program(rng, drows, cl)
        rm, wm = compute_row_masks_py(mat)
        idx = len(prog_mats)
        prog_mats.append(mat)
        prog_masks.append((rm, wm))
        prog_id_to_ver_idx[(p, 1)] = idx
        base_progs.append((p, cl, drows))

    if version_bump_fn is not None:
        for p, cl, drows in base_progs:
            for ver in (2, 3):
                mat = make_sparse_row_program(rng, drows, cl)
                rm, wm = compute_row_masks_py(mat)
                idx = len(prog_mats)
                prog_mats.append(mat)
                prog_masks.append((rm, wm))
                prog_id_to_ver_idx[(p, ver)] = idx

    cluster_progs = {
        c: [p for p in range(num_unique_progs) if p % len(clusters) == c]
        for c in range(len(clusters))
    }

    tasks: List[Dict[str, int]] = []
    task_ord = 0
    for ep in range(num_chains_per_warp):
        for w in range(4):
            if unique_chains:
                # Strictly unique non-repeating chain signature for every (ep, w) pair
                cl_id = w % len(clusters)
                cands = cluster_progs[cl_id]
                chain_uid = ep * 4 + w
                link_progs = [cands[(ep + j) % len(cands)] for j in range(chain_len)]
                link_steps = [
                    1 + ((ep * 2 + j * 3 + (chain_uid % 5)) % 14)
                    for j in range(chain_len)
                ]
            elif homogeneous_across_warps:
                # All 4 warps in wave `ep` execute the EXACT same ordered 4-link chain
                cl_id = ep % len(clusters)
                cands = cluster_progs[cl_id]
                tmpl = (ep // len(clusters)) % 2
                link_progs = [cands[(tmpl + j) % len(cands)] for j in range(chain_len)]
                link_steps = [((tmpl + j) % 3) + 3 for j in range(chain_len)]
            else:
                # Per-warp repeating chain templates
                cl_id = w % len(clusters)
                cands = cluster_progs[cl_id]
                tmpl = ep % 2
                link_progs = [cands[(tmpl + j) % len(cands)] for j in range(chain_len)]
                link_steps = [((tmpl + j) % 3) + 3 for j in range(chain_len)]

            for j in range(chain_len):
                pid = link_progs[j]
                ver = 1
                if version_bump_fn is not None:
                    cand_ver = int(version_bump_fn(ep, w, j, pid))
                    if (pid, cand_ver) in prog_id_to_ver_idx:
                        ver = cand_ver
                pidx = prog_id_to_ver_idx[(pid, ver)]
                rm, wm = prog_masks[pidx]
                ff = int(fault_fn(ep, w, j, task_ord, rng))
                tasks.append(
                    {
                        "prog_id": pid,
                        "prog_version": ver,
                        "steps": link_steps[j],
                        "prog_index": pidx,
                        "read_row_mask": rm,
                        "write_row_mask": wm,
                        "warp_mask": 1 << w,
                        "fault_flag": ff,
                    }
                )
                task_ord += 1

    return {
        "name": name,
        "split": split,
        "prog_mats": prog_mats,
        "tasks": tasks,
    }


def build_v97_workloads(seed: int) -> List[Dict[str, object]]:
    """Build 6 workloads (3 Train, 3 Held-Out Test) covering all 3 v9.7 innovations and boundaries."""
    rng = random.Random(seed)
    workloads: List[Dict[str, object]] = []

    # 1. Train (192 tasks, 0% fault): All 4 warps execute the SAME ordered 4-link sparse chain
    workloads.append(
        _build_chain_workload(
            name="train_crosswarp_homog_chains",
            split="train",
            rng=rng,
            num_chains_per_warp=12,
            chain_len=4,
            num_unique_progs=16,
            fault_fn=lambda ep, w, j, _o, _r: 0,
            homogeneous_across_warps=True,
        )
    )

    # 2. Train (160 tasks, uniform 25% fault across ALL 4 warps): Tests Hierarchical Dispersion EWMA Escalation
    workloads.append(
        _build_chain_workload(
            name="train_global_fault_storm_25pct",
            split="train",
            rng=rng,
            num_chains_per_warp=10,
            chain_len=4,
            num_unique_progs=16,
            fault_fn=lambda ep, w, j, _o, _r: 1 if ((ep + w + j) % 4 == 0) else 0,
            homogeneous_across_warps=False,
        )
    )

    # 3. Train (160 tasks): Warp 0 = 50% fault, Warps 1..3 = 0% fault executing homogeneous repeating chains
    workloads.append(
        _build_chain_workload(
            name="train_noisy_neighbor_crosswarp",
            split="train",
            rng=rng,
            num_chains_per_warp=10,
            chain_len=4,
            num_unique_progs=16,
            fault_fn=lambda ep, w, j, _o, _r: 1 if (w == 0 and (ep + j) % 2 == 0) else 0,
            homogeneous_across_warps=True,
        )
    )

    # 4. Held-Out Test (192 tasks): Unseen programs + version bumps 1->2->3, Warp 3 noisy 40%, Warps 0..2 homog chains
    workloads.append(
        _build_chain_workload(
            name="holdout_unseen_crosswarp_version_bumps",
            split="test",
            rng=rng,
            num_chains_per_warp=12,
            chain_len=4,
            num_unique_progs=24,
            fault_fn=lambda ep, w, j, _o, _r: 1 if (w == 3 and ((ep * 4 + j) % 5) < 2) else 0,
            version_bump_fn=lambda ep, w, j, pid: 1 if ep < 4 else (2 if ep < 8 else 3),
            homogeneous_across_warps=True,
        )
    )

    # 5. Held-Out Test (192 tasks): 3-phase systemic storm (0% -> 33% ALL warps -> 0% all warps)
    def storm_to_recovery_fault(ep: int, w: int, j: int, _o: int, _r: random.Random) -> int:
        if 4 <= ep < 8:
            return 1 if ((ep * 4 + w + j) % 3 == 0) else 0
        return 0

    workloads.append(
        _build_chain_workload(
            name="holdout_global_storm_to_recovery",
            split="test",
            rng=rng,
            num_chains_per_warp=12,
            chain_len=4,
            num_unique_progs=16,
            fault_fn=storm_to_recovery_fault,
            homogeneous_across_warps=True,
        )
    )

    # 6. Held-Out Test (128 tasks): Unique non-repeating chains, 0% reuse (tests 2-Hit Ghost Filter)
    workloads.append(
        _build_chain_workload(
            name="holdout_unique_chain_streaming",
            split="test",
            rng=rng,
            num_chains_per_warp=8,
            chain_len=4,
            num_unique_progs=32,
            fault_fn=lambda ep, w, j, _o, _r: 0,
            unique_chains=True,
        )
    )

    return workloads


def run_mutation_verification(rt: GnoV97Runtime, seed: int) -> Dict[str, object]:
    """Verify all 5 controlled mutants are killed by the Pure-Python Z/2^64Z oracle."""
    rng = random.Random(seed + 777)
    init_state = make_initial_state(rng)

    # Two non-commuting sparse matrices on overlapping rows {0,1,2,3}
    cl = [0, 1, 2, 3]
    mA_v1 = make_sparse_row_program(rng, [0, 1], cl)
    mB_v1 = make_sparse_row_program(rng, [1, 2], cl)
    mA_v2 = make_sparse_row_program(rng, [0, 1], cl)

    # Pure RAW pair with zero WAR/WAW: prod writes {10} reading {10}; cons writes {11} reading {10, 11}
    mRawProd = make_sparse_row_program(rng, [10], [10])
    mRawCons = make_sparse_row_program(rng, [11], [10, 11])
    mRawCons[11][10] = 7
    mats = [mA_v1, mB_v1, mA_v2, mRawProd, mRawCons]
    masks = [compute_row_masks_py(m) for m in mats]

    # Diagnostic task sequence covering all 5 mutants:
    # 1) Multi-warp homogeneous chain A(v1)->B(v1) on Warp 0 (fault on link 1) & Warp 1 (healthy)
    #    -> kills MUTANT_CROSSWARP_ROLLBACK_WRONG_WARP
    # 2) Repeat A(v1)->B(v1) on Warp 2 (ensures L0-Chain admission even under 2-hit ghost filter)
    # 3) Reversed-order chain B(v1)->A(v1) on Warp 1
    #    -> kills MUTANT_CHAIN_TAG_IGNORE_ORDER & MUTANT_REVERSE_CHAIN_ORDER
    # 4) Version-bumped chain A(v2)->B(v1) on Warp 2
    #    -> kills MUTANT_CHAIN_TAG_IGNORE_VERSION
    # 5) Pure RAW pair mRawProd -> mRawCons on Warp 0
    #    -> kills MUTANT_IGNORE_DAG_RAW
    diag_tasks = [
        # Multi-warp homogeneous chain: Warp 0 faults on link 1, Warp 1 is healthy
        {"prog_id": 0, "prog_version": 1, "steps": 3, "prog_index": 0, "read_row_mask": masks[0][0], "write_row_mask": masks[0][1], "warp_mask": 1, "fault_flag": 0},
        {"prog_id": 1, "prog_version": 1, "steps": 2, "prog_index": 1, "read_row_mask": masks[1][0], "write_row_mask": masks[1][1], "warp_mask": 1, "fault_flag": 1},
        {"prog_id": 0, "prog_version": 1, "steps": 3, "prog_index": 0, "read_row_mask": masks[0][0], "write_row_mask": masks[0][1], "warp_mask": 2, "fault_flag": 0},
        {"prog_id": 1, "prog_version": 1, "steps": 2, "prog_index": 1, "read_row_mask": masks[1][0], "write_row_mask": masks[1][1], "warp_mask": 2, "fault_flag": 0},
        # Second wave occurrence of A(v1)->B(v1) on Warp 1 (same warp forces new wave -> 2nd L0C miss -> admits past 2-hit ghost filter)
        {"prog_id": 0, "prog_version": 1, "steps": 3, "prog_index": 0, "read_row_mask": masks[0][0], "write_row_mask": masks[0][1], "warp_mask": 2, "fault_flag": 0},
        {"prog_id": 1, "prog_version": 1, "steps": 2, "prog_index": 1, "read_row_mask": masks[1][0], "write_row_mask": masks[1][1], "warp_mask": 2, "fault_flag": 0},
        # Reversed-order chain B(v1)->A(v1) on Warp 1
        {"prog_id": 1, "prog_version": 1, "steps": 2, "prog_index": 1, "read_row_mask": masks[1][0], "write_row_mask": masks[1][1], "warp_mask": 2, "fault_flag": 0},
        {"prog_id": 0, "prog_version": 1, "steps": 3, "prog_index": 0, "read_row_mask": masks[0][0], "write_row_mask": masks[0][1], "warp_mask": 2, "fault_flag": 0},
        # Version-bumped chain A(v2)->B(v1) on Warp 2
        {"prog_id": 0, "prog_version": 2, "steps": 3, "prog_index": 2, "read_row_mask": masks[2][0], "write_row_mask": masks[2][1], "warp_mask": 4, "fault_flag": 0},
        {"prog_id": 1, "prog_version": 1, "steps": 2, "prog_index": 1, "read_row_mask": masks[1][0], "write_row_mask": masks[1][1], "warp_mask": 4, "fault_flag": 0},
        # Pure RAW pair on Warp 0: mRawProd (writes row 10) -> mRawCons (reads row 10, writes row 11)
        {"prog_id": 3, "prog_version": 1, "steps": 2, "prog_index": 3, "read_row_mask": masks[3][0], "write_row_mask": masks[3][1], "warp_mask": 1, "fault_flag": 0},
        {"prog_id": 4, "prog_version": 1, "steps": 2, "prog_index": 4, "read_row_mask": masks[4][0], "write_row_mask": masks[4][1], "warp_mask": 1, "fault_flag": 0},
    ]

    _, oracle_hash = reference_oracle_python(init_state, mats, diag_tasks)
    prog_buf = rt.pack_prog_mats(mats)
    task_buf = rt.pack_tasks(diag_tasks)

    # Verify clean MUTANT_NONE matches oracle
    pol_chain = GnoV97Policy(16, 16, 2, 8, 80, 1, 1, 0)
    rt.reset()
    st_clean = rt.pack_state(init_state)
    _, clean_hash, _ = rt.dispatch_packed(
        st_clean,
        prog_buf,
        len(mats),
        task_buf,
        len(diag_tasks),
        MODE_M4_UNIFIED_V97,
        pol_chain,
        MUTANT_NONE,
    )
    if clean_hash != oracle_hash:
        raise AssertionError(
            f"Clean diagnostic run mismatched oracle: {clean_hash:#x} != {oracle_hash:#x}"
        )

    killed: Dict[str, bool] = {}
    for mid, mname in MUTANT_NAMES.items():
        # For IGNORE_DAG_RAW, disable chain fusion so RAW reordering occurs across wave items
        pol = GnoV97Policy(16, 16, 1, 8, 80, 1, 1, 0) if mid == MUTANT_IGNORE_DAG_RAW else pol_chain
        rt.reset()
        st = rt.pack_state(init_state)
        _, mhash, _ = rt.dispatch_packed(
            st,
            prog_buf,
            len(mats),
            task_buf,
            len(diag_tasks),
            MODE_M4_UNIFIED_V97,
            pol,
            mid,
        )
        killed[mname] = mhash != oracle_hash

    return {
        "killed_count": sum(1 for v in killed.values() if v),
        "total_mutants": len(killed),
        "details": killed,
    }


def _policy_from_vec(vec: Sequence[int]) -> GnoV97Policy:
    return GnoV97Policy(
        int(vec[0]),
        int(vec[1]),
        int(vec[2]),
        int(vec[3]),
        int(vec[4]),
        int(vec[5]),
        int(vec[6]),
        int(vec[7]),
    )


def _eval_policy_on_split(
    rt: GnoV97Runtime,
    packed_workloads: Sequence[Dict[str, object]],
    baseline_m1_us: Dict[str, float],
    pol: GnoV97Policy,
    reps: int = 5,
) -> Tuple[float, float]:
    """Return (mean_speedup_vs_m1, worst_speedup_vs_m1) across given workloads."""
    speedups: List[float] = []
    for pw in packed_workloads:
        times: List[float] = []
        for _ in range(reps):
            rt.reset()
            st = (ctypes.c_uint64 * (NROWS * LANES))()
            ctypes.memmove(st, pw["init_buf"], ctypes.sizeof(st))
            us, h, _ = rt.dispatch_packed(
                st,
                pw["prog_buf"],
                int(pw["num_progs"]),
                pw["task_buf"],
                int(pw["num_tasks"]),
                MODE_M5_ADAPTIVE_CVAR,
                pol,
                MUTANT_NONE,
            )
            if h != int(pw["oracle_hash"]):
                raise AssertionError(f"Policy search oracle mismatch on {pw['name']}")
            times.append(us)
        med = statistics.median(times)
        speedups.append(baseline_m1_us[str(pw["name"])] / max(med, 1e-9))
    return statistics.mean(speedups), min(speedups)


def run_policy_search_comparison(
    rt: GnoV97Runtime,
    packed_train: Sequence[Dict[str, object]],
    packed_test: Sequence[Dict[str, object]],
    baseline_m1_us: Dict[str, float],
    seed: int,
    budget: int = 16,
) -> Tuple[GnoV97Policy, List[Dict[str, object]]]:
    """Compare random_search, evo_1plus1_es, and evo_cvar_minimax under equal budget on Train."""
    space = [
        [4, 8, 16],        # max_wave_size
        [8, 12, 16],       # lookahead_window
        [2, 4, 6],         # max_chain_len
        [6, 8, 12],        # max_chain_union_dirty
        [6, 10, 16, 25],   # ewma_fault_thresh_pct
        [0, 1],            # enable_hier_dispersion
        [0, 1],            # enable_crosswarp_chain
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
    best_cvar_pol = default_policy_for_mode(MODE_M4_UNIFIED_V97)

    for opt_idx, opt_name in enumerate(("random_search", "evo_1plus1_es", "evo_cvar_minimax")):
        r = random.Random(seed + (opt_idx + 1) * 1009)
        best_vec: List[int] = [8, 16, 4, 8, 10, 1, 1, 1]
        best_obj = -1e9
        best_tr_mean = 0.0
        best_tr_worst = 0.0

        cur_vec = sample_rand(r) if opt_name != "evo_cvar_minimax" else [8, 16, 4, 8, 10, 1, 1, 1]
        for step in range(budget):
            if opt_name == "random_search":
                cand = sample_rand(r)
            elif step == 0:
                cand = cur_vec
            else:
                cand = mutate(best_vec, r)

            tr_mean, tr_worst = _eval_policy_on_split(
                rt, packed_train, baseline_m1_us, _policy_from_vec(cand), reps=5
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
            rt, packed_test, baseline_m1_us, _policy_from_vec(best_vec), reps=5
        )
        if opt_name == "evo_cvar_minimax":
            best_cvar_pol = _policy_from_vec(best_vec)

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


def run_v97_experiment(
    seed: int = 97202612,
    samples: int = 15,
    search_budget: int = 16,
    out_dir: Path | None = None,
) -> Dict[str, object]:
    out_path = out_dir if out_dir is not None else Path(__file__).resolve().parent
    out_path.mkdir(parents=True, exist_ok=True)

    rt = GnoV97Runtime()
    try:
        sympy_res = verify_symbolic_v97_properties()
        mutant_res = run_mutation_verification(rt, seed)

        workloads = build_v97_workloads(seed)
        rng_state = random.Random(seed + 101)
        init_state = make_initial_state(rng_state)
        init_buf = rt.pack_state(init_state)

        packed_all: List[Dict[str, object]] = []
        for wl in workloads:
            _, oracle_hash = reference_oracle_python(init_state, wl["prog_mats"], wl["tasks"])
            packed_all.append(
                {
                    "name": wl["name"],
                    "split": wl["split"],
                    "num_progs": len(wl["prog_mats"]),
                    "num_tasks": len(wl["tasks"]),
                    "init_buf": init_buf,
                    "prog_buf": rt.pack_prog_mats(wl["prog_mats"]),
                    "task_buf": rt.pack_tasks(wl["tasks"]),
                    "oracle_hash": oracle_hash,
                }
            )

        # Preliminary M1 (v9.6 baseline) median timing for Train-only policy search
        baseline_m1_us: Dict[str, float] = {}
        for pw in packed_all:
            m1_times: List[float] = []
            for _ in range(5):
                rt.reset()
                st = (ctypes.c_uint64 * (NROWS * LANES))()
                ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                us, h, _ = rt.dispatch_packed(
                    st,
                    pw["prog_buf"],
                    int(pw["num_progs"]),
                    pw["task_buf"],
                    int(pw["num_tasks"]),
                    MODE_M1_V96_PER_WARP_L0C,
                    default_policy_for_mode(MODE_M1_V96_PER_WARP_L0C),
                    MUTANT_NONE,
                )
                if h != int(pw["oracle_hash"]):
                    raise AssertionError(f"M1 oracle mismatch on {pw['name']}")
                m1_times.append(us)
            baseline_m1_us[str(pw["name"])] = statistics.median(m1_times)

        packed_train = [pw for pw in packed_all if pw["split"] == "train"]
        packed_test = [pw for pw in packed_all if pw["split"] == "test"]
        cvar_policy, search_rows = run_policy_search_comparison(
            rt, packed_train, packed_test, baseline_m1_us, seed=seed, budget=search_budget
        )

        modes = [
            MODE_M0_REF_DENSE,
            MODE_M1_V96_PER_WARP_L0C,
            MODE_M2_HIER_EWMA_ONLY,
            MODE_M3_CROSSWARP_CHAIN_ONLY,
            MODE_M4_UNIFIED_V97,
            MODE_M5_ADAPTIVE_CVAR,
        ]

        # Paired round-robin benchmark across all 6 workloads x 6 modes
        oracle_matches = 0
        oracle_total = 0
        csv_rows: List[Dict[str, object]] = []

        for pw in packed_all:
            mode_times: Dict[int, List[float]] = {m: [] for m in modes}
            mode_stats: Dict[int, Dict[str, int]] = {}

            # Warmup 2 iterations
            for _ in range(2):
                for m in modes:
                    pol = cvar_policy if m == MODE_M5_ADAPTIVE_CVAR else default_policy_for_mode(m)
                    rt.reset()
                    st = (ctypes.c_uint64 * (NROWS * LANES))()
                    ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                    rt.dispatch_packed(
                        st,
                        pw["prog_buf"],
                        int(pw["num_progs"]),
                        pw["task_buf"],
                        int(pw["num_tasks"]),
                        m,
                        pol,
                        MUTANT_NONE,
                    )

            for s_idx in range(samples):
                # Rotate mode order each sample to cancel thermal/cache drift
                order = modes[s_idx % len(modes) :] + modes[: s_idx % len(modes)]
                for m in order:
                    pol = cvar_policy if m == MODE_M5_ADAPTIVE_CVAR else default_policy_for_mode(m)
                    rt.reset()
                    st = (ctypes.c_uint64 * (NROWS * LANES))()
                    ctypes.memmove(st, init_buf, ctypes.sizeof(st))
                    us, h, stats = rt.dispatch_packed(
                        st,
                        pw["prog_buf"],
                        int(pw["num_progs"]),
                        pw["task_buf"],
                        int(pw["num_tasks"]),
                        m,
                        pol,
                        MUTANT_NONE,
                    )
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

            m0_med = statistics.median(mode_times[MODE_M0_REF_DENSE])
            m1_med = statistics.median(mode_times[MODE_M1_V96_PER_WARP_L0C])

            for m in modes:
                ts = mode_times[m]
                med = statistics.median(ts)
                p95 = _p95(ts)
                st_m = mode_stats[m]
                l0c_tot = st_m["l0c_hits"] + st_m["l0c_misses"]
                l0c_hit_rate = (st_m["l0c_hits"] / l0c_tot) if l0c_tot > 0 else 0.0
                csv_rows.append(
                    {
                        "workload": pw["name"],
                        "split": pw["split"],
                        "mode": MODE_NAMES[m],
                        "tasks": pw["num_tasks"],
                        "median_us": round(med, 3),
                        "p95_us": round(p95, 3),
                        "speedup_vs_m0": round(m0_med / max(med, 1e-9), 3),
                        "speedup_vs_v96": round(m1_med / max(med, 1e-9), 3),
                        "waves": st_m["waves_executed"],
                        "chains_fused": st_m["chains_fused"],
                        "cross_warp_chain_fusions": st_m["cross_warp_chain_fusions"],
                        "tasks_fused": st_m["tasks_temporally_fused"],
                        "chain_aborts": st_m["chain_aborts"],
                        "recomputed": st_m["recomputed_tasks"],
                        "hier_escalations": st_m["hier_global_escalations"],
                        "warp_throttles": st_m["warp_ewma_throttles"],
                        "l0c_hits": st_m["l0c_hits"],
                        "l0c_misses": st_m["l0c_misses"],
                        "l0c_hit_rate": round(l0c_hit_rate, 3),
                        "l0c_inserts": st_m["l0c_inserts"],
                        "l0c_ghost_filtered": st_m["l0c_ghost_filtered"],
                        "l0_hits": st_m["l0_hits"],
                        "l0_misses": st_m["l0_misses"],
                    }
                )

        meas_csv = out_path / "measurements_summary-v97.csv"
        with meas_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

        search_csv = out_path / "search_compare-v97.csv"
        with search_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        return {
            "version": "v9.7",
            "codename": "GNO-OS-V97-HIERARCHICAL-EWMA-CROSSWARP-CHAIN",
            "physical_gpu_ready": False,
            "has_avx512": rt.has_avx512(),
            "cache_kb": round(rt.cache_bytes() / 1024.0, 2),
            "seed": seed,
            "samples": samples,
            "oracle_matches": oracle_matches,
            "oracle_total": oracle_total,
            "sympy": sympy_res,
            "mutants": mutant_res,
            "measurements_csv_sha256_prefix": _sha256_prefix(meas_csv),
            "search_csv_sha256_prefix": _sha256_prefix(search_csv),
            "search_compare": search_rows,
        }
    finally:
        rt.close()
