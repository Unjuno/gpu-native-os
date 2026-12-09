"""Experiment runner for GNO-OS-V84-SCAN-RESISTANT-CACHE:
Scan-resistant Adaptive SLRU+MRU multi-program plan cache + random_search vs evo_1plus1_es policy search.
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
import statistics
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

from .runtime import (
    GNO_V84_LANES,
    GNO_V84_MODE_M0_REF_DENSE,
    GNO_V84_MODE_M1_V83_LRU_8,
    GNO_V84_MODE_M2_V84_MRU_8,
    GNO_V84_MODE_M3_V84_SLRU_8,
    GNO_V84_MODE_M4_V84_ADAPTIVE,
    GNO_V84_MUTANT_NONE,
    GNO_V84_ROWS,
    MASK64,
    MODE_NAMES,
    MUTANT_NAMES,
    CachePolicy,
    DispatchStep,
    TraceStatsV84,
    V84Runtime,
    python_oracle_trace,
    verify_sympy_policy_invariance,
)

DEFAULT_SEED = 84202612
DEFAULT_SAMPLES = 12
SEARCH_BUDGET = 24
ALL_MODES = (
    GNO_V84_MODE_M0_REF_DENSE,
    GNO_V84_MODE_M1_V83_LRU_8,
    GNO_V84_MODE_M2_V84_MRU_8,
    GNO_V84_MODE_M3_V84_SLRU_8,
    GNO_V84_MODE_M4_V84_ADAPTIVE,
)


@dataclass
class ScheduleSpec:
    name: str
    split: str  # "train" or "holdout"
    working_set_size: int
    description: str
    init_state: List[int]
    mat_bank: List[int]
    n_mats: int
    steps: List[DispatchStep]


def make_gl32_dirty_matrix(rng: random.Random, dirty_rows: Sequence[int]) -> List[int]:
    """Generate a 32x32 invertible matrix in GL_32(Z_{2^64}) modifying only `dirty_rows`."""
    mat = [0] * (GNO_V84_ROWS * GNO_V84_ROWS)
    for r in range(GNO_V84_ROWS):
        mat[r * GNO_V84_ROWS + r] = 1

    dirty_list = list(dirty_rows)
    n_d = len(dirty_list)
    for i, r in enumerate(dirty_list):
        diag = ((rng.getrandbits(63) << 1) | 1) & MASK64
        mat[r * GNO_V84_ROWS + r] = diag
        if n_d > 1:
            n_links = min(3, n_d - 1)
            for k in range(1, n_links + 1):
                c = dirty_list[(i + k) % n_d]
                even_val = ((rng.getrandbits(62) | 1) << 1) & MASK64
                mat[r * GNO_V84_ROWS + c] = even_val
    return mat


def make_initial_state(rng: random.Random) -> List[int]:
    return [rng.getrandbits(64) for _ in range(GNO_V84_ROWS * GNO_V84_LANES)]


def build_schedules(seed: int = DEFAULT_SEED) -> List[ScheduleSpec]:
    """Build 5 deterministic multi-program OS schedules (2 train + 3 strictly unseen holdout)."""
    rng = random.Random(seed)
    schedules: List[ScheduleSpec] = []

    # Train 1: train_cyclic_overflow_12prog (12 programs cyclic x 3 rounds = 36 dispatches, W=12 > 8)
    init1 = make_initial_state(rng)
    mats1: List[int] = []
    for p in range(12):
        start_r = (p * 2) % 28
        mats1.extend(make_gl32_dirty_matrix(rng, list(range(start_r, start_r + 4))))
    steps1: List[DispatchStep] = []
    for _rnd in range(3):
        for p in range(12):
            steps1.append(DispatchStep(prog_id=100 + p, prog_version=1, n_ticks=16, fault_mask=0, mat_offset=p))
    schedules.append(
        ScheduleSpec(
            name="train_cyclic_overflow_12prog",
            split="train",
            working_set_size=12,
            description="12 programs cyclic round-robin x 3 rounds (W=12 > 8 slots), 36 dispatches",
            init_state=init1,
            mat_bank=mats1,
            n_mats=12,
            steps=steps1,
        )
    )

    # Train 2: train_hot5_plus_scan_stream (5 hot OS daemons + 12 one-shot streaming background jobs,
    # plus 1 fault and 1 version bump on hot prog_id=2), 36 dispatches.
    init2 = make_initial_state(rng)
    mats2: List[int] = []
    for p in range(5):
        mats2.extend(make_gl32_dirty_matrix(rng, list(range(p * 4, p * 4 + 4))))
    for s in range(12):
        start_r = (s * 2) % 28
        mats2.extend(make_gl32_dirty_matrix(rng, list(range(start_r, start_r + 4))))
    # Matrix offset 17 = v2 of hot prog_id=2 (rows 4..7)
    mats2.extend(make_gl32_dirty_matrix(rng, list(range(4, 8))))
    steps2: List[DispatchStep] = []
    # Warm the 5 hot daemons twice, then interleave bursts of 4 streaming scan jobs with hot daemons
    for _ in range(2):
        for p in range(5):
            steps2.append(DispatchStep(prog_id=p + 1, prog_version=1, n_ticks=16, fault_mask=0, mat_offset=p))
    scan_idx = 0
    for burst in range(3):
        for _ in range(4):
            steps2.append(
                DispatchStep(
                    prog_id=200 + scan_idx,
                    prog_version=1,
                    n_ticks=16,
                    fault_mask=0,
                    mat_offset=5 + scan_idx,
                )
            )
            scan_idx += 1
        for p in range(5):
            pid = p + 1
            is_v2 = (burst == 2 and pid == 2)
            ver = 2 if is_v2 else 1
            moff = 17 if is_v2 else p
            fmask = (1 << 6) if (burst == 1 and pid == 2) else 0
            steps2.append(DispatchStep(prog_id=pid, prog_version=ver, n_ticks=16, fault_mask=fmask, mat_offset=moff))
    schedules.append(
        ScheduleSpec(
            name="train_hot5_plus_scan_stream",
            split="train",
            working_set_size=17,
            description="5 hot daemons interleaved with 12 one-shot scan jobs + fault + v2 bump, 37 dispatches",
            init_state=init2,
            mat_bank=mats2,
            n_mats=18,
            steps=steps2,
        )
    )

    # Holdout 1 (strictly unseen): holdout_phase_shift_4_to_4 (Phase A: 1..4 -> Phase B: 5..8 -> Phase C: 9..12)
    # Honest boundary test exposing MRU / overly rigid SLRU weakness on permanent phase shifts!
    rng_h1 = random.Random(seed ^ 0x1111AAAA)
    init3 = make_initial_state(rng_h1)
    mats3: List[int] = []
    for p in range(12):
        start_r = (p * 2) % 28
        mats3.extend(make_gl32_dirty_matrix(rng_h1, list(range(start_r, start_r + 4))))
    steps3: List[DispatchStep] = []
    for phase in range(3):
        base_p = phase * 4
        for _rnd in range(4):
            for k in range(4):
                p = base_p + k
                steps3.append(DispatchStep(prog_id=300 + p, prog_version=1, n_ticks=16, fault_mask=0, mat_offset=p))
    schedules.append(
        ScheduleSpec(
            name="holdout_phase_shift_4_to_4",
            split="holdout",
            working_set_size=12,
            description="3 sequential phases of 4 programs each (permanent phase shift boundary test), 48 dispatches",
            init_state=init3,
            mat_bank=mats3,
            n_mats=12,
            steps=steps3,
        )
    )

    # Holdout 2 (strictly unseen): holdout_cyclic_10prog_faults (W=10 > 8 cyclic with faults + mixed 4/8 dirty)
    rng_h2 = random.Random(seed ^ 0x2222BBBB)
    init4 = make_initial_state(rng_h2)
    mats4: List[int] = []
    for p in range(10):
        width = 8 if (p % 3 == 0) else 4
        start_r = (p * 3) % (32 - width)
        mats4.extend(make_gl32_dirty_matrix(rng_h2, list(range(start_r, start_r + width))))
    steps4: List[DispatchStep] = []
    for rnd in range(3):
        for p in range(10):
            fmask = (1 << 5) if (rnd == 1 and p in (1, 4, 7, 9)) else 0
            steps4.append(DispatchStep(prog_id=400 + p, prog_version=1, n_ticks=16, fault_mask=fmask, mat_offset=p))
    schedules.append(
        ScheduleSpec(
            name="holdout_cyclic_10prog_faults",
            split="holdout",
            working_set_size=10,
            description="10 programs cyclic x 3 rounds (W=10 > 8) + 4 faults + mixed 4/8 dirty, 30 dispatches",
            init_state=init4,
            mat_bank=mats4,
            n_mats=10,
            steps=steps4,
        )
    )

    # Holdout 3 (strictly unseen): holdout_skewed_zipf_16prog (6 hot + 10 cold Zipf-skewed, 40 dispatches)
    rng_h3 = random.Random(seed ^ 0x3333CCCC)
    init5 = make_initial_state(rng_h3)
    mats5: List[int] = []
    for p in range(16):
        start_r = (p * 2) % 28
        mats5.extend(make_gl32_dirty_matrix(rng_h3, list(range(start_r, start_r + 4))))
    # Deterministic Zipf-like access weights: top 6 programs ~75%, remaining 10 ~25%
    weights = [18, 15, 13, 11, 10, 8] + [2] * 10
    steps5: List[DispatchStep] = []
    for _ in range(40):
        p = rng_h3.choices(range(16), weights=weights, k=1)[0]
        steps5.append(DispatchStep(prog_id=500 + p, prog_version=1, n_ticks=16, fault_mask=0, mat_offset=p))
    schedules.append(
        ScheduleSpec(
            name="holdout_skewed_zipf_16prog",
            split="holdout",
            working_set_size=16,
            description="16 programs Zipf-skewed (6 hot ~75% / 10 cold ~25%), 40 dispatches",
            init_state=init5,
            mat_bank=mats5,
            n_mats=16,
            steps=steps5,
        )
    )

    return schedules


def _eval_policy_on_train(
    rt: V84Runtime,
    train_schedules: Sequence[ScheduleSpec],
    pol: CachePolicy,
) -> Tuple[int, float]:
    """Evaluate a candidate CachePolicy on train schedules only: (total_misses, total_us)."""
    total_misses = 0
    total_us = 0.0
    for sched in train_schedules:
        st = rt.run_trace(
            sched.init_state,
            sched.mat_bank,
            sched.n_mats,
            sched.steps,
            mode=GNO_V84_MODE_M4_V84_ADAPTIVE,
            policy=pol,
            reset_before=True,
        )
        total_misses += st.cache_misses
        total_us += st.total_us
    return total_misses, total_us


def _random_policy(rng: random.Random) -> CachePolicy:
    return CachePolicy(
        k_protected=rng.randint(0, 6),
        promote_hits=rng.randint(1, 3),
        scan_miss_thresh=rng.randint(2, 16),
        mru_in_protected=rng.randint(0, 1),
    )


def _mutate_policy(rng: random.Random, pol: CachePolicy) -> CachePolicy:
    k = pol.k_protected
    ph = pol.promote_hits
    smt = pol.scan_miss_thresh
    mip = pol.mru_in_protected
    field = rng.randint(0, 3)
    if field == 0:
        k = max(0, min(6, k + rng.choice([-2, -1, 1, 2])))
    elif field == 1:
        ph = max(1, min(3, ph + rng.choice([-1, 1])))
    elif field == 2:
        smt = max(2, min(16, smt + rng.choice([-4, -2, -1, 1, 2, 4])))
    else:
        mip = 1 - mip
    return CachePolicy(k_protected=k, promote_hits=ph, scan_miss_thresh=smt, mru_in_protected=mip)


def compare_policy_search_methods(
    rt: V84Runtime,
    train_schedules: Sequence[ScheduleSpec],
    seed: int = DEFAULT_SEED,
    budget: int = SEARCH_BUDGET,
) -> Dict[str, object]:
    """Compare random_search vs evo_1plus1_es on the train split under equal evaluation budget."""
    rng_rand = random.Random(seed ^ 0x77770001)
    best_rand_pol = _random_policy(rng_rand)
    best_rand_score = _eval_policy_on_train(rt, train_schedules, best_rand_pol)
    for _ in range(budget - 1):
        cand = _random_policy(rng_rand)
        sc = _eval_policy_on_train(rt, train_schedules, cand)
        if sc < best_rand_score:
            best_rand_pol = cand
            best_rand_score = sc

    rng_es = random.Random(seed ^ 0x77770002)
    cur_pol = CachePolicy(k_protected=3, promote_hits=2, scan_miss_thresh=8, mru_in_protected=0)
    cur_score = _eval_policy_on_train(rt, train_schedules, cur_pol)
    for _ in range(budget - 1):
        cand = _mutate_policy(rng_es, cur_pol)
        sc = _eval_policy_on_train(rt, train_schedules, cand)
        if sc <= cur_score:
            cur_pol = cand
            cur_score = sc

    winner_name = "evo_1plus1_es" if cur_score <= best_rand_score else "random_search"
    winner_pol = cur_pol if cur_score <= best_rand_score else best_rand_pol
    return {
        "budget_per_method": budget,
        "random_search": {
            "best_policy": asdict(best_rand_pol),
            "train_misses": best_rand_score[0],
            "train_total_us": round(best_rand_score[1], 3),
        },
        "evo_1plus1_es": {
            "best_policy": asdict(cur_pol),
            "train_misses": cur_score[0],
            "train_total_us": round(cur_score[1], 3),
        },
        "winner": winner_name,
        "selected_policy": asdict(winner_pol),
        "_selected_policy_obj": winner_pol,
    }


def run_mutant_kill_suite(
    rt: V84Runtime,
    sched: ScheduleSpec,
    policy: CachePolicy,
) -> Dict[str, bool]:
    oracle_h = python_oracle_trace(sched.init_state, sched.mat_bank, sched.steps)
    results: Dict[str, bool] = {}
    for mut_id, mut_name in MUTANT_NAMES.items():
        st = rt.run_trace(
            sched.init_state,
            sched.mat_bank,
            sched.n_mats,
            sched.steps,
            mode=GNO_V84_MODE_M4_V84_ADAPTIVE,
            policy=policy,
            mutant_id=mut_id,
            reset_before=True,
        )
        results[mut_name] = (st.final_state_hash != oracle_h)
    return results


def run_full_experiment(
    seed: int = DEFAULT_SEED,
    samples: int = DEFAULT_SAMPLES,
    search_budget: int = SEARCH_BUDGET,
    csv_path: str | None = None,
) -> Dict[str, object]:
    rt = V84Runtime()
    schedules = build_schedules(seed=seed)

    sympy_ok, sympy_backend = verify_sympy_policy_invariance()
    if not sympy_ok:
        raise AssertionError(f"Formal proof failed: {sympy_backend}")

    train_schedules = [s for s in schedules if s.split == "train"]
    search_summary = compare_policy_search_methods(rt, train_schedules, seed=seed, budget=search_budget)
    selected_policy: CachePolicy = search_summary.pop("_selected_policy_obj")  # type: ignore[assignment]

    # Run 4-mutant kill suite on train_hot5_plus_scan_stream (exercises alias, version, WAR, fault)
    mutant_results = run_mutant_kill_suite(rt, schedules[1], selected_policy)
    mutants_killed = sum(1 for v in mutant_results.values() if v)

    rows: List[Dict[str, object]] = []
    oracle_matches = 0
    oracle_total = 0

    for sched in schedules:
        oracle_hash = python_oracle_trace(sched.init_state, sched.mat_bank, sched.steps)

        for mode in ALL_MODES:
            rt.run_trace(
                sched.init_state,
                sched.mat_bank,
                sched.n_mats,
                sched.steps,
                mode=mode,
                policy=selected_policy,
                mutant_id=GNO_V84_MUTANT_NONE,
                reset_before=True,
            )

        mode_medians: Dict[int, float] = {}
        mode_records: Dict[int, Tuple[List[TraceStatsV84], TraceStatsV84]] = {}

        for mode in ALL_MODES:
            sample_stats: List[TraceStatsV84] = []
            for _ in range(samples):
                st = rt.run_trace(
                    sched.init_state,
                    sched.mat_bank,
                    sched.n_mats,
                    sched.steps,
                    mode=mode,
                    policy=selected_policy,
                    mutant_id=GNO_V84_MUTANT_NONE,
                    reset_before=True,
                )
                sample_stats.append(st)

            oracle_total += 1
            if all(st.final_state_hash == oracle_hash for st in sample_stats):
                oracle_matches += 1
            else:
                raise AssertionError(
                    f"Oracle mismatch on {sched.name} / {MODE_NAMES[mode]}: "
                    f"got {sample_stats[0].final_state_hash:#x}, expected {oracle_hash:#x}"
                )

            med_total = statistics.median(st.total_us for st in sample_stats)
            mode_medians[mode] = med_total
            mode_records[mode] = (sample_stats, sample_stats[0])

        m0_us = mode_medians[GNO_V84_MODE_M0_REF_DENSE]
        m1_us = mode_medians[GNO_V84_MODE_M1_V83_LRU_8]

        for mode in ALL_MODES:
            sample_stats, rep = mode_records[mode]
            med_total = statistics.median(st.total_us for st in sample_stats)
            med_plan = statistics.median(st.plan_us for st in sample_stats)
            med_exec = statistics.median(st.exec_us for st in sample_stats)
            total_lookups = rep.cache_hits + rep.cache_misses
            hit_rate = (rep.cache_hits / total_lookups) if total_lookups > 0 else 0.0
            rows.append(
                {
                    "schedule": sched.name,
                    "split": sched.split,
                    "working_set": sched.working_set_size,
                    "dispatches": len(sched.steps),
                    "mode": MODE_NAMES[mode],
                    "median_total_us": round(med_total, 3),
                    "median_plan_us": round(med_plan, 3),
                    "median_exec_us": round(med_exec, 3),
                    "speedup_vs_m0": round(m0_us / med_total, 3) if med_total > 0 else 0.0,
                    "speedup_vs_m1_lru": round(m1_us / med_total, 3) if med_total > 0 else 0.0,
                    "cache_hits": rep.cache_hits,
                    "cache_misses": rep.cache_misses,
                    "cache_hit_rate": round(hit_rate, 4),
                    "cache_evictions": rep.cache_evictions,
                    "scan_mru_evictions": rep.scan_mru_evictions,
                    "version_invalidations": rep.version_invalidations,
                    "rows_written": rep.total_rows_written,
                    "faults": rep.total_faults,
                    "rollbacks": rep.total_rollbacks,
                    "state_hash_hex": f"{rep.final_state_hash:016x}",
                    "oracle_match": True,
                }
            )

    csv_sha256_prefix = ""
    if csv_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        with open(csv_path, "rb") as fh:
            csv_sha256_prefix = hashlib.sha256(fh.read()).hexdigest()[:12]

    return {
        "seed": seed,
        "samples": samples,
        "used_avx512": rt.used_avx512,
        "physical_gpu_ready": False,
        "sympy_ok": sympy_ok,
        "sympy_backend": sympy_backend,
        "oracle_matches": oracle_matches,
        "oracle_total": oracle_total,
        "mutant_results": mutant_results,
        "mutants_killed": mutants_killed,
        "search_comparison": search_summary,
        "csv_sha256_prefix": csv_sha256_prefix,
        "rows": rows,
    }
