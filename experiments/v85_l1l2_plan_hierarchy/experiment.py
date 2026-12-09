"""Experiment runner for GNO-OS-V85-L1L2-PLAN-HIERARCHY:
L1(8) + L2(32) compact sparse dyadic plan hierarchy vs L1-only(8) and flat L1(32),
with P50/P95/P99 latency, static memory footprint, and random_search vs evo_1plus1_es policy search.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import random
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

from .runtime import (
    GNO_V85_LANES,
    GNO_V85_MODE_M0_REF_DENSE,
    GNO_V85_MODE_M1_V84_L1_ONLY_8,
    GNO_V85_MODE_M2_FLAT_L1_32,
    GNO_V85_MODE_M3_L1_8_L2_32_DIRECT,
    GNO_V85_MODE_M4_L1_8_L2_32_PROMOTE,
    GNO_V85_MUTANT_NONE,
    GNO_V85_ROWS,
    MASK64,
    MODE_NAMES,
    MUTANT_NAMES,
    DispatchStep,
    HierarchyPolicy,
    TraceStatsV85,
    V85Runtime,
    python_oracle_trace,
    verify_sympy_l1l2_equivalence,
)

DEFAULT_SEED = 85202612
DEFAULT_SAMPLES = 12
SEARCH_BUDGET = 16
ALL_MODES = (
    GNO_V85_MODE_M0_REF_DENSE,
    GNO_V85_MODE_M1_V84_L1_ONLY_8,
    GNO_V85_MODE_M2_FLAT_L1_32,
    GNO_V85_MODE_M3_L1_8_L2_32_DIRECT,
    GNO_V85_MODE_M4_L1_8_L2_32_PROMOTE,
)


@dataclass
class ScheduleSpec:
    name: str
    split: str
    working_set_size: int
    description: str
    init_state: List[int]
    mat_bank: List[int]
    n_mats: int
    steps: List[DispatchStep]


def _percentile(values: Sequence[float], pct: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return s[idx]


def make_gl32_dirty_matrix(rng: random.Random, dirty_rows: Sequence[int]) -> List[int]:
    """Generate a 32x32 invertible matrix in GL_32(Z_{2^64}) modifying only `dirty_rows`."""
    mat = [0] * (GNO_V85_ROWS * GNO_V85_ROWS)
    for r in range(GNO_V85_ROWS):
        mat[r * GNO_V85_ROWS + r] = 1
    dirty_list = list(dirty_rows)
    n_d = len(dirty_list)
    for i, r in enumerate(dirty_list):
        mat[r * GNO_V85_ROWS + r] = ((rng.getrandbits(63) << 1) | 1) & MASK64
        if n_d > 1:
            n_links = min(3, n_d - 1)
            for k in range(1, n_links + 1):
                c = dirty_list[(i + k) % n_d]
                mat[r * GNO_V85_ROWS + c] = ((rng.getrandbits(62) | 1) << 1) & MASK64
    return mat


def make_initial_state(rng: random.Random) -> List[int]:
    return [rng.getrandbits(64) for _ in range(GNO_V85_ROWS * GNO_V85_LANES)]


def build_schedules(seed: int = DEFAULT_SEED) -> List[ScheduleSpec]:
    """Build 4 deterministic multi-program OS schedules (2 train + 2 strictly unseen holdout)."""
    rng = random.Random(seed)
    schedules: List[ScheduleSpec] = []

    # Train 1: train_24prog_cyclic_sparse (W=24 > 8, <= 32, 4 dirty rows -> fits compact L2)
    init1 = make_initial_state(rng)
    mats1: List[int] = []
    for p in range(24):
        start_r = (p * 3) % 28
        mats1.extend(make_gl32_dirty_matrix(rng, list(range(start_r, start_r + 4))))
    steps1: List[DispatchStep] = []
    for _rnd in range(2):
        for p in range(24):
            steps1.append(DispatchStep(prog_id=100 + p, prog_version=1, n_ticks=16, fault_mask=0, mat_offset=p))
    schedules.append(
        ScheduleSpec(
            name="train_24prog_cyclic_sparse",
            split="train",
            working_set_size=24,
            description="24 sparse programs (4 dirty rows) cyclic x 2 rounds (W=24 > L1=8, <= L2=32), 48 dispatches",
            init_state=init1,
            mat_bank=mats1,
            n_mats=24,
            steps=steps1,
        )
    )

    # Train 2: train_hot6_plus_20warm_faults (6 hot + 20 warm = W=26, plus 2 faults and 1 L2 version bump)
    init2 = make_initial_state(rng)
    mats2: List[int] = []
    for p in range(26):
        start_r = (p * 5) % 28
        mats2.extend(make_gl32_dirty_matrix(rng, list(range(start_r, start_r + 4))))
    # Matrix offset 26 = upgraded v2 of warm program prog_id=207 (p=7)
    mats2.extend(make_gl32_dirty_matrix(rng, list(range((7 * 5) % 28, ((7 * 5) % 28) + 4))))
    steps2: List[DispatchStep] = []
    # Round 1: warm all 6 hot + 20 warm
    for p in range(6):
        steps2.append(DispatchStep(prog_id=200 + p, prog_version=1, n_ticks=16, fault_mask=0, mat_offset=p))
    for p in range(6, 26):
        steps2.append(DispatchStep(prog_id=200 + p, prog_version=1, n_ticks=16, fault_mask=0, mat_offset=p))
    # Round 2: hot burst (evicts warm from L1 into L2), then warm revisit with fault & v2 bump on p=7
    for p in range(6):
        steps2.append(DispatchStep(prog_id=200 + p, prog_version=1, n_ticks=16, fault_mask=(1 << 4) if p == 1 else 0, mat_offset=p))
    for p in range(6, 26):
        is_v2 = (p == 7)
        steps2.append(
            DispatchStep(
                prog_id=200 + p,
                prog_version=2 if is_v2 else 1,
                n_ticks=16,
                fault_mask=(1 << 9) if p == 12 else 0,
                mat_offset=26 if is_v2 else p,
            )
        )
    schedules.append(
        ScheduleSpec(
            name="train_hot6_plus_20warm_faults",
            split="train",
            working_set_size=26,
            description="6 hot + 20 warm sparse programs (W=26) + 2 faults + L2 version bump, 52 dispatches",
            init_state=init2,
            mat_bank=mats2,
            n_mats=27,
            steps=steps2,
        )
    )

    # Holdout 1 (strictly unseen): holdout_32prog_sparse_burst (W=32 == L2 capacity, mixed 4/6 dirty, 4 faults)
    rng_h1 = random.Random(seed ^ 0x11115555)
    init3 = make_initial_state(rng_h1)
    mats3: List[int] = []
    for p in range(32):
        width = 6 if (p % 4 == 0) else 4
        start_r = (p * 3) % (32 - width)
        mats3.extend(make_gl32_dirty_matrix(rng_h1, list(range(start_r, start_r + width))))
    steps3: List[DispatchStep] = []
    for rnd in range(2):
        for p in range(32):
            fmask = (1 << 7) if (rnd == 1 and p in (3, 11, 19, 27)) else 0
            steps3.append(DispatchStep(prog_id=300 + p, prog_version=1, n_ticks=16, fault_mask=fmask, mat_offset=p))
    schedules.append(
        ScheduleSpec(
            name="holdout_32prog_sparse_burst",
            split="holdout",
            working_set_size=32,
            description="32 sparse programs (W=32 == L2 cap, 4/6 dirty) x 2 rounds + 4 faults, 64 dispatches",
            init_state=init3,
            mat_bank=mats3,
            n_mats=32,
            steps=steps3,
        )
    )

    # Holdout 2 (strictly unseen, honest boundary test): holdout_16prog_dense_overflow
    # 16 DENSE (32-dirty-row) programs -> exceed L2 compact budget (64 nnz/pow), must cleanly bypass L2!
    rng_h2 = random.Random(seed ^ 0x22226666)
    init4 = make_initial_state(rng_h2)
    mats4: List[int] = []
    for _p in range(16):
        mats4.extend(make_gl32_dirty_matrix(rng_h2, list(range(32))))
    steps4: List[DispatchStep] = []
    for _rnd in range(2):
        for p in range(16):
            steps4.append(DispatchStep(prog_id=400 + p, prog_version=1, n_ticks=16, fault_mask=0, mat_offset=p))
    schedules.append(
        ScheduleSpec(
            name="holdout_16prog_dense_overflow",
            split="holdout",
            working_set_size=16,
            description="16 DENSE 32-dirty programs (exceeds L2 64-nnz cap -> honest L2 bypass test), 32 dispatches",
            init_state=init4,
            mat_bank=mats4,
            n_mats=16,
            steps=steps4,
        )
    )

    return schedules


def _eval_policy_on_train(
    rt: V85Runtime,
    train_schedules: Sequence[ScheduleSpec],
    pol: HierarchyPolicy,
) -> Tuple[int, float]:
    total_misses = 0
    total_us = 0.0
    for sched in train_schedules:
        st = rt.run_trace(
            sched.init_state,
            sched.mat_bank,
            sched.n_mats,
            sched.steps,
            mode=GNO_V85_MODE_M4_L1_8_L2_32_PROMOTE,
            policy=pol,
            reset_before=True,
        )
        total_misses += st.full_misses
        total_us += st.total_us
    return total_misses, total_us


def compare_policy_search_methods(
    rt: V85Runtime,
    train_schedules: Sequence[ScheduleSpec],
    seed: int = DEFAULT_SEED,
    budget: int = SEARCH_BUDGET,
) -> Dict[str, object]:
    def rand_pol(r: random.Random) -> HierarchyPolicy:
        return HierarchyPolicy(
            scan_miss_thresh=r.randint(2, 12),
            l2_promote_thresh=r.randint(1, 4),
            l2_use_mru_on_scan=r.randint(0, 1),
        )

    def mut_pol(r: random.Random, p: HierarchyPolicy) -> HierarchyPolicy:
        s, pr, m = p.scan_miss_thresh, p.l2_promote_thresh, p.l2_use_mru_on_scan
        f = r.randint(0, 2)
        if f == 0:
            s = max(2, min(12, s + r.choice([-2, -1, 1, 2])))
        elif f == 1:
            pr = max(1, min(4, pr + r.choice([-1, 1])))
        else:
            m = 1 - m
        return HierarchyPolicy(scan_miss_thresh=s, l2_promote_thresh=pr, l2_use_mru_on_scan=m)

    rng_r = random.Random(seed ^ 0x55550001)
    best_r = rand_pol(rng_r)
    best_r_sc = _eval_policy_on_train(rt, train_schedules, best_r)
    for _ in range(budget - 1):
        c = rand_pol(rng_r)
        sc = _eval_policy_on_train(rt, train_schedules, c)
        if sc < best_r_sc:
            best_r, best_r_sc = c, sc

    rng_e = random.Random(seed ^ 0x55550002)
    cur_e = HierarchyPolicy(scan_miss_thresh=6, l2_promote_thresh=2, l2_use_mru_on_scan=0)
    cur_e_sc = _eval_policy_on_train(rt, train_schedules, cur_e)
    for _ in range(budget - 1):
        c = mut_pol(rng_e, cur_e)
        sc = _eval_policy_on_train(rt, train_schedules, c)
        if sc <= cur_e_sc:
            cur_e, cur_e_sc = c, sc

    winner = "evo_1plus1_es" if cur_e_sc <= best_r_sc else "random_search"
    win_pol = cur_e if cur_e_sc <= best_r_sc else best_r
    return {
        "budget_per_method": budget,
        "random_search": {
            "best_policy": asdict(best_r),
            "train_full_misses": best_r_sc[0],
            "train_total_us": round(best_r_sc[1], 3),
        },
        "evo_1plus1_es": {
            "best_policy": asdict(cur_e),
            "train_full_misses": cur_e_sc[0],
            "train_total_us": round(cur_e_sc[1], 3),
        },
        "winner": winner,
        "selected_policy": asdict(win_pol),
        "_selected_policy_obj": win_pol,
    }


def run_mutant_kill_suite(
    rt: V85Runtime,
    sched: ScheduleSpec,
    policy: HierarchyPolicy,
) -> Dict[str, bool]:
    oracle_h = python_oracle_trace(sched.init_state, sched.mat_bank, sched.steps)
    results: Dict[str, bool] = {}
    for mut_id, mut_name in MUTANT_NAMES.items():
        st = rt.run_trace(
            sched.init_state,
            sched.mat_bank,
            sched.n_mats,
            sched.steps,
            mode=GNO_V85_MODE_M3_L1_8_L2_32_DIRECT,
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
    rt = V85Runtime()
    schedules = build_schedules(seed=seed)

    sympy_ok, sympy_backend = verify_sympy_l1l2_equivalence()
    if not sympy_ok:
        raise AssertionError(f"Formal proof failed: {sympy_backend}")

    train_schedules = [s for s in schedules if s.split == "train"]
    search_summary = compare_policy_search_methods(rt, train_schedules, seed=seed, budget=search_budget)
    selected_policy: HierarchyPolicy = search_summary.pop("_selected_policy_obj")  # type: ignore[assignment]

    # Run 4-mutant kill suite on train_hot6_plus_20warm_faults (exercises L2 hits, L2 version bump, WAR, faults)
    mutant_results = run_mutant_kill_suite(rt, schedules[1], selected_policy)
    mutants_killed = sum(1 for v in mutant_results.values() if v)

    rows: List[Dict[str, object]] = []
    oracle_matches = 0
    oracle_total = 0

    for sched in schedules:
        oracle_hash = python_oracle_trace(sched.init_state, sched.mat_bank, sched.steps)

        for mode in ALL_MODES:
            rt.run_trace(
                sched.init_state, sched.mat_bank, sched.n_mats, sched.steps,
                mode=mode, policy=selected_policy, mutant_id=GNO_V85_MUTANT_NONE, reset_before=True,
            )

        mode_p50: Dict[int, float] = {}
        mode_records: Dict[int, Tuple[List[TraceStatsV85], TraceStatsV85]] = {}

        for mode in ALL_MODES:
            sample_stats: List[TraceStatsV85] = []
            for _ in range(samples):
                st = rt.run_trace(
                    sched.init_state, sched.mat_bank, sched.n_mats, sched.steps,
                    mode=mode, policy=selected_policy, mutant_id=GNO_V85_MUTANT_NONE, reset_before=True,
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

            mode_p50[mode] = _percentile([st.total_us for st in sample_stats], 50.0)
            mode_records[mode] = (sample_stats, sample_stats[0])

        m0_us = mode_p50[GNO_V85_MODE_M0_REF_DENSE]
        m1_us = mode_p50[GNO_V85_MODE_M1_V84_L1_ONLY_8]

        for mode in ALL_MODES:
            sample_stats, rep = mode_records[mode]
            totals = [st.total_us for st in sample_stats]
            p50 = _percentile(totals, 50.0)
            p95 = _percentile(totals, 95.0)
            p99 = _percentile(totals, 99.0)
            plan_p50 = _percentile([st.plan_us for st in sample_stats], 50.0)
            exec_p50 = _percentile([st.exec_us for st in sample_stats], 50.0)
            total_ops = rep.l1_hits + rep.l2_hits + rep.full_misses
            comb_hit_rate = ((rep.l1_hits + rep.l2_hits) / total_ops) if total_ops > 0 else 0.0
            rows.append(
                {
                    "schedule": sched.name,
                    "split": sched.split,
                    "working_set": sched.working_set_size,
                    "dispatches": len(sched.steps),
                    "mode": MODE_NAMES[mode],
                    "cache_kb": rep.cache_footprint_kb,
                    "p50_us": round(p50, 3),
                    "p95_us": round(p95, 3),
                    "p99_us": round(p99, 3),
                    "plan_p50_us": round(plan_p50, 3),
                    "exec_p50_us": round(exec_p50, 3),
                    "speedup_vs_m0": round(m0_us / p50, 3) if p50 > 0 else 0.0,
                    "speedup_vs_m1_l1only": round(m1_us / p50, 3) if p50 > 0 else 0.0,
                    "l1_hits": rep.l1_hits,
                    "l2_hits": rep.l2_hits,
                    "full_misses": rep.full_misses,
                    "combined_hit_rate": round(comb_hit_rate, 4),
                    "l2_promotions": rep.l2_promotions,
                    "l2_dense_bypasses": rep.l2_dense_bypasses,
                    "version_invalidations": rep.version_invalidations,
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
        "cache_kb_by_mode": {MODE_NAMES[m]: round(rt.mode_cache_kb(m), 2) for m in ALL_MODES},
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
