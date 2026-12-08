"""Experiment runner for GNO-OS-V83-MULTIPROG-LRU:
8-slot zero-allocation LRU multi-program plan cache vs single-slot (v8.2) & direct-mapped (8-slot).
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
import statistics
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .runtime import (
    GNO_V83_LANES,
    GNO_V83_MODE_M0_REF_DENSE,
    GNO_V83_MODE_M1_V82_SINGLE_SLOT,
    GNO_V83_MODE_M2_DIRECT_MAPPED_8,
    GNO_V83_MODE_M3_LRU_8,
    GNO_V83_MUTANT_INPLACE_WAR_HAZARD,
    GNO_V83_MUTANT_NONE,
    GNO_V83_MUTANT_SKIP_FAULT_ROLLBACK,
    GNO_V83_MUTANT_STALE_HANDLE_VERSION,
    GNO_V83_MUTANT_STALE_SLOT_ALIAS,
    GNO_V83_ROWS,
    MASK64,
    MODE_NAMES,
    MUTANT_NAMES,
    DispatchStep,
    TraceStatsV83,
    V83Runtime,
    python_oracle_trace,
    verify_sympy_multiprog_isolation,
)

DEFAULT_SEED = 83202612
DEFAULT_SAMPLES = 16
ALL_MODES = (
    GNO_V83_MODE_M0_REF_DENSE,
    GNO_V83_MODE_M1_V82_SINGLE_SLOT,
    GNO_V83_MODE_M2_DIRECT_MAPPED_8,
    GNO_V83_MODE_M3_LRU_8,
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
    """Generate a 32x32 invertible matrix in GL_32(Z_{2^64}) modifying only `dirty_rows`.

    Odd diagonal + even non-zero off-diagonal => det(M) == 1 (mod 2), preventing 2-adic nilpotency.
    """
    mat = [0] * (GNO_V83_ROWS * GNO_V83_ROWS)
    for r in range(GNO_V83_ROWS):
        mat[r * GNO_V83_ROWS + r] = 1

    dirty_list = list(dirty_rows)
    n_d = len(dirty_list)
    for i, r in enumerate(dirty_list):
        # Odd diagonal entry
        diag = ((rng.getrandbits(63) << 1) | 1) & MASK64
        mat[r * GNO_V83_ROWS + r] = diag
        # Couple to 2 other dirty rows (or all if n_d <= 4) with non-zero even off-diagonals
        if n_d > 1:
            n_links = min(3, n_d - 1)
            for k in range(1, n_links + 1):
                c = dirty_list[(i + k) % n_d]
                even_val = ((rng.getrandbits(62) | 1) << 1) & MASK64
                mat[r * GNO_V83_ROWS + c] = even_val
    return mat


def make_initial_state(rng: random.Random) -> List[int]:
    return [rng.getrandbits(64) for _ in range(GNO_V83_ROWS * GNO_V83_LANES)]


def build_schedules(seed: int = DEFAULT_SEED) -> List[ScheduleSpec]:
    """Build 4 deterministic multi-program OS schedules (2 train + 2 strictly unseen holdout)."""
    rng = random.Random(seed)
    schedules: List[ScheduleSpec] = []

    # 1. train_4prog_round_robin: 4 distinct programs (IDs 1..4), 4 dirty rows each, 16 dispatches
    init1 = make_initial_state(rng)
    mats1: List[int] = []
    for p in range(4):
        drows = list(range(p * 4, p * 4 + 4))
        mats1.extend(make_gl32_dirty_matrix(rng, drows))
    steps1: List[DispatchStep] = []
    for _round in range(4):
        for p in range(4):
            steps1.append(DispatchStep(prog_id=p + 1, prog_version=1, n_ticks=16, fault_mask=0, mat_offset=p))
    schedules.append(
        ScheduleSpec(
            name="train_4prog_round_robin",
            split="train",
            working_set_size=4,
            description="4 programs (IDs 1..4, 4 dirty rows, 16 ticks clean), 16 interleaved dispatches",
            init_state=init1,
            mat_bank=mats1,
            n_mats=4,
            steps=steps1,
        )
    )

    # 2. train_alias_conflict_4prog: 4 programs with strided IDs (1, 9, 17, 25 -> all == 1 mod 8),
    # plus 1 fault in round 2 and 1 version bump on prog_id=9 in round 3.
    init2 = make_initial_state(rng)
    mats2: List[int] = []
    alias_ids = (1, 9, 17, 25)
    for p in range(4):
        drows = list(range(p * 4, p * 4 + 4))
        mats2.extend(make_gl32_dirty_matrix(rng, drows))
    # Matrix offset 4 = upgraded version (v2) of prog_id=9 (rows 4..7)
    mats2.extend(make_gl32_dirty_matrix(rng, list(range(4, 8))))
    steps2: List[DispatchStep] = []
    for rnd in range(4):
        for p in range(4):
            pid = alias_ids[p]
            ver = 2 if (pid == 9 and rnd == 3) else 1
            moff = 4 if (pid == 9 and rnd == 3) else p
            fmask = (1 << 7) if (rnd == 2 and p == 1) else 0
            steps2.append(DispatchStep(prog_id=pid, prog_version=ver, n_ticks=16, fault_mask=fmask, mat_offset=moff))
    schedules.append(
        ScheduleSpec(
            name="train_alias_conflict_4prog",
            split="train",
            working_set_size=4,
            description="4 strided-handle programs (IDs 1,9,17,25 == 1 mod 8) + fault + v2 bump, 16 dispatches",
            init_state=init2,
            mat_bank=mats2,
            n_mats=5,
            steps=steps2,
        )
    )

    # 3. holdout_8prog_mixed_faults (strictly unseen holdout): 8 programs (4 aliasing mod 8 + 4 non-aliasing),
    # mixed dirty counts (4, 8, 32), mixed ticks (16, 24), faults, 24 interleaved dispatches.
    rng_h1 = random.Random(seed ^ 0x5A5A1111)
    init3 = make_initial_state(rng_h1)
    mats3: List[int] = []
    holdout8_ids = (10, 18, 26, 34, 11, 12, 13, 14)
    dirty_profiles = (
        list(range(0, 4)),
        list(range(4, 8)),
        list(range(8, 12)),
        list(range(12, 16)),
        list(range(16, 24)),
        list(range(24, 32)),
        list(range(0, 8)),
        list(range(0, 32)),  # dense program
    )
    for drows in dirty_profiles:
        mats3.extend(make_gl32_dirty_matrix(rng_h1, drows))
    steps3: List[DispatchStep] = []
    for rnd in range(3):
        for p in range(8):
            ticks = 24 if (p % 3 == 0) else 16
            fmask = ((1 << 5) | (1 << 11)) if (rnd == 1 and p in (1, 7)) else 0
            steps3.append(
                DispatchStep(prog_id=holdout8_ids[p], prog_version=1, n_ticks=ticks, fault_mask=fmask, mat_offset=p)
            )
    schedules.append(
        ScheduleSpec(
            name="holdout_8prog_mixed_faults",
            split="holdout",
            working_set_size=8,
            description="8 programs (working set = N_SLOTS, 4 mod-8 aliases, 4/8/32 dirty, faults), 24 dispatches",
            init_state=init3,
            mat_bank=mats3,
            n_mats=8,
            steps=steps3,
        )
    )

    # 4. holdout_12prog_capacity_overflow (strictly unseen holdout, honest boundary test):
    # 12 distinct programs in cyclic round-robin (24 dispatches) -> exceeds 8-slot LRU capacity!
    rng_h2 = random.Random(seed ^ 0xA5A52222)
    init4 = make_initial_state(rng_h2)
    mats4: List[int] = []
    for p in range(12):
        start_r = (p * 2) % 28
        drows = list(range(start_r, start_r + 4))
        mats4.extend(make_gl32_dirty_matrix(rng_h2, drows))
    steps4: List[DispatchStep] = []
    for _rnd in range(2):
        for p in range(12):
            steps4.append(DispatchStep(prog_id=100 + p, prog_version=1, n_ticks=16, fault_mask=0, mat_offset=p))
    schedules.append(
        ScheduleSpec(
            name="holdout_12prog_capacity_overflow",
            split="holdout",
            working_set_size=12,
            description="12 programs cyclic round-robin (working set 12 > 8 slots: capacity thrash test), 24 dispatches",
            init_state=init4,
            mat_bank=mats4,
            n_mats=12,
            steps=steps4,
        )
    )

    return schedules


def run_mutant_kill_suite(rt: V83Runtime, sched: ScheduleSpec) -> Dict[str, bool]:
    """Verify that all 4 fault-injection mutants diverge from the exact Python oracle hash."""
    oracle_h = python_oracle_trace(sched.init_state, sched.mat_bank, sched.steps)
    results: Dict[str, bool] = {}
    for mut_id, mut_name in MUTANT_NAMES.items():
        st = rt.run_trace(
            sched.init_state,
            sched.mat_bank,
            sched.n_mats,
            sched.steps,
            mode=GNO_V83_MODE_M3_LRU_8,
            mutant_id=mut_id,
            reset_before=True,
        )
        results[mut_name] = (st.final_state_hash != oracle_h)
    return results


def run_full_experiment(
    seed: int = DEFAULT_SEED,
    samples: int = DEFAULT_SAMPLES,
    csv_path: str | None = None,
) -> Dict[str, object]:
    rt = V83Runtime()
    schedules = build_schedules(seed=seed)

    sympy_ok, sympy_backend = verify_sympy_multiprog_isolation()
    if not sympy_ok:
        raise AssertionError(f"Formal proof failed: {sympy_backend}")

    # Run 4-mutant kill suite on train_alias_conflict_4prog (which exercises alias, version, WAR, and fault)
    mutant_sched = schedules[1]
    mutant_results = run_mutant_kill_suite(rt, mutant_sched)
    mutants_killed = sum(1 for v in mutant_results.values() if v)

    rows: List[Dict[str, object]] = []
    oracle_matches = 0
    oracle_total = 0

    for sched in schedules:
        oracle_hash = python_oracle_trace(sched.init_state, sched.mat_bank, sched.steps)

        # Warmup once per mode
        for mode in ALL_MODES:
            rt.run_trace(
                sched.init_state,
                sched.mat_bank,
                sched.n_mats,
                sched.steps,
                mode=mode,
                mutant_id=GNO_V83_MUTANT_NONE,
                reset_before=True,
            )

        mode_medians: Dict[int, float] = {}
        mode_records: Dict[int, Tuple[List[TraceStatsV83], TraceStatsV83]] = {}

        for mode in ALL_MODES:
            sample_stats: List[TraceStatsV83] = []
            for _ in range(samples):
                st = rt.run_trace(
                    sched.init_state,
                    sched.mat_bank,
                    sched.n_mats,
                    sched.steps,
                    mode=mode,
                    mutant_id=GNO_V83_MUTANT_NONE,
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

        m0_us = mode_medians[GNO_V83_MODE_M0_REF_DENSE]
        m1_us = mode_medians[GNO_V83_MODE_M1_V82_SINGLE_SLOT]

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
                    "speedup_vs_m1": round(m1_us / med_total, 3) if med_total > 0 else 0.0,
                    "cache_hits": rep.cache_hits,
                    "cache_misses": rep.cache_misses,
                    "cache_hit_rate": round(hit_rate, 4),
                    "cache_evictions": rep.cache_evictions,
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
        "csv_sha256_prefix": csv_sha256_prefix,
        "rows": rows,
    }
