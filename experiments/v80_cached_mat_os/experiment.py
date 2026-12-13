"""v8.0 (GNO-OS-V8-CACHED-MAT) 4-workload x 4-mode benchmark, oracle, and 4-mutant kill suite."""

from __future__ import annotations

import csv
import hashlib
import os
import platform
import random
import statistics
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .runtime import (
    GNO_V80_BATCH,
    GNO_V80_DIM,
    GNO_V80_MODE_CACHED_PLAN_16T,
    GNO_V80_MODE_POWER_SKIP_16T,
    GNO_V80_MODE_REF_DENSE_16T,
    GNO_V80_MODE_V79_REPLAN_16T,
    GNO_V80_MUTANT_BAD_POW_EXP,
    GNO_V80_MUTANT_BAD_SIMD_LANE,
    GNO_V80_MUTANT_NONE,
    GNO_V80_MUTANT_SKIP_FAULT_ROLLBACK,
    GNO_V80_MUTANT_STALE_CACHE_KEY,
    MASK64,
    V80Runtime,
    python_oracle_epoch,
    verify_sympy_power_associativity,
)

NUM_STEPS = 8
NUM_TICKS = 16
SAMPLES_PER_CELL = 16
BASE_SEED = 80202612

MODES: List[Tuple[str, int]] = [
    ("M0_ref_dense_16t", GNO_V80_MODE_REF_DENSE_16T),
    ("M1_v79_replan_16t", GNO_V80_MODE_V79_REPLAN_16T),
    ("M2_v80_cached_plan_16t", GNO_V80_MODE_CACHED_PLAN_16T),
    ("M3_v80_power_skip_16t", GNO_V80_MODE_POWER_SKIP_16T),
]


@dataclass
class WorkloadSpec:
    name: str
    split: str
    init_soa: List[int]
    mats: List[int]
    biases: List[int]
    tick_faults: List[int]
    description: str


def _make_identity_mats(num_steps: int) -> List[int]:
    mats = [0] * (num_steps * GNO_V80_DIM * GNO_V80_DIM)
    for s in range(num_steps):
        base = s * GNO_V80_DIM * GNO_V80_DIM
        for r in range(GNO_V80_DIM):
            mats[base + r * GNO_V80_DIM + r] = 1
    return mats


def _make_init_soa(rng: random.Random) -> List[int]:
    return [rng.getrandbits(64) for _ in range(GNO_V80_DIM * GNO_V80_BATCH)]


def build_workloads(seed: int = BASE_SEED) -> List[WorkloadSpec]:
    workloads: List[WorkloadSpec] = []

    # 1. os_sparse_16t_clean: 4 dirty OS state rows, 0 faults (tests full 16-tick power skip)
    rng1 = random.Random(seed + 1)
    mats1 = _make_identity_mats(NUM_STEPS)
    biases1 = [0] * (NUM_STEPS * GNO_V80_DIM)
    dirty1 = (0, 1, 2, 3)
    for s in range(NUM_STEPS):
        base_m = s * GNO_V80_DIM * GNO_V80_DIM
        base_b = s * GNO_V80_DIM
        for r in dirty1:
            mats1[base_m + r * GNO_V80_DIM + r] = (rng1.getrandbits(32) | 1)
            peer = dirty1[(r + 1) % len(dirty1)]
            mats1[base_m + r * GNO_V80_DIM + peer] = rng1.getrandbits(24) | 1
            biases1[base_b + r] = rng1.getrandbits(64)
    workloads.append(
        WorkloadSpec(
            name="os_sparse_16t_clean",
            split="train",
            init_soa=_make_init_soa(rng1),
            mats=mats1,
            biases=biases1,
            tick_faults=[0] * NUM_TICKS,
            description="Sparse 4-row OS state transition over 16 fault-free ticks",
        )
    )

    # 2. os_sparse_16t_faults: 4 dirty OS state rows, faults at ticks 5 and 11
    rng2 = random.Random(seed + 2)
    mats2 = _make_identity_mats(NUM_STEPS)
    biases2 = [0] * (NUM_STEPS * GNO_V80_DIM)
    dirty2 = (4, 5, 6, 7)
    for s in range(NUM_STEPS):
        base_m = s * GNO_V80_DIM * GNO_V80_DIM
        base_b = s * GNO_V80_DIM
        for r in dirty2:
            mats2[base_m + r * GNO_V80_DIM + r] = (rng2.getrandbits(32) | 1)
            peer = dirty2[(dirty2.index(r) + 1) % len(dirty2)]
            mats2[base_m + r * GNO_V80_DIM + peer] = rng2.getrandbits(24) | 1
            biases2[base_b + r] = rng2.getrandbits(64)
    faults2 = [1 if t in (5, 11) else 0 for t in range(NUM_TICKS)]
    workloads.append(
        WorkloadSpec(
            name="os_sparse_16t_faults",
            split="train",
            init_soa=_make_init_soa(rng2),
            mats=mats2,
            biases=biases2,
            tick_faults=faults2,
            description="Sparse 4-row OS transition with 2 fault-rollback ticks (t=5,11)",
        )
    )

    # 3. os_dense_16t_faults: dense 32x32 affine mixing, faults at ticks 4 and 12
    rng3 = random.Random(seed + 3)
    mats3 = [rng3.getrandbits(32) | 1 for _ in range(NUM_STEPS * GNO_V80_DIM * GNO_V80_DIM)]
    biases3 = [rng3.getrandbits(64) for _ in range(NUM_STEPS * GNO_V80_DIM)]
    faults3 = [1 if t in (4, 12) else 0 for t in range(NUM_TICKS)]
    workloads.append(
        WorkloadSpec(
            name="os_dense_16t_faults",
            split="train",
            init_soa=_make_init_soa(rng3),
            mats=mats3,
            biases=biases3,
            tick_faults=faults3,
            description="Dense 32x32 affine mixing over 16 ticks with 2 fault ticks (t=4,12)",
        )
    )

    # 4. holdout_fillin_16t_faults (strictly unseen holdout): sparse shift-mix chain that fills in under powering
    rng4 = random.Random(seed + 404)
    mats4 = _make_identity_mats(NUM_STEPS)
    biases4 = [0] * (NUM_STEPS * GNO_V80_DIM)
    for s in range(NUM_STEPS):
        base_m = s * GNO_V80_DIM * GNO_V80_DIM
        base_b = s * GNO_V80_DIM
        stride = (s + 1)
        for r in range(GNO_V80_DIM):
            mats4[base_m + r * GNO_V80_DIM + r] = (rng4.getrandbits(24) | 1)
            col2 = (r + stride) % GNO_V80_DIM
            mats4[base_m + r * GNO_V80_DIM + col2] = (rng4.getrandbits(20) | 1)
            biases4[base_b + r] = rng4.getrandbits(64)
    faults4 = [1 if t in (3, 7, 13) else 0 for t in range(NUM_TICKS)]
    workloads.append(
        WorkloadSpec(
            name="holdout_fillin_16t_faults",
            split="unseen_holdout",
            init_soa=_make_init_soa(rng4),
            mats=mats4,
            biases=biases4,
            tick_faults=faults4,
            description="Unseen holdout: sparse step chain (64 NNZ/step -> dense fill-in) with 3 faults",
        )
    )

    return workloads


def run_mutant_kill_suite(rt: V80Runtime, workloads: List[WorkloadSpec]) -> Dict[str, bool]:
    wl_clean = workloads[0]
    wl_fault = workloads[1]
    wl_dense = workloads[2]

    results: Dict[str, bool] = {}

    # 1. MUTANT_BAD_POW_EXP: run M3 on clean 16-tick workload
    rt.reset_engine()
    ref1 = rt.run_epoch(
        wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
        NUM_STEPS, NUM_TICKS, wl_clean.tick_faults,
        GNO_V80_MODE_POWER_SKIP_16T, GNO_V80_MUTANT_NONE,
    )
    mut1 = rt.run_epoch(
        wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
        NUM_STEPS, NUM_TICKS, wl_clean.tick_faults,
        GNO_V80_MODE_POWER_SKIP_16T, GNO_V80_MUTANT_BAD_POW_EXP,
    )
    results["MUTANT_BAD_POW_EXP"] = (mut1.state_hash != ref1.state_hash)

    # 2. MUTANT_STALE_CACHE_KEY: warm cache with wl_clean, then run wl_dense with stale cache mutant
    rt.reset_engine()
    ref2 = rt.run_epoch(
        wl_dense.init_soa, wl_dense.mats, wl_dense.biases,
        NUM_STEPS, NUM_TICKS, wl_dense.tick_faults,
        GNO_V80_MODE_CACHED_PLAN_16T, GNO_V80_MUTANT_NONE,
    )
    rt.reset_engine()
    _ = rt.run_epoch(
        wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
        NUM_STEPS, NUM_TICKS, wl_clean.tick_faults,
        GNO_V80_MODE_CACHED_PLAN_16T, GNO_V80_MUTANT_NONE,
    )
    mut2 = rt.run_epoch(
        wl_dense.init_soa, wl_dense.mats, wl_dense.biases,
        NUM_STEPS, NUM_TICKS, wl_dense.tick_faults,
        GNO_V80_MODE_CACHED_PLAN_16T, GNO_V80_MUTANT_STALE_CACHE_KEY,
    )
    results["MUTANT_STALE_CACHE_KEY"] = (mut2.state_hash != ref2.state_hash)

    # 3. MUTANT_SKIP_FAULT_ROLLBACK: run M3 on faulting workload
    rt.reset_engine()
    ref3 = rt.run_epoch(
        wl_fault.init_soa, wl_fault.mats, wl_fault.biases,
        NUM_STEPS, NUM_TICKS, wl_fault.tick_faults,
        GNO_V80_MODE_POWER_SKIP_16T, GNO_V80_MUTANT_NONE,
    )
    mut3 = rt.run_epoch(
        wl_fault.init_soa, wl_fault.mats, wl_fault.biases,
        NUM_STEPS, NUM_TICKS, wl_fault.tick_faults,
        GNO_V80_MODE_POWER_SKIP_16T, GNO_V80_MUTANT_SKIP_FAULT_ROLLBACK,
    )
    results["MUTANT_SKIP_FAULT_ROLLBACK"] = (mut3.state_hash != ref3.state_hash)

    # 4. MUTANT_BAD_SIMD_LANE: run M2 on clean workload
    rt.reset_engine()
    ref4 = rt.run_epoch(
        wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
        NUM_STEPS, NUM_TICKS, wl_clean.tick_faults,
        GNO_V80_MODE_CACHED_PLAN_16T, GNO_V80_MUTANT_NONE,
    )
    mut4 = rt.run_epoch(
        wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
        NUM_STEPS, NUM_TICKS, wl_clean.tick_faults,
        GNO_V80_MODE_CACHED_PLAN_16T, GNO_V80_MUTANT_BAD_SIMD_LANE,
    )
    results["MUTANT_BAD_SIMD_LANE"] = (mut4.state_hash != ref4.state_hash)

    return results


def _toolchain_info() -> Dict[str, str]:
    try:
        gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0].strip()
    except Exception:
        gcc_ver = "unknown"
    return {
        "machine": platform.machine(),
        "python": platform.python_version(),
        "gcc": gcc_ver,
        "physical_gpu_ready": "false",
    }


def run_benchmark(
    samples: int = SAMPLES_PER_CELL,
    csv_out: str | None = None,
) -> Dict[str, object]:
    rt = V80Runtime()
    try:
        sympy_ok, sympy_note = verify_sympy_power_associativity()
        workloads = build_workloads(BASE_SEED)
        mutants = run_mutant_kill_suite(rt, workloads)

        rows: List[Dict[str, object]] = []
        oracle_all_match = True

        for wl in workloads:
            oracle_hash = python_oracle_epoch(
                wl.init_soa, wl.mats, wl.biases, NUM_STEPS, NUM_TICKS, wl.tick_faults
            )
            mode_medians: Dict[str, float] = {}
            wl_rows: List[Dict[str, object]] = []

            for mode_name, mode_id in MODES:
                rt.reset_engine()
                # Cold compile (warmup 1x for M2/M3 to measure steady-state cached epoch,
                # and also record cold-start plans_compiled separately)
                cold_st = rt.run_epoch(
                    wl.init_soa, wl.mats, wl.biases,
                    NUM_STEPS, NUM_TICKS, wl.tick_faults,
                    mode_id, GNO_V80_MUTANT_NONE,
                )
                if cold_st.state_hash != oracle_hash:
                    oracle_all_match = False

                plan_samples: List[float] = []
                exec_samples: List[float] = []
                total_samples: List[float] = []
                last_st = cold_st

                for _ in range(samples):
                    st = rt.run_epoch(
                        wl.init_soa, wl.mats, wl.biases,
                        NUM_STEPS, NUM_TICKS, wl.tick_faults,
                        mode_id, GNO_V80_MUTANT_NONE,
                    )
                    if st.state_hash != oracle_hash:
                        oracle_all_match = False
                    plan_samples.append(st.plan_us)
                    exec_samples.append(st.exec_us)
                    total_samples.append(st.total_us)
                    last_st = st

                med_total = statistics.median(total_samples)
                med_plan = statistics.median(plan_samples)
                med_exec = statistics.median(exec_samples)
                mode_medians[mode_name] = med_total

                wl_rows.append(
                    {
                        "workload": wl.name,
                        "split": wl.split,
                        "mode": mode_name,
                        "samples": samples,
                        "median_plan_us": round(med_plan, 3),
                        "median_exec_us": round(med_exec, 3),
                        "median_total_us": round(med_total, 3),
                        "cold_plans_compiled": cold_st.plans_compiled,
                        "steady_plans_compiled": last_st.plans_compiled,
                        "ckpt_bytes_total": last_st.ckpt_bytes_total,
                        "nnz_exec_total": last_st.nnz_exec_total,
                        "heap_allocs": last_st.heap_allocs,
                        "faults_rolled_back": last_st.faults_rolled_back,
                        "used_avx512": last_st.used_avx512,
                        "oracle_match": (last_st.state_hash == oracle_hash),
                        "state_hash_hex": f"{last_st.state_hash:016x}",
                    }
                )

            m0 = mode_medians["M0_ref_dense_16t"]
            m1 = mode_medians["M1_v79_replan_16t"]
            for r in wl_rows:
                t_us = float(r["median_total_us"])
                r["speedup_vs_m0"] = round(m0 / t_us, 2) if t_us > 0 else 0.0
                r["speedup_vs_m1"] = round(m1 / t_us, 2) if t_us > 0 else 0.0
                rows.append(r)

        if csv_out is None:
            csv_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "measurements_summary-v80.csv")

        fieldnames = list(rows[0].keys())
        with open(csv_out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        with open(csv_out, "rb") as fh:
            csv_sha256 = hashlib.sha256(fh.read()).hexdigest()[:12]

        return {
            "version": "v8.0",
            "codename": "GNO-OS-V8-CACHED-MAT",
            "physical_gpu_ready": False,
            "toolchain": _toolchain_info(),
            "seed": BASE_SEED,
            "samples_per_cell": samples,
            "sympy_verified": sympy_ok,
            "sympy_note": sympy_note,
            "oracle_all_match": oracle_all_match,
            "mutants_killed": mutants,
            "all_mutants_killed": all(mutants.values()),
            "csv_path": csv_out,
            "csv_sha256_prefix": csv_sha256,
            "rows": rows,
        }
    finally:
        rt.close()
