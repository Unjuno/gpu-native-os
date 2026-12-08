"""v8.1 (GNO-OS-V81-POWTABLE-GATE) 6-workload x 5-mode benchmark, tau search, and 4-mutant suite."""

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
    GNO_V81_BATCH,
    GNO_V81_DIM,
    GNO_V81_MODE_REF_DENSE,
    GNO_V81_MODE_V80_CACHED_TICK,
    GNO_V81_MODE_V80_RECOMP_POW,
    GNO_V81_MODE_V81_COST_GATED,
    GNO_V81_MODE_V81_DYADIC_TABLE,
    GNO_V81_MUTANT_BAD_SIMD_LANE,
    GNO_V81_MUTANT_DROP_DYADIC_BIT,
    GNO_V81_MUTANT_NONE,
    GNO_V81_MUTANT_SKIP_FAULT_ROLLBACK,
    GNO_V81_MUTANT_STALE_CACHE_KEY,
    V81Runtime,
    python_oracle_epoch,
    verify_sympy_dyadic_decomposition,
)

NUM_STEPS = 8
SAMPLES_PER_CELL = 16
BASE_SEED = 81202612

MODES: List[Tuple[str, int]] = [
    ("M0_ref_dense", GNO_V81_MODE_REF_DENSE),
    ("M1_v80_cached_tick", GNO_V81_MODE_V80_CACHED_TICK),
    ("M2_v80_recomp_pow", GNO_V81_MODE_V80_RECOMP_POW),
    ("M3_v81_dyadic_table", GNO_V81_MODE_V81_DYADIC_TABLE),
    ("M4_v81_cost_gated", GNO_V81_MODE_V81_COST_GATED),
]


@dataclass
class WorkloadSpecV81:
    name: str
    split: str
    num_ticks: int
    init_soa: List[int]
    mats: List[int]
    biases: List[int]
    tick_faults: List[int]
    description: str


def _make_identity_mats(num_steps: int) -> List[int]:
    mats = [0] * (num_steps * GNO_V81_DIM * GNO_V81_DIM)
    for s in range(num_steps):
        base = s * GNO_V81_DIM * GNO_V81_DIM
        for r in range(GNO_V81_DIM):
            mats[base + r * GNO_V81_DIM + r] = 1
    return mats


def _make_init_soa(rng: random.Random) -> List[int]:
    return [rng.getrandbits(64) for _ in range(GNO_V81_DIM * GNO_V81_BATCH)]


def build_workloads(seed: int = BASE_SEED) -> List[WorkloadSpecV81]:
    workloads: List[WorkloadSpecV81] = []

    # 1. os_sparse_16t_clean (train)
    rng1 = random.Random(seed + 1)
    mats1 = _make_identity_mats(NUM_STEPS)
    biases1 = [0] * (NUM_STEPS * GNO_V81_DIM)
    dirty1 = (0, 1, 2, 3)
    for s in range(NUM_STEPS):
        bm = s * GNO_V81_DIM * GNO_V81_DIM
        bb = s * GNO_V81_DIM
        for r in dirty1:
            mats1[bm + r * GNO_V81_DIM + r] = rng1.getrandbits(32) | 1
            peer = dirty1[(r + 1) % len(dirty1)]
            mats1[bm + r * GNO_V81_DIM + peer] = (rng1.getrandbits(24) << 1) | 2
            biases1[bb + r] = rng1.getrandbits(64)
    workloads.append(
        WorkloadSpecV81(
            name="os_sparse_16t_clean",
            split="train",
            num_ticks=16,
            init_soa=_make_init_soa(rng1),
            mats=mats1,
            biases=biases1,
            tick_faults=[0] * 16,
            description="Sparse 4-row OS state over 16 fault-free ticks (L=16)",
        )
    )

    # 2. os_sparse_16t_faults (train — v8.0 crossover workload!)
    rng2 = random.Random(seed + 2)
    mats2 = _make_identity_mats(NUM_STEPS)
    biases2 = [0] * (NUM_STEPS * GNO_V81_DIM)
    dirty2 = (4, 5, 6, 7)
    for s in range(NUM_STEPS):
        bm = s * GNO_V81_DIM * GNO_V81_DIM
        bb = s * GNO_V81_DIM
        for r in dirty2:
            mats2[bm + r * GNO_V81_DIM + r] = rng2.getrandbits(32) | 1
            peer = dirty2[(dirty2.index(r) + 1) % len(dirty2)]
            mats2[bm + r * GNO_V81_DIM + peer] = (rng2.getrandbits(24) << 1) | 2
            biases2[bb + r] = rng2.getrandbits(64)
    workloads.append(
        WorkloadSpecV81(
            name="os_sparse_16t_faults",
            split="train",
            num_ticks=16,
            init_soa=_make_init_soa(rng2),
            mats=mats2,
            biases=biases2,
            tick_faults=[1 if t in (5, 11) else 0 for t in range(16)],
            description="Sparse 4-row OS transition with faults at t=5,11 (L=5,5,4)",
        )
    )

    # 3. os_dense_16t_faults (train)
    rng3 = random.Random(seed + 3)
    mats3 = [rng3.getrandbits(32) | 1 for _ in range(NUM_STEPS * GNO_V81_DIM * GNO_V81_DIM)]
    biases3 = [rng3.getrandbits(64) for _ in range(NUM_STEPS * GNO_V81_DIM)]
    workloads.append(
        WorkloadSpecV81(
            name="os_dense_16t_faults",
            split="train",
            num_ticks=16,
            init_soa=_make_init_soa(rng3),
            mats=mats3,
            biases=biases3,
            tick_faults=[1 if t in (4, 12) else 0 for t in range(16)],
            description="Dense 32x32 affine mixing over 16 ticks with faults at t=4,12",
        )
    )

    # 4. holdout_fillin_16t_faults (unseen holdout)
    rng4 = random.Random(seed + 404)
    mats4 = _make_identity_mats(NUM_STEPS)
    biases4 = [0] * (NUM_STEPS * GNO_V81_DIM)
    for s in range(NUM_STEPS):
        bm = s * GNO_V81_DIM * GNO_V81_DIM
        bb = s * GNO_V81_DIM
        stride = s + 1
        for r in range(GNO_V81_DIM):
            mats4[bm + r * GNO_V81_DIM + r] = rng4.getrandbits(24) | 1
            col2 = (r + stride) % GNO_V81_DIM
            mats4[bm + r * GNO_V81_DIM + col2] = rng4.getrandbits(20) | 1
            biases4[bb + r] = rng4.getrandbits(64)
    workloads.append(
        WorkloadSpecV81(
            name="holdout_fillin_16t_faults",
            split="unseen_holdout",
            num_ticks=16,
            init_soa=_make_init_soa(rng4),
            mats=mats4,
            biases=biases4,
            tick_faults=[1 if t in (3, 7, 13) else 0 for t in range(16)],
            description="Unseen holdout: sparse shift-mix chain with dense fill-in and 3 faults",
        )
    )

    # 5. holdout_heavy_fault_storm (unseen holdout: 7 faults => L=1,1,1,1,1,1,1,2)
    rng5 = random.Random(seed + 505)
    mats5 = _make_identity_mats(NUM_STEPS)
    biases5 = [0] * (NUM_STEPS * GNO_V81_DIM)
    dirty5 = (8, 9, 10, 11)
    for s in range(NUM_STEPS):
        bm = s * GNO_V81_DIM * GNO_V81_DIM
        bb = s * GNO_V81_DIM
        for r in dirty5:
            mats5[bm + r * GNO_V81_DIM + r] = rng5.getrandbits(32) | 1
            peer = dirty5[(dirty5.index(r) + 1) % len(dirty5)]
            mats5[bm + r * GNO_V81_DIM + peer] = (rng5.getrandbits(24) << 1) | 2
            biases5[bb + r] = rng5.getrandbits(64)
    workloads.append(
        WorkloadSpecV81(
            name="holdout_heavy_fault_storm",
            split="unseen_holdout",
            num_ticks=16,
            init_soa=_make_init_soa(rng5),
            mats=mats5,
            biases=biases5,
            tick_faults=[1 if t in (1, 3, 5, 7, 9, 11, 13) else 0 for t in range(16)],
            description="Unseen holdout: heavy fault storm (7/16 ticks fault, L<=2)",
        )
    )

    # 6. holdout_block_diag_32t (unseen holdout: T=32 ticks, 8x8 block diagonal, faults at t=9,21 => L=9,11,10)
    rng6 = random.Random(seed + 606)
    mats6 = _make_identity_mats(NUM_STEPS)
    biases6 = [0] * (NUM_STEPS * GNO_V81_DIM)
    for s in range(NUM_STEPS):
        bm = s * GNO_V81_DIM * GNO_V81_DIM
        bb = s * GNO_V81_DIM
        for r in range(8):
            mats6[bm + r * GNO_V81_DIM + r] = rng6.getrandbits(28) | 1
            mats6[bm + r * GNO_V81_DIM + ((r + 1) % 8)] = (rng6.getrandbits(20) << 1) | 2
            biases6[bb + r] = rng6.getrandbits(64)
    workloads.append(
        WorkloadSpecV81(
            name="holdout_block_diag_32t",
            split="unseen_holdout",
            num_ticks=32,
            init_soa=_make_init_soa(rng6),
            mats=mats6,
            biases=biases6,
            tick_faults=[1 if t in (9, 21) else 0 for t in range(32)],
            description="Unseen holdout: 32-tick 8x8 block-diagonal OS state with faults at t=9,21 (L=9,11,10)",
        )
    )

    return workloads


def run_mutant_kill_suite(rt: V81Runtime, workloads: List[WorkloadSpecV81]) -> Dict[str, bool]:
    wl_clean = workloads[0]
    wl_fault = workloads[1]
    wl_dense = workloads[2]
    results: Dict[str, bool] = {}

    # 1. MUTANT_DROP_DYADIC_BIT on M3 (L=5,5,4)
    rt.reset_engine()
    ref1 = rt.run_epoch(
        wl_fault.init_soa, wl_fault.mats, wl_fault.biases,
        NUM_STEPS, wl_fault.num_ticks, wl_fault.tick_faults,
        GNO_V81_MODE_V81_DYADIC_TABLE, 1.0, GNO_V81_MUTANT_NONE,
    )
    mut1 = rt.run_epoch(
        wl_fault.init_soa, wl_fault.mats, wl_fault.biases,
        NUM_STEPS, wl_fault.num_ticks, wl_fault.tick_faults,
        GNO_V81_MODE_V81_DYADIC_TABLE, 1.0, GNO_V81_MUTANT_DROP_DYADIC_BIT,
    )
    results["MUTANT_DROP_DYADIC_BIT"] = (mut1.state_hash != ref1.state_hash)

    # 2. MUTANT_STALE_CACHE_KEY: warm cache with wl_clean, run wl_dense with stale cache mutant
    rt.reset_engine()
    ref2 = rt.run_epoch(
        wl_dense.init_soa, wl_dense.mats, wl_dense.biases,
        NUM_STEPS, wl_dense.num_ticks, wl_dense.tick_faults,
        GNO_V81_MODE_V81_COST_GATED, 1.0, GNO_V81_MUTANT_NONE,
    )
    rt.reset_engine()
    _ = rt.run_epoch(
        wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
        NUM_STEPS, wl_clean.num_ticks, wl_clean.tick_faults,
        GNO_V81_MODE_V81_COST_GATED, 1.0, GNO_V81_MUTANT_NONE,
    )
    mut2 = rt.run_epoch(
        wl_dense.init_soa, wl_dense.mats, wl_dense.biases,
        NUM_STEPS, wl_dense.num_ticks, wl_dense.tick_faults,
        GNO_V81_MODE_V81_COST_GATED, 1.0, GNO_V81_MUTANT_STALE_CACHE_KEY,
    )
    results["MUTANT_STALE_CACHE_KEY"] = (mut2.state_hash != ref2.state_hash)

    # 3. MUTANT_SKIP_FAULT_ROLLBACK on M4
    rt.reset_engine()
    ref3 = rt.run_epoch(
        wl_fault.init_soa, wl_fault.mats, wl_fault.biases,
        NUM_STEPS, wl_fault.num_ticks, wl_fault.tick_faults,
        GNO_V81_MODE_V81_COST_GATED, 1.0, GNO_V81_MUTANT_NONE,
    )
    mut3 = rt.run_epoch(
        wl_fault.init_soa, wl_fault.mats, wl_fault.biases,
        NUM_STEPS, wl_fault.num_ticks, wl_fault.tick_faults,
        GNO_V81_MODE_V81_COST_GATED, 1.0, GNO_V81_MUTANT_SKIP_FAULT_ROLLBACK,
    )
    results["MUTANT_SKIP_FAULT_ROLLBACK"] = (mut3.state_hash != ref3.state_hash)

    # 4. MUTANT_BAD_SIMD_LANE on M3
    rt.reset_engine()
    ref4 = rt.run_epoch(
        wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
        NUM_STEPS, wl_clean.num_ticks, wl_clean.tick_faults,
        GNO_V81_MODE_V81_DYADIC_TABLE, 1.0, GNO_V81_MUTANT_NONE,
    )
    mut4 = rt.run_epoch(
        wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
        NUM_STEPS, wl_clean.num_ticks, wl_clean.tick_faults,
        GNO_V81_MODE_V81_DYADIC_TABLE, 1.0, GNO_V81_MUTANT_BAD_SIMD_LANE,
    )
    results["MUTANT_BAD_SIMD_LANE"] = (mut4.state_hash != ref4.state_hash)

    return results


def _eval_tau_on_split(rt: V81Runtime, wls: List[WorkloadSpecV81], tau: float, reps: int = 6) -> float:
    total_med = 0.0
    for wl in wls:
        rt.reset_engine()
        _ = rt.run_epoch(
            wl.init_soa, wl.mats, wl.biases,
            NUM_STEPS, wl.num_ticks, wl.tick_faults,
            GNO_V81_MODE_V81_COST_GATED, tau, GNO_V81_MUTANT_NONE,
        )
        vals = [
            rt.run_epoch(
                wl.init_soa, wl.mats, wl.biases,
                NUM_STEPS, wl.num_ticks, wl.tick_faults,
                GNO_V81_MODE_V81_COST_GATED, tau, GNO_V81_MUTANT_NONE,
            ).total_us
            for _ in range(reps)
        ]
        total_med += statistics.median(vals)
    return total_med


def compare_search_methods(rt: V81Runtime, workloads: List[WorkloadSpecV81], seed: int = BASE_SEED) -> Dict[str, object]:
    """Compare random search vs (1+1)-ES over gate_tau on train split, then evaluate on unseen holdout."""
    train_wls = [w for w in workloads if w.split == "train"]
    holdout_wls = [w for w in workloads if w.split == "unseen_holdout"]
    rng = random.Random(seed + 999)

    # Random search (8 candidates in [0.5, 1.5])
    best_rand_tau, best_rand_train = 1.0, float("inf")
    for _ in range(8):
        cand = round(rng.uniform(0.5, 1.5), 3)
        score = _eval_tau_on_split(rt, train_wls, cand)
        if score < best_rand_train:
            best_rand_tau, best_rand_train = cand, score

    # (1+1)-ES with decaying step sigma (8 evaluations starting from 1.0)
    es_tau = 1.0
    es_train = _eval_tau_on_split(rt, train_wls, es_tau)
    sigma = 0.25
    for _ in range(7):
        cand = max(0.5, min(1.5, round(es_tau + rng.gauss(0.0, sigma), 3)))
        score = _eval_tau_on_split(rt, train_wls, cand)
        if score < es_train:
            es_tau, es_train = cand, score
        sigma *= 0.8

    rand_holdout = _eval_tau_on_split(rt, holdout_wls, best_rand_tau)
    es_holdout = _eval_tau_on_split(rt, holdout_wls, es_tau)
    return {
        "random_search": {
            "best_tau": best_rand_tau,
            "train_sum_us": round(best_rand_train, 3),
            "unseen_holdout_sum_us": round(rand_holdout, 3),
        },
        "evo_1plus1_es": {
            "best_tau": es_tau,
            "train_sum_us": round(es_train, 3),
            "unseen_holdout_sum_us": round(es_holdout, 3),
        },
    }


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
    run_search: bool = True,
) -> Dict[str, object]:
    rt = V81Runtime()
    try:
        sympy_ok, sympy_note = verify_sympy_dyadic_decomposition()
        workloads = build_workloads(BASE_SEED)
        mutants = run_mutant_kill_suite(rt, workloads)
        search_res = compare_search_methods(rt, workloads, BASE_SEED) if run_search else {}

        rows: List[Dict[str, object]] = []
        oracle_all_match = True

        for wl in workloads:
            oracle_hash = python_oracle_epoch(
                wl.init_soa, wl.mats, wl.biases, NUM_STEPS, wl.num_ticks, wl.tick_faults
            )
            mode_medians: Dict[str, float] = {}
            wl_rows: List[Dict[str, object]] = []

            for mode_name, mode_id in MODES:
                rt.reset_engine()
                cold_st = rt.run_epoch(
                    wl.init_soa, wl.mats, wl.biases,
                    NUM_STEPS, wl.num_ticks, wl.tick_faults,
                    mode_id, 1.0, GNO_V81_MUTANT_NONE,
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
                        NUM_STEPS, wl.num_ticks, wl.tick_faults,
                        mode_id, 1.0, GNO_V81_MUTANT_NONE,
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
                        "num_ticks": wl.num_ticks,
                        "mode": mode_name,
                        "samples": samples,
                        "median_plan_us": round(med_plan, 3),
                        "median_exec_us": round(med_exec, 3),
                        "median_total_us": round(med_total, 3),
                        "runtime_matmuls": last_st.runtime_matmuls,
                        "dyadic_segments": last_st.dyadic_segments,
                        "gated_direct_segments": last_st.gated_direct_segments,
                        "ckpt_bytes_total": last_st.ckpt_bytes_total,
                        "nnz_exec_total": last_st.nnz_exec_total,
                        "heap_allocs": last_st.heap_allocs,
                        "faults_rolled_back": last_st.faults_rolled_back,
                        "used_avx512": last_st.used_avx512,
                        "oracle_match": (last_st.state_hash == oracle_hash),
                        "state_hash_hex": f"{last_st.state_hash:016x}",
                    }
                )

            m0 = mode_medians["M0_ref_dense"]
            m1 = mode_medians["M1_v80_cached_tick"]
            m2 = mode_medians["M2_v80_recomp_pow"]
            for r in wl_rows:
                t_us = float(r["median_total_us"])
                r["speedup_vs_m0"] = round(m0 / t_us, 2) if t_us > 0 else 0.0
                r["speedup_vs_m1"] = round(m1 / t_us, 2) if t_us > 0 else 0.0
                r["speedup_vs_m2"] = round(m2 / t_us, 2) if t_us > 0 else 0.0
                rows.append(r)

        if csv_out is None:
            csv_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "measurements_summary-v81.csv")

        fieldnames = list(rows[0].keys())
        with open(csv_out, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        with open(csv_out, "rb") as fh:
            csv_sha256 = hashlib.sha256(fh.read()).hexdigest()[:12]

        return {
            "version": "v8.1",
            "codename": "GNO-OS-V81-POWTABLE-GATE",
            "physical_gpu_ready": False,
            "toolchain": _toolchain_info(),
            "seed": BASE_SEED,
            "samples_per_cell": samples,
            "sympy_verified": sympy_ok,
            "sympy_note": sympy_note,
            "oracle_all_match": oracle_all_match,
            "mutants_killed": mutants,
            "all_mutants_killed": all(mutants.values()),
            "search_comparison": search_res,
            "csv_path": csv_out,
            "csv_sha256_prefix": csv_sha256,
            "rows": rows,
        }
    finally:
        rt.close()
