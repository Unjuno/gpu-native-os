"""GPU-Native OS v8.3 (`GNO-V83-PAIR-SOA-HYBRID-MEGAKERNEL`):
Part A: Controlled 3-layout ablation (AoS 24B vs Split-SoA 17B vs Pair-SoA 17B) + prefetching
        across L1/L2 (`medium_464k_dag`), L2/L3 (`heavy_unique_os_65k`), and L3/DRAM (`heavy_unique_os_131k`).
Part B: 20 adversarial 18-op TX/crash-recovery holdouts verified on AoS & Pair-SoA (`S in {1, 2, 4}`) + ASan/UBSan.
Part C: Noise-Robust Memory-Hierarchy Meta-Search (3-repeat median measurements, complete 5-action space,
        RS vs ES vs BO-GP-EI vs UCB1-Bandit) on Disjoint Train vs OOD Holdout (`ood_2k..ood_131k`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import time
from typing import Any, Dict, List, Sequence

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v77.experiment import generate_v77_multi_loop_stream
from experiments.v79.meta_search import (
    run_bayesian_opt_gp_ei,
    run_evolutionary_search,
    run_random_search,
)
from experiments.v81.experiment import (
    _check_oracle,
    generate_unique_os_stream,
    run_ucb1_bandit_policy_search,
)
from experiments.v83.hybrid_codegen import compile_and_run_v83_hybrid


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def select_v83_hybrid_config(n_os: int, x: Sequence[float]) -> str:
    """5-action memory-hierarchy policy routing between AoS (L1) and Pair-SoA + Prefetch (L2/L3/DRAM)."""
    log_ops = math.log10(max(1, n_os))
    t_pair = 2.5 + 2.5 * x[0]       # AoS_S2_PF0 -> pair_S2_PF0
    t_pf4 = t_pair + 1.5 * x[1]     # pair_S2_PF0 -> pair_S2_PF4
    t_pf8 = t_pf4 + 1.5 * x[2]      # pair_S2_PF4 -> pair_S2_PF8 or pair_S4_PF8
    if log_ops < t_pair:
        return "aos_S2_PF0"
    if log_ops < t_pf4:
        return "pair_S2_PF0"
    if log_ops < t_pf8:
        return "pair_S2_PF4"
    return "pair_S4_PF8" if (len(x) > 3 and x[3] >= 0.5) else "pair_S2_PF8"


def _median_run_v83(
    insts: Sequence[Any],
    reg_dim: int,
    layout: str,
    n_shards: int,
    prefetch_dist: int,
    total_kv_cap: int,
    n_warm_trials: int = 15,
    n_repeats: int = 3,
) -> Dict[str, Any]:
    """Compile once and run `n_repeats` processes, taking the median latency to suppress vCPU spikes."""
    return compile_and_run_v83_hybrid(
        insts,
        reg_dim,
        layout=layout,
        n_shards=n_shards,
        prefetch_dist=prefetch_dist,
        total_kv_cap=total_kv_cap,
        enable_undo_elision=True,
        n_warm_trials=n_warm_trials,
        use_asan=False,
        n_proc_repeats=n_repeats,
    )


def run_v83_experiment(out_dir: str | None = None) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    total_checks = 0
    total_mismatches = 0

    def _rec(r: Dict[str, Any], n_ops: int) -> Dict[str, Any]:
        return {
            "warm_min_us": round(r["warm_min_us"], 2),
            "warm_p50_us": round(r["warm_p50_us"], 2),
            "warm_p95_us": round(r["warm_p95_us"], 2),
            "warm_p99_us": round(r["warm_p99_us"], 2),
            "warm_p50_mops": round(n_ops / max(r["warm_p50_us"], 1e-6), 2),
            "mem_kv_kib": round(r["mem_kv_bytes"] / 1024.0, 2),
            "mem_total_kib": round(r["mem_total_bytes"] / 1024.0, 2),
        }

    # =========================================================================
    # Part A1: medium_464k_dag (L1/L2-resident crossover)
    # =========================================================================
    med_insts, med_dim, _ = generate_v77_multi_loop_stream(
        n_os_per_phase=16_384,
        sched_dim=16,
        loop_specs=((32, 1500), (48, 1500), (64, 1500)),
        glue_lens=(7, 9, 11, 5),
        n_phases=2,
        seed=7701,
    )
    med_oracle = eval_v76_flat_vm_oracle(med_insts, med_dim)
    med_results: Dict[str, Any] = {}
    cu_out_path = os.path.join(out_dir, "gno_v83_generated_bench.cu")
    for label, lay, s, pf in (
        ("aos_S2_PF0", "aos", 2, 0),
        ("split_S2_PF0", "swiss16_split", 2, 0),
        ("pair_S2_PF0", "swiss16_pair", 2, 0),
        ("pair_S2_PF4", "swiss16_pair", 2, 4),
    ):
        r = compile_and_run_v83_hybrid(
            med_insts, med_dim, layout=lay, n_shards=s, prefetch_dist=pf,
            total_kv_cap=8192, enable_undo_elision=True, n_warm_trials=21,
            use_asan=False, save_cu_path=(cu_out_path if label == "pair_S2_PF4" else None),
        )
        total_checks += 1
        if not _check_oracle(r, med_oracle):
            total_mismatches += 1
        med_results[label] = _rec(r, len(med_insts))

    # =========================================================================
    # Part A2: heavy_unique_os_65k (L2/L3-bound, 65,536 unique keys)
    # =========================================================================
    heavy65_insts, heavy65_dim = generate_unique_os_stream(n_unique_keys=65_536, reg_dim=16, seed=8101)
    heavy65_oracle = eval_v76_flat_vm_oracle(heavy65_insts, heavy65_dim)
    heavy65_results: Dict[str, Any] = {}
    for label, lay, s, pf in (
        ("aos_S2_PF0", "aos", 2, 0),
        ("aos_S2_PF4", "aos", 2, 4),
        ("split_S2_PF0", "swiss16_split", 2, 0),
        ("split_S2_PF4", "swiss16_split", 2, 4),
        ("pair_S2_PF0", "swiss16_pair", 2, 0),
        ("pair_S2_PF2", "swiss16_pair", 2, 2),
        ("pair_S2_PF4", "swiss16_pair", 2, 4),
        ("pair_S2_PF8", "swiss16_pair", 2, 8),
        ("pair_S4_PF8", "swiss16_pair", 4, 8),
    ):
        r = _median_run_v83(
            heavy65_insts, heavy65_dim, layout=lay, n_shards=s, prefetch_dist=pf,
            total_kv_cap=262_144, n_warm_trials=11, n_repeats=3,
        )
        total_checks += 1
        if not _check_oracle(r, heavy65_oracle):
            total_mismatches += 1
        heavy65_results[label] = _rec(r, len(heavy65_insts))

    # =========================================================================
    # Part A3: heavy_unique_os_131k (L3/DRAM-bound, 131,072 unique keys)
    # =========================================================================
    heavy131_insts, heavy131_dim = generate_unique_os_stream(n_unique_keys=131_072, reg_dim=16, seed=8309)
    heavy131_oracle = eval_v76_flat_vm_oracle(heavy131_insts, heavy131_dim)
    heavy131_results: Dict[str, Any] = {}
    for label, lay, s, pf in (
        ("aos_S2_PF0", "aos", 2, 0),
        ("aos_S2_PF4", "aos", 2, 4),
        ("split_S2_PF4", "swiss16_split", 2, 4),
        ("pair_S2_PF0", "swiss16_pair", 2, 0),
        ("pair_S2_PF4", "swiss16_pair", 2, 4),
        ("pair_S2_PF8", "swiss16_pair", 2, 8),
        ("pair_S4_PF8", "swiss16_pair", 4, 8),
    ):
        r = _median_run_v83(
            heavy131_insts, heavy131_dim, layout=lay, n_shards=s, prefetch_dist=pf,
            total_kv_cap=524_288, n_warm_trials=9, n_repeats=3,
        )
        total_checks += 1
        if not _check_oracle(r, heavy131_oracle):
            total_mismatches += 1
        heavy131_results[label] = _rec(r, len(heavy131_insts))

    # =========================================================================
    # Part B: 20 Adversarial TX/Crash Holdouts on AoS & Pair-SoA + ASan/UBSan
    # =========================================================================
    tx_checks = 0
    tx_mismatches = 0
    for idx in range(20):
        insts, dim = generate_v76_tx_holdout(seed=83000 + idx)
        orc = eval_v76_flat_vm_oracle(insts, dim)
        tx_cfgs = (("aos", 2, 0), ("swiss16_pair", 1, 0), ("swiss16_pair", 4, 4)) if idx < 5 else (("swiss16_pair", 1, 0), ("swiss16_pair", 4, 4))
        for lay, s, pf in tx_cfgs:
            r = compile_and_run_v83_hybrid(
                insts, dim, layout=lay, n_shards=s, prefetch_dist=pf,
                total_kv_cap=2048, enable_undo_elision=True, n_warm_trials=3, use_asan=False,
            )
            tx_checks += 1
            total_checks += 1
            if not _check_oracle(r, orc):
                tx_mismatches += 1
                total_mismatches += 1

    asan_insts, asan_dim = generate_v76_tx_holdout(seed=83999)
    asan_orc = eval_v76_flat_vm_oracle(asan_insts, asan_dim)
    asan_pass = True
    for lay, s, pf in (("aos", 2, 0), ("swiss16_pair", 4, 4)):
        r_a = compile_and_run_v83_hybrid(
            asan_insts, asan_dim, layout=lay, n_shards=s, prefetch_dist=pf,
            total_kv_cap=2048, enable_undo_elision=True, n_warm_trials=3, use_asan=True,
        )
        total_checks += 1
        if not _check_oracle(r_a, asan_orc):
            asan_pass = False
            total_mismatches += 1

    # =========================================================================
    # Part C: Noise-Robust Memory-Hierarchy Meta-Search (Disjoint Train vs OOD)
    # =========================================================================
    actions = (
        ("aos_S2_PF0", "aos", 2, 0),
        ("pair_S2_PF0", "swiss16_pair", 2, 0),
        ("pair_S2_PF4", "swiss16_pair", 2, 4),
        ("pair_S2_PF8", "swiss16_pair", 2, 8),
        ("pair_S4_PF8", "swiss16_pair", 4, 8),
    )

    def _measure_regime(name: str, n_uniq: int, seed: int, kv_cap: int, reuse: Dict[str, Any] | None = None) -> Dict[str, Any]:
        nonlocal total_checks, total_mismatches
        if reuse is not None:
            return {
                "name": name,
                "n_os": n_uniq,
                "times": {k: reuse[k]["warm_p50_us"] for k, _, _, _ in actions},
                "p99s": {k: reuse[k]["warm_p99_us"] for k, _, _, _ in actions},
            }
        insts, dim = generate_unique_os_stream(n_unique_keys=n_uniq, reg_dim=16, seed=seed)
        orc = eval_v76_flat_vm_oracle(insts, dim)
        times: Dict[str, float] = {}
        p99s: Dict[str, float] = {}
        for label, lay, s, pf in actions:
            r = _median_run_v83(
                insts, dim, layout=lay, n_shards=s, prefetch_dist=pf,
                total_kv_cap=kv_cap, n_warm_trials=11, n_repeats=3,
            )
            total_checks += 1
            if not _check_oracle(r, orc):
                total_mismatches += 1
            times[label] = r["warm_p50_us"]
            p99s[label] = r["warm_p99_us"]
        return {"name": name, "n_os": n_uniq, "times": times, "p99s": p99s}

    train_regimes = [
        _measure_regime("train_1k_os", 1024, 8301, 4096),
        _measure_regime("train_8k_os", 8192, 8302, 32_768),
        _measure_regime("train_65k_os", 65_536, 8101, 262_144, reuse=heavy65_results),
    ]
    ood_regimes = [
        _measure_regime("ood_2k_os", 2048, 8311, 8192),
        _measure_regime("ood_16k_os", 16_384, 8312, 65_536),
        _measure_regime("ood_32k_os", 32_768, 8313, 131_072),
        _measure_regime("ood_131k_os", 131_072, 8309, 524_288, reuse=heavy131_results),
    ]

    def eval_policy(x: Sequence[float], regs: List[Dict[str, Any]]) -> float:
        return sum(r["times"][select_v83_hybrid_config(r["n_os"], x)] for r in regs)

    def eval_policy_p99(x: Sequence[float], regs: List[Dict[str, Any]]) -> float:
        return sum(r["p99s"][select_v83_hybrid_config(r["n_os"], x)] for r in regs)

    train_oracle_us = sum(min(r["times"].values()) for r in train_regimes)
    ood_oracle_us = sum(min(r["times"].values()) for r in ood_regimes)
    static_baselines = {
        label: round(sum(r["times"][label] for r in ood_regimes), 2)
        for label, _, _, _ in actions
    }

    search_budget = 24
    seeds = [8300, 8301, 8302, 8303, 8304]
    algo_results: Dict[str, Any] = {}
    train_obj = lambda x: eval_policy(x, train_regimes)

    for algo_name, afn in (
        ("random_search", run_random_search),
        ("evolutionary_es", run_evolutionary_search),
        ("bayesian_gp_ei", run_bayesian_opt_gp_ei),
    ):
        ood_vals, ood_p99_vals = [], []
        best_tr = float("inf")
        best_ch: Dict[str, str] = {}
        for sd in seeds:
            bx, by, _ = afn(train_obj, budget=search_budget, seed=sd)
            ood_vals.append(eval_policy(bx, ood_regimes))
            ood_p99_vals.append(eval_policy_p99(bx, ood_regimes))
            if by < best_tr:
                best_tr = by
                best_ch = {r["name"]: select_v83_hybrid_config(r["n_os"], bx) for r in ood_regimes}
        mean_ood = sum(ood_vals) / len(ood_vals)
        algo_results[algo_name] = {
            "ood_mean_p50_us": round(mean_ood, 2),
            "ood_mean_p99_us": round(sum(ood_p99_vals) / len(ood_p99_vals), 2),
            "ood_regret_pct": round(100.0 * (mean_ood - ood_oracle_us) / max(ood_oracle_us, 1e-6), 2),
            "speedup_vs_static_aos": round(static_baselines["aos_S2_PF0"] / max(mean_ood, 1e-6), 2),
            "best_policy_ood_choices": best_ch,
        }

    ucb_arms = [
        (a, b, c, d, 0.5, 0.5)
        for a in (0.05, 0.45, 0.85)
        for b, c, d in ((0.1, 0.3, 0.2), (0.35, 0.5, 0.8), (0.65, 0.7, 0.2), (0.95, 0.9, 0.8))
    ]
    u_vals, u_p99_vals = [], []
    u_best_tr = float("inf")
    u_best_ch: Dict[str, str] = {}
    for sd in seeds:
        bx, by = run_ucb1_bandit_policy_search(train_obj, ucb_arms, budget=search_budget, seed=sd)
        u_vals.append(eval_policy(bx, ood_regimes))
        u_p99_vals.append(eval_policy_p99(bx, ood_regimes))
        if by < u_best_tr:
            u_best_tr = by
            u_best_ch = {r["name"]: select_v83_hybrid_config(r["n_os"], bx) for r in ood_regimes}
    u_mean_ood = sum(u_vals) / len(u_vals)
    algo_results["ucb1_bandit"] = {
        "ood_mean_p50_us": round(u_mean_ood, 2),
        "ood_mean_p99_us": round(sum(u_p99_vals) / len(u_p99_vals), 2),
        "ood_regret_pct": round(100.0 * (u_mean_ood - ood_oracle_us) / max(ood_oracle_us, 1e-6), 2),
        "speedup_vs_static_aos": round(static_baselines["aos_S2_PF0"] / max(u_mean_ood, 1e-6), 2),
        "best_policy_ood_choices": u_best_ch,
    }

    try:
        gxx_ver = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    except Exception:
        gxx_ver = "unknown"

    summary = {
        "experiment_id": "GNO-V83-PAIR-SOA-HYBRID-MEGAKERNEL",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware_honesty": {
            "execution_domain": "cpu_emulated_x86_64",
            "physical_gpu_ready": False,
            "nvcc_available": False,
            "cpu_model": platform.processor() or "x86_64",
            "os": platform.platform(),
            "compiler": gxx_ver,
        },
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
            "tx_holdout_checks": tx_checks,
            "tx_holdout_mismatches": tx_mismatches,
            "asan_ubsan_pass": asan_pass,
        },
        "part_a1_medium_464k_dag": med_results,
        "part_a2_heavy_unique_os_65k": heavy65_results,
        "part_a3_heavy_unique_os_131k": heavy131_results,
        "part_c_robust_meta_search": {
            "train_oracle_us": round(train_oracle_us, 2),
            "ood_oracle_us": round(ood_oracle_us, 2),
            "static_ood_baselines_us": static_baselines,
            "ood_per_regime_p50_us": {
                r["name"]: {k: round(v, 2) for k, v in r["times"].items()} for r in ood_regimes
            },
            "algorithms": algo_results,
        },
        "artifacts_sha256": {
            "gno_v83_hybrid_megakernel.cuh": _sha256_file(os.path.join(out_dir, "gno_v83_hybrid_megakernel.cuh")),
            "hybrid_codegen.py": _sha256_file(os.path.join(out_dir, "hybrid_codegen.py")),
            "experiment.py": _sha256_file(os.path.join(out_dir, "experiment.py")),
            "Makefile": _sha256_file(os.path.join(out_dir, "Makefile")),
        },
    }
    summary_path = os.path.join(out_dir, "summary-v83.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_v83_experiment()
    print(json.dumps(res, indent=2))
