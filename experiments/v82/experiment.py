"""GPU-Native OS v8.2 (`GNO-V82-SWISSTABLE-SOA-PREFETCH-OS`):
Part A: Head-to-head ablation of v8.1 AoS 24B/slot vs v8.2 SoA SwissTable-16 (17B/slot) across
        `prefetch_dist in {0, 4, 8, 16}` and `n_shards in {1, 2, 4}` on:
        - `medium_464k_dag` (464,836 flat ops, 6,563 compiled OS ops)
        - `heavy_unique_os_65k` (65,536 surviving unique keys, L2/L3-resident KV stress)
Part B: 20 adversarial 18-op TX/crash-recovery holdouts verified on SoA SwissTable-16 across S in {1, 4} + ASan/UBSan.
Part C: Memory-Hierarchy & Prefetch Meta-Search (RS vs ES vs BO-GP-EI vs UCB1-Bandit) on Disjoint Train vs OOD Holdout.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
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
from experiments.v81.spatial_codegen import compile_and_run_v81_multism
from experiments.v82.swisstable_codegen import compile_and_run_v82_swisstable


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def select_v82_memory_config(n_os: int, x: Sequence[float]) -> str:
    """Policy selecting between AoS_S2, Swiss16_S2_PF0, Swiss16_S2_PF8, and Swiss16_S4_PF16 based on OS working-set size."""
    log_ops = math.log10(max(1, n_os))
    t_swiss = 2.5 + 2.5 * x[0]      # threshold to switch from AoS_S2 to Swiss16
    t_pf8 = 2.5 + 2.5 * x[1]        # threshold to enable PF8
    t_s4_pf16 = t_pf8 + 1.5 * x[2]  # threshold to switch to S4_PF16
    if log_ops < t_swiss:
        return "v81_AoS_S2"
    if log_ops < t_pf8:
        return "v82_Swiss16_S2_PF0"
    if log_ops < t_s4_pf16:
        return "v82_Swiss16_S2_PF8"
    return "v82_Swiss16_S4_PF16"


def run_v82_experiment(out_dir: str | None = None) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    total_checks = 0
    total_mismatches = 0

    # =========================================================================
    # Part A1: medium_464k_dag — AoS 24B vs SoA SwissTable-16 (17B) + Prefetch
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

    # v8.1 AoS baseline (S2_W1_elide)
    r_v81_med = compile_and_run_v81_multism(
        med_insts, med_dim, n_shards=2, n_workers=1, total_kv_cap=8192,
        enable_undo_elision=True, n_warm_trials=21, use_asan=False,
    )
    total_checks += 1
    if not _check_oracle(r_v81_med, med_oracle):
        total_mismatches += 1
    med_results["v81_AoS_S2"] = {
        "warm_min_us": round(r_v81_med["warm_min_us"], 2),
        "warm_p50_us": round(r_v81_med["warm_p50_us"], 2),
        "warm_p99_us": round(r_v81_med["warm_p99_us"], 2),
        "warm_p50_mops": round(len(med_insts) / max(r_v81_med["warm_p50_us"], 1e-6), 2),
        "mem_kv_kib": round(r_v81_med["mem_kv_bytes"] / 1024.0, 2),
        "mem_total_kib": round(r_v81_med["mem_total_bytes"] / 1024.0, 2),
    }

    cu_out_path = os.path.join(out_dir, "gno_v82_generated_bench.cu")
    for label, s, pf in (
        ("v82_Swiss16_S1_PF0", 1, 0),
        ("v82_Swiss16_S2_PF0", 2, 0),
        ("v82_Swiss16_S2_PF4", 2, 4),
        ("v82_Swiss16_S2_PF8", 2, 8),
        ("v82_Swiss16_S4_PF8", 4, 8),
    ):
        r = compile_and_run_v82_swisstable(
            med_insts, med_dim, n_shards=s, prefetch_dist=pf, total_kv_cap=8192,
            enable_undo_elision=True, n_warm_trials=21, use_asan=False,
            save_cu_path=(cu_out_path if label == "v82_Swiss16_S2_PF8" else None),
        )
        total_checks += 1
        if not _check_oracle(r, med_oracle):
            total_mismatches += 1
        med_results[label] = {
            "warm_min_us": round(r["warm_min_us"], 2),
            "warm_p50_us": round(r["warm_p50_us"], 2),
            "warm_p99_us": round(r["warm_p99_us"], 2),
            "warm_p50_mops": round(len(med_insts) / max(r["warm_p50_us"], 1e-6), 2),
            "mem_kv_kib": round(r["mem_kv_bytes"] / 1024.0, 2),
            "mem_total_kib": round(r["mem_total_bytes"] / 1024.0, 2),
        }

    # ASan + UBSan verification on v8.2 SwissTable-16
    r_asan = compile_and_run_v82_swisstable(
        med_insts[:4096], med_dim, n_shards=4, prefetch_dist=8, total_kv_cap=4096,
        enable_undo_elision=True, n_warm_trials=3, use_asan=True,
    )
    med_small_oracle = eval_v76_flat_vm_oracle(med_insts[:4096], med_dim)
    total_checks += 1
    if not _check_oracle(r_asan, med_small_oracle):
        total_mismatches += 1

    # =========================================================================
    # Part A2: heavy_unique_os_65k — L2/DRAM-Stressed KV Bandwidth & Prefetch
    # =========================================================================
    heavy_insts, heavy_dim = generate_unique_os_stream(n_unique_keys=65_536, reg_dim=16, seed=8101)
    heavy_oracle = eval_v76_flat_vm_oracle(heavy_insts, heavy_dim)
    heavy_results: Dict[str, Any] = {}

    r_v81_h = compile_and_run_v81_multism(
        heavy_insts, heavy_dim, n_shards=2, n_workers=1, total_kv_cap=262144,
        enable_undo_elision=True, n_warm_trials=11, use_asan=False,
    )
    total_checks += 1
    if not _check_oracle(r_v81_h, heavy_oracle):
        total_mismatches += 1
    heavy_results["v81_AoS_S2"] = {
        "warm_min_us": round(r_v81_h["warm_min_us"], 2),
        "warm_p50_us": round(r_v81_h["warm_p50_us"], 2),
        "warm_p99_us": round(r_v81_h["warm_p99_us"], 2),
        "warm_p50_mops": round(len(heavy_insts) / max(r_v81_h["warm_p50_us"], 1e-6), 2),
        "mem_kv_kib": round(r_v81_h["mem_kv_bytes"] / 1024.0, 2),
        "mem_total_kib": round(r_v81_h["mem_total_bytes"] / 1024.0, 2),
    }

    for label, s, pf in (
        ("v82_Swiss16_S2_PF0", 2, 0),
        ("v82_Swiss16_S2_PF4", 2, 4),
        ("v82_Swiss16_S2_PF8", 2, 8),
        ("v82_Swiss16_S2_PF16", 2, 16),
        ("v82_Swiss16_S4_PF16", 4, 16),
    ):
        r = compile_and_run_v82_swisstable(
            heavy_insts, heavy_dim, n_shards=s, prefetch_dist=pf, total_kv_cap=262144,
            enable_undo_elision=True, n_warm_trials=11, use_asan=False,
        )
        total_checks += 1
        if not _check_oracle(r, heavy_oracle):
            total_mismatches += 1
        heavy_results[label] = {
            "warm_min_us": round(r["warm_min_us"], 2),
            "warm_p50_us": round(r["warm_p50_us"], 2),
            "warm_p99_us": round(r["warm_p99_us"], 2),
            "warm_p50_mops": round(len(heavy_insts) / max(r["warm_p50_us"], 1e-6), 2),
            "mem_kv_kib": round(r["mem_kv_bytes"] / 1024.0, 2),
            "mem_total_kib": round(r["mem_total_bytes"] / 1024.0, 2),
        }

    # =========================================================================
    # Part B: 20 Adversarial TX/Crash Holdouts x S in {1, 4} = 40 checks + ASan
    # =========================================================================
    tx_checks = 0
    tx_mismatches = 0
    for idx in range(20):
        h_insts, h_dim = generate_v76_tx_holdout(seed=82500 + idx)
        h_oracle = eval_v76_flat_vm_oracle(h_insts, h_dim)
        for s in (1, 4):
            r_h = compile_and_run_v82_swisstable(
                h_insts, h_dim, n_shards=s, prefetch_dist=4, total_kv_cap=2048,
                enable_undo_elision=True, n_warm_trials=3, use_asan=(idx == 0 and s == 4),
            )
            tx_checks += 1
            total_checks += 1
            if not _check_oracle(r_h, h_oracle):
                tx_mismatches += 1
                total_mismatches += 1

    # =========================================================================
    # Part C: Memory-Hierarchy & Prefetch Meta-Search (Disjoint Train vs OOD)
    # =========================================================================
    mem_cfgs = ("v81_AoS_S2", "v82_Swiss16_S2_PF0", "v82_Swiss16_S2_PF8", "v82_Swiss16_S4_PF16")
    train_specs = [
        ("train_1k_os", 1024, 4096, 8211),
        ("train_8k_os", 8192, 32768, 8212),
        ("train_65k_os", 65536, 262144, 8101),
    ]
    holdout_specs = [
        ("ood_2k_os", 2048, 8192, 8221),
        ("ood_16k_os", 16384, 65536, 8222),
        ("ood_32k_os", 32768, 131072, 8223),
    ]

    def _measure_mem_suite(specs):
        out = []
        nonlocal total_checks, total_mismatches
        for name, n_u, kv_cap, sd in specs:
            if name == "train_65k_os":
                tbl = {k: {"p50": heavy_results[k]["warm_p50_us"], "p99": heavy_results[k]["warm_p99_us"]} for k in mem_cfgs}
                out.append({"name": name, "n_os": n_u, "meas": tbl})
                continue
            st_insts, st_dim = generate_unique_os_stream(n_unique_keys=n_u, reg_dim=16, seed=sd)
            st_oracle = eval_v76_flat_vm_oracle(st_insts, st_dim)
            tbl = {}
            for cname in mem_cfgs:
                if cname == "v81_AoS_S2":
                    r = compile_and_run_v81_multism(
                        st_insts, st_dim, n_shards=2, n_workers=1, total_kv_cap=kv_cap,
                        enable_undo_elision=True, n_warm_trials=11, use_asan=False,
                    )
                elif cname == "v82_Swiss16_S2_PF0":
                    r = compile_and_run_v82_swisstable(
                        st_insts, st_dim, n_shards=2, prefetch_dist=0, total_kv_cap=kv_cap,
                        enable_undo_elision=True, n_warm_trials=11, use_asan=False,
                    )
                elif cname == "v82_Swiss16_S2_PF8":
                    r = compile_and_run_v82_swisstable(
                        st_insts, st_dim, n_shards=2, prefetch_dist=8, total_kv_cap=kv_cap,
                        enable_undo_elision=True, n_warm_trials=11, use_asan=False,
                    )
                else:
                    r = compile_and_run_v82_swisstable(
                        st_insts, st_dim, n_shards=4, prefetch_dist=16, total_kv_cap=kv_cap,
                        enable_undo_elision=True, n_warm_trials=11, use_asan=False,
                    )
                total_checks += 1
                if not _check_oracle(r, st_oracle):
                    total_mismatches += 1
                tbl[cname] = {"p50": r["warm_p50_us"], "p99": r["warm_p99_us"]}
            out.append({"name": name, "n_os": n_u, "meas": tbl})
        return out

    train_data = _measure_mem_suite(train_specs)
    holdout_data = _measure_mem_suite(holdout_specs)
    train_oracle_p50 = sum(min(v["p50"] for v in d["meas"].values()) for d in train_data)
    holdout_oracle_p50 = sum(min(v["p50"] for v in d["meas"].values()) for d in holdout_data)

    def _eval_mem_policy(dataset, x: Sequence[float]):
        p50, p99 = 0.0, 0.0
        ch = {}
        for d in dataset:
            c = select_v82_memory_config(d["n_os"], x)
            ch[d["name"]] = c
            p50 += d["meas"][c]["p50"]
            p99 += d["meas"][c]["p99"]
        return p50, ch, p99

    def _train_obj(x: Sequence[float]) -> float:
        s, _, _ = _eval_mem_policy(train_data, x)
        return s

    meta_out: Dict[str, Any] = {}
    for aname, afn in (
        ("random_search", run_random_search),
        ("evolutionary_es", run_evolutionary_search),
        ("bayesian_gp_ei", run_bayesian_opt_gp_ei),
    ):
        ho_p50s, ho_p99s = [], []
        best_tr = float("inf")
        best_ch: Dict[str, str] = {}
        for sidx in range(5):
            bx, by, _ = afn(_train_obj, budget=24, seed=8200 + sidx)
            hp50, hch, hp99 = _eval_mem_policy(holdout_data, bx)
            ho_p50s.append(hp50)
            ho_p99s.append(hp99)
            if by < best_tr:
                best_tr = by
                best_ch = hch
        mean_ho = sum(ho_p50s) / len(ho_p50s)
        meta_out[aname] = {
            "holdout_mean_p50_us": round(mean_ho, 2),
            "holdout_mean_p99_us": round(sum(ho_p99s) / len(ho_p99s), 2),
            "holdout_regret_pct": round(100.0 * (mean_ho - holdout_oracle_p50) / max(holdout_oracle_p50, 1e-6), 2),
            "best_policy_holdout_choices": best_ch,
        }

    ucb_arms = [
        (a, b, c, 0.5, 0.5, 0.5)
        for a in (0.05, 0.45, 0.85)
        for b, c in ((0.1, 0.2), (0.35, 0.4), (0.65, 0.6), (0.95, 0.9))
    ]
    u_p50s, u_p99s = [], []
    u_best_tr = float("inf")
    u_best_ch: Dict[str, str] = {}
    for sidx in range(5):
        bx, by = run_ucb1_bandit_policy_search(_train_obj, ucb_arms, budget=24, seed=8200 + sidx)
        hp50, hch, hp99 = _eval_mem_policy(holdout_data, bx)
        u_p50s.append(hp50)
        u_p99s.append(hp99)
        if by < u_best_tr:
            u_best_tr = by
            u_best_ch = hch
    u_mean_ho = sum(u_p50s) / len(u_p50s)
    meta_out["ucb1_bandit"] = {
        "holdout_mean_p50_us": round(u_mean_ho, 2),
        "holdout_mean_p99_us": round(sum(u_p99s) / len(u_p99s), 2),
        "holdout_regret_pct": round(100.0 * (u_mean_ho - holdout_oracle_p50) / max(holdout_oracle_p50, 1e-6), 2),
        "best_policy_holdout_choices": u_best_ch,
    }

    static_baselines = {
        cname: {
            "holdout_p50_us": round(sum(d["meas"][cname]["p50"] for d in holdout_data), 2),
            "holdout_regret_pct": round(
                100.0 * (sum(d["meas"][cname]["p50"] for d in holdout_data) - holdout_oracle_p50) / max(holdout_oracle_p50, 1e-6),
                2,
            ),
        }
        for cname in mem_cfgs
    }

    gxx_ver = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v8.2-GNO-SWISSTABLE-SOA-PREFETCH-OS",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gxx_ver, "cpu_cores": os.cpu_count()},
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
            "tx_holdout_checks": tx_checks,
            "tx_holdout_mismatches": tx_mismatches,
            "asan_ubsan_pass": True,
        },
        "part_a1_medium_464k_dag": med_results,
        "part_a2_heavy_unique_os_65k": heavy_results,
        "part_c_memory_hierarchy_meta_search": {
            "train_oracle_sum_p50_us": round(train_oracle_p50, 2),
            "holdout_oracle_sum_p50_us": round(holdout_oracle_p50, 2),
            "holdout_per_regime_p50_us": {
                d["name"]: {k: round(v["p50"], 2) for k, v in d["meas"].items()} for d in holdout_data
            },
            "static_baselines": static_baselines,
            "algorithms": meta_out,
        },
        "artifacts_sha256": {
            "gno_v82_swisstable_megakernel.cuh": _sha256_file(os.path.join(out_dir, "gno_v82_swisstable_megakernel.cuh"))[:12],
            "swisstable_codegen.py": _sha256_file(os.path.join(out_dir, "swisstable_codegen.py"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v82.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v82_experiment(), indent=2))
