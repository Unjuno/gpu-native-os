"""GPU-Native OS v8.9 (`GNO-V89-ZERO-COPY-HASH-CACHED-PARTITION-OS`):
1. Part A1: Zero-Copy 8-Byte `GnoV89Ref {idx, h32}` vs v8.8 32-Byte Copy vs Honest 0-us-Plan Direct Serial
   across `skewed_shard0_65k`, `uniform_65k`, `mixed_tx_and_bulk_45k`, and large-DRAM stress test
   `large_uniform_262k` (262,144 ops = 10.5 MiB input stream, testing indirect-read spatial locality).
2. Part A2: Repeated-Execution (`x16`) Amortized Throughput — `v88_copy40_par` vs `v89_ref8_stride_par`
   vs `v89_ref8_exact_par` vs `direct_serial` on `skewed_shard0_65k` and `large_uniform_262k`.
3. Part B: 80 adversarial 18-op TX/Crash holdouts + ASan/UBSan (`-Wall -Wextra -Werror`).
4. Part C: Joint E2E Meta-Search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`) across 8 configs on
   6 Disjoint OOD Regimes (`B = 16`, 5 seeds).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from experiments.v73.dag_compiler import FlatInst
from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v86.experiment import _gp_ei_select, _oracle_matches
from experiments.v86.runtime import COAL_CHECKPOINT_GATE, COAL_OFF
from experiments.v87.experiment import (
    gen_adversarial_skewed_shard0_stream,
    gen_barrier_heavy_tx_stream,
    gen_dead_snapshot_stream,
    gen_uniform_stream,
)
from experiments.v87.runtime import REMAP_LPT64
from experiments.v88.experiment import gen_mixed_tx_and_bulk_stream
from experiments.v89.runtime import (
    MODE_DIRECT_SERIAL,
    MODE_REF8_EXACT_PAR,
    MODE_REF8_STRIDE_PAR,
    MODE_V88_COPY40_PAR,
    run_v89_asan_ubsan_check,
    run_v89_zerocopy,
)


def _sha256_prefix(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:12]


def run_part_a1_zerocopy_vs_direct() -> Tuple[Dict[str, Any], int, int]:
    workloads = {
        "skewed_shard0_65k": (gen_adversarial_skewed_shard0_stream(n_ops=65536, n_unique=12288, skew_frac=0.90, n_shards=4, seed=8901), 4096, 65536),
        "uniform_65k": (gen_uniform_stream(n_ops=65536, n_unique=12288, seed=8902), 4096, 65536),
        "mixed_tx_and_bulk_45k": (gen_mixed_tx_and_bulk_stream(n_tx=100, ops_per_tx=128, bulk_ops=16384, seed=8903), 4096, 65536),
        "large_uniform_262k": (gen_uniform_stream(n_ops=262144, n_unique=32768, seed=8904), 16384, 131072),
    }
    variants = [
        ("direct_serial_0plan", MODE_DIRECT_SERIAL),
        ("v88_copy40_1p_par", MODE_V88_COPY40_PAR),
        ("v89_ref8_stride_par", MODE_REF8_STRIDE_PAR),
        ("v89_ref8_exact_par", MODE_REF8_EXACT_PAR),
    ]
    out: Dict[str, Any] = {}
    checks = 0
    mismatches = 0

    for wname, (insts, icap, mcap) in workloads.items():
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim=16)
        wres: Dict[str, Any] = {"n_insts": len(insts), "variants": {}}
        for vname, emode in variants:
            r = run_v89_zerocopy(
                insts, reg_dim=16, n_shards=4,
                init_total_cap=icap, max_total_cap=mcap,
                coal_mode=COAL_OFF, remap_mode=REMAP_LPT64,
                exec_mode=emode, min_par_ops=512,
                n_compile_trials=7, n_exec_trials=11 if len(insts) > 100000 else 15,
            )
            exact = _oracle_matches(r, oracle)
            checks += 1
            if not exact:
                mismatches += 1
            wres["variants"][vname] = {
                "compile_plan_p50_us": round(r["compile_plan_p50_us"], 2),
                "exec_p50_us": round(r["exec_p50_us"], 2),
                "exec_p99_us": round(r["exec_p99_us"], 2),
                "e2e_1shot_p50_us": round(r["e2e_1shot_p50_us"], 2),
                "e2e_x16_p50_us": round(r["compile_plan_p50_us"] + 16.0 * r["exec_p50_us"], 2),
                "plan_scatter_kib": r["plan_scatter_kib"],
                "actual_final_imbalance": r["actual_final_imbalance"],
                "oracle_exact": exact,
            }
        c40_p = wres["variants"]["v88_copy40_1p_par"]["compile_plan_p50_us"]
        r8_p = wres["variants"]["v89_ref8_stride_par"]["compile_plan_p50_us"]
        c40_e2e = wres["variants"]["v88_copy40_1p_par"]["e2e_1shot_p50_us"]
        r8_e2e = wres["variants"]["v89_ref8_stride_par"]["e2e_1shot_p50_us"]
        ds_e2e = wres["variants"]["direct_serial_0plan"]["e2e_1shot_p50_us"]
        ds_x16 = wres["variants"]["direct_serial_0plan"]["e2e_x16_p50_us"]
        r8e_x16 = wres["variants"]["v89_ref8_exact_par"]["e2e_x16_p50_us"]
        wres["plan_speedup_ref8_vs_copy40"] = round(c40_p / max(1e-6, r8_p), 3)
        wres["e2e_1shot_speedup_ref8_vs_copy40"] = round(c40_e2e / max(1e-6, r8_e2e), 3)
        wres["e2e_1shot_speedup_ref8_vs_direct_serial"] = round(ds_e2e / max(1e-6, r8_e2e), 3)
        wres["e2e_x16_speedup_ref8_exact_vs_direct_serial"] = round(ds_x16 / max(1e-6, r8e_x16), 3)
        out[wname] = wres
    return out, checks, mismatches


def run_part_b_verification() -> Tuple[Dict[str, Any], int, int]:
    checks = 0
    mismatches = 0
    for idx in range(10):
        prog, rdim = generate_v76_tx_holdout(seed=89000 + idx)
        oracle = eval_v76_flat_vm_oracle(prog, reg_dim=rdim)
        for s in (1, 4):
            for em in (MODE_V88_COPY40_PAR, MODE_REF8_STRIDE_PAR, MODE_REF8_EXACT_PAR, MODE_DIRECT_SERIAL):
                r = run_v89_zerocopy(
                    prog, reg_dim=rdim, n_shards=s,
                    init_total_cap=1024, max_total_cap=16384,
                    coal_mode=COAL_CHECKPOINT_GATE, remap_mode=REMAP_LPT64,
                    exec_mode=em, min_par_ops=512,
                    n_compile_trials=1, n_exec_trials=1,
                )
                checks += 1
                if not _oracle_matches(r, oracle):
                    mismatches += 1

    tx_prog, tx_rdim = generate_v76_tx_holdout(seed=89999)
    asan_tx = run_v89_asan_ubsan_check(tx_prog, reg_dim=tx_rdim, n_shards=4, remap_mode=REMAP_LPT64)
    asan_skew = run_v89_asan_ubsan_check(
        gen_adversarial_skewed_shard0_stream(n_ops=4096, n_unique=1024, skew_frac=0.90, n_shards=4, seed=89998),
        reg_dim=16, n_shards=4, remap_mode=REMAP_LPT64,
    )
    return {
        "tx_holdout_checks": checks,
        "tx_holdout_mismatches": mismatches,
        "asan_tx_pass": bool(asan_tx["pass"]),
        "asan_skew_pass": bool(asan_skew["pass"]),
        "asan_ubsan_pass": bool(asan_tx["pass"] and asan_skew["pass"]),
    }, checks, mismatches


def run_part_c_meta_search() -> Tuple[Dict[str, Any], int, int]:
    configs: List[Tuple[int, int]] = []
    for cm in (COAL_OFF, COAL_CHECKPOINT_GATE):
        for em in (MODE_DIRECT_SERIAL, MODE_V88_COPY40_PAR, MODE_REF8_STRIDE_PAR, MODE_REF8_EXACT_PAR):
            configs.append((cm, em))
    features = [(1.0 if cm else 0.0, float(em) / 3.0) for (cm, em) in configs]

    train_streams = {
        "train_skewed": (gen_adversarial_skewed_shard0_stream(n_ops=24576, n_unique=4096, skew_frac=0.90, n_shards=4, seed=89101), 4096, 32768),
        "train_uniform": (gen_uniform_stream(n_ops=24576, n_unique=4096, seed=89102), 4096, 32768),
        "train_mixed": (gen_mixed_tx_and_bulk_stream(n_tx=40, ops_per_tx=96, bulk_ops=8192, seed=89103), 4096, 32768),
        "train_barrier": (gen_barrier_heavy_tx_stream(n_tx=40, ops_per_tx=96, seed=89104), 4096, 16384),
        "train_deadsnap": (gen_dead_snapshot_stream(n_epochs=40, ops_per_epoch=192, seed=89105), 4096, 16384),
    }
    ood_streams = {
        "ood_skewed": (gen_adversarial_skewed_shard0_stream(n_ops=32768, n_unique=6144, skew_frac=0.90, n_shards=4, seed=89201), 4096, 32768),
        "ood_uniform": (gen_uniform_stream(n_ops=32768, n_unique=6144, seed=89202), 4096, 32768),
        "ood_mixed": (gen_mixed_tx_and_bulk_stream(n_tx=60, ops_per_tx=96, bulk_ops=12288, seed=89203), 4096, 32768),
        "ood_barrier": (gen_barrier_heavy_tx_stream(n_tx=60, ops_per_tx=96, seed=89204), 4096, 16384),
        "ood_deadsnap": (gen_dead_snapshot_stream(n_epochs=60, ops_per_epoch=192, seed=89205), 4096, 16384),
    }

    regimes = [
        ("skewed_x1", "skewed", 1),
        ("skewed_x16", "skewed", 16),
        ("uniform_x1", "uniform", 1),
        ("mixed_x1", "mixed", 1),
        ("barrier_x1", "barrier", 1),
        ("deadsnap_x16", "deadsnap", 16),
    ]

    checks = 0
    mismatches = 0

    def eval_table(stream_map: Dict[str, Tuple[List[FlatInst], int, int]]) -> Dict[str, List[Dict[str, float]]]:
        nonlocal checks, mismatches
        tbl: Dict[str, List[Dict[str, float]]] = {}
        for sname, (insts, icap, mcap) in stream_map.items():
            oracle = eval_v76_flat_vm_oracle(insts, reg_dim=16)
            rows = []
            for (cm, em) in configs:
                r = run_v89_zerocopy(
                    insts, reg_dim=16, n_shards=4,
                    init_total_cap=icap, max_total_cap=mcap,
                    coal_mode=cm, remap_mode=REMAP_LPT64,
                    exec_mode=em, min_par_ops=512,
                    n_compile_trials=5, n_exec_trials=9,
                )
                checks += 1
                if not _oracle_matches(r, oracle):
                    mismatches += 1
                rows.append({
                    "comp_p50": r["compile_plan_p50_us"],
                    "comp_p99": r["compile_plan_p99_us"],
                    "exec_p50": r["exec_p50_us"],
                    "exec_p99": r["exec_p99_us"],
                })
            tbl[sname] = rows
        return tbl

    train_tbl = eval_table(train_streams)
    ood_tbl = eval_table(ood_streams)

    def regime_cost(tbl: Dict[str, List[Dict[str, float]]], prefix: str, skey: str, n_exec: int, cfg_idx: int, stat: str) -> float:
        row = tbl[f"{prefix}_{skey}"][cfg_idx]
        return row[f"comp_{stat}"] + n_exec * row[f"exec_{stat}"]

    mode_names = {
        MODE_DIRECT_SERIAL: "direct_ser",
        MODE_V88_COPY40_PAR: "copy40_par",
        MODE_REF8_STRIDE_PAR: "ref8_str_par",
        MODE_REF8_EXACT_PAR: "ref8_ex_par",
    }

    ood_oracle_total = 0.0
    ood_oracle_choices: Dict[str, Any] = {}
    for rname, skey, n_exec in regimes:
        best_i = min(range(len(configs)), key=lambda i: regime_cost(ood_tbl, "ood", skey, n_exec, i, "p50"))
        best_c = regime_cost(ood_tbl, "ood", skey, n_exec, best_i, "p50")
        ood_oracle_total += best_c
        cm, em = configs[best_i]
        ood_oracle_choices[rname] = {
            "config": f"{'gate' if cm else 'off'}_{mode_names[em]}",
            "ood_p50_us": round(best_c, 2),
        }

    static_baselines: Dict[str, float] = {}
    for label, target in [
        ("static_off_direct_ser", (COAL_OFF, MODE_DIRECT_SERIAL)),
        ("static_gate_copy40_par", (COAL_CHECKPOINT_GATE, MODE_V88_COPY40_PAR)),
        ("static_gate_ref8_ex_par", (COAL_CHECKPOINT_GATE, MODE_REF8_EXACT_PAR)),
    ]:
        ci = configs.index(target)
        static_baselines[label] = round(
            sum(regime_cost(ood_tbl, "ood", skey, n_exec, ci, "p50") for _, skey, n_exec in regimes), 2
        )

    budget = 16
    seeds = [101, 202, 303, 404, 505]
    algos = ["random_search", "evolutionary_es", "bayesian_gp_ei", "ucb1_bandit"]
    algo_results: Dict[str, Any] = {}

    for algo in algos:
        seed_p50s = []
        seed_p99s = []
        for sd in seeds:
            rng = random.Random(sd)
            tot_p50 = 0.0
            tot_p99 = 0.0
            for _, skey, n_exec in regimes:
                if algo == "random_search":
                    picks = [rng.randrange(len(configs)) for _ in range(budget)]
                    best_i = min(picks, key=lambda i: regime_cost(train_tbl, "train", skey, n_exec, i, "p50"))
                elif algo == "evolutionary_es":
                    pop = [rng.randrange(len(configs)) for _ in range(4)]
                    evaluated = list(pop)
                    for _ in range(3):
                        pop.sort(key=lambda i: regime_cost(train_tbl, "train", skey, n_exec, i, "p50"))
                        elites = pop[:2]
                        new_pop = list(elites)
                        while len(new_pop) < 4:
                            p = rng.choice(elites)
                            cm, em = configs[p]
                            if rng.randrange(2) == 0:
                                cm = COAL_CHECKPOINT_GATE if cm == COAL_OFF else COAL_OFF
                            else:
                                em = rng.choice([MODE_DIRECT_SERIAL, MODE_V88_COPY40_PAR, MODE_REF8_STRIDE_PAR, MODE_REF8_EXACT_PAR])
                            cand = configs.index((cm, em))
                            new_pop.append(cand)
                            evaluated.append(cand)
                        pop = new_pop
                    best_i = min(evaluated, key=lambda i: regime_cost(train_tbl, "train", skey, n_exec, i, "p50"))
                elif algo == "bayesian_gp_ei":
                    init_idxs = rng.sample(range(len(configs)), 3)
                    ev = [(i, regime_cost(train_tbl, "train", skey, n_exec, i, "p50")) for i in init_idxs]
                    for _ in range(budget - len(ev)):
                        nxt = _gp_ei_select(ev, features, rng)
                        ev.append((nxt, regime_cost(train_tbl, "train", skey, n_exec, nxt, "p50")))
                    best_i = min(ev, key=lambda t: t[1])[0]
                else:
                    counts = [0] * len(configs)
                    sums = [0.0] * len(configs)
                    order = list(range(len(configs)))
                    rng.shuffle(order)
                    for step in range(budget):
                        if step < len(configs):
                            arm = order[step]
                        else:
                            scale = max(1.0, min(sums[i] / counts[i] for i in range(len(configs)) if counts[i] > 0))
                            arm = max(
                                range(len(configs)),
                                key=lambda i: -(sums[i] / counts[i]) / scale + 0.35 * math.sqrt(math.log(step + 1) / counts[i]),
                            )
                        c = regime_cost(train_tbl, "train", skey, n_exec, arm, "p50")
                        counts[arm] += 1
                        sums[arm] += c
                    best_i = min(range(len(configs)), key=lambda i: sums[i] / max(1, counts[i]))

                tot_p50 += regime_cost(ood_tbl, "ood", skey, n_exec, best_i, "p50")
                tot_p99 += regime_cost(ood_tbl, "ood", skey, n_exec, best_i, "p99")
            seed_p50s.append(tot_p50)
            seed_p99s.append(tot_p99)
        med_p50 = statistics.median(seed_p50s)
        med_p99 = statistics.median(seed_p99s)
        regret_pct = 100.0 * (med_p50 - ood_oracle_total) / max(1e-6, ood_oracle_total)
        algo_results[algo] = {
            "ood_p50_us": round(med_p50, 2),
            "ood_p99_us": round(med_p99, 2),
            "ood_regret_pct": round(regret_pct, 2),
            "speedup_vs_static_direct_ser": round(static_baselines["static_off_direct_ser"] / max(1e-6, med_p50), 3),
            "per_seed_ood_p50_us": [round(x, 2) for x in seed_p50s],
        }

    return {
        "n_configs": len(configs),
        "budget": budget,
        "seeds": seeds,
        "ood_oracle_total_p50_us": round(ood_oracle_total, 2),
        "ood_oracle_choices": ood_oracle_choices,
        "static_baselines_ood_p50_us": static_baselines,
        "algorithms": algo_results,
    }, checks, mismatches


def main() -> None:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    gxx_ver = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]

    part_a1, c1, m1 = run_part_a1_zerocopy_vs_direct()
    part_b, c2, m2 = run_part_b_verification()
    part_c, c3, m3 = run_part_c_meta_search()

    total_checks = c1 + c2 + c3
    total_mismatches = m1 + m2 + m3

    summary = {
        "experiment_id": "GNO-V89-ZERO-COPY-HASH-CACHED-PARTITION-OS",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "platform": platform.platform(),
            "compiler": gxx_ver,
            "python": sys.version.split()[0],
            "cpu_cores": os.cpu_count(),
            "execution_domain": "cpu_emulated_x86_64",
            "physical_gpu_ready": False,
            "notes": "NO_NVCC, NO_Z3; 2-vCPU container; physical SM80/SM90 measurements require NVIDIA GPU via `make sm80` / `make sm90`.",
        },
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
            **part_b,
        },
        "part_a1_zerocopy_vs_direct": part_a1,
        "part_c_joint_meta_search": part_c,
        "htdcu": {
            "H": "Replacing 32-byte per-shard instruction copies with 8-byte zero-copy `GnoV89Ref {idx, h32}` (4x lower scatter write bandwidth + zero splitmix64 calls during lookup/prefetch) slashes planning latency and accelerates both 1-shot and x16 execution, while testing honestly against 0-us-plan `direct_serial` and 262k-op DRAM stress.",
            "T": "Evaluated direct_serial vs v88_copy40 vs v89_ref8_stride vs v89_ref8_exact on skewed_shard0_65k, uniform_65k, mixed_tx_and_bulk_45k, and large_uniform_262k (Part A1); 80 TX/crash holdouts + ASan/UBSan (Part B); and 4 meta-search algorithms over 8 configs on 6 disjoint OOD regimes (Part C).",
            "D": "PASS if 0/N oracle mismatches, ASan/UBSan PASS, plan_scatter_kib drops by 4.0x vs copy40, and honest 1-shot vs x16 crossover against direct_serial is measured without spin.",
            "C": "On 1-shot streams, 0-us-plan direct_serial has zero scatter cost; if direct_serial beats partitioned parallel on 1-shot, report that crossover honestly and let meta-search select direct_serial for 1-shot and ref8_exact_par for repeated execution.",
            "U": "Measured on 2 vCPUs (execution_domain=cpu_emulated_x86_64, physical_gpu_ready=false); indirect reads into `base_ops` may behave differently under GPU warp coalescing on real SM80/SM90 silicon.",
        },
        "artifact_sha256_prefix12": {
            "experiments/v89/gno_v89_zerocopy_os.cuh": _sha256_prefix(os.path.join(exp_dir, "gno_v89_zerocopy_os.cuh")),
            "experiments/v89/gno_v89_bridge.cpp": _sha256_prefix(os.path.join(exp_dir, "gno_v89_bridge.cpp")),
            "experiments/v89/runtime.py": _sha256_prefix(os.path.join(exp_dir, "runtime.py")),
            "experiments/v89/experiment.py": _sha256_prefix(os.path.join(exp_dir, "experiment.py")),
            "experiments/v89/Makefile": _sha256_prefix(os.path.join(exp_dir, "Makefile")),
        },
    }

    out_path = os.path.join(exp_dir, "summary-v89.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    summary["artifact_sha256_prefix12"]["experiments/v89/summary-v89.json"] = _sha256_prefix(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "verification": summary["verification"],
        "part_a1": part_a1,
        "part_c_algos": part_c["algorithms"],
        "part_c_static": part_c["static_baselines_ood_p50_us"],
        "part_c_oracle": part_c["ood_oracle_total_p50_us"],
        "part_c_choices": part_c["ood_oracle_choices"],
    }, indent=2))

    if total_mismatches != 0 or not part_b["asan_ubsan_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
