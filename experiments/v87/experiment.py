"""GPU-Native OS v8.7 (`GNO-V87-SKEW-AWARE-SHARD-PARALLEL-OS`):
1. Part A1: Adversarial Shard-0 Skew (`skewed_shard0_65k`, 90% of keys hash to static shard 0),
   Uniform (`uniform_65k`), and Small-Stream Negative Control (`small_stream_2k`) comparing
   static vs 64-vbucket LPT remapping x serial vs persistent 2-thread parallel execution.
2. Part A2: Barrier-Heavy Control (`barrier_heavy_100tx`, 100 real TX pairs -> 201 epochs) vs
   Dead-SNAPSHOT Collapse (`dead_snap_100ep`, 100 dead SNAPSHOTs -> 1 parallel wave).
3. Part B: 80 adversarial 18-op TX/Crash holdouts (`S in {1, 4}` x `remap in {static, lpt64}` x
   `parallel in {False, True}`) + ASan/UBSan (`-Wall -Wextra -Werror`).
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

from experiments.v60.oracle_v60 import MASK64
from experiments.v73.dag_compiler import FlatInst
from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v86.experiment import _gp_ei_select, _oracle_matches
from experiments.v86.runtime import COAL_CHECKPOINT_GATE, COAL_OFF
from experiments.v87.runtime import (
    REMAP_LPT64,
    REMAP_STATIC,
    run_v87_asan_ubsan_check,
    run_v87_skew_parallel,
)


def _splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def _sha256_prefix(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:12]


def gen_adversarial_skewed_shard0_stream(
    n_ops: int = 65536,
    n_unique: int = 12288,
    skew_frac: float = 0.90,
    n_shards: int = 4,
    seed: int = 8701,
) -> List[FlatInst]:
    """Generates keys where `skew_frac` of all keys hash to static shard 0 (`splitmix64(k) & (S-1) == 0`).
    Under static modulo sharding, shard 0 receives ~90% of traffic (`imbalance ~3.6x`) and balloons
    to 4x capacity; under 64-vbucket LPT remapping, those keys spread across 16 vbuckets -> ~1.0x!
    """
    rng = random.Random(seed)
    mask = n_shards - 1
    n_s0 = int(n_unique * skew_frac)
    n_other = n_unique - n_s0
    s0_keys: List[int] = []
    other_keys: List[int] = []
    cand = seed * 100000 + 1
    while len(s0_keys) < n_s0 or len(other_keys) < n_other:
        h = _splitmix64_py(cand)
        if (h & mask) == 0:
            if len(s0_keys) < n_s0:
                s0_keys.append(cand)
        else:
            if len(other_keys) < n_other:
                other_keys.append(cand)
        cand += 1

    all_keys = s0_keys + other_keys
    insts: List[FlatInst] = []
    # Initial inserts of all unique keys so shard capacity stress is real
    for idx, k in enumerate(all_keys):
        insts.append((0, 0, 0, 0, k, (idx * 29 + 3) & 0xFFFFFFFF, 0))
    rem = max(0, n_ops - len(all_keys))
    for i in range(rem):
        if rng.random() < skew_frac:
            k = s0_keys[rng.randrange(len(s0_keys))]
        else:
            k = other_keys[rng.randrange(len(other_keys))]
        insts.append((2, 0, 0, 0, k, (i % 13) + 1, 0))
    return insts


def gen_uniform_stream(n_ops: int = 65536, n_unique: int = 12288, seed: int = 8702) -> List[FlatInst]:
    rng = random.Random(seed)
    keys = [seed * 100000 + i + 1 for i in range(n_unique)]
    insts: List[FlatInst] = []
    for idx, k in enumerate(keys):
        insts.append((0, 0, 0, 0, k, (idx * 17 + 5) & 0xFFFFFFFF, 0))
    for i in range(max(0, n_ops - n_unique)):
        k = keys[rng.randrange(n_unique)]
        insts.append((2, 0, 0, 0, k, (i % 11) + 1, 0))
    return insts


def gen_barrier_heavy_tx_stream(n_tx: int = 100, ops_per_tx: int = 128, seed: int = 8703) -> List[FlatInst]:
    """100 real TX_BEGIN/TX_COMMIT epochs (201 barriers, cannot be elided)."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    for t in range(n_tx):
        insts.append((6, 0, 0, 0, 0, 0, 0))  # TX_BEGIN
        for j in range(ops_per_tx):
            k = (t * 64 + rng.randrange(512)) + 1
            insts.append((2 if (j & 1) else 0, 0, 0, 0, k, j + 1, 0))
        insts.append((7, 0, 0, 0, 0, 0, 0))  # TX_COMMIT
    return insts


def gen_dead_snapshot_stream(n_epochs: int = 100, ops_per_epoch: int = 256, seed: int = 8704) -> List[FlatInst]:
    """100 epochs separated by dead SNAPSHOTs (no trailing CRASH_RECOVER).
    Without coalescing: 101 tiny epochs; with CHECKPOINT_GATE dead-SNAPSHOT elision: 1 parallel wave!
    """
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    for e in range(n_epochs):
        for j in range(ops_per_epoch):
            k = rng.randrange(2048) + 1
            insts.append((2 if (j & 1) else 0, 0, 0, 0, k, (e + j) % 19 + 1, 0))
        insts.append((9, 0, 0, 0, 0, 0, 0))  # SNAPSHOT (dead: no CRASH_RECOVER)
    return insts


def run_part_a1_skew_and_parallel() -> Tuple[Dict[str, Any], int, int]:
    workloads = {
        "skewed_shard0_65k": (gen_adversarial_skewed_shard0_stream(n_ops=65536, n_unique=12288, skew_frac=0.90, n_shards=4, seed=8701), 4096, 65536),
        "uniform_65k": (gen_uniform_stream(n_ops=65536, n_unique=12288, seed=8702), 4096, 65536),
        "small_stream_2k": (gen_uniform_stream(n_ops=2048, n_unique=512, seed=8705), 2048, 16384),
    }
    variants = [
        ("static_serial", REMAP_STATIC, False),
        ("static_parallel_2t", REMAP_STATIC, True),
        ("lpt64_serial", REMAP_LPT64, False),
        ("lpt64_parallel_2t", REMAP_LPT64, True),
    ]
    out: Dict[str, Any] = {}
    checks = 0
    mismatches = 0

    for wname, (insts, icap, mcap) in workloads.items():
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim=16)
        wres: Dict[str, Any] = {"n_insts": len(insts), "variants": {}}
        for vname, rmode, par in variants:
            r = run_v87_skew_parallel(
                insts, reg_dim=16, n_shards=4,
                init_total_cap=icap, max_total_cap=mcap,
                rehash_occ_pct=80, shrink_load_pct=12,
                coal_mode=COAL_OFF, remap_mode=rmode,
                parallel_exec=par, min_par_ops=0,
                n_compile_trials=7, n_exec_trials=15,
            )
            exact = _oracle_matches(r, oracle)
            checks += 1
            if not exact:
                mismatches += 1
            wres["variants"][vname] = {
                "compile_plan_p50_us": round(r["compile_plan_p50_us"], 2),
                "exec_p50_us": round(r["exec_p50_us"], 2),
                "exec_p95_us": round(r["exec_p95_us"], 2),
                "exec_p99_us": round(r["exec_p99_us"], 2),
                "e2e_1shot_p50_us": round(r["e2e_1shot_p50_us"], 2),
                "static_imbalance": r["static_imbalance"],
                "final_imbalance": r["final_imbalance"],
                "remap_triggered": r["remap_triggered"],
                "max_shard_peak_kv_kib": r["max_shard_peak_kv_kib"],
                "total_final_kv_kib": r["total_final_kv_kib"],
                "n_epochs": r["n_epochs"],
                "n_threads_used": r["n_threads_used"],
                "oracle_exact": exact,
            }
        ss = wres["variants"]["static_serial"]["exec_p50_us"]
        sp = wres["variants"]["static_parallel_2t"]["exec_p50_us"]
        lp = wres["variants"]["lpt64_parallel_2t"]["exec_p50_us"]
        wres["lpt_par_vs_static_serial_speedup"] = round(ss / max(1e-6, lp), 3)
        wres["lpt_par_vs_static_par_speedup"] = round(sp / max(1e-6, lp), 3)
        out[wname] = wres
    return out, checks, mismatches


def run_part_a2_barrier_vs_elision() -> Tuple[Dict[str, Any], int, int]:
    checks = 0
    mismatches = 0
    out: Dict[str, Any] = {}

    for wname, insts in [
        ("barrier_heavy_100tx", gen_barrier_heavy_tx_stream(n_tx=100, ops_per_tx=128, seed=8703)),
        ("dead_snap_100ep", gen_dead_snapshot_stream(n_epochs=100, ops_per_epoch=256, seed=8704)),
    ]:
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim=16)
        wres: Dict[str, Any] = {"n_insts": len(insts), "variants": {}}
        for vname, cmode, par in [
            ("coal_off_serial", COAL_OFF, False),
            ("coal_off_parallel_2t", COAL_OFF, True),
            ("checkpoint_gate_parallel_2t", COAL_CHECKPOINT_GATE, True),
        ]:
            r = run_v87_skew_parallel(
                insts, reg_dim=16, n_shards=4,
                init_total_cap=4096, max_total_cap=32768,
                rehash_occ_pct=80, shrink_load_pct=12,
                coal_mode=cmode, remap_mode=REMAP_LPT64,
                parallel_exec=par, min_par_ops=0,
                n_compile_trials=7, n_exec_trials=15,
            )
            exact = _oracle_matches(r, oracle)
            checks += 1
            if not exact:
                mismatches += 1
            wres["variants"][vname] = {
                "compile_plan_p50_us": round(r["compile_plan_p50_us"], 2),
                "exec_p50_us": round(r["exec_p50_us"], 2),
                "exec_p99_us": round(r["exec_p99_us"], 2),
                "n_epochs": r["n_epochs"],
                "snapshots_elided": r["snapshots_elided"],
                "op_reduction_pct": r["op_reduction_pct"],
                "oracle_exact": exact,
            }
        out[wname] = wres
    return out, checks, mismatches


def run_part_b_verification() -> Tuple[Dict[str, Any], int, int]:
    checks = 0
    mismatches = 0
    for idx in range(10):
        prog, rdim = generate_v76_tx_holdout(seed=87000 + idx)
        oracle = eval_v76_flat_vm_oracle(prog, reg_dim=rdim)
        for s in (1, 4):
            for rm in (REMAP_STATIC, REMAP_LPT64):
                for par in (False, True):
                    r = run_v87_skew_parallel(
                        prog, reg_dim=rdim, n_shards=s,
                        init_total_cap=1024, max_total_cap=16384,
                        coal_mode=COAL_CHECKPOINT_GATE, remap_mode=rm,
                        parallel_exec=par, n_compile_trials=1, n_exec_trials=1,
                    )
                    checks += 1
                    if not _oracle_matches(r, oracle):
                        mismatches += 1

    tx_prog, tx_rdim = generate_v76_tx_holdout(seed=87999)
    asan_tx = run_v87_asan_ubsan_check(tx_prog, reg_dim=tx_rdim, n_shards=4, remap_mode=REMAP_LPT64)
    asan_skew = run_v87_asan_ubsan_check(
        gen_adversarial_skewed_shard0_stream(n_ops=4096, n_unique=1024, skew_frac=0.90, n_shards=4, seed=87998),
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
    configs: List[Tuple[int, int, bool]] = []
    for cm in (COAL_OFF, COAL_CHECKPOINT_GATE):
        for rm in (REMAP_STATIC, REMAP_LPT64):
            for par in (False, True):
                configs.append((cm, rm, par))
    features = [(1.0 if cm else 0.0, float(rm), 1.0 if par else 0.0) for (cm, rm, par) in configs]

    train_streams = {
        "train_skewed": (gen_adversarial_skewed_shard0_stream(n_ops=24576, n_unique=4096, skew_frac=0.90, n_shards=4, seed=87101), 4096, 32768),
        "train_uniform": (gen_uniform_stream(n_ops=24576, n_unique=4096, seed=87102), 4096, 32768),
        "train_small": (gen_uniform_stream(n_ops=2048, n_unique=512, seed=87103), 2048, 16384),
        "train_barrier": (gen_barrier_heavy_tx_stream(n_tx=40, ops_per_tx=96, seed=87104), 4096, 16384),
        "train_deadsnap": (gen_dead_snapshot_stream(n_epochs=40, ops_per_epoch=192, seed=87105), 4096, 16384),
    }
    ood_streams = {
        "ood_skewed": (gen_adversarial_skewed_shard0_stream(n_ops=32768, n_unique=6144, skew_frac=0.90, n_shards=4, seed=87201), 4096, 32768),
        "ood_uniform": (gen_uniform_stream(n_ops=32768, n_unique=6144, seed=87202), 4096, 32768),
        "ood_small": (gen_uniform_stream(n_ops=2048, n_unique=512, seed=87203), 2048, 16384),
        "ood_barrier": (gen_barrier_heavy_tx_stream(n_tx=60, ops_per_tx=96, seed=87204), 4096, 16384),
        "ood_deadsnap": (gen_dead_snapshot_stream(n_epochs=60, ops_per_epoch=192, seed=87205), 4096, 16384),
    }

    regimes = [
        ("skewed_x1", "skewed", 1),
        ("skewed_x16", "skewed", 16),
        ("uniform_x16", "uniform", 16),
        ("small_x1", "small", 1),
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
            for (cm, rm, par) in configs:
                r = run_v87_skew_parallel(
                    insts, reg_dim=16, n_shards=4,
                    init_total_cap=icap, max_total_cap=mcap,
                    coal_mode=cm, remap_mode=rm, parallel_exec=par,
                    min_par_ops=0, n_compile_trials=5, n_exec_trials=9,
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

    ood_oracle_total = 0.0
    ood_oracle_choices: Dict[str, Any] = {}
    for rname, skey, n_exec in regimes:
        best_i = min(range(len(configs)), key=lambda i: regime_cost(ood_tbl, "ood", skey, n_exec, i, "p50"))
        best_c = regime_cost(ood_tbl, "ood", skey, n_exec, best_i, "p50")
        ood_oracle_total += best_c
        cm, rm, par = configs[best_i]
        ood_oracle_choices[rname] = {
            "config": f"{'gate' if cm else 'off'}_{'lpt64' if rm else 'static'}_{'par2t' if par else 'ser'}",
            "ood_p50_us": round(best_c, 2),
        }

    static_baselines: Dict[str, float] = {}
    for label, target in [
        ("static_off_static_ser", (COAL_OFF, REMAP_STATIC, False)),
        ("static_gate_static_par2t", (COAL_CHECKPOINT_GATE, REMAP_STATIC, True)),
        ("static_gate_lpt64_par2t", (COAL_CHECKPOINT_GATE, REMAP_LPT64, True)),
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
                            cm, rm, par = configs[p]
                            mut = rng.randrange(3)
                            if mut == 0:
                                cm = COAL_CHECKPOINT_GATE if cm == COAL_OFF else COAL_OFF
                            elif mut == 1:
                                rm = REMAP_LPT64 if rm == REMAP_STATIC else REMAP_STATIC
                            else:
                                par = not par
                            cand = configs.index((cm, rm, par))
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
            "speedup_vs_static_off_ser": round(static_baselines["static_off_static_ser"] / max(1e-6, med_p50), 3),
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

    part_a1, c1, m1 = run_part_a1_skew_and_parallel()
    part_a2, c2, m2 = run_part_a2_barrier_vs_elision()
    part_b, c3, m3 = run_part_b_verification()
    part_c, c4, m4 = run_part_c_meta_search()

    total_checks = c1 + c2 + c3 + c4
    total_mismatches = m1 + m2 + m3 + m4

    summary = {
        "experiment_id": "GNO-V87-SKEW-AWARE-SHARD-PARALLEL-OS",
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
        "part_a1_skew_and_parallel": part_a1,
        "part_a2_barrier_vs_elision": part_a2,
        "part_c_joint_meta_search": part_c,
        "htdcu": {
            "H": "64-virtual-bucket LPT bin-packing (64-byte L1 table) + pre-partitioned per-shard epoch queues eliminates adversarial shard-0 key skew (imbalance ~3.6x -> ~1.0x) and unlocks real multi-core shard-parallel speedup on 2 vCPUs while preserving 0/N bit-exactness across TX/crash/bridge ops.",
            "T": "Evaluated static vs LPT-64 x serial vs 2-thread persistent spin-worker across skewed_shard0_65k, uniform_65k, and small_stream_2k (Part A1); barrier_heavy_100tx vs dead_snap_100ep (Part A2); 80 adversarial 18-op TX/crash holdouts + ASan/UBSan (Part B); and 4 meta-search algorithms over 8 configs on 6 disjoint OOD regimes (Part C).",
            "D": "PASS if 0/N oracle mismatches, ASan/UBSan PASS, skewed_shard0_65k imbalance drops from >3.0x to <1.15x with hot-shard peak RAM reduction >=2x, and lpt64_parallel_2t achieves real speedup on skewed_shard0_65k and uniform_65k.",
            "C": "Small streams (small_stream_2k) and barrier-heavy 100-TX streams exhibit honest thread-sync overhead when parallelized unconditionally; both negative controls are measured and reported.",
            "U": "All timings are CPU-emulated x86_64 on 2 vCPUs (execution_domain=cpu_emulated_x86_64, physical_gpu_ready=false); spin-worker synchronization jitter affects microsecond P99 tails.",
        },
        "artifact_sha256_prefix12": {
            "experiments/v87/gno_v87_skew_parallel_os.cuh": _sha256_prefix(os.path.join(exp_dir, "gno_v87_skew_parallel_os.cuh")),
            "experiments/v87/gno_v87_bridge.cpp": _sha256_prefix(os.path.join(exp_dir, "gno_v87_bridge.cpp")),
            "experiments/v87/runtime.py": _sha256_prefix(os.path.join(exp_dir, "runtime.py")),
            "experiments/v87/experiment.py": _sha256_prefix(os.path.join(exp_dir, "experiment.py")),
            "experiments/v87/Makefile": _sha256_prefix(os.path.join(exp_dir, "Makefile")),
        },
    }

    out_path = os.path.join(exp_dir, "summary-v87.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    summary["artifact_sha256_prefix12"]["experiments/v87/summary-v87.json"] = _sha256_prefix(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "verification": summary["verification"],
        "part_a1": part_a1,
        "part_a2": part_a2,
        "part_c_algos": part_c["algorithms"],
        "part_c_static": part_c["static_baselines_ood_p50_us"],
        "part_c_oracle": part_c["ood_oracle_total_p50_us"],
    }, indent=2))

    if total_mismatches != 0 or not part_b["asan_ubsan_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
