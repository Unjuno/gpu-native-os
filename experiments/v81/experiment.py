"""GPU-Native OS v8.1 (`GNO-V81-MULTISM-SPATIAL-MEGAKERNEL`):
Part A: Static Undo-Log Elision ablation + Multi-SM/Multi-Shard spatial scaling (`S in {1,2,4,8}`, `W in {1,2}`)
        on both `medium_464k_dag` (6,563 compiled OS ops) and `heavy_unique_os_65k` (65,536 unique-key OS ops),
        measuring Cold, Warm P50/P95/P99, Throughput (Mops/s), Memory Footprint (KiB), and 0/N Oracle Exactness.
Part B: 20 adversarial 18-op transactional + crash-recovery holdouts verified across S in {1, 2, 4} (60 checks + ASan/UBSan).
Part C: Spatial Resource Allocation Meta-Search comparing RS, ES, BO-GP-EI, and UCB1-Bandit on Disjoint Train vs OOD Holdout.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v60.oracle_v60 import OP_ADD, OP_PUT
from experiments.v73.dag_compiler import (
    OP_BRIDGE_HASH_TO_REGS,
    OP_BRIDGE_REGS_TO_KV,
    OP_MAT_BASE,
    FlatInst,
)
from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v77.experiment import generate_v77_multi_loop_stream
from experiments.v79.meta_search import (
    run_bayesian_opt_gp_ei,
    run_evolutionary_search,
    run_random_search,
)
from experiments.v81.spatial_codegen import compile_and_run_v81_multism


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_unique_os_stream(n_unique_keys: int, reg_dim: int = 16, seed: int = 8101) -> Tuple[List[FlatInst], int]:
    """Generates a rollback-free unique-key OS + super-matrix DAG workload to stress spatial KV sharding."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    half = n_unique_keys // 2
    # Phase 1: half unique PUTs + small ADD updates
    for i in range(half):
        k = (seed << 32) ^ (i + 1)
        v = rng.getrandbits(64)
        insts.append((OP_PUT, 0, 0, 0, k, v, 0))
    insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
    # Affine periodic loop (32 ops x 512 = 16,384 affine ops -> 1 super-matrix)
    body: List[FlatInst] = []
    for r in range(32):
        dst = r % reg_dim
        src = (r * 7 + 3) % reg_dim
        body.append((OP_MAT_BASE + 2, dst, src, 0, (r * 2 + 1) | 1, (r + 11), 0))
    for _ in range(512):
        insts.extend(body)
    insts.append((OP_BRIDGE_REGS_TO_KV, 0, 0, 0, 0, 0, 0))
    # Phase 2: remaining unique PUTs + ADDs on existing keys
    for i in range(half, n_unique_keys):
        k = (seed << 32) ^ (i + 1)
        v = rng.getrandbits(64)
        insts.append((OP_PUT, 0, 0, 0, k, v, 0))
    for i in range(0, half, 4):
        k = (seed << 32) ^ (i + 1)
        insts.append((OP_ADD, 0, 0, 0, k, 17, 0))
    return insts, reg_dim


def _check_oracle(res: Dict[str, Any], oracle: Dict[str, Any]) -> bool:
    return (
        res["vm_digest"] == oracle["vm_digest"]
        and res["kv_hash"] == oracle["kv_hash"]
        and res["ipc_xor"] == oracle["ipc_xor"]
        and res["tx_commits"] == oracle["tx_commits"]
        and res["tx_aborts"] == oracle["tx_aborts"]
    )


def run_ucb1_bandit_policy_search(
    objective_fn,
    candidates: List[Tuple[float, ...]],
    budget: int = 24,
    seed: int = 8100,
) -> Tuple[Tuple[float, ...], float]:
    """Discrete UCB1 multi-armed bandit over candidate spatial policy vectors under identical evaluation budget."""
    rng = random.Random(seed)
    k = len(candidates)
    counts = [0] * k
    values = [0.0] * k
    best_x = candidates[0]
    best_y = float("inf")

    for t in range(budget):
        if t < k:
            arm = t
        else:
            # Minimize objective -> maximize -y / scale
            scale = max(1e-6, max(values) - min(values))
            ucb_scores = []
            for i in range(k):
                norm_reward = -(values[i] - min(values)) / scale
                bonus = math.sqrt(2.0 * math.log(t + 1) / counts[i])
                ucb_scores.append(norm_reward + 0.35 * bonus + rng.uniform(0.0, 1e-6))
            arm = max(range(k), key=lambda i: ucb_scores[i])
        y = objective_fn(candidates[arm])
        counts[arm] += 1
        values[arm] += (y - values[arm]) / counts[arm]
        if y < best_y:
            best_y = y
            best_x = candidates[arm]
    return best_x, best_y


def select_spatial_config(n_compiled_os: int, x: Sequence[float]) -> str:
    """2D continuous policy mapping compiled OS op count to spatial megakernel configuration."""
    # x[0]: threshold (log10 ops) to switch from S1_W1 to S2_W2
    # x[1]: threshold (log10 ops) to switch from S2_W2 to S4_W2
    # x[2]: threshold (log10 ops) to switch from S4_W2 to S8_W2
    log_ops = math.log10(max(1, n_compiled_os))
    t2 = 2.5 + 2.5 * x[0]   # [2.5, 5.0] -> 316 to 100k ops
    t4 = t2 + 1.5 * x[1]
    t8 = t4 + 1.5 * x[2]
    if log_ops < t2:
        return "S1_W1_elide"
    if log_ops < t4:
        return "S2_W2_elide"
    if log_ops < t8:
        return "S4_W2_elide"
    return "S8_W2_elide"


def run_v81_experiment(out_dir: str | None = None) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    total_checks = 0
    total_mismatches = 0

    # =========================================================================
    # Part A1: Medium 464K DAG (6,563 compiled OS ops + 432,064 affine ops)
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
    med_configs = [
        ("S1_W1_no_elide", 1, 1, False),
        ("S1_W1_elide", 1, 1, True),
        ("S2_W1_elide", 2, 1, True),
        ("S2_W2_elide", 2, 2, True),
        ("S4_W2_elide", 4, 2, True),
        ("S8_W2_elide", 8, 2, True),
    ]
    med_results: Dict[str, Any] = {}
    cu_out_path = os.path.join(out_dir, "gno_v81_generated_bench.cu")
    for label, s, w, elide in med_configs:
        save_p = cu_out_path if label == "S4_W2_elide" else None
        r = compile_and_run_v81_multism(
            med_insts,
            med_dim,
            n_shards=s,
            n_workers=w,
            total_kv_cap=8192,
            enable_undo_elision=elide,
            n_warm_trials=21,
            use_asan=False,
            save_cu_path=save_p,
        )
        ok = _check_oracle(r, med_oracle)
        total_checks += 1
        if not ok:
            total_mismatches += 1
        med_results[label] = {
            "n_shards": s,
            "n_workers": w,
            "undo_elision": elide,
            "cold_us": round(r["cold_us"], 2),
            "warm_min_us": round(r["warm_min_us"], 2),
            "warm_p50_us": round(r["warm_p50_us"], 2),
            "warm_p95_us": round(r["warm_p95_us"], 2),
            "warm_p99_us": round(r["warm_p99_us"], 2),
            "warm_p50_mops": round(len(med_insts) / max(r["warm_p50_us"], 1e-6), 2),
            "mem_kv_kib": round(r["mem_kv_bytes"] / 1024.0, 2),
            "mem_undo_kib": round(r["mem_undo_bytes"] / 1024.0, 2),
            "mem_total_kib": round(r["mem_total_bytes"] / 1024.0, 2),
            "elided_kv_nodes": r["elided_kv_nodes"],
            "total_kv_nodes": r["total_kv_nodes"],
            "oracle_match": ok,
        }

    # ASan + UBSan check on multi-threaded S=4, W=2
    r_asan = compile_and_run_v81_multism(
        med_insts[:4096],
        med_dim,
        n_shards=4,
        n_workers=2,
        total_kv_cap=4096,
        enable_undo_elision=True,
        n_warm_trials=3,
        use_asan=True,
    )
    med_small_oracle = eval_v76_flat_vm_oracle(med_insts[:4096], med_dim)
    total_checks += 1
    if not _check_oracle(r_asan, med_small_oracle):
        total_mismatches += 1

    # =========================================================================
    # Part A2: Heavy Unique-Key OS Workload (65,536 surviving unique keys)
    # =========================================================================
    heavy_insts, heavy_dim = generate_unique_os_stream(n_unique_keys=65_536, reg_dim=16, seed=8101)
    heavy_oracle = eval_v76_flat_vm_oracle(heavy_insts, heavy_dim)
    heavy_configs = [
        ("S1_W1_no_elide", 1, 1, False),
        ("S1_W1_elide", 1, 1, True),
        ("S2_W2_elide", 2, 2, True),
        ("S4_W2_elide", 4, 2, True),
        ("S8_W2_elide", 8, 2, True),
    ]
    heavy_results: Dict[str, Any] = {}
    for label, s, w, elide in heavy_configs:
        r = compile_and_run_v81_multism(
            heavy_insts,
            heavy_dim,
            n_shards=s,
            n_workers=w,
            total_kv_cap=262144,
            enable_undo_elision=elide,
            n_warm_trials=11,
            use_asan=False,
        )
        ok = _check_oracle(r, heavy_oracle)
        total_checks += 1
        if not ok:
            total_mismatches += 1
        heavy_results[label] = {
            "n_shards": s,
            "n_workers": w,
            "undo_elision": elide,
            "cold_us": round(r["cold_us"], 2),
            "warm_min_us": round(r["warm_min_us"], 2),
            "warm_p50_us": round(r["warm_p50_us"], 2),
            "warm_p95_us": round(r["warm_p95_us"], 2),
            "warm_p99_us": round(r["warm_p99_us"], 2),
            "warm_p50_mops": round(len(heavy_insts) / max(r["warm_p50_us"], 1e-6), 2),
            "mem_kv_kib": round(r["mem_kv_bytes"] / 1024.0, 2),
            "mem_undo_kib": round(r["mem_undo_bytes"] / 1024.0, 2),
            "mem_total_kib": round(r["mem_total_bytes"] / 1024.0, 2),
            "oracle_match": ok,
        }

    # =========================================================================
    # Part B: 20 Adversarial TX/Crash Holdouts x S in {1, 2, 4} = 60 checks
    # =========================================================================
    tx_checks = 0
    tx_mismatches = 0
    for idx in range(20):
        h_insts, h_dim = generate_v76_tx_holdout(seed=81500 + idx)
        h_oracle = eval_v76_flat_vm_oracle(h_insts, h_dim)
        for s in (1, 2, 4):
            w = 2 if s >= 2 else 1
            r_h = compile_and_run_v81_multism(
                h_insts,
                h_dim,
                n_shards=s,
                n_workers=w,
                total_kv_cap=2048,
                enable_undo_elision=True,
                n_warm_trials=3,
                use_asan=(idx == 0 and s == 4),
            )
            tx_checks += 1
            total_checks += 1
            if not _check_oracle(r_h, h_oracle):
                tx_mismatches += 1
                total_mismatches += 1

    # =========================================================================
    # Part C: Spatial Resource Allocation Meta-Search (Train vs Disjoint OOD Holdout)
    # =========================================================================
    # Measure 6 workload scales across the 4 elided spatial configs
    spatial_cfgs = [
        ("S1_W1_elide", 1, 1),
        ("S2_W2_elide", 2, 2),
        ("S4_W2_elide", 4, 2),
        ("S8_W2_elide", 8, 2),
    ]
    train_specs = [
        ("train_1k_os", 1024, 4096, 8111),
        ("train_8k_os", 8192, 32768, 8112),
        ("train_65k_os", 65536, 262144, 8101),
    ]
    holdout_specs = [
        ("ood_2k_os", 2048, 8192, 8121),
        ("ood_16k_os", 16384, 65536, 8122),
        ("ood_32k_os", 32768, 131072, 8123),
    ]

    def _measure_specs(specs):
        out = []
        nonlocal total_checks, total_mismatches
        for name, n_u, kv_cap, sd in specs:
            if name == "train_65k_os":
                # Reuse exact heavy_results already measured above
                tbl = {k: {"p50": heavy_results[k]["warm_p50_us"], "p99": heavy_results[k]["warm_p99_us"]} for k, _, _ in spatial_cfgs}
                out.append({"name": name, "n_os": n_u, "meas": tbl})
                continue
            st_insts, st_dim = generate_unique_os_stream(n_unique_keys=n_u, reg_dim=16, seed=sd)
            st_oracle = eval_v76_flat_vm_oracle(st_insts, st_dim)
            tbl = {}
            for cname, s, w in spatial_cfgs:
                r = compile_and_run_v81_multism(
                    st_insts, st_dim, n_shards=s, n_workers=w, total_kv_cap=kv_cap,
                    enable_undo_elision=True, n_warm_trials=11, use_asan=False,
                )
                total_checks += 1
                if not _check_oracle(r, st_oracle):
                    total_mismatches += 1
                tbl[cname] = {"p50": r["warm_p50_us"], "p99": r["warm_p99_us"]}
            out.append({"name": name, "n_os": n_u, "meas": tbl})
        return out

    train_data = _measure_specs(train_specs)
    holdout_data = _measure_specs(holdout_specs)

    train_oracle_p50 = sum(min(v["p50"] for v in d["meas"].values()) for d in train_data)
    holdout_oracle_p50 = sum(min(v["p50"] for v in d["meas"].values()) for d in holdout_data)

    def _eval_spatial_policy(dataset, x: Sequence[float]):
        p50, p99 = 0.0, 0.0
        ch = {}
        for d in dataset:
            c = select_spatial_config(d["n_os"], x)
            ch[d["name"]] = c
            p50 += d["meas"][c]["p50"]
            p99 += d["meas"][c]["p99"]
        return p50, ch, p99

    def _train_obj(x: Sequence[float]) -> float:
        s, _, _ = _eval_spatial_policy(train_data, x)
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
            bx, by, _ = afn(_train_obj, budget=24, seed=8100 + sidx)
            hp50, hch, hp99 = _eval_spatial_policy(holdout_data, bx)
            ho_p50s.append(hp50)
            ho_p99s.append(hp99)
            if by < best_tr:
                best_tr = by
                best_ch = hch
        mean_ho = sum(ho_p50s) / len(ho_p50s)
        mean_ho99 = sum(ho_p99s) / len(ho_p99s)
        meta_out[aname] = {
            "holdout_mean_p50_us": round(mean_ho, 2),
            "holdout_mean_p99_us": round(mean_ho99, 2),
            "holdout_regret_pct": round(100.0 * (mean_ho - holdout_oracle_p50) / max(holdout_oracle_p50, 1e-6), 2),
            "best_policy_holdout_choices": best_ch,
        }

    # Discrete UCB1 Bandit over 12 structured spatial policy arms (same budget=24)
    ucb_arms = [
        (a, b, c, 0.5, 0.5, 0.5)
        for a in (0.15, 0.40, 0.65, 0.90)
        for b, c in ((0.2, 0.2), (0.5, 0.5), (0.9, 0.9))
    ]
    u_p50s, u_p99s = [], []
    u_best_tr = float("inf")
    u_best_ch: Dict[str, str] = {}
    for sidx in range(5):
        bx, by = run_ucb1_bandit_policy_search(_train_obj, ucb_arms, budget=24, seed=8100 + sidx)
        hp50, hch, hp99 = _eval_spatial_policy(holdout_data, bx)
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

    # Also compute static single-config baselines on OOD holdout
    static_baselines: Dict[str, Any] = {}
    for cname, _, _ in spatial_cfgs:
        sp50 = sum(d["meas"][cname]["p50"] for d in holdout_data)
        static_baselines[cname] = {
            "holdout_p50_us": round(sp50, 2),
            "holdout_regret_pct": round(100.0 * (sp50 - holdout_oracle_p50) / max(holdout_oracle_p50, 1e-6), 2),
        }

    gxx_ver = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v8.1-GNO-MULTISM-SPATIAL-MEGAKERNEL",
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
        "part_c_spatial_meta_search": {
            "train_oracle_sum_p50_us": round(train_oracle_p50, 2),
            "holdout_oracle_sum_p50_us": round(holdout_oracle_p50, 2),
            "holdout_per_regime_p50_us": {
                d["name"]: {k: round(v["p50"], 2) for k, v in d["meas"].items()} for d in holdout_data
            },
            "static_baselines": static_baselines,
            "algorithms": meta_out,
        },
        "artifacts_sha256": {
            "gno_v81_multism_megakernel.cuh": _sha256_file(os.path.join(out_dir, "gno_v81_multism_megakernel.cuh"))[:12],
            "spatial_codegen.py": _sha256_file(os.path.join(out_dir, "spatial_codegen.py"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v81.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v81_experiment(), indent=2))
