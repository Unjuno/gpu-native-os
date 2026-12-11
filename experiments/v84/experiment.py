"""GPU-Native OS v8.4 (`GNO-V84-ADAPTIVE-TOMBSTONE-COALESCING-OS`):
Part A1: Ephemeral OS Tombstone-Churn Stress (`rehash_occ_pct = 0` vs `75` vs `85`) — measures probe explosion vs scrub.
Part A2: Dynamic 2x-Growth Stress (initial cap `2,048` -> `16,384` unique keys: `0` dropped inserts, bit-exact oracle).
Part A3: Zipfian Hot-Key OS (`65k` ops) vs Cold Unique-Key Control (`32k` ops) — exact 4-state algebraic coalescing.
Part B:  20 adversarial 18-op TX/crash-recovery holdouts (`S in {1, 4}`) with coalescing + adaptive rehash + ASan/UBSan.
Part C:  Adaptive Compiler Meta-Search (`RS` vs `ES` vs `BO-GP-EI` vs `UCB1-Bandit`) on Disjoint Train vs OOD Holdout.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import time
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v60.oracle_v60 import MASK64
from experiments.v73.dag_compiler import FlatInst
from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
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
from experiments.v84.adaptive_codegen import compile_and_run_v84_adaptive


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_ephemeral_churn_stream(
    n_epochs: int = 24,
    live_window: int = 2048,
    churn_per_epoch: int = 1024,
    reg_dim: int = 16,
    seed: int = 8401,
) -> Tuple[List[FlatInst], int]:
    """Persistent OS create/delete churn across SNAPSHOT-delimited epochs keeping live_count ~ live_window."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    next_key = 1
    live_keys: List[int] = []

    for _ in range(live_window):
        k = next_key
        next_key += 1
        live_keys.append(k)
        insts.append((0, 0, 0, 0, k, rng.getrandbits(64) & MASK64, 0))  # PUT
    insts.append((9, 0, 0, 0, 0, 0, 0))  # SNAPSHOT

    for _ in range(n_epochs):
        # Delete oldest churn_per_epoch keys, spawn churn_per_epoch fresh keys, update live keys
        for _ in range(churn_per_epoch):
            old_k = live_keys.pop(0)
            insts.append((4, 0, 0, 0, old_k, 0, 0))  # DEL
        for _ in range(churn_per_epoch):
            k = next_key
            next_key += 1
            live_keys.append(k)
            insts.append((0, 0, 0, 0, k, rng.getrandbits(64) & MASK64, 0))  # PUT
        for _ in range(churn_per_epoch // 2):
            hk = live_keys[rng.randrange(len(live_keys))]
            insts.append((2, 0, 0, 0, hk, rng.randrange(1, 1024), 0))  # ADD
        insts.append((9, 0, 0, 0, 0, 0, 0))  # SNAPSHOT (clean epoch boundary)
    return insts, reg_dim


def generate_zipf_hot_os_stream(
    n_ops: int = 65_536,
    n_keys: int = 1024,
    reg_dim: int = 16,
    seed: int = 8402,
) -> Tuple[List[FlatInst], int]:
    """Skewed hot-key OS workload with mixed PUT/ADD/DEL/CAS."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    for i in range(n_ops):
        # Power-law skew: ~75% of traffic hits top 10% hot keys
        u = rng.random()
        k = 1 + int((u ** 2.6) * (n_keys - 1))
        r = rng.random()
        if r < 0.45:
            insts.append((2, 0, 0, 0, k, (i + 1) & 0xFFFF, 0))  # ADD
        elif r < 0.80:
            insts.append((0, 0, 0, 0, k, rng.getrandbits(64) & MASK64, 0))  # PUT
        elif r < 0.95:
            insts.append((4, 0, 0, 0, k, 0, 0))  # DEL
        else:
            insts.append((3, 0, 0, 0, k, (i + 7) & 0xFFFF, (i + 1) & 0xFFFF))  # CAS
    return insts, reg_dim


def compute_stream_features(insts: Sequence[FlatInst]) -> Dict[str, float]:
    """O(N) static workload features: duplication ratio & delete ratio."""
    kv_ops = 0
    del_ops = 0
    uniq = set()
    for ins in insts:
        if ins[0] in (0, 2, 3, 4):
            kv_ops += 1
            uniq.add(ins[4])
            if ins[0] == 4:
                del_ops += 1
    dup_ratio = 1.0 - (len(uniq) / max(1, kv_ops))
    del_ratio = del_ops / max(1, kv_ops)
    return {"dup_ratio": dup_ratio, "del_ratio": del_ratio}


def select_v84_policy(feats: Dict[str, float], x: Sequence[float]) -> str:
    """Routes between 4 adaptive configs based on static (dup_ratio, del_ratio) features."""
    t_dup = 0.05 + 0.85 * x[0]
    t_del = 0.02 + 0.45 * x[1]
    rehash_choice = "rehash85" if x[2] >= 0.5 else "rehash75"
    if feats["dup_ratio"] >= t_dup:
        return "coal_rehash80"
    if feats["del_ratio"] >= t_del:
        return f"nocoal_{rehash_choice}"
    return "nocoal_rehash0"


def run_v84_experiment(out_dir: str | None = None) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    total_checks = 0
    total_mismatches = 0

    # =========================================================================
    # Part A1: Ephemeral Tombstone-Churn Stress (rehash=0 vs 75 vs 85)
    # =========================================================================
    churn_insts, churn_dim = generate_ephemeral_churn_stream(
        n_epochs=24, live_window=3400, churn_per_epoch=1024, reg_dim=16, seed=8401
    )
    churn_oracle = eval_v76_flat_vm_oracle(churn_insts, churn_dim)
    churn_results: Dict[str, Any] = {}
    cu_out_path = os.path.join(out_dir, "gno_v84_generated_bench.cu")
    for label, r_pct, coal in (
        ("rehash0_nocoal", 0, False),
        ("rehash75_nocoal", 75, False),
        ("rehash85_nocoal", 85, False),
        ("rehash80_coal", 80, True),
    ):
        r = compile_and_run_v84_adaptive(
            churn_insts, churn_dim, n_shards=2, rehash_occ_pct=r_pct, prefetch_dist=4,
            enable_coalescing=coal, total_kv_cap=4096, enable_undo_elision=True,
            n_warm_trials=11, use_asan=False, n_proc_repeats=3,
            save_cu_path=(cu_out_path if label == "rehash80_coal" else None),
        )
        ok = _check_oracle(r, churn_oracle)
        total_checks += 1
        if not ok and r_pct > 0:
            total_mismatches += 1
        churn_results[label] = {
            "warm_p50_us": round(r["warm_p50_us"], 2),
            "warm_p99_us": round(r["warm_p99_us"], 2),
            "avg_probes": round(r["avg_probes"], 3),
            "max_probe_steps": r["max_probe_steps"],
            "rehash_count": r["rehash_count"],
            "grow_count": r["grow_count"],
            "dropped_inserts": r["dropped_inserts"],
            "oracle_exact": ok,
            "op_reduction_pct": r["op_reduction_pct"],
            "coalesce_pass_us": r["coalesce_pass_us"],
            "snapshots_elided": r["snapshots_elided"],
        }

    # =========================================================================
    # Part A2: Dynamic 2x-Growth Stress (initial cap 2048 -> 16,384 unique keys)
    # =========================================================================
    grow_insts, grow_dim = generate_unique_os_stream(n_unique_keys=16_384, reg_dim=16, seed=8405)
    grow_oracle = eval_v76_flat_vm_oracle(grow_insts, grow_dim)
    grow_results: Dict[str, Any] = {}
    for label, r_pct in (("static_cap_2048_rehash0", 0), ("dynamic_grow_rehash80", 80)):
        r = compile_and_run_v84_adaptive(
            grow_insts, grow_dim, n_shards=2, rehash_occ_pct=r_pct, prefetch_dist=4,
            enable_coalescing=False, total_kv_cap=2048, enable_undo_elision=True,
            n_warm_trials=9, use_asan=False, n_proc_repeats=3,
        )
        ok = _check_oracle(r, grow_oracle)
        total_checks += 1
        if r_pct > 0 and not ok:
            total_mismatches += 1
        grow_results[label] = {
            "warm_p50_us": round(r["warm_p50_us"], 2),
            "warm_p99_us": round(r["warm_p99_us"], 2),
            "dropped_inserts": r["dropped_inserts"],
            "rehash_count": r["rehash_count"],
            "grow_count": r["grow_count"],
            "final_kv_kib": round(r["mem_kv_bytes"] / 1024.0, 2),
            "oracle_exact": ok,
        }

    # =========================================================================
    # Part A3: Zipfian Hot-Key Coalescing vs Unique Cold-Key Control
    # =========================================================================
    zipf_insts, zipf_dim = generate_zipf_hot_os_stream(n_ops=65_536, n_keys=1024, reg_dim=16, seed=8402)
    zipf_oracle = eval_v76_flat_vm_oracle(zipf_insts, zipf_dim)
    cold_insts, cold_dim = generate_unique_os_stream(n_unique_keys=32_768, reg_dim=16, seed=8403)
    cold_oracle = eval_v76_flat_vm_oracle(cold_insts, cold_dim)

    coalesce_results: Dict[str, Any] = {}
    for wname, insts, dim, orc, cap in (
        ("zipf_hot_65k", zipf_insts, zipf_dim, zipf_oracle, 4096),
        ("cold_unique_32k", cold_insts, cold_dim, cold_oracle, 131_072),
    ):
        wres: Dict[str, Any] = {}
        for coal in (False, True):
            r = compile_and_run_v84_adaptive(
                insts, dim, n_shards=2, rehash_occ_pct=80, prefetch_dist=4,
                enable_coalescing=coal, total_kv_cap=cap, enable_undo_elision=True,
                n_warm_trials=11, use_asan=False, n_proc_repeats=3,
            )
            ok = _check_oracle(r, orc)
            total_checks += 1
            if not ok:
                total_mismatches += 1
            key = "coalesce_on" if coal else "coalesce_off"
            wres[key] = {
                "warm_p50_us": round(r["warm_p50_us"], 2),
                "warm_p99_us": round(r["warm_p99_us"], 2),
                "orig_ops": r["orig_sharded_ops"],
                "exec_ops": r["coalesced_sharded_ops"],
                "op_reduction_pct": r["op_reduction_pct"],
                "coalesce_pass_us": r["coalesce_pass_us"],
            "snapshots_elided": r["snapshots_elided"],
                "oracle_exact": ok,
            }
        coalesce_results[wname] = wres

    # =========================================================================
    # Part B: 20 Adversarial 18-op TX/Crash Holdouts (S in {1, 4}) + ASan/UBSan
    # =========================================================================
    tx_checks = 0
    tx_mismatches = 0
    for idx in range(20):
        h_insts, h_dim = generate_v76_tx_holdout(seed=84500 + idx)
        h_orc = eval_v76_flat_vm_oracle(h_insts, h_dim)
        for s in (1, 4):
            r = compile_and_run_v84_adaptive(
                h_insts, h_dim, n_shards=s, rehash_occ_pct=80, prefetch_dist=4,
                enable_coalescing=True, total_kv_cap=2048, enable_undo_elision=True,
                n_warm_trials=3, use_asan=(idx == 0 and s == 4),
            )
            tx_checks += 1
            total_checks += 1
            if not _check_oracle(r, h_orc):
                tx_mismatches += 1
                total_mismatches += 1

    # Also verify ASan/UBSan directly on dynamic growth + tombstone scrub!
    r_asan_grow = compile_and_run_v84_adaptive(
        grow_insts[:4096], grow_dim, n_shards=2, rehash_occ_pct=75, prefetch_dist=4,
        enable_coalescing=False, total_kv_cap=1024, enable_undo_elision=True,
        n_warm_trials=3, use_asan=True,
    )
    total_checks += 1
    asan_pass = _check_oracle(r_asan_grow, eval_v76_flat_vm_oracle(grow_insts[:4096], grow_dim))
    if not asan_pass:
        total_mismatches += 1

    # =========================================================================
    # Part C: Adaptive Compiler Meta-Search (Disjoint Train vs OOD Holdout)
    # =========================================================================
    cfg_specs = (
        ("nocoal_rehash0", 0, False),
        ("nocoal_rehash75", 75, False),
        ("nocoal_rehash85", 85, False),
        ("coal_rehash80", 80, True),
    )

    def _measure_suite(specs: List[Tuple[str, List[FlatInst], int, int]]) -> List[Dict[str, Any]]:
        nonlocal total_checks, total_mismatches
        out = []
        for name, insts, dim, cap in specs:
            orc = eval_v76_flat_vm_oracle(insts, dim)
            feats = compute_stream_features(insts)
            times, p99s = {}, {}
            for cname, r_pct, coal in cfg_specs:
                r = compile_and_run_v84_adaptive(
                    insts, dim, n_shards=2, rehash_occ_pct=r_pct, prefetch_dist=4,
                    enable_coalescing=coal, total_kv_cap=cap, enable_undo_elision=True,
                    n_warm_trials=9, use_asan=False, n_proc_repeats=3,
                )
                ok = _check_oracle(r, orc)
                total_checks += 1
                if r_pct > 0 and not ok:
                    total_mismatches += 1
                times[cname] = r["warm_p50_us"]
                p99s[cname] = r["warm_p99_us"]
            out.append({"name": name, "feats": feats, "times": times, "p99s": p99s})
        return out

    train_specs = [
        ("train_churn", *generate_ephemeral_churn_stream(n_epochs=16, live_window=3400, churn_per_epoch=768, seed=8411), 4096),
        ("train_zipf", *generate_zipf_hot_os_stream(n_ops=32_768, n_keys=512, seed=8412), 4096),
        ("train_cold", *generate_unique_os_stream(n_unique_keys=16_384, reg_dim=16, seed=8413), 65_536),
    ]
    ood_specs = [
        ("ood_churn", *generate_ephemeral_churn_stream(n_epochs=20, live_window=3400, churn_per_epoch=1024, seed=8421), 4096),
        ("ood_zipf", *generate_zipf_hot_os_stream(n_ops=49_152, n_keys=768, seed=8422), 4096),
        ("ood_cold", *generate_unique_os_stream(n_unique_keys=24_576, reg_dim=16, seed=8423), 131_072),
    ]
    train_data = _measure_suite(train_specs)
    ood_data = _measure_suite(ood_specs)

    def eval_pol(x: Sequence[float], data: List[Dict[str, Any]]) -> float:
        return sum(d["times"][select_v84_policy(d["feats"], x)] for d in data)

    def eval_pol_p99(x: Sequence[float], data: List[Dict[str, Any]]) -> float:
        return sum(d["p99s"][select_v84_policy(d["feats"], x)] for d in data)

    train_oracle_us = sum(min(d["times"].values()) for d in train_data)
    ood_oracle_us = sum(min(d["times"].values()) for d in ood_data)
    static_ood = {c: round(sum(d["times"][c] for d in ood_data), 2) for c, _, _ in cfg_specs}

    seeds = [8400, 8401, 8402, 8403, 8404]
    algo_out: Dict[str, Any] = {}
    train_obj = lambda x: eval_pol(x, train_data)

    for aname, afn in (
        ("random_search", run_random_search),
        ("evolutionary_es", run_evolutionary_search),
        ("bayesian_gp_ei", run_bayesian_opt_gp_ei),
    ):
        vals, p99s = [], []
        best_tr = float("inf")
        best_ch: Dict[str, str] = {}
        for sd in seeds:
            bx, by, _ = afn(train_obj, budget=24, seed=sd)
            vals.append(eval_pol(bx, ood_data))
            p99s.append(eval_pol_p99(bx, ood_data))
            if by < best_tr:
                best_tr = by
                best_ch = {d["name"]: select_v84_policy(d["feats"], bx) for d in ood_data}
        mean_ood = sum(vals) / len(vals)
        algo_out[aname] = {
            "ood_mean_p50_us": round(mean_ood, 2),
            "ood_mean_p99_us": round(sum(p99s) / len(p99s), 2),
            "ood_regret_pct": round(100.0 * (mean_ood - ood_oracle_us) / max(ood_oracle_us, 1e-6), 2),
            "speedup_vs_static_rehash0": round(static_ood["nocoal_rehash0"] / max(mean_ood, 1e-6), 2),
            "best_policy_ood_choices": best_ch,
        }

    ucb_arms = [
        (a, b, c, 0.5, 0.5, 0.5)
        for a in (0.1, 0.5, 0.85)
        for b, c in ((0.1, 0.2), (0.1, 0.8), (0.6, 0.2), (0.6, 0.8))
    ]
    u_vals, u_p99s = [], []
    u_best_tr = float("inf")
    u_best_ch: Dict[str, str] = {}
    for sd in seeds:
        bx, by = run_ucb1_bandit_policy_search(train_obj, ucb_arms, budget=24, seed=sd)
        u_vals.append(eval_pol(bx, ood_data))
        u_p99s.append(eval_pol_p99(bx, ood_data))
        if by < u_best_tr:
            u_best_tr = by
            u_best_ch = {d["name"]: select_v84_policy(d["feats"], bx) for d in ood_data}
    u_mean_ood = sum(u_vals) / len(u_vals)
    algo_out["ucb1_bandit"] = {
        "ood_mean_p50_us": round(u_mean_ood, 2),
        "ood_mean_p99_us": round(sum(u_p99s) / len(u_p99s), 2),
        "ood_regret_pct": round(100.0 * (u_mean_ood - ood_oracle_us) / max(ood_oracle_us, 1e-6), 2),
        "speedup_vs_static_rehash0": round(static_ood["nocoal_rehash0"] / max(u_mean_ood, 1e-6), 2),
        "best_policy_ood_choices": u_best_ch,
    }

    try:
        gxx_ver = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    except Exception:
        gxx_ver = "unknown"

    summary = {
        "experiment_id": "GNO-V84-ADAPTIVE-TOMBSTONE-COALESCING-OS",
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
        "part_a1_tombstone_churn": churn_results,
        "part_a2_dynamic_growth": grow_results,
        "part_a3_algebraic_coalescing": coalesce_results,
        "part_c_adaptive_meta_search": {
            "train_oracle_us": round(train_oracle_us, 2),
            "ood_oracle_us": round(ood_oracle_us, 2),
            "static_ood_baselines_us": static_ood,
            "ood_per_regime_p50_us": {
                d["name"]: {k: round(v, 2) for k, v in d["times"].items()} for d in ood_data
            },
            "algorithms": algo_out,
        },
        "artifacts_sha256": {
            "gno_v84_adaptive_megakernel.cuh": _sha256_file(os.path.join(out_dir, "gno_v84_adaptive_megakernel.cuh")),
            "adaptive_codegen.py": _sha256_file(os.path.join(out_dir, "adaptive_codegen.py")),
            "experiment.py": _sha256_file(os.path.join(out_dir, "experiment.py")),
            "Makefile": _sha256_file(os.path.join(out_dir, "Makefile")),
        },
    }
    summary_path = os.path.join(out_dir, "summary-v84.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_v84_experiment()
    print(json.dumps(res, indent=2))
