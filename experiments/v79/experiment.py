"""GPU-Native OS v7.9 (`GNO-META-SEARCH-COMPILER-79`):
Head-to-Head Comparison of Random Search, Evolutionary Strategy, and GP-EI Bayesian Optimization
with Disjoint Train vs OOD Holdout Regimes & P50 / P95 / P99 Latency Reporting.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v60.oracle_v60 import (
    OP_ADD,
    OP_CRASH_RECOVER,
    OP_GET,
    OP_IPC_PUSH,
    OP_PUT,
    OP_SNAPSHOT,
)
from experiments.v73.dag_compiler import (
    OP_BRIDGE_HASH_TO_REGS,
    OP_BRIDGE_REGS_TO_KV,
    OP_MAT_BASE,
    FlatInst,
)
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v77.experiment import generate_v77_multi_loop_stream
from experiments.v77.runtime import GnoV77SuperMatrixSession
from experiments.v78.runtime import (
    MODE_SCALAR_FLAT,
    GnoV78AlgebraicOsSession,
    pack_flat_insts,
)
from experiments.v79.meta_search import (
    BACKENDS,
    extract_fast_features,
    run_bayesian_opt_gp_ei,
    run_evolutionary_search,
    run_random_search,
    select_backend_from_policy,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _percentiles(vals: Sequence[float]) -> Dict[str, float]:
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0}

    def _at(p: float) -> float:
        idx = min(n - 1, max(0, int(math.ceil(p * n)) - 1))
        return round(s[idx], 2)

    return {"p50": _at(0.50), "p95": _at(0.95), "p99": _at(0.99)}


def _gen_cold_non_periodic_sparse(seed: int, n_os: int = 8_192, n_aff: int = 8_192) -> Tuple[List[FlatInst], int, int, int]:
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    for i in range(n_os):
        k = (1 << 48) | (i + 1)
        insts.append((OP_PUT, 0, 0, 0, k, rng.getrandbits(64), 0))
    insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
    for _ in range(n_aff):
        insts.append((OP_MAT_BASE + rng.randrange(5), rng.randrange(16), rng.randrange(16), 0,
                      rng.getrandbits(64), rng.getrandbits(64), 0))
    insts.append((OP_BRIDGE_REGS_TO_KV, 0, 0, 0, 0, 0, 0))
    return insts, 16, n_os + 64, 1


def _gen_massive_sparse_2core(seed: int, n_os: int = 48_000, loop_reps: int = 512) -> Tuple[List[FlatInst], int, int, int]:
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    for i in range(n_os):
        k = ((i % 8 + 1) << 48) | (i + 1)
        insts.append((OP_PUT, i % 8, 0, 0, k, rng.getrandbits(64), 0))
    insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
    body = [
        (OP_MAT_BASE + rng.randrange(5), rng.randrange(16), rng.randrange(16), 0,
         rng.getrandbits(64), rng.getrandbits(64), 0)
        for _ in range(32)
    ]
    for _ in range(loop_reps):
        insts.extend(body)
    insts.append((OP_BRIDGE_REGS_TO_KV, 0, 0, 0, 0, 0, 0))
    return insts, 16, n_os + 64, 3


def _gen_warm_mixed_skew(seed: int, n_os: int = 12_000, loop_reps: int = 800) -> Tuple[List[FlatInst], int, int, int]:
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    for i in range(n_os):
        if i == n_os // 2:
            insts.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 0))
            continue
        if i == (3 * n_os) // 4:
            insts.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, 0))
            continue
        k = (1 << 48) | (rng.randrange(512) + 1)
        r = rng.randrange(10)
        if r < 4:
            insts.append((OP_PUT, 0, 0, 0, k, rng.getrandbits(64), 0))
        elif r < 7:
            insts.append((OP_ADD, 0, 0, 0, k, rng.randint(1, 500), 0))
        elif r < 9:
            insts.append((OP_GET, 0, 0, 0, k, 0, 0))
        else:
            insts.append((OP_IPC_PUSH, 0, 1, 0, 0, rng.getrandbits(64), 0))
    insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
    for _ in range(5):
        insts.append((OP_MAT_BASE + rng.randrange(5), rng.randrange(16), rng.randrange(16), 0,
                      rng.getrandbits(64), rng.getrandbits(64), 0))
    body = [
        (OP_MAT_BASE + rng.randrange(5), rng.randrange(16), rng.randrange(16), 0,
         rng.getrandbits(64), rng.getrandbits(64), 0)
        for _ in range(29)
    ]
    for _ in range(loop_reps):
        insts.extend(body)
    for _ in range(3):
        insts.append((OP_MAT_BASE + rng.randrange(5), rng.randrange(16), rng.randrange(16), 0,
                      rng.getrandbits(64), rng.getrandbits(64), 0))
    insts.append((OP_BRIDGE_REGS_TO_KV, 0, 0, 0, 0, 0, 0))
    return insts, 16, 1024, 2


def build_regime_suite(split: str) -> List[Dict[str, Any]]:
    if split == "train":
        r1 = _gen_cold_non_periodic_sparse(seed=79001, n_os=8_192, n_aff=8_192)
        i2, d2, u2 = generate_v77_multi_loop_stream(
            n_os_per_phase=8_192, sched_dim=16, loop_specs=((32, 800), (48, 800)),
            glue_lens=(7, 9, 5), n_phases=2, seed=79002
        )
        r2 = (i2, d2, u2, 3)
        r3 = _gen_massive_sparse_2core(seed=79003, n_os=48_000, loop_reps=512)
        r4 = _gen_warm_mixed_skew(seed=79004, n_os=12_000, loop_reps=800)
    else:
        r1 = _gen_cold_non_periodic_sparse(seed=79901, n_os=10_000, n_aff=10_000)
        i2, d2, u2 = generate_v77_multi_loop_stream(
            n_os_per_phase=10_000, sched_dim=16, loop_specs=((24, 1000), (40, 1000), (56, 1000)),
            glue_lens=(5, 7, 9, 3), n_phases=2, seed=79902
        )
        r2 = (i2, d2, u2, 4)
        r3 = _gen_massive_sparse_2core(seed=79903, n_os=56_000, loop_reps=640)
        r4 = _gen_warm_mixed_skew(seed=79904, n_os=14_000, loop_reps=950)

    specs = [
        ("cold_non_periodic_sparse", r1),
        ("warm_hot_tx_multiloop", r2),
        ("massive_sparse_2core", r3),
        ("warm_mixed_skew_medium", r4),
    ]
    out: List[Dict[str, Any]] = []
    for name, (insts, reg_dim, est_u, n_reuses) in specs:
        out.append({
            "name": name,
            "insts": insts,
            "packed": pack_flat_insts(insts),
            "n_insts": len(insts),
            "reg_dim": reg_dim,
            "est_u": est_u,
            "n_reuses": n_reuses,
            "features": extract_fast_features(insts, n_reuses=n_reuses),
            "oracle": eval_v76_flat_vm_oracle(insts, reg_dim),
        })
    return out


def measure_all_backends_on_suite(
    suite: List[Dict[str, Any]],
    n_trials: int = 8,
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], int, int]:
    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    checks = 0
    mismatches = 0

    for reg in suite:
        rname = reg["name"]
        packed = reg["packed"]
        n_insts = reg["n_insts"]
        reg_dim = reg["reg_dim"]
        est_u = reg["est_u"]
        n_reuses = reg["n_reuses"]
        oracle = reg["oracle"]

        s77_1 = GnoV77SuperMatrixSession(1, est_u, n_insts)
        s77_2 = GnoV77SuperMatrixSession(2, est_u, n_insts)
        s78_1 = GnoV78AlgebraicOsSession(1, est_u, n_insts)
        s78_2 = GnoV78AlgebraicOsSession(2, est_u, n_insts)

        def _exec_backend(b: str) -> Tuple[float, Dict[str, Any]]:
            if b == "c11_scalar_flat":
                r = s78_1.run_stream(packed, n_insts, reg_dim, mode=MODE_SCALAR_FLAT)
                return r["e2e_total_us"], r
            if b == "v77_super_1w":
                rc = s77_1.compile_only(packed, n_insts, reg_dim)
                re = s77_1.execute_compiled(packed, n_insts, reg_dim)
                return rc["compile_us"] / n_reuses + re["exec_total_us"], re
            if b == "v77_super_2w":
                rc = s77_2.compile_only(packed, n_insts, reg_dim)
                re = s77_2.execute_compiled(packed, n_insts, reg_dim)
                return rc["compile_us"] / n_reuses + re["exec_total_us"], re
            if b == "v78_alg_os_1w":
                rc = s78_1.compile_only(packed, n_insts, reg_dim)
                re = s78_1.execute_compiled(packed, n_insts, reg_dim)
                return rc["compile_us"] / n_reuses + re["exec_total_us"], re
            rc = s78_2.compile_only(packed, n_insts, reg_dim)
            re = s78_2.execute_compiled(packed, n_insts, reg_dim)
            return rc["compile_us"] / n_reuses + re["exec_total_us"], re

        for b in BACKENDS:
            _exec_backend(b)

        lat_map: Dict[str, List[float]] = {b: [] for b in BACKENDS}
        for t in range(n_trials):
            shift = t % len(BACKENDS)
            order = BACKENDS[shift:] + BACKENDS[:shift]
            for b in order:
                amort_us, res = _exec_backend(b)
                checks += 1
                if (
                    res["vm_digest"] != oracle["vm_digest"]
                    or res["kv_hash"] != oracle["kv_hash"]
                    or res["ipc_xor"] != oracle["ipc_xor"]
                ):
                    mismatches += 1
                lat_map[b].append(amort_us)

        s77_1.close()
        s77_2.close()
        s78_1.close()
        s78_2.close()

        results[rname] = {b: _percentiles(lat_map[b]) for b in BACKENDS}

    return results, checks, mismatches


def eval_policy_suite_score(
    suite: List[Dict[str, Any]],
    measurements: Dict[str, Dict[str, Dict[str, float]]],
    policy_x: Sequence[float],
) -> Tuple[float, Dict[str, str], float]:
    total_p50 = 0.0
    total_p99 = 0.0
    choices: Dict[str, str] = {}
    for reg in suite:
        b = select_backend_from_policy(reg["features"], policy_x)
        choices[reg["name"]] = b
        total_p50 += measurements[reg["name"]][b]["p50"]
        total_p99 += measurements[reg["name"]][b]["p99"]
    return total_p50, choices, total_p99


def run_v79_experiment(out_dir: str | None = None, n_trials: int = 9, budget: int = 24, n_search_seeds: int = 5) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))

    train_suite = build_regime_suite("train")
    holdout_suite = build_regime_suite("holdout")

    train_meas, c1, m1 = measure_all_backends_on_suite(train_suite, n_trials=n_trials)
    holdout_meas, c2, m2 = measure_all_backends_on_suite(holdout_suite, n_trials=n_trials)
    total_checks = c1 + c2
    total_mismatches = m1 + m2

    train_oracle_best = sum(min(v["p50"] for v in train_meas[r["name"]].values()) for r in train_suite)
    holdout_oracle_best = sum(min(v["p50"] for v in holdout_meas[r["name"]].values()) for r in holdout_suite)

    static_holdout: Dict[str, Dict[str, float]] = {}
    for b in BACKENDS:
        h_p50 = sum(holdout_meas[r["name"]][b]["p50"] for r in holdout_suite)
        h_p99 = sum(holdout_meas[r["name"]][b]["p99"] for r in holdout_suite)
        static_holdout[b] = {
            "holdout_sum_p50_us": round(h_p50, 2),
            "holdout_sum_p99_us": round(h_p99, 2),
            "regret_pct_vs_oracle": round(100.0 * (h_p50 - holdout_oracle_best) / max(holdout_oracle_best, 1e-6), 2),
        }

    def _train_obj(x: Sequence[float]) -> float:
        score, _, _ = eval_policy_suite_score(train_suite, train_meas, x)
        return score

    algos = {
        "random_search": run_random_search,
        "evolutionary_es": run_evolutionary_search,
        "bayesian_gp_ei": run_bayesian_opt_gp_ei,
    }
    search_summary: Dict[str, Any] = {}
    raw_search_rows: List[Dict[str, Any]] = []

    for aname, afn in algos.items():
        tr_scores, ho_p50s, ho_p99s = [], [], []
        best_overall_x: List[float] = []
        best_overall_tr = float("inf")
        best_ho_choices: Dict[str, str] = {}

        for sidx in range(n_search_seeds):
            bx, by, _trace = afn(_train_obj, budget=budget, seed=7900 + sidx)
            ho_p50, ho_choices, ho_p99 = eval_policy_suite_score(holdout_suite, holdout_meas, bx)
            tr_scores.append(by)
            ho_p50s.append(ho_p50)
            ho_p99s.append(ho_p99)
            if by < best_overall_tr:
                best_overall_tr = by
                best_overall_x = bx
                best_ho_choices = ho_choices
            raw_search_rows.append({
                "algorithm": aname,
                "seed": 7900 + sidx,
                "budget": budget,
                "train_p50_us": round(by, 2),
                "holdout_p50_us": round(ho_p50, 2),
                "holdout_p99_us": round(ho_p99, 2),
                "holdout_regret_pct": round(100.0 * (ho_p50 - holdout_oracle_best) / max(holdout_oracle_best, 1e-6), 2),
            })

        mean_tr = sum(tr_scores) / len(tr_scores)
        mean_ho = sum(ho_p50s) / len(ho_p50s)
        mean_ho99 = sum(ho_p99s) / len(ho_p99s)
        search_summary[aname] = {
            "budget": budget,
            "train_mean_p50_us": round(mean_tr, 2),
            "train_regret_pct": round(100.0 * (mean_tr - train_oracle_best) / max(train_oracle_best, 1e-6), 2),
            "holdout_mean_p50_us": round(mean_ho, 2),
            "holdout_mean_p99_us": round(mean_ho99, 2),
            "holdout_regret_pct": round(100.0 * (mean_ho - holdout_oracle_best) / max(holdout_oracle_best, 1e-6), 2),
            "best_policy_holdout_choices": best_ho_choices,
            "best_policy_vector": [round(v, 3) for v in best_overall_x],
        }

    meas_csv = os.path.join(out_dir, "measurements-v79.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_search_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_search_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v7.9-GNO-META-SEARCH-COMPILER-79",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
        },
        "oracle_lower_bounds": {
            "train_oracle_sum_p50_us": round(train_oracle_best, 2),
            "holdout_oracle_sum_p50_us": round(holdout_oracle_best, 2),
        },
        "static_baselines_holdout": static_holdout,
        "search_algorithms_comparison": search_summary,
        "holdout_per_regime_latencies": holdout_meas,
        "artifacts_sha256": {
            "meta_search.py": _sha256_file(os.path.join(out_dir, "meta_search.py"))[:12],
            "measurements-v79.csv": _sha256_file(meas_csv)[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v79.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v79_experiment(), indent=2))
