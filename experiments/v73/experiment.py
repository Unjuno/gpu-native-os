"""Automated architecture search & meta-search comparison harness for GPU-Native OS v7.3 (`GNO-EVO-BO`)."""
import csv
import json
import math
import os
import platform
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from experiments.v72.runtime import DEFAULT_CFG_V72, GnoV72NativeKernel, eval_asplit_python_oracle
from .search_engines import run_bayesian_gp_search, run_evolutionary_search, run_random_search

DIR = os.path.dirname(os.path.abspath(__file__))
REGIME_NAMES = {0: "mixed_skew", 1: "massive_sparse", 2: "hot_overwrite"}


def _pct(vals: List[float], q: float) -> float:
    return float(np.percentile(np.array(vals, dtype=np.float64), q))


def run_v73_experiment(
    budget: int = 36,
    search_seeds: Tuple[int, ...] = (7301, 7302, 7303),
    train_n_ops: int = 36_864,
    holdout_n_ops: int = 184_320,
    holdout_seeds: Tuple[int, ...] = (5001, 6001, 7001),
    holdout_reps_per_seed: int = 5,
) -> Dict[str, Any]:
    t0 = time.time()
    k = GnoV72NativeKernel()
    counterexamples: List[Dict[str, Any]] = []
    search_rows: List[Dict[str, Any]] = []
    holdout_rows: List[Dict[str, Any]] = []

    try:
        train_ref: Dict[int, Dict[str, Any]] = {}
        for reg in (0, 1, 2):
            runs = [
                k.run_asplit_bench("v72_asplit", workers=2, n_ops=train_n_ops, regime=reg, seed=3001, config=DEFAULT_CFG_V72)
                for _ in range(3)
            ]
            runs.sort(key=lambda r: r["elapsed_us"])
            train_ref[reg] = runs[1]

        def eval_train_cfg(cfg: Dict[str, int]) -> float:
            full_cfg = dict(DEFAULT_CFG_V72)
            full_cfg.update(cfg)
            log_ratio_sum = 0.0
            mem_ratio_sum = 0.0
            for reg in (0, 1, 2):
                r = k.run_asplit_bench("v72_asplit", workers=2, n_ops=train_n_ops, regime=reg, seed=3001, config=full_cfg)
                ref = train_ref[reg]
                if (
                    r["read_xor_64"] != ref["read_xor_64"]
                    or r["ipc_xor_64"] != ref["ipc_xor_64"]
                    or r["recovered_xor_64"] != ref["recovered_xor_64"]
                ):
                    counterexamples.append({"stage": "train", "regime": reg, "cfg": dict(cfg)})
                    return 1e6
                log_ratio_sum += math.log(max(1.0, r["elapsed_us"]) / max(1.0, ref["elapsed_us"]))
                mem_ratio_sum += r["retained_bytes"] / max(1.0, ref["retained_bytes"])
            gmean_time = math.exp(log_ratio_sum / 3.0)
            mean_mem = mem_ratio_sum / 3.0
            return gmean_time + 0.05 * max(0.0, mean_mem - 1.0)

        def eval_train_paired_anchor(cfg: Dict[str, int]) -> float:
            """Denoised objective: back-to-back interleaved ratio vs live DEFAULT_CFG_V72 anchor cancels host throttling."""
            full_cfg = dict(DEFAULT_CFG_V72)
            full_cfg.update(cfg)
            log_ratio_sum = 0.0
            mem_ratio_sum = 0.0
            for reg in (0, 1, 2):
                ra = k.run_asplit_bench("v72_asplit", workers=2, n_ops=train_n_ops, regime=reg, seed=3001, config=DEFAULT_CFG_V72)
                rb = k.run_asplit_bench("v72_asplit", workers=2, n_ops=train_n_ops, regime=reg, seed=3001, config=full_cfg)
                if (
                    rb["read_xor_64"] != ra["read_xor_64"]
                    or rb["ipc_xor_64"] != ra["ipc_xor_64"]
                    or rb["recovered_xor_64"] != ra["recovered_xor_64"]
                ):
                    counterexamples.append({"stage": "train_paired", "regime": reg, "cfg": dict(cfg)})
                    return 1e6
                log_ratio_sum += math.log(max(1.0, rb["elapsed_us"]) / max(1.0, ra["elapsed_us"]))
                mem_ratio_sum += rb["retained_bytes"] / max(1.0, ra["retained_bytes"])
            gmean_time = math.exp(log_ratio_sum / 3.0)
            mean_mem = mem_ratio_sum / 3.0
            return gmean_time + 0.05 * max(0.0, mean_mem - 1.0)

        best_by_method: Dict[str, Dict[str, Any]] = {}
        runners = [
            ("random_search", run_random_search, eval_train_cfg),
            ("evolutionary_ea", run_evolutionary_search, eval_train_cfg),
            ("bayesian_gp_bo", run_bayesian_gp_search, eval_train_cfg),
            ("paired_gp_bo", run_bayesian_gp_search, eval_train_paired_anchor),
        ]
        for mname, fn, efn in runners:
            runs_m = []
            for s in search_seeds:
                res = fn(efn, budget=budget, seed=s)
                runs_m.append(res)
                search_rows.append({
                    "method": mname,
                    "search_seed": s,
                    "budget": budget,
                    "best_train_score": round(res["best_score"], 4),
                    "best_cfg_json": json.dumps(res["best_cfg"], sort_keys=True),
                })
                print(f"[SEARCH] {mname:16s} seed={s}: best_train_score={res['best_score']:.4f} cfg={res['best_cfg']}")
            runs_m.sort(key=lambda r: r["best_score"])
            best_by_method[mname] = runs_m[0]

        for reg in (0, 1, 2):
            oracle = eval_asplit_python_oracle(n_ops=9_600, regime=reg, seed=5001)
            for mname, bres in best_by_method.items():
                full_cfg = dict(DEFAULT_CFG_V72)
                full_cfg.update(bres["best_cfg"])
                r = k.run_asplit_bench("v72_asplit", workers=2, n_ops=9_600, regime=reg, seed=5001, config=full_cfg)
                for fld in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "fault_cnt", "committed_writes", "aborted_writes"):
                    if int(r[fld]) != int(oracle[fld]):
                        counterexamples.append({"stage": "holdout_oracle", "method": mname, "regime": reg, "field": fld})
                        raise AssertionError(f"Oracle mismatch for {mname} reg={reg} {fld}")

        candidates = [("v72_hand_default", dict(DEFAULT_CFG_V72))]
        for mname in ("random_search", "evolutionary_ea", "bayesian_gp_bo", "paired_gp_bo"):
            c = dict(DEFAULT_CFG_V72)
            c.update(best_by_method[mname]["best_cfg"])
            candidates.append((mname, c))

        for reg in (0, 1, 2):
            samples: Dict[str, List[float]] = {name: [] for name, _ in candidates}
            mops_s: Dict[str, List[float]] = {name: [] for name, _ in candidates}
            ret_b: Dict[str, int] = {}
            wins_vs_def: Dict[str, int] = {name: 0 for name, _ in candidates}
            total_reps = len(holdout_seeds) * holdout_reps_per_seed

            for hs in holdout_seeds:
                for rep in range(holdout_reps_per_seed):
                    order = candidates if (rep & 1) == 0 else list(reversed(candidates))
                    rep_t: Dict[str, float] = {}
                    for name, cfg in order:
                        r = k.run_asplit_bench("v72_asplit", workers=2, n_ops=holdout_n_ops, regime=reg, seed=hs, config=cfg)
                        samples[name].append(r["elapsed_us"])
                        mops_s[name].append(r["m_ops_per_sec"])
                        ret_b[name] = int(r["retained_bytes"])
                        rep_t[name] = r["elapsed_us"]
                    base_t = rep_t["v72_hand_default"]
                    for name, _ in candidates:
                        if rep_t[name] < base_t:
                            wins_vs_def[name] += 1

            def_p50 = _pct(samples["v72_hand_default"], 50)
            for name, _ in candidates:
                p50 = _pct(samples[name], 50)
                p95 = _pct(samples[name], 95)
                p99 = _pct(samples[name], 99)
                delta = ((p50 / def_p50) - 1.0) * 100.0
                row = {
                    "regime": REGIME_NAMES[reg],
                    "candidate": name,
                    "holdout_n_ops": holdout_n_ops,
                    "samples": total_reps,
                    "p50_us": round(p50, 2),
                    "p95_us": round(p95, 2),
                    "p99_us": round(p99, 2),
                    "delta_vs_v72_pct": round(delta, 2),
                    "wins_vs_v72": f"{wins_vs_def[name]}/{total_reps}",
                    "m_ops_p50": round(_pct(mops_s[name], 50), 3),
                    "retained_bytes": ret_b[name],
                }
                holdout_rows.append(row)
                print(
                    f"[HOLDOUT] {REGIME_NAMES[reg]:14s} {name:16s}: P50={p50:7.1f}us P95={p95:7.1f}us P99={p99:7.1f}us "
                    f"({delta:+6.2f}%, wins={row['wins_vs_v72']}) mem={ret_b[name]}"
                )
    finally:
        k.close()

    if counterexamples:
        with open(os.path.join(DIR, "counterexamples-v73.json"), "w", encoding="utf-8") as f:
            json.dump(counterexamples, f, indent=2)

    s_csv = os.path.join(DIR, "search-comparison-v73.csv")
    with open(s_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    h_csv = os.path.join(DIR, "holdout-v73.csv")
    with open(h_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(holdout_rows[0].keys()))
        w.writeheader()
        w.writerows(holdout_rows)

    return {
        "host": platform.platform(),
        "physical_gpu_ready": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "counterexamples": len(counterexamples),
        "search_csv": s_csv,
        "holdout_csv": h_csv,
    }


if __name__ == "__main__":
    meta = run_v73_experiment()
    print(json.dumps(meta, indent=2))
