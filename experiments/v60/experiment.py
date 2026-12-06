"""GPU-Native OS v6.0 (`GNO-UNI / GNO-PIPE`) Interleaved Holdout Benchmark & Equal-Budget B=18 Auto-Tuning Experiment."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import time
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v60.mm_nig_ts_v2 import (
    MMNIGTSv2,
    V59OneHotMMNIGTS,
    KernelConfig,
    build_v60_search_space,
    maximin_warm_start,
)
from experiments.v60.oracle_v60 import (
    REGIME_NAMES,
    eval_v60_python_oracle,
    generate_v60_trace,
)
from experiments.v60.runtime import GnoV60NativeKernel


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _stats(vals: Sequence[float]) -> Dict[str, float]:
    p25 = _percentile(vals, 0.25)
    p50 = _percentile(vals, 0.50)
    p75 = _percentile(vals, 0.75)
    p95 = _percentile(vals, 0.95)
    p99 = _percentile(vals, 0.99)
    return {
        "median": p50,
        "iqr": p75 - p25,
        "p95": p95,
        "p99": p99,
        "mean": statistics.fmean(vals),
    }


def _eval_search_method(
    method_name: str,
    kernel: GnoV60NativeKernel,
    candidates: Sequence[KernelConfig],
    train_traces: Dict[int, Tuple[bytes, int, int]],
    budget: int,
    seed: int,
) -> Tuple[KernelConfig, List[Dict[str, Any]]]:
    rng = random.Random(seed)
    R = len(train_traces)
    regime_keys = sorted(train_traces.keys())
    logs: List[Dict[str, Any]] = []

    if method_name == "v60_mm_nig_ts_v2":
        opt = MMNIGTSv2(candidates=candidates, num_regimes=R, budget=budget, seed=seed)
        for step in range(budget):
            c_idx, r_idx, cfg = opt.suggest()
            packed, n_ops, est_u = train_traces[regime_keys[r_idx]]
            res = kernel.run_trace(packed, n_ops, est_u, mode="gno_v60_pipe", config=cfg.to_c_dict())
            opt.observe(c_idx, r_idx, res["elapsed_us"])
            logs.append({
                "method": method_name,
                "seed": seed,
                "step": step,
                "train_regime": REGIME_NAMES[regime_keys[r_idx]],
                "probe_mode": cfg.probe_mode,
                "load_factor_pct": cfg.load_factor_pct,
                "promote_thresh": cfg.promote_thresh,
                "prefetch_k": cfg.prefetch_k,
                "tx_tile": cfg.tx_tile,
                "elapsed_us": res["elapsed_us"],
            })
        _, best_cfg = opt.recommend()
        return best_cfg, logs

    if method_name == "v59_onehot_mm_nig_ts":
        opt59 = V59OneHotMMNIGTS(candidates=candidates, num_regimes=R, budget=budget, seed=seed)
        for step in range(budget):
            c_idx, r_idx, cfg = opt59.suggest()
            packed, n_ops, est_u = train_traces[regime_keys[r_idx]]
            res = kernel.run_trace(packed, n_ops, est_u, mode="gno_v60_pipe", config=cfg.to_c_dict())
            opt59.observe(c_idx, r_idx, res["elapsed_us"])
            logs.append({
                "method": method_name,
                "seed": seed,
                "step": step,
                "train_regime": REGIME_NAMES[regime_keys[r_idx]],
                "probe_mode": cfg.probe_mode,
                "load_factor_pct": cfg.load_factor_pct,
                "promote_thresh": cfg.promote_thresh,
                "prefetch_k": cfg.prefetch_k,
                "tx_tile": cfg.tx_tile,
                "elapsed_us": res["elapsed_us"],
            })
        _, best_cfg = opt59.recommend()
        return best_cfg, logs

    n_cfgs = budget // R
    if method_name == "lhs_multi":
        chosen_idxs = maximin_warm_start(candidates, n_cfgs, rng)
    else:
        chosen_idxs = rng.sample(range(len(candidates)), n_cfgs)

    obs: Dict[int, Dict[int, float]] = {}
    step = 0
    for c_idx in chosen_idxs:
        cfg = candidates[c_idx]
        obs[c_idx] = {}
        for r_idx in range(R):
            packed, n_ops, est_u = train_traces[regime_keys[r_idx]]
            res = kernel.run_trace(packed, n_ops, est_u, mode="gno_v60_pipe", config=cfg.to_c_dict())
            obs[c_idx][r_idx] = math.log(max(res["elapsed_us"], 1e-6))
            logs.append({
                "method": method_name,
                "seed": seed,
                "step": step,
                "train_regime": REGIME_NAMES[regime_keys[r_idx]],
                "probe_mode": cfg.probe_mode,
                "load_factor_pct": cfg.load_factor_pct,
                "promote_thresh": cfg.promote_thresh,
                "prefetch_k": cfg.prefetch_k,
                "tx_tile": cfg.tx_tile,
                "elapsed_us": res["elapsed_us"],
            })
            step += 1

    z_star = [min(obs[c][r] for c in chosen_idxs) for r in range(R)]
    best_idx = min(
        chosen_idxs,
        key=lambda c: max(obs[c][r] - z_star[r] for r in range(R))
        + 0.05 * sum(obs[c][r] - z_star[r] for r in range(R)),
    )
    return candidates[best_idx], logs


def run_v60_experiment(
    out_dir: str | None = None,
    n_ops_holdout: int = 184_320,
    n_trials: int = 15,
    n_ops_train: int = 32_768,
    search_seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    kernel = GnoV60NativeKernel()

    holdout_traces: Dict[str, Tuple[bytes, int, int, Dict[str, int]]] = {}
    for r_id, r_name in enumerate(REGIME_NAMES):
        ops_list, packed, est_u = generate_v60_trace(r_id, n_ops=n_ops_holdout, seed=9001, ood=True)
        oracle = eval_v60_python_oracle(ops_list)
        holdout_traces[r_name] = (packed, n_ops_holdout, est_u, oracle)

    variants: List[Tuple[str, str, Dict[str, int]]] = [
        ("posix_pipe_criu", "posix_pipe_criu", {"load_factor_pct": 70}),
        ("gno_v60_k1", "gno_v60_pipe", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 1, "l2_gate_kb": 0}),
        ("gno_v60_k4", "gno_v60_pipe", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 4, "l2_gate_kb": 0}),
        ("gno_v60_k8", "gno_v60_pipe", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 8, "l2_gate_kb": 0}),
        ("gno_v60_k8_gated", "gno_v60_pipe", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 8, "l2_gate_kb": 2048}),
    ]

    raw_rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    total_checks = 0
    summary_regimes: Dict[str, Dict[str, Any]] = {}

    for r_name in REGIME_NAMES:
        packed, n_ops, est_u, oracle = holdout_traces[r_name]
        per_var_times: Dict[str, List[float]] = {v[0]: [] for v in variants}
        per_var_ckpt: Dict[str, List[float]] = {v[0]: [] for v in variants}
        per_var_rec: Dict[str, List[float]] = {v[0]: [] for v in variants}
        per_var_meta: Dict[str, Dict[str, Any]] = {}

        for _ in range(2):
            for v_name, mode, cfg in variants:
                kernel.run_trace(packed, n_ops, est_u, mode=mode, config=cfg)

        for trial in range(n_trials):
            shift = trial % len(variants)
            order = variants[shift:] + variants[:shift]
            for v_name, mode, cfg in order:
                res = kernel.run_trace(packed, n_ops, est_u, mode=mode, config=cfg)
                total_checks += 1
                match = (
                    res["kv_hash"] == oracle["kv_hash"]
                    and res["ipc_hash"] == oracle["ipc_hash"]
                    and res["out_hash"] == oracle["out_hash"]
                    and res["final_hash"] == oracle["final_hash"]
                )
                if not match:
                    oracle_mismatches += 1
                per_var_times[v_name].append(res["elapsed_us"])
                per_var_ckpt[v_name].append(res["ckpt_us"])
                per_var_rec[v_name].append(res["recover_us"])
                per_var_meta[v_name] = {
                    "table_buckets": res["table_buckets"],
                    "prefetch_k_used": res["prefetch_k_used"],
                    "dirty_slots_flushed": res["dirty_slots_flushed"],
                    "posix_pages_flushed": res["posix_pages_flushed"],
                    "hazard_reprobes": res["hazard_reprobes"],
                    "tombstones_reclaimed": res["tombstones_reclaimed"],
                }
                raw_rows.append({
                    "regime": r_name,
                    "variant": v_name,
                    "trial": trial,
                    "n_ops": n_ops,
                    "elapsed_us": round(res["elapsed_us"], 3),
                    "exec_us": round(res["exec_us"], 3),
                    "ckpt_us": round(res["ckpt_us"], 3),
                    "recover_us": round(res["recover_us"], 3),
                    "ns_per_op": round(res["ns_per_op"], 3),
                    "m_ops_per_sec": round(res["m_ops_per_sec"], 4),
                    "oracle_match": int(match),
                    "prefetch_k_used": res["prefetch_k_used"],
                    "dirty_slots_flushed": res["dirty_slots_flushed"],
                    "posix_pages_flushed": res["posix_pages_flushed"],
                    "hazard_reprobes": res["hazard_reprobes"],
                })

        r_sum: Dict[str, Any] = {}
        posix_med = _stats(per_var_times["posix_pipe_criu"])["median"]
        k1_med = _stats(per_var_times["gno_v60_k1"])["median"]
        for v_name, _, _ in variants:
            st = _stats(per_var_times[v_name])
            r_sum[v_name] = {
                "median_us": round(st["median"], 2),
                "iqr_us": round(st["iqr"], 2),
                "p95_us": round(st["p95"], 2),
                "p99_us": round(st["p99"], 2),
                "ns_per_op": round((st["median"] * 1000.0) / n_ops, 2),
                "speedup_vs_posix": round(posix_med / max(st["median"], 1e-6), 2),
                "speedup_vs_k1": round(k1_med / max(st["median"], 1e-6), 3),
                "ckpt_median_us": round(_stats(per_var_ckpt[v_name])["median"], 2),
                "recover_median_us": round(_stats(per_var_rec[v_name])["median"], 2),
                **per_var_meta[v_name],
            }
        summary_regimes[r_name] = r_sum

    train_traces: Dict[int, Tuple[bytes, int, int]] = {}
    for r_id in (1, 2):
        _, packed, est_u = generate_v60_trace(r_id, n_ops=n_ops_train, seed=1001, ood=False)
        train_traces[r_id] = (packed, n_ops_train, est_u)

    candidates = build_v60_search_space()
    methods = ("v60_mm_nig_ts_v2", "v59_onehot_mm_nig_ts", "random_1x_multi", "lhs_multi")
    search_logs: List[Dict[str, Any]] = []
    search_eval_rows: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}

    for seed in search_seeds:
        recs: Dict[str, KernelConfig] = {}
        for m in methods:
            best_cfg, logs = _eval_search_method(m, kernel, candidates, train_traces, budget=18, seed=seed)
            recs[m] = best_cfg
            search_logs.extend(logs)

        for m in methods:
            cfg_dict = recs[m].to_c_dict()
            rec_scores: Dict[str, float] = {}
            for r_name in ("massive_sparse", "hot_overwrite", "mixed_skew", "read_heavy_kv"):
                packed, n_ops, est_u, _ = holdout_traces[r_name]
                times = [
                    kernel.run_trace(packed, n_ops, est_u, mode="gno_v60_pipe", config=cfg_dict)["elapsed_us"]
                    for _ in range(3)
                ]
                rec_scores[r_name] = statistics.median(times)
            rec_scores["cfg_str"] = f"{recs[m].probe_mode}/lf{recs[m].load_factor_pct}/pt{recs[m].promote_thresh}/k{recs[m].prefetch_k}/t{recs[m].tx_tile}"
            search_eval_rows[m].append(rec_scores)

    search_summary: Dict[str, Any] = {}
    all_reg_vals: Dict[str, List[float]] = {
        rn: [row[rn] for m in methods for row in search_eval_rows[m]]
        for rn in ("massive_sparse", "hot_overwrite", "mixed_skew", "read_heavy_kv")
    }
    ref_min = {rn: min(vals) for rn, vals in all_reg_vals.items()}

    for m in methods:
        rows = search_eval_rows[m]
        mm_ratios = [
            max(row[rn] / ref_min[rn] for rn in ("hot_overwrite", "mixed_skew"))
            for row in rows
        ]
        ood_ratios = [
            max(row[rn] / ref_min[rn] for rn in ("massive_sparse", "read_heavy_kv"))
            for row in rows
        ]
        search_summary[m] = {
            "massive_sparse_med_us": round(statistics.median(r["massive_sparse"] for r in rows), 2),
            "hot_overwrite_med_us": round(statistics.median(r["hot_overwrite"] for r in rows), 2),
            "mixed_skew_med_us": round(statistics.median(r["mixed_skew"] for r in rows), 2),
            "read_heavy_kv_med_us": round(statistics.median(r["read_heavy_kv"] for r in rows), 2),
            "train_minimax_ratio_med": round(statistics.median(mm_ratios), 4),
            "ood_minimax_ratio_med": round(statistics.median(ood_ratios), 4),
            "configs_picked": [r["cfg_str"] for r in rows],
        }

    meas_csv = os.path.join(out_dir, "measurements-v60.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    search_csv = os.path.join(out_dir, "search-v60.csv")
    with open(search_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(search_logs[0].keys()))
        w.writeheader()
        w.writerows(search_logs)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v6.0-GNO-UNI-PIPE",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "compiler": gcc_ver,
            "flags": "-O3 -march=native -std=c11 -pthread -Wall -Wextra -Werror",
        },
        "protocol": {
            "n_ops_holdout": n_ops_holdout,
            "n_trials": n_trials,
            "n_ops_train": n_ops_train,
            "search_budget": 18,
            "search_seeds": list(search_seeds),
        },
        "verification": {
            "oracle_checks": total_checks,
            "oracle_mismatches": oracle_mismatches,
        },
        "regimes": summary_regimes,
        "search_comparison_b18": search_summary,
        "artifacts_sha256": {
            "measurements-v60.csv": _sha256_file(meas_csv)[:12],
            "search-v60.csv": _sha256_file(search_csv)[:12],
            "v60_kernel.c": _sha256_file(os.path.join(out_dir, "v60_kernel.c"))[:12],
            "gno_v60_uni_pipe_megakernel.cu": _sha256_file(os.path.join(out_dir, "gno_v60_uni_pipe_megakernel.cu"))[:12],
        },
    }

    sum_json = os.path.join(out_dir, "summary-v60.json")
    with open(sum_json, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    s = run_v60_experiment()
    print(json.dumps(s, indent=2))
