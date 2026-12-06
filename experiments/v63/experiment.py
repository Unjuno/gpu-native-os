"""GPU-Native OS v6.3 (`GNO-PARETO-63`) 6-Regime Benchmark & 3-Regime Basis B=18 Search Comparison."""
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

from experiments.v60.mm_nig_ts_v2 import HierarchicalNIGModel, _dot
from experiments.v60.oracle_v60 import (
    REGIME_NAMES,
    eval_v60_python_oracle,
    generate_v60_trace,
)
from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v61.runtime import GnoV61NativeKernel
from experiments.v62.experiment import (
    V62Config,
    _maximin_v62,
    _stats,
    build_v62_search_space,
    extract_v62_features,
)
from experiments.v62.runtime import GnoV62NativeKernel
from experiments.v63.runtime import GnoV63NativeKernel


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_mm_nig_ts_v3_triplets(
    k63: GnoV63NativeKernel,
    cands: Sequence[V62Config],
    train_traces: Dict[int, Tuple[bytes, int, int]],
    budget: int = 18,
    seed: int = 42,
) -> V62Config:
    """3-Regime Contrasting Basis (6 triplets = B=18): 2 maximin warm-start triplets + 4 NIG-TS triplets."""
    rng = random.Random(seed)
    r_keys = sorted(train_traces.keys())
    R = len(r_keys)
    phis = [extract_v62_features(c) for c in cands]
    model = HierarchicalNIGModel(num_regimes=R, d=10)

    n_triplets = budget // R
    warm_idxs = _maximin_v62(cands, 2, rng)
    obs: Dict[int, List[float]] = {}
    best_z = [math.inf] * R
    tried = set()

    for t in range(n_triplets):
        if t < len(warm_idxs):
            ci = warm_idxs[t]
        else:
            frac = (t - len(warm_idxs)) / max(n_triplets - len(warm_idxs), 1)
            tau = 0.20 + 0.30 * (1.0 + math.cos(math.pi * frac))
            betas = model.sample_regime_betas(rng, temperature=tau)
            sz = [[_dot(phi, betas[r]) for r in range(R)] for phi in phis]
            zs = [min(best_z[r], min(row[r] for row in sz)) - 0.01 for r in range(R)]
            elig = [i for i in range(len(cands)) if i not in tried]
            ci = min(
                elig,
                key=lambda i: max(sz[i][r] - zs[r] for r in range(R))
                + 0.05 * sum(sz[i][r] - zs[r] for r in range(R)),
            )

        tried.add(ci)
        z_vec: List[float] = []
        for rr in range(R):
            packed, n_ops, est_u = train_traces[r_keys[rr]]
            res = k63.run_trace(packed, n_ops, est_u, config=cands[ci].to_c_dict())
            z = math.log(max(res["elapsed_us"], 1e-6))
            model.update(phis[ci], rr, z)
            z_vec.append(z)
            if z < best_z[rr]:
                best_z[rr] = z
        obs[ci] = z_vec

    zs = [min(obs[c][r] for c in obs) for r in range(R)]
    best_ci = min(
        obs.keys(),
        key=lambda c: max(obs[c][r] - zs[r] for r in range(R))
        + 0.05 * sum(obs[c][r] - zs[r] for r in range(R)),
    )
    return cands[best_ci]


def run_v63_experiment(
    out_dir: str | None = None,
    n_ops_holdout: int = 184_320,
    n_trials: int = 15,
    n_ops_train: int = 32_768,
    search_seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    k60 = GnoV60NativeKernel()
    k61 = GnoV61NativeKernel()
    k62 = GnoV62NativeKernel()
    k63 = GnoV63NativeKernel()

    holdout_traces: Dict[str, Tuple[bytes, int, int, Dict[str, int]]] = {}
    for r_id, r_name in enumerate(REGIME_NAMES):
        ops_list, packed, est_u = generate_v60_trace(r_id, n_ops=n_ops_holdout, seed=9001, ood=True)
        oracle = eval_v60_python_oracle(ops_list)
        holdout_traces[r_name] = (packed, n_ops_holdout, est_u, oracle)

    variants = [
        ("posix_pipe_criu", "v60", "posix_pipe_criu", {"load_factor_pct": 70}),
        ("v61_adapt_l1", "v61", "gno_v61_adapt_l1", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 8, "l2_gate_kb": 1024, "reuse_thresh_pct": 65}),
        ("v62_dual_path", "v62", "gno_v62_dual_path", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 8, "l2_gate_kb": 1024, "reuse_thresh_pct": 65}),
        ("v63_pareto", "v63", "gno_v63_pareto", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 8, "l2_gate_kb": 1024, "reuse_thresh_pct": 65}),
    ]

    raw_rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    total_checks = 0
    summary_regimes: Dict[str, Dict[str, Any]] = {}

    for r_name in REGIME_NAMES:
        packed, n_ops, est_u, oracle = holdout_traces[r_name]
        times: Dict[str, List[float]] = {v[0]: [] for v in variants}
        ckpts: Dict[str, List[float]] = {v[0]: [] for v in variants}
        recs: Dict[str, List[float]] = {v[0]: [] for v in variants}

        for _ in range(2):
            for _, eng, mode, cfg in variants:
                if eng == "v60":
                    k60.run_trace(packed, n_ops, est_u, mode=mode, config=cfg)
                elif eng == "v61":
                    k61.run_trace(packed, n_ops, est_u, config=cfg)
                elif eng == "v62":
                    k62.run_trace(packed, n_ops, est_u, config=cfg)
                else:
                    k63.run_trace(packed, n_ops, est_u, config=cfg)

        for trial in range(n_trials):
            shift = trial % len(variants)
            order = variants[shift:] + variants[:shift]
            for v_name, eng, mode, cfg in order:
                if eng == "v60":
                    res = k60.run_trace(packed, n_ops, est_u, mode=mode, config=cfg)
                elif eng == "v61":
                    res = k61.run_trace(packed, n_ops, est_u, config=cfg)
                elif eng == "v62":
                    res = k62.run_trace(packed, n_ops, est_u, config=cfg)
                else:
                    res = k63.run_trace(packed, n_ops, est_u, config=cfg)
                total_checks += 1
                match = (
                    res["kv_hash"] == oracle["kv_hash"]
                    and res["ipc_hash"] == oracle["ipc_hash"]
                    and res["out_hash"] == oracle["out_hash"]
                    and res["final_hash"] == oracle["final_hash"]
                )
                if not match:
                    oracle_mismatches += 1
                times[v_name].append(res["elapsed_us"])
                ckpts[v_name].append(res["ckpt_us"])
                recs[v_name].append(res["recover_us"])
                raw_rows.append({
                    "regime": r_name,
                    "variant": v_name,
                    "trial": trial,
                    "elapsed_us": round(res["elapsed_us"], 3),
                    "ns_per_op": round(res["ns_per_op"], 3),
                    "prefetch_k_used": res["prefetch_k_used"],
                    "oracle_match": int(match),
                })

        posix_med = _stats(times["posix_pipe_criu"])["median"]
        v61_med = _stats(times["v61_adapt_l1"])["median"]
        v62_med = _stats(times["v62_dual_path"])["median"]
        r_sum: Dict[str, Any] = {}
        for v_name, _, _, _ in variants:
            st = _stats(times[v_name])
            r_sum[v_name] = {
                "median_us": round(st["median"], 2),
                "iqr_us": round(st["iqr"], 2),
                "p95_us": round(st["p95"], 2),
                "ns_per_op": round((st["median"] * 1000.0) / n_ops, 2),
                "speedup_vs_posix": round(posix_med / max(st["median"], 1e-6), 2),
                "speedup_vs_v61": round(v61_med / max(st["median"], 1e-6), 3),
                "speedup_vs_v62": round(v62_med / max(st["median"], 1e-6), 3),
                "ckpt_median_us": round(_stats(ckpts[v_name])["median"], 2),
                "recover_median_us": round(_stats(recs[v_name])["median"], 2),
            }
        summary_regimes[r_name] = r_sum

    train_traces: Dict[int, Tuple[bytes, int, int]] = {}
    for r_id in (1, 2, 3):
        _, packed, est_u = generate_v60_trace(r_id, n_ops=n_ops_train, seed=1001, ood=False)
        train_traces[r_id] = (packed, n_ops_train, est_u)

    cands = build_v62_search_space()
    methods = ("v63_mm_nig_ts_v3_3r", "random_1x_3r", "lhs_3r")
    eval_rows: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    all_eval = ("massive_sparse", "hot_overwrite", "mixed_skew", "read_heavy_kv", "cas_tx_contention", "burst_ipc_crash_rec")

    for seed in search_seeds:
        for m in methods:
            if m == "v63_mm_nig_ts_v3_3r":
                best_cfg = run_mm_nig_ts_v3_triplets(k63, cands, train_traces, budget=18, seed=seed)
            else:
                rng = random.Random(seed)
                chosen = _maximin_v62(cands, 6, rng) if m == "lhs_3r" else rng.sample(range(len(cands)), 6)
                ob: Dict[int, List[float]] = {}
                for ci in chosen:
                    ob[ci] = []
                    for r_id in (1, 2, 3):
                        packed, n_ops, est_u = train_traces[r_id]
                        res = k63.run_trace(packed, n_ops, est_u, config=cands[ci].to_c_dict())
                        ob[ci].append(math.log(max(res["elapsed_us"], 1e-6)))
                zs = [min(ob[c][r] for c in chosen) for r in range(3)]
                bi = min(chosen, key=lambda c: max(ob[c][r] - zs[r] for r in range(3)) + 0.05 * sum(ob[c][r] - zs[r] for r in range(3)))
                best_cfg = cands[bi]

            cdict = best_cfg.to_c_dict()
            sc: Dict[str, Any] = {
                "cfg": f"{best_cfg.probe_mode}/lf{best_cfg.load_factor_pct}/k{best_cfg.prefetch_k}/g{best_cfg.l2_gate_kb}/r{best_cfg.reuse_thresh_pct}"
            }
            for rn in all_eval:
                packed, n_ops, est_u, _ = holdout_traces[rn]
                sc[rn] = statistics.median(
                    k63.run_trace(packed, n_ops, est_u, config=cdict)["elapsed_us"]
                    for _ in range(3)
                )
            eval_rows[m].append(sc)

    ref_min = {rn: min(row[rn] for m in methods for row in eval_rows[m]) for rn in all_eval}
    search_summary: Dict[str, Any] = {}
    for m in methods:
        rows = eval_rows[m]
        tr_mm = [max(r[rn] / ref_min[rn] for rn in ("hot_overwrite", "mixed_skew", "read_heavy_kv")) for r in rows]
        ood_mm = [max(r[rn] / ref_min[rn] for rn in ("massive_sparse", "cas_tx_contention", "burst_ipc_crash_rec")) for r in rows]
        search_summary[m] = {
            "train_minimax_ratio_med": round(statistics.median(tr_mm), 4),
            "ood_minimax_ratio_med": round(statistics.median(ood_mm), 4),
            "massive_sparse_med_us": round(statistics.median(r["massive_sparse"] for r in rows), 2),
            "mixed_skew_med_us": round(statistics.median(r["mixed_skew"] for r in rows), 2),
            "read_heavy_kv_med_us": round(statistics.median(r["read_heavy_kv"] for r in rows), 2),
            "configs_picked": [r["cfg"] for r in rows],
        }

    meas_csv = os.path.join(out_dir, "measurements-v63.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v6.3-GNO-PARETO-63",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver},
        "verification": {"oracle_checks": total_checks, "oracle_mismatches": oracle_mismatches},
        "regimes": summary_regimes,
        "search_comparison_b18_3r": search_summary,
        "artifacts_sha256": {
            "measurements-v63.csv": _sha256_file(meas_csv)[:12],
            "v63_kernel.c": _sha256_file(os.path.join(out_dir, "v63_kernel.c"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v63.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v63_experiment(), indent=2))
