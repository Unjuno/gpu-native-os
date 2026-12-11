"""GPU-Native OS v6.4 (`GNO-SHARD-64`) Multi-Shard Spatial Partitioning Scaling Benchmark (1w vs 2w vs v6.3 vs Fair POSIX)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from typing import Any, Dict, List, Tuple

from experiments.v60.oracle_v60 import (
    REGIME_NAMES,
    eval_v60_python_oracle,
    generate_v60_trace,
)
from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v62.experiment import _stats
from experiments.v63.runtime import GnoV63NativeKernel
from experiments.v64.runtime import GnoV64NativeKernel


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_v64_experiment(
    out_dir: str | None = None,
    n_ops_holdout: int = 184_320,
    n_trials: int = 15,
) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    k60 = GnoV60NativeKernel()
    k63 = GnoV63NativeKernel()
    k64 = GnoV64NativeKernel()

    holdout_traces: Dict[str, Tuple[bytes, int, int, Dict[str, int]]] = {}
    for r_id, r_name in enumerate(REGIME_NAMES):
        ops_list, packed, est_u = generate_v60_trace(r_id, n_ops=n_ops_holdout, seed=9001, ood=True)
        oracle = eval_v60_python_oracle(ops_list)
        holdout_traces[r_name] = (packed, n_ops_holdout, est_u, oracle)

    cfg_default = {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 8, "l2_gate_kb": 1024, "reuse_thresh_pct": 65}
    variants = [
        ("posix_pipe_criu", "v60", 1, {"load_factor_pct": 70}),
        ("v63_pareto_1w", "v63", 1, cfg_default),
        ("v64_shard_2w", "v64", 2, cfg_default),
        ("v64_shard_4w", "v64", 4, cfg_default),
    ]

    raw_rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    total_checks = 0
    summary_regimes: Dict[str, Dict[str, Any]] = {}

    for r_name in REGIME_NAMES:
        packed, n_ops, est_u, oracle = holdout_traces[r_name]
        times: Dict[str, List[float]] = {v[0]: [] for v in variants}

        for _ in range(2):
            for _, eng, nw, cfg in variants:
                if eng == "v60":
                    k60.run_trace(packed, n_ops, est_u, mode="posix_pipe_criu", config=cfg)
                elif eng == "v63":
                    k63.run_trace(packed, n_ops, est_u, config=cfg)
                else:
                    k64.run_trace(packed, n_ops, est_u, n_workers=nw, config=cfg)

        for trial in range(n_trials):
            shift = trial % len(variants)
            order = variants[shift:] + variants[:shift]
            for v_name, eng, nw, cfg in order:
                if eng == "v60":
                    res = k60.run_trace(packed, n_ops, est_u, mode="posix_pipe_criu", config=cfg)
                elif eng == "v63":
                    res = k63.run_trace(packed, n_ops, est_u, config=cfg)
                else:
                    res = k64.run_trace(packed, n_ops, est_u, n_workers=nw, config=cfg)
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
                raw_rows.append({
                    "regime": r_name,
                    "variant": v_name,
                    "trial": trial,
                    "elapsed_us": round(res["elapsed_us"], 3),
                    "ns_per_op": round(res["ns_per_op"], 3),
                    "m_ops_per_sec": round(res["m_ops_per_sec"], 3),
                    "oracle_match": int(match),
                })

        posix_med = _stats(times["posix_pipe_criu"])["median"]
        v63_med = _stats(times["v63_pareto_1w"])["median"]
        r_sum: Dict[str, Any] = {}
        for v_name, _, _, _ in variants:
            st = _stats(times[v_name])
            r_sum[v_name] = {
                "median_us": round(st["median"], 2),
                "iqr_us": round(st["iqr"], 2),
                "p95_us": round(st["p95"], 2),
                "ns_per_op": round((st["median"] * 1000.0) / n_ops, 2),
                "m_ops_per_sec": round(n_ops / max(st["median"], 1e-6), 2),
                "speedup_vs_posix": round(posix_med / max(st["median"], 1e-6), 2),
                "speedup_vs_1w": round(v63_med / max(st["median"], 1e-6), 3),
            }
        summary_regimes[r_name] = r_sum

    meas_csv = os.path.join(out_dir, "measurements-v64.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v6.4-GNO-SHARD-64",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "verification": {"oracle_checks": total_checks, "oracle_mismatches": oracle_mismatches},
        "regimes": summary_regimes,
        "artifacts_sha256": {
            "measurements-v64.csv": _sha256_file(meas_csv)[:12],
            "v64_kernel.c": _sha256_file(os.path.join(out_dir, "v64_kernel.c"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v64.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v64_experiment(), indent=2))
