"""GPU-Native OS v6.6 (`GNO-HEAVY-LPT-66`): Breaking Zipfian Skew Stragglers via Disjoint Heavy-Hitter LPT Placement."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from typing import Any, Dict, List

from experiments.v60.oracle_v60 import generate_v60_trace
from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v62.experiment import _stats
from experiments.v65.runtime import (
    GnoV65NativeKernel,
    eval_v65_xor_oracle,
    preshard_ops,
)
from experiments.v66.runtime import (
    GnoV66NativeKernel,
    calibrate_heavy_hitter_router,
    preshard_ops_lpt,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_v66_experiment(
    out_dir: str | None = None,
    n_ops_holdout: int = 184_320,
    n_trials: int = 15,
) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    k60 = GnoV60NativeKernel()
    k65 = GnoV65NativeKernel()
    k66 = GnoV66NativeKernel()

    kv_regimes = ("massive_sparse", "hot_overwrite", "mixed_skew", "read_heavy_kv")
    cfg_default = {
        "probe_mode": 2,
        "load_factor_pct": 70,
        "promote_thresh": 16,
        "prefetch_k": 8,
        "l2_gate_kb": 1024,
        "reuse_thresh_pct": 65,
        "spin_iters": 4000,
    }

    raw_rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    total_checks = 0
    summary_regimes: Dict[str, Dict[str, Any]] = {}

    for r_name in kv_regimes:
        train_ops, _, _ = generate_v60_trace(r_name, n_ops=16_384, seed=42, ood=False)
        router_2w = calibrate_heavy_hitter_router(train_ops, n_shards=2, top_h=32, min_heavy_share=0.005)

        ops_list, packed_full, est_u = generate_v60_trace(r_name, n_ops=n_ops_holdout, seed=9001, ood=True)
        oracle = eval_v65_xor_oracle(ops_list)

        s1_ops, s1_idx, s1_cnt = preshard_ops(ops_list, 1)
        h2_ops, h2_idx, h2_cnt = preshard_ops(ops_list, 2)
        l2_ops, l2_idx, l2_cnt = preshard_ops_lpt(ops_list, router_2w)

        variants = ["posix_1w", "v65_hash_2w", "v66_lpt_1w", "v66_lpt_2w"]
        times: Dict[str, List[float]] = {v: [] for v in variants}

        def _exec(v: str) -> Dict[str, Any]:
            if v == "posix_1w":
                return k60.run_trace(packed_full, n_ops_holdout, est_u, mode="posix_pipe_criu", config={"load_factor_pct": 70})
            if v == "v65_hash_2w":
                return k65.run_presharded(h2_ops, h2_idx, h2_cnt, est_u, config=cfg_default)
            if v == "v66_lpt_1w":
                return k66.run_presharded(s1_ops, s1_idx, s1_cnt, est_u, config=cfg_default)
            return k66.run_presharded(l2_ops, l2_idx, l2_cnt, est_u, config=cfg_default)

        for _ in range(2):
            for v in variants:
                _exec(v)

        for trial in range(n_trials):
            shift = trial % len(variants)
            order = variants[shift:] + variants[:shift]
            for v in order:
                res = _exec(v)
                total_checks += 1
                if v == "posix_1w":
                    match = (res["kv_hash"] == oracle["kv_hash"])
                else:
                    match = (
                        res["kv_hash"] == oracle["kv_hash"]
                        and res["out_xor"] == oracle["out_xor"]
                        and res["final_xor_hash"] == oracle["final_xor_hash"]
                    )
                if not match:
                    oracle_mismatches += 1
                times[v].append(res["elapsed_us"])
                raw_rows.append({
                    "regime": r_name,
                    "variant": v,
                    "trial": trial,
                    "elapsed_us": round(res["elapsed_us"], 3),
                    "ns_per_op": round(res["ns_per_op"], 3),
                    "m_ops_per_sec": round(res["m_ops_per_sec"], 3),
                    "oracle_match": int(match),
                })

        posix_med = _stats(times["posix_1w"])["median"]
        w1_med = _stats(times["v66_lpt_1w"])["median"]
        v65_med = _stats(times["v65_hash_2w"])["median"]
        r_sum: Dict[str, Any] = {
            "heavy_keys_calibrated": len(router_2w.heavy_map),
            "hash_2w_max_shard_frac": round(max(h2_cnt) / sum(h2_cnt), 4),
            "lpt_2w_max_shard_frac": round(max(l2_cnt) / sum(l2_cnt), 4),
        }
        for v in variants:
            st = _stats(times[v])
            r_sum[v] = {
                "median_us": round(st["median"], 2),
                "iqr_us": round(st["iqr"], 2),
                "p95_us": round(st["p95"], 2),
                "ns_per_op": round((st["median"] * 1000.0) / n_ops_holdout, 2),
                "m_ops_per_sec": round(n_ops_holdout / max(st["median"], 1e-6), 2),
                "speedup_vs_posix": round(posix_med / max(st["median"], 1e-6), 2),
                "speedup_vs_v66_1w": round(w1_med / max(st["median"], 1e-6), 3),
                "speedup_vs_v65_2w": round(v65_med / max(st["median"], 1e-6), 3),
            }
        summary_regimes[r_name] = r_sum

    meas_csv = os.path.join(out_dir, "measurements-v66.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v6.6-GNO-HEAVY-LPT-66",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "verification": {"oracle_checks": total_checks, "oracle_mismatches": oracle_mismatches},
        "regimes": summary_regimes,
        "artifacts_sha256": {
            "measurements-v66.csv": _sha256_file(meas_csv)[:12],
            "v66_kernel.c": _sha256_file(os.path.join(out_dir, "v66_kernel.c"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v66.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v66_experiment(), indent=2))
