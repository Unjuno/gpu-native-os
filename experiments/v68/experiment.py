"""GPU-Native OS v6.8 (`GNO-ZERO-BARRIER-68`): Eliminating 38 Inter-Epoch Futex Barriers + L1 Dirty-Bypass Across All 6 Regimes."""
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
from experiments.v66.runtime import calibrate_heavy_hitter_router
from experiments.v67.oracle_v67 import eval_v67_uni_xor_oracle
from experiments.v67.runtime import (
    GnoV67NativeKernel,
    calibrate_asid_lpt_map,
    compile_v67_epochs,
)
from experiments.v68.runtime import GnoV68NativeKernel


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_v68_experiment(
    out_dir: str | None = None,
    n_ops_holdout: int = 184_320,
    n_trials: int = 15,
) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    k60 = GnoV60NativeKernel()
    k67 = GnoV67NativeKernel()
    k68 = GnoV68NativeKernel()

    all_regimes = (
        "burst_ipc_crash_rec",
        "cas_tx_contention",
        "hot_overwrite",
        "mixed_skew",
        "read_heavy_kv",
        "massive_sparse",
    )
    cfg_default = {
        "probe_mode": 2,
        "load_factor_pct": 70,
        "promote_thresh": 16,
        "prefetch_k": 8,
        "l2_gate_kb": 1024,
        "reuse_thresh_pct": 65,
    }

    raw_rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    total_checks = 0
    summary_regimes: Dict[str, Dict[str, Any]] = {}

    for r_name in all_regimes:
        train_ops, _, _ = generate_v60_trace(r_name, n_ops=16_384, seed=42, ood=False)
        ops_list, packed_full, est_u = generate_v60_trace(r_name, n_ops=n_ops_holdout, seed=9001, ood=True)
        oracle = eval_v67_uni_xor_oracle(ops_list)

        if r_name == "burst_ipc_crash_rec":
            asid_map = calibrate_asid_lpt_map(train_ops, n_shards=2)
            comp_1w = compile_v67_epochs(ops_list, n_shards=1, routing_mode="asid_lpt")
            comp_2w = compile_v67_epochs(ops_list, n_shards=2, routing_mode="asid_lpt", asid_map=asid_map)
            routing_used = "asid_lpt_2w_async"
        elif r_name == "cas_tx_contention":
            comp_1w = compile_v67_epochs(ops_list, n_shards=1, routing_mode="asid_lpt")
            comp_2w = comp_1w
            routing_used = "single_asid_tx_1w_bypass"
        else:
            key_router = calibrate_heavy_hitter_router(train_ops, n_shards=2, top_h=32, min_heavy_share=0.005)
            comp_1w = compile_v67_epochs(ops_list, n_shards=1, routing_mode="key_lpt")
            comp_2w = compile_v67_epochs(ops_list, n_shards=2, routing_mode="key_lpt", key_router=key_router)
            routing_used = "key_lpt_2w_async"

        variants = ["posix_1w", "v67_barrier", "v68_async_1w", "v68_async_opt"]
        times: Dict[str, List[float]] = {v: [] for v in variants}
        ckpts: Dict[str, List[float]] = {v: [] for v in variants}
        recs: Dict[str, List[float]] = {v: [] for v in variants}

        def _exec(v: str) -> Dict[str, Any]:
            if v == "posix_1w":
                return k60.run_trace(packed_full, n_ops_holdout, est_u, mode="posix_pipe_criu", config={"load_factor_pct": 70})
            if v == "v67_barrier":
                return k67.run_compiled(comp_2w, est_u, config=cfg_default)
            if v == "v68_async_1w":
                return k68.run_compiled(comp_1w, est_u, config=cfg_default)
            return k68.run_compiled(comp_2w, est_u, config=cfg_default)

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
                        and res["ipc_xor"] == oracle["ipc_xor"]
                        and res["final_uni_hash"] == oracle["final_uni_hash"]
                    )
                if not match:
                    oracle_mismatches += 1
                times[v].append(res["elapsed_us"])
                ckpts[v].append(res.get("ckpt_us", 0.0))
                recs[v].append(res.get("recover_us", 0.0))
                raw_rows.append({
                    "regime": r_name,
                    "variant": v,
                    "trial": trial,
                    "elapsed_us": round(res["elapsed_us"], 3),
                    "ckpt_us": round(res.get("ckpt_us", 0.0), 3),
                    "recover_us": round(res.get("recover_us", 0.0), 3),
                    "ns_per_op": round(res["ns_per_op"], 3),
                    "m_ops_per_sec": round(res["m_ops_per_sec"], 3),
                    "oracle_match": int(match),
                })

        posix_med = _stats(times["posix_1w"])["median"]
        w1_med = _stats(times["v68_async_1w"])["median"]
        v67_med = _stats(times["v67_barrier"])["median"]
        r_sum: Dict[str, Any] = {
            "routing": routing_used,
            "n_epochs": len(comp_2w["epochs"]),
        }
        for v in variants:
            st = _stats(times[v])
            r_sum[v] = {
                "median_us": round(st["median"], 2),
                "iqr_us": round(st["iqr"], 2),
                "p95_us": round(st["p95"], 2),
                "ckpt_median_us": round(_stats(ckpts[v])["median"], 2),
                "recover_median_us": round(_stats(recs[v])["median"], 2),
                "ns_per_op": round((st["median"] * 1000.0) / n_ops_holdout, 2),
                "m_ops_per_sec": round(n_ops_holdout / max(st["median"], 1e-6), 2),
                "speedup_vs_posix": round(posix_med / max(st["median"], 1e-6), 2),
                "speedup_vs_1w": round(w1_med / max(st["median"], 1e-6), 3),
                "speedup_vs_v67": round(v67_med / max(st["median"], 1e-6), 3),
            }
        summary_regimes[r_name] = r_sum

    meas_csv = os.path.join(out_dir, "measurements-v68.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v6.8-GNO-ZERO-BARRIER-68",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "verification": {"oracle_checks": total_checks, "oracle_mismatches": oracle_mismatches},
        "regimes": summary_regimes,
        "artifacts_sha256": {
            "measurements-v68.csv": _sha256_file(meas_csv)[:12],
            "v68_kernel.c": _sha256_file(os.path.join(out_dir, "v68_kernel.c"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v68.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v68_experiment(), indent=2))
