"""GPU-Native OS v6.9 (`GNO-DRIFT-REBAL-69`): Evaluating Online Space-Saving Rebalancing & O(|Delta H|) Migration under Non-Stationary Drift."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from typing import Any, Dict, List

from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v62.experiment import _stats
from experiments.v67.oracle_v67 import eval_v67_uni_xor_oracle
from experiments.v69.runtime import (
    GnoV69NativeKernel,
    compile_v69_adaptive_epochs,
    generate_drift_skew_trace,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_v69_experiment(
    out_dir: str | None = None,
    n_ops: int = 184_320,
    n_trials: int = 15,
) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    k60 = GnoV60NativeKernel()
    k69 = GnoV69NativeKernel()

    ops_list, packed_full, est_u = generate_drift_skew_trace(n_ops=n_ops, n_phases=4, seed=9001)
    oracle = eval_v67_uni_xor_oracle(ops_list)

    comp_1w = compile_v69_adaptive_epochs(ops_list, n_shards=1, epoch_size=46_080, adaptive=False)
    comp_static_2w = compile_v69_adaptive_epochs(ops_list, n_shards=2, epoch_size=46_080, adaptive=False)
    comp_adapt_2w = compile_v69_adaptive_epochs(ops_list, n_shards=2, epoch_size=46_080, probe_window=1_024, top_h=32, adaptive=True)

    variants = ["posix_1w", "v69_1w", "v69_static_hash_2w", "v69_drift_adapt_2w"]
    times: Dict[str, List[float]] = {v: [] for v in variants}
    migs_us: Dict[str, List[float]] = {v: [] for v in variants}
    raw_rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    total_checks = 0
    last_mig_cnt = 0

    def _exec(v: str) -> Dict[str, Any]:
        if v == "posix_1w":
            return k60.run_trace(packed_full, n_ops, est_u, mode="posix_pipe_criu", config={"load_factor_pct": 70})
        if v == "v69_1w":
            return k69.run_compiled(comp_1w, est_u)
        if v == "v69_static_hash_2w":
            return k69.run_compiled(comp_static_2w, est_u)
        return k69.run_compiled(comp_adapt_2w, est_u)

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
                    and res["final_uni_hash"] == oracle["final_uni_hash"]
                )
            if not match:
                oracle_mismatches += 1
            if v == "v69_drift_adapt_2w":
                last_mig_cnt = res["total_migrations"]
            times[v].append(res["elapsed_us"])
            migs_us[v].append(res.get("migration_us", 0.0))
            raw_rows.append({
                "regime": "drift_skew_shift_4phase",
                "variant": v,
                "trial": trial,
                "elapsed_us": round(res["elapsed_us"], 3),
                "migration_us": round(res.get("migration_us", 0.0), 3),
                "ns_per_op": round(res["ns_per_op"], 3),
                "m_ops_per_sec": round(res["m_ops_per_sec"], 3),
                "oracle_match": int(match),
            })

    posix_med = _stats(times["posix_1w"])["median"]
    w1_med = _stats(times["v69_1w"])["median"]
    stat_med = _stats(times["v69_static_hash_2w"])["median"]
    v_sum: Dict[str, Any] = {}
    for v in variants:
        st = _stats(times[v])
        v_sum[v] = {
            "median_us": round(st["median"], 2),
            "iqr_us": round(st["iqr"], 2),
            "p95_us": round(st["p95"], 2),
            "migration_median_us": round(_stats(migs_us[v])["median"], 2),
            "ns_per_op": round((st["median"] * 1000.0) / n_ops, 2),
            "m_ops_per_sec": round(n_ops / max(st["median"], 1e-6), 2),
            "speedup_vs_posix": round(posix_med / max(st["median"], 1e-6), 2),
            "speedup_vs_1w": round(w1_med / max(st["median"], 1e-6), 3),
            "speedup_vs_static_2w": round(stat_med / max(st["median"], 1e-6), 3),
        }

    meas_csv = os.path.join(out_dir, "measurements-v69.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v6.9-GNO-DRIFT-REBAL-69",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "verification": {"oracle_checks": total_checks, "oracle_mismatches": oracle_mismatches},
        "drift_balance": {
            "static_2w_phase_max_frac": comp_static_2w["phase_imbalances"],
            "adapt_2w_phase_max_frac": comp_adapt_2w["phase_imbalances"],
            "planned_migrations": comp_adapt_2w["total_planned_migs"],
            "executed_live_key_migrations": last_mig_cnt,
        },
        "variants": v_sum,
        "artifacts_sha256": {
            "measurements-v69.csv": _sha256_file(meas_csv)[:12],
            "v69_kernel.c": _sha256_file(os.path.join(out_dir, "v69_kernel.c"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v69.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v69_experiment(), indent=2))
