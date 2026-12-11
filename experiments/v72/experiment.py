"""GPU-Native OS v7.2 (`GNO-HYBRID-OS-72`): End-to-End Hybrid OS Benchmark (Multi-ASID IPC/Crash-Rec + Affine Scheduler Loop)."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import time
from typing import Any, Dict, List

from experiments.v62.experiment import _stats
from experiments.v67.runtime import calibrate_asid_lpt_map, compile_v67_epochs
from experiments.v72.hybrid_os import (
    GnoV72HybridOS,
    eval_v72_hybrid_oracle,
    generate_v72_hybrid_workload,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_v72_experiment(out_dir: str | None = None, n_trials: int = 15) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    os_eng = GnoV72HybridOS()

    wl = generate_v72_hybrid_workload(
        n_os_ops=92_160,
        sched_dim=16,
        sched_ops_per_tick=256,
        sched_ticks=4_096,
        seed=7201,
    )
    oracle = eval_v72_hybrid_oracle(wl, verify_full_sched_python=False)
    asid_map = calibrate_asid_lpt_map(wl["train_os"], n_shards=2)
    comp_s1_1w = compile_v67_epochs(wl["stage1_ops"], n_shards=1, routing_mode="asid_lpt")
    comp_s1_2w = compile_v67_epochs(wl["stage1_ops"], n_shards=2, routing_mode="asid_lpt", asid_map=asid_map)

    variants = ["posix_scalar_os", "gno_v72_hybrid_1w", "gno_v72_hybrid_2w"]
    k_times: Dict[str, List[float]] = {v: [] for v in variants}
    s1_times: Dict[str, List[float]] = {v: [] for v in variants}
    s2_times: Dict[str, List[float]] = {v: [] for v in variants}
    raw_rows: List[Dict[str, Any]] = []
    checks = 0
    mismatches = 0

    def _exec(v: str) -> Dict[str, Any]:
        if v == "posix_scalar_os":
            return os_eng.run_baseline_posix_scalar(wl)
        if v == "gno_v72_hybrid_1w":
            return os_eng.run_hybrid_gno(wl, comp_s1_1w, n_shards=1)
        return os_eng.run_hybrid_gno(wl, comp_s1_2w, n_shards=2)

    for _ in range(2):
        for v in variants:
            _exec(v)

    for trial in range(n_trials):
        shift = trial % len(variants)
        order = variants[shift:] + variants[:shift]
        for v in order:
            res = _exec(v)
            checks += 1
            match = (res["hybrid_digest"] == oracle["hybrid_digest"])
            if not match:
                mismatches += 1
            k_times[v].append(res["kernel_us"])
            s1_times[v].append(res["stage1_us"])
            s2_times[v].append(res["stage2_us"])
            raw_rows.append({
                "variant": v,
                "trial": trial,
                "stage1_us": round(res["stage1_us"], 3),
                "stage2_us": round(res["stage2_us"], 3),
                "stage3_us": round(res["stage3_us"], 3),
                "kernel_us": round(res["kernel_us"], 3),
                "oracle_match": int(match),
            })

    base_med = _stats(k_times["posix_scalar_os"])["median"]
    total_logical_ops = len(wl["stage1_ops"]) + wl["sched_ops_per_tick"] * wl["sched_ticks"] + wl["sched_dim"]
    v_sum: Dict[str, Any] = {}
    for v in variants:
        st = _stats(k_times[v])
        v_sum[v] = {
            "kernel_median_us": round(st["median"], 2),
            "kernel_iqr_us": round(st["iqr"], 2),
            "kernel_p95_us": round(st["p95"], 2),
            "stage1_median_us": round(_stats(s1_times[v])["median"], 2),
            "stage2_median_us": round(_stats(s2_times[v])["median"], 2),
            "logical_m_ops_per_sec": round(total_logical_ops / max(st["median"], 1e-6), 2),
            "speedup_vs_posix_scalar": round(base_med / max(st["median"], 1e-6), 2),
        }

    meas_csv = os.path.join(out_dir, "measurements-v72.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v7.2-GNO-HYBRID-OS-72",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "workload": {
            "stage1_os_ops": len(wl["stage1_ops"]),
            "stage2_sched_logical_ops": wl["sched_ops_per_tick"] * wl["sched_ticks"],
            "stage3_commit_ops": wl["sched_dim"],
            "total_logical_ops": total_logical_ops,
        },
        "verification": {"oracle_checks": checks, "oracle_mismatches": mismatches},
        "variants": v_sum,
        "artifacts_sha256": {
            "measurements-v72.csv": _sha256_file(meas_csv)[:12],
            "hybrid_os.py": _sha256_file(os.path.join(out_dir, "hybrid_os.py"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v72.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v72_experiment(), indent=2))
