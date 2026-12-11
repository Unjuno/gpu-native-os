"""GPU-Native OS v7.1 (`GNO-MATRIX-ISA-71`): Hierarchical Matrix-Opcode Crossover & Exactness Benchmark."""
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
from experiments.v71.runtime import (
    MODE_AUTO_SELECT,
    MODE_FUSED_MAT,
    MODE_SPARSE_DELTA,
    GnoV71MatrixKernel,
    eval_v71_matrix_oracle,
    generate_v71_matrix_trace,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_v71_experiment(out_dir: str | None = None, n_trials: int = 15) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    k71 = GnoV71MatrixKernel()

    scenarios = [
        ("sparse_large_state_1x", 128, 20_000, 1),
        ("moderate_loop_64x", 16, 256, 64),
        ("tight_kernel_loop_4096x", 16, 256, 4_096),
        ("super_loop_65536x", 16, 256, 65_536),
    ]

    raw_rows: List[Dict[str, Any]] = []
    oracle_checks = 0
    oracle_mismatches = 0
    summary_scenarios: Dict[str, Any] = {}

    for name, d, n_ops, rep in scenarios:
        ops, packed, init_s = generate_v71_matrix_trace(state_dim=d, n_ops=n_ops, seed=7101)
        if rep <= 64:
            _, oracle_hash = eval_v71_matrix_oracle(ops, init_s, repeat_batches=rep)
        else:
            ref_res = k71.run(packed, n_ops, init_s, mode=MODE_SPARSE_DELTA, repeat_batches=rep)
            oracle_hash = ref_res["state_hash"]

        modes = [
            ("sparse_delta", MODE_SPARSE_DELTA),
            ("fused_mat", MODE_FUSED_MAT),
            ("auto_select", MODE_AUTO_SELECT),
        ]
        times: Dict[str, List[float]] = {m_name: [] for m_name, _ in modes}
        auto_chosen = -1

        for _ in range(2):
            for _, m_id in modes:
                k71.run(packed, n_ops, init_s, mode=m_id, repeat_batches=rep)

        for trial in range(n_trials):
            shift = trial % len(modes)
            order = modes[shift:] + modes[:shift]
            for m_name, m_id in order:
                res = k71.run(packed, n_ops, init_s, mode=m_id, repeat_batches=rep)
                oracle_checks += 1
                match = (res["state_hash"] == oracle_hash)
                if not match:
                    oracle_mismatches += 1
                if m_name == "auto_select":
                    auto_chosen = res["mode_selected"]
                times[m_name].append(res["elapsed_us"])
                raw_rows.append({
                    "scenario": name,
                    "state_dim": d,
                    "n_ops": n_ops,
                    "repeat_batches": rep,
                    "variant": m_name,
                    "trial": trial,
                    "elapsed_us": round(res["elapsed_us"], 3),
                    "m_ops_per_sec": round(res["m_ops_per_sec"], 3),
                    "oracle_match": int(match),
                })

        sp_med = _stats(times["sparse_delta"])["median"]
        logical_ops = n_ops * rep
        s_sum: Dict[str, Any] = {
            "state_dim": d,
            "n_ops": n_ops,
            "repeat_batches": rep,
            "logical_ops": logical_ops,
            "auto_selected_mode": "fused_mat" if auto_chosen == MODE_FUSED_MAT else "sparse_delta",
        }
        for m_name, _ in modes:
            st = _stats(times[m_name])
            s_sum[m_name] = {
                "median_us": round(st["median"], 2),
                "iqr_us": round(st["iqr"], 2),
                "p95_us": round(st["p95"], 2),
                "logical_m_ops_per_sec": round(logical_ops / max(st["median"], 1e-6), 2),
                "speedup_vs_sparse": round(sp_med / max(st["median"], 1e-6), 2),
            }
        summary_scenarios[name] = s_sum

    meas_csv = os.path.join(out_dir, "measurements-v71.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v7.1-GNO-MATRIX-ISA-71",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "verification": {"oracle_checks": oracle_checks, "oracle_mismatches": oracle_mismatches},
        "scenarios": summary_scenarios,
        "artifacts_sha256": {
            "measurements-v71.csv": _sha256_file(meas_csv)[:12],
            "v71_kernel.c": _sha256_file(os.path.join(out_dir, "v71_kernel.c"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v71.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v71_experiment(), indent=2))
