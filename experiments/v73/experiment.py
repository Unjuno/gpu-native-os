"""GPU-Native OS v7.3 (`GNO-DAG-FUSION-73`): Automatic Flat-Bytecode DAG Compilation & Loop-Fusion Benchmark."""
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
from experiments.v73.dag_compiler import (
    GnoV73DAGCompiler,
    eval_v73_flat_vm_oracle,
    generate_v73_mixed_bytecode,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_v73_experiment(out_dir: str | None = None, n_trials: int = 10) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    compiler = GnoV73DAGCompiler()

    insts, reg_dim, est_u = generate_v73_mixed_bytecode(
        n_os_per_phase=16_384,
        sched_dim=16,
        loop_body_len=64,
        loop_repeats=2_048,
        n_mixed_phases=2,
        seed=7301,
    )
    t_comp0 = time.perf_counter()
    dag = compiler.compile_flat_stream(insts, reg_dim)
    compile_ms = (time.perf_counter() - t_comp0) * 1e3

    oracle = eval_v73_flat_vm_oracle(insts, reg_dim)

    variants = ["posix_unrolled_flat", "gno_v73_dag_fused_1w", "gno_v73_dag_fused_2w"]
    k_times: Dict[str, List[float]] = {v: [] for v in variants}
    os_times: Dict[str, List[float]] = {v: [] for v in variants}
    af_times: Dict[str, List[float]] = {v: [] for v in variants}
    raw_rows: List[Dict[str, Any]] = []
    checks = 0
    mismatches = 0

    def _exec(v: str) -> Dict[str, Any]:
        if v == "posix_unrolled_flat":
            return compiler.execute_dag(dag, est_u, use_optimized=False, n_shards=1)
        if v == "gno_v73_dag_fused_1w":
            return compiler.execute_dag(dag, est_u, use_optimized=True, n_shards=1)
        return compiler.execute_dag(dag, est_u, use_optimized=True, n_shards=2)

    for _ in range(1):
        for v in variants:
            _exec(v)

    for trial in range(n_trials):
        shift = trial % len(variants)
        order = variants[shift:] + variants[:shift]
        for v in order:
            res = _exec(v)
            checks += 1
            match = (res["vm_digest"] == oracle["vm_digest"])
            if not match:
                mismatches += 1
            k_times[v].append(res["kernel_us"])
            os_times[v].append(res["os_us"])
            af_times[v].append(res["affine_us"])
            raw_rows.append({
                "variant": v,
                "trial": trial,
                "os_us": round(res["os_us"], 3),
                "affine_us": round(res["affine_us"], 3),
                "kernel_us": round(res["kernel_us"], 3),
                "oracle_match": int(match),
            })

    base_med = _stats(k_times["posix_unrolled_flat"])["median"]
    total_insts = len(insts)
    v_sum: Dict[str, Any] = {}
    for v in variants:
        st = _stats(k_times[v])
        v_sum[v] = {
            "kernel_median_us": round(st["median"], 2),
            "kernel_iqr_us": round(st["iqr"], 2),
            "os_median_us": round(_stats(os_times[v])["median"], 2),
            "affine_median_us": round(_stats(af_times[v])["median"], 2),
            "logical_m_ops_per_sec": round(total_insts / max(st["median"], 1e-6), 2),
            "speedup_vs_posix_flat": round(base_med / max(st["median"], 1e-6), 2),
        }

    meas_csv = os.path.join(out_dir, "measurements-v73.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v7.3-GNO-DAG-FUSION-73",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "compiler_ir": {
            "total_flat_instructions": total_insts,
            "dag_nodes": dag["n_nodes"],
            "detected_periodic_loops": dag["detected_loops"],
            "affine_compression_ratio": round(dag["total_affine_raw"] / max(dag["total_affine_folded"], 1), 1),
            "compile_ms": round(compile_ms, 2),
        },
        "verification": {"oracle_checks": checks, "oracle_mismatches": mismatches},
        "variants": v_sum,
        "artifacts_sha256": {
            "measurements-v73.csv": _sha256_file(meas_csv)[:12],
            "dag_compiler.py": _sha256_file(os.path.join(out_dir, "dag_compiler.py"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v73.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v73_experiment(), indent=2))
