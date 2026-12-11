"""GPU-Native OS v7.8 (`GNO-OS-ALGEBRAIC-DCE-78`): Algebraic OS Compression & Super-Matrix Collapse Benchmark."""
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
from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v77.experiment import generate_v77_multi_loop_stream
from experiments.v77.runtime import GnoV77SuperMatrixSession
from experiments.v78.runtime import (
    MODE_ALGEBRAIC_JIT,
    MODE_SCALAR_FLAT,
    GnoV78AlgebraicOsSession,
    pack_flat_insts,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_v78_experiment(out_dir: str | None = None, n_trials: int = 15) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))

    insts, reg_dim, est_u = generate_v77_multi_loop_stream(
        n_os_per_phase=16_384,
        sched_dim=16,
        loop_specs=((32, 1500), (48, 1500), (64, 1500)),
        glue_lens=(7, 9, 11, 5),
        n_phases=2,
        seed=7701,
    )
    packed = pack_flat_insts(insts)
    n_insts = len(insts)
    oracle = eval_v76_flat_vm_oracle(insts, reg_dim)

    s77_1w = GnoV77SuperMatrixSession(1, est_u, n_insts)
    s78_1w = GnoV78AlgebraicOsSession(1, est_u, n_insts)
    s78_2w = GnoV78AlgebraicOsSession(2, est_u, n_insts)

    s77_1w.compile_only(packed, n_insts, reg_dim)
    v78_meta = s78_1w.compile_only(packed, n_insts, reg_dim)
    s78_2w.compile_only(packed, n_insts, reg_dim)

    variants = [
        "c11_scalar_flat_vm",
        "v77_super_matrix_warm_1w",
        "v78_algebraic_os_cold_1w",
        "v78_algebraic_os_warm_1w",
        "v78_algebraic_os_warm_2w",
    ]

    def _run_var(v: str) -> Dict[str, Any]:
        if v == "c11_scalar_flat_vm":
            return s78_1w.run_stream(packed, n_insts, reg_dim, mode=MODE_SCALAR_FLAT)
        if v == "v77_super_matrix_warm_1w":
            return s77_1w.execute_compiled(packed, n_insts, reg_dim)
        if v == "v78_algebraic_os_cold_1w":
            return s78_1w.run_stream(packed, n_insts, reg_dim, mode=MODE_ALGEBRAIC_JIT)
        if v == "v78_algebraic_os_warm_1w":
            return s78_1w.execute_compiled(packed, n_insts, reg_dim)
        return s78_2w.execute_compiled(packed, n_insts, reg_dim)

    for v in variants:
        _run_var(v)
    s77_1w.compile_only(packed, n_insts, reg_dim)
    s78_1w.compile_only(packed, n_insts, reg_dim)
    s78_2w.compile_only(packed, n_insts, reg_dim)

    e2e_times: Dict[str, List[float]] = {v: [] for v in variants}
    comp_times: Dict[str, List[float]] = {v: [] for v in variants}
    os_times: Dict[str, List[float]] = {v: [] for v in variants}
    af_times: Dict[str, List[float]] = {v: [] for v in variants}
    raw_rows: List[Dict[str, Any]] = []
    checks = 0
    mismatches = 0

    for trial in range(n_trials):
        shift = trial % len(variants)
        order = variants[shift:] + variants[:shift]
        for v in order:
            res = _run_var(v)
            checks += 1
            match = (
                res["kv_hash"] == oracle["kv_hash"]
                and res["reg_hash"] == oracle["reg_hash"]
                and res["vm_digest"] == oracle["vm_digest"]
                and res["ipc_xor"] == oracle["ipc_xor"]
                and res["tx_commits"] == oracle["tx_commits"]
                and res["tx_aborts"] == oracle["tx_aborts"]
            )
            if not match:
                mismatches += 1
            e2e_times[v].append(res["e2e_total_us"])
            comp_times[v].append(res["compile_us"])
            os_times[v].append(res["exec_os_us"])
            af_times[v].append(res["exec_affine_us"])
            raw_rows.append({
                "variant": v,
                "trial": trial,
                "compile_us": round(res["compile_us"], 3),
                "exec_os_us": round(res["exec_os_us"], 3),
                "exec_affine_us": round(res["exec_affine_us"], 3),
                "e2e_total_us": round(res["e2e_total_us"], 3),
                "oracle_match": int(match),
            })

    s77_1w.close()
    s78_1w.close()
    s78_2w.close()

    holdout_checks = 0
    holdout_mismatches = 0
    for idx in range(20):
        h_insts, h_dim = generate_v76_tx_holdout(seed=78500 + idx)
        h_pack = pack_flat_insts(h_insts)
        h_oracle = eval_v76_flat_vm_oracle(h_insts, h_dim)
        with GnoV78AlgebraicOsSession(1, 256, len(h_insts)) as hs1, \
             GnoV78AlgebraicOsSession(2, 256, len(h_insts)) as hs2:
            r_sc = hs1.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_SCALAR_FLAT)
            r_1w = hs1.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_ALGEBRAIC_JIT)
            r_2w = hs2.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_ALGEBRAIC_JIT)
            for r in (r_sc, r_1w, r_2w):
                holdout_checks += 1
                checks += 1
                if (
                    r["vm_digest"] != h_oracle["vm_digest"]
                    or r["kv_hash"] != h_oracle["kv_hash"]
                    or r["ipc_xor"] != h_oracle["ipc_xor"]
                    or r["tx_commits"] != h_oracle["tx_commits"]
                    or r["tx_aborts"] != h_oracle["tx_aborts"]
                ):
                    holdout_mismatches += 1
                    mismatches += 1

    scalar_med = _stats(e2e_times["c11_scalar_flat_vm"])["median"]
    v77_med = _stats(e2e_times["v77_super_matrix_warm_1w"])["median"]
    v_sum: Dict[str, Any] = {}
    for v in variants:
        st_e2e = _stats(e2e_times[v])
        v_sum[v] = {
            "compile_median_us": round(_stats(comp_times[v])["median"], 2),
            "exec_os_median_us": round(_stats(os_times[v])["median"], 2),
            "exec_affine_median_us": round(_stats(af_times[v])["median"], 3),
            "e2e_median_us": round(st_e2e["median"], 2),
            "e2e_min_us": round(min(e2e_times[v]), 2),
            "logical_m_ops_per_sec": round(n_insts / max(st_e2e["median"], 1e-6), 2),
            "speedup_vs_c11_scalar": round(scalar_med / max(st_e2e["median"], 1e-6), 2),
            "speedup_vs_v77_warm": round(v77_med / max(st_e2e["median"], 1e-6), 2),
        }

    meas_csv = os.path.join(out_dir, "measurements-v78.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v7.8-GNO-OS-ALGEBRAIC-DCE-78",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "algebraic_compression": {
            "total_flat_instructions": n_insts,
            "total_os_raw": v78_meta["total_os_raw"],
            "total_os_compiled": v78_meta["total_os_compiled"],
            "os_compression_ratio": round(
                v78_meta["total_os_raw"] / max(v78_meta["total_os_compiled"], 1), 2
            ),
            "total_affine_raw": v78_meta["total_affine_raw"],
            "super_matrices_built": v78_meta["super_matrices_built"],
            "detected_loops": v78_meta["detected_loops"],
        },
        "verification": {
            "total_oracle_checks": checks,
            "total_oracle_mismatches": mismatches,
            "holdout_checks": holdout_checks,
            "holdout_mismatches": holdout_mismatches,
        },
        "variants": v_sum,
        "artifacts_sha256": {
            "v78_algebraic_os_jit.c": _sha256_file(os.path.join(out_dir, "v78_algebraic_os_jit.c"))[:12],
            "measurements-v78.csv": _sha256_file(meas_csv)[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v78.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v78_experiment(), indent=2))
