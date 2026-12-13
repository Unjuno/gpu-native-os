"""v7.2 GNO-DYNAMIC-PARTITION: Spatial Partitioning vs Fine Atomic Queue vs Batched Work-Stealing."""

from __future__ import annotations

import csv
import platform
import subprocess
from pathlib import Path
from typing import Dict

import numpy as np

from .runtime import (
    MUTANT_BAD_ASID_OFFSET,
    MUTANT_DOUBLE_STEAL,
    MUTANT_DROP_TAIL,
    SCHED_ATOMIC_FINE_B1,
    SCHED_DYN_STEAL,
    SCHED_SEQ_1T,
    SCHED_STATIC_SPATIAL,
    GnoV72Runtime,
    build_partition_workload,
    detect_physical_gpu,
    python_partition_oracle,
    run_sympy_conservation_proofs,
)

_DIR = Path(__file__).resolve().parent


def verify_all(rt: GnoV72Runtime) -> Dict[str, object]:
    sym_res = run_sympy_conservation_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    wl = build_partition_workload("verify_skew", [128, 128, 8, 8, 8, 8, 8, 8], work_iters=16, seed=901)
    py_out, py_hash = python_partition_oracle(wl)

    oracle_checks, oracle_mismatches = 0, 0
    for sched, bs in ((SCHED_SEQ_1T, 1), (SCHED_STATIC_SPATIAL, 1), (SCHED_ATOMIC_FINE_B1, 1), (SCHED_DYN_STEAL, 16), (SCHED_DYN_STEAL, 64)):
        out_s, st = rt.run(wl, sched, batch_size=bs)
        oracle_checks += 1
        if int(st.state_hash) != py_hash or int(st.total_executed) != wl.total_tasks or [int(x) for x in out_s] != py_out:
            oracle_mismatches += 1

    mutants = [("MUTANT_DOUBLE_STEAL", MUTANT_DOUBLE_STEAL), ("MUTANT_DROP_TAIL", MUTANT_DROP_TAIL), ("MUTANT_BAD_ASID_OFFSET", MUTANT_BAD_ASID_OFFSET)]
    killed = 0
    for _m_name, m_id in mutants:
        _, st_m = rt.run(wl, SCHED_DYN_STEAL, batch_size=16, mutant_id=m_id)
        if int(st_m.state_hash) != py_hash or int(st_m.total_executed) != wl.total_tasks:
            killed += 1

    return {"sympy_proofs": sym_res, "oracle_checks": oracle_checks, "oracle_mismatches": oracle_mismatches, "mutants_total": len(mutants), "mutants_killed": killed}


def main() -> None:
    gpu_info = detect_physical_gpu()
    rt = GnoV72Runtime(sanitize=False)
    ver = verify_all(rt)
    assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

    regimes = [
        ("uniform_8asid", [1024] * 8, 64),
        ("skewed_2elephant_6mouse", [3840, 3840, 64, 64, 96, 96, 96, 96], 64),
        ("micro_task_storm", [4096, 4096, 64, 64, 64, 64, 64, 64], 4),
    ]
    schedulers = [
        ("seq_1t", SCHED_SEQ_1T, 1), ("static_spatial", SCHED_STATIC_SPATIAL, 1),
        ("atomic_fine_b1", SCHED_ATOMIC_FINE_B1, 1), ("dyn_steal_b16", SCHED_DYN_STEAL, 16),
        ("dyn_steal_b64", SCHED_DYN_STEAL, 64),
    ]

    raw_rows = []
    for s in (1901, 2001):
        for rname, tasks_cfg, iters in regimes:
            wl = build_partition_workload(rname, tasks_cfg, iters, seed=s)
            _, st_ref = rt.run(wl, SCHED_SEQ_1T)
            ref_h = int(st_ref.state_hash)
            for sname, smode, bs in schedulers:
                rt.run(wl, smode, batch_size=bs)
                for _ in range(6):
                    _, st = rt.run(wl, smode, batch_size=bs)
                    assert int(st.state_hash) == ref_h and int(st.total_executed) == wl.total_tasks
                    raw_rows.append(
                        {"regime": rname, "scheduler": sname, "exec_us": float(st.exec_us),
                         "atomic_ops": int(st.atomic_ops), "stolen_tasks": int(st.stolen_tasks),
                         "w0_tasks": int(st.worker0_tasks), "w1_tasks": int(st.worker1_tasks)}
                    )

    summary_rows = []
    for rname, _, _ in regimes:
        ref_p50 = float(np.median([r["exec_us"] for r in raw_rows if r["regime"] == rname and r["scheduler"] == "seq_1t"]))
        for sname, _, _ in schedulers:
            sub = [r for r in raw_rows if r["regime"] == rname and r["scheduler"] == sname]
            lats = np.array([r["exec_us"] for r in sub], dtype=np.float64)
            p50, p95, p99 = [float(x) for x in np.percentile(lats, [50, 95, 99])]
            summary_rows.append(
                {
                    "regime": rname, "scheduler": sname, "samples": len(sub),
                    "p50_us": round(p50, 2), "p95_us": round(p95, 2), "p99_us": round(p99, 2),
                    "speedup": round(ref_p50 / p50, 2),
                    "atomic_ops": int(np.median([r["atomic_ops"] for r in sub])),
                    "stolen_tasks": int(np.median([r["stolen_tasks"] for r in sub])),
                    "w0_tasks": int(np.median([r["w0_tasks"] for r in sub])),
                    "w1_tasks": int(np.median([r["w1_tasks"] for r in sub])),
                }
            )

    with (_DIR / "measurements_summary-v72.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print(f"Done on {platform.machine()} / {gcc_ver} / Python {platform.python_version()} / GPU={gpu_info}")


if __name__ == "__main__":
    main()
