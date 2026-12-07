"""v7.3 GNO-SPARSE-PTR-VM: Sparse Dynamic-Pointer CoW VM vs Dense Flat VM Density Crossover Benchmark."""

from __future__ import annotations

import csv
import platform
import subprocess
from pathlib import Path
from typing import Dict

import numpy as np

from .runtime import (
    MUTANT_BAD_ADDR_DECOMP,
    MUTANT_COW_ALIAS_LEAK,
    MUTANT_ROLLBACK_STALE_PTR,
    VM_DENSE_FLAT,
    VM_SPARSE_COW_PTR,
    GnoV73Runtime,
    build_vm_workload,
    python_vm_oracle,
    run_sympy_vm_proofs,
)

_DIR = Path(__file__).resolve().parent


def verify_all(rt: GnoV73Runtime) -> Dict[str, object]:
    sym_res = run_sympy_vm_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    wl = build_vm_workload("verify_sparse", 0.0625, 256, seed=701)
    py_p, py_c, py_r = python_vm_oracle(wl)

    oracle_checks, oracle_mismatches = 0, 0
    for mode in (VM_DENSE_FLAT, VM_SPARSE_COW_PTR):
        st = rt.run(wl, mode)
        oracle_checks += 1
        if (int(st.parent_hash), int(st.child_hash), int(st.read_acc_hash)) != (py_p, py_c, py_r):
            oracle_mismatches += 1

    mutants = [("MUTANT_COW_ALIAS_LEAK", MUTANT_COW_ALIAS_LEAK), ("MUTANT_ROLLBACK_STALE_PTR", MUTANT_ROLLBACK_STALE_PTR), ("MUTANT_BAD_ADDR_DECOMP", MUTANT_BAD_ADDR_DECOMP)]
    killed = 0
    for _m_name, m_id in mutants:
        st_m = rt.run(wl, VM_SPARSE_COW_PTR, mutant_id=m_id)
        if (int(st_m.parent_hash), int(st_m.child_hash), int(st_m.read_acc_hash)) != (py_p, py_c, py_r):
            killed += 1

    return {"sympy_proofs": sym_res, "oracle_checks": oracle_checks, "oracle_mismatches": oracle_mismatches, "mutants_total": len(mutants), "mutants_killed": killed}


def main() -> None:
    rt = GnoV73Runtime(sanitize=False)
    ver = verify_all(rt)
    assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

    regimes = [("sparse_1.56pct_16pg", 0.015625, 256), ("sparse_6.25pct_64pg", 0.0625, 512), ("medium_25.0pct_256pg", 0.25, 1024), ("dense_100.0pct_1024pg", 1.00, 2048)]
    modes = [("dense_flat", VM_DENSE_FLAT), ("sparse_cow_ptr", VM_SPARSE_COW_PTR)]

    raw_rows = []
    for s in (2101, 2201):
        for rname, frac, nops in regimes:
            wl = build_vm_workload(rname, frac, nops, seed=s)
            st_ref = rt.run(wl, VM_DENSE_FLAT)
            ref_sig = (int(st_ref.parent_hash), int(st_ref.child_hash), int(st_ref.read_acc_hash))
            for mname, mid in modes:
                rt.run(wl, mid)
                for _ in range(6):
                    st = rt.run(wl, mid)
                    assert (int(st.parent_hash), int(st.child_hash), int(st.read_acc_hash)) == ref_sig
                    raw_rows.append({"regime": rname, "vm_mode": mname, "total_us": float(st.total_us), "phys_bytes": int(st.phys_bytes_used), "cow_copies": int(st.cow_copies)})

    summary_rows = []
    for rname, _, _ in regimes:
        ref_p50 = float(np.median([r["total_us"] for r in raw_rows if r["regime"] == rname and r["vm_mode"] == "dense_flat"]))
        ref_mem = int([r["phys_bytes"] for r in raw_rows if r["regime"] == rname and r["vm_mode"] == "dense_flat"][0])
        for mname, _ in modes:
            sub = [r for r in raw_rows if r["regime"] == rname and r["vm_mode"] == mname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50, p95, p99 = [float(x) for x in np.percentile(lats, [50, 95, 99])]
            mem = int(sub[0]["phys_bytes"])
            summary_rows.append({"regime": rname, "vm_mode": mname, "samples": len(sub), "p50_us": round(p50, 2), "p95_us": round(p95, 2), "p99_us": round(p99, 2), "speedup": round(ref_p50 / p50, 2), "phys_bytes": mem, "mem_reduction": round(float(ref_mem) / float(mem), 2), "cow_copies": int(sub[0]["cow_copies"])})

    with (_DIR / "measurements_summary-v73.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print(f"Done on {platform.machine()} / {gcc_ver} / Python {platform.python_version()}")


if __name__ == "__main__":
    main()
