"""v7.9 GNO-SPARSE-MAT-CKPT: Sparse Matrix-ISA Composition, Fill-In Gate & Delta Checkpoint Study."""

from __future__ import annotations

import csv
import hashlib
import platform
import subprocess
from pathlib import Path
from typing import Dict

import numpy as np

from .runtime import (
    MODE_DENSE_COMPOSE,
    MODE_DENSE_STEP,
    MODE_SPARSE_GATE_DELTA,
    MODE_SPARSE_STEP,
    MUTANT_BAD_MAT_COMPOSE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_DROP_CSR_NNZ,
    MUTANT_SKIP_DELTA_ROLLBACK,
    GnoV79Runtime,
    build_mat_profile,
    python_mat_oracle,
    run_sympy_mat_proofs,
)

_DIR = Path(__file__).resolve().parent
GATE_LABELS = {0: "DENSE_STEP", 1: "DENSE_COMP", 2: "SPARSE_STEP", 3: "SPARSE_COMP"}


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def verify_all(rt: GnoV79Runtime) -> Dict[str, object]:
    sym_res = run_sympy_mat_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    prof = build_mat_profile("verify_block", "block_diag_sparse", num_steps=6, seed=979)
    py_hash = python_mat_oracle(prof)

    oracle_checks, oracle_mismatches = 0, 0
    for m in (MODE_DENSE_STEP, MODE_DENSE_COMPOSE, MODE_SPARSE_STEP, MODE_SPARSE_GATE_DELTA):
        st = rt.run(prof, m)
        oracle_checks += 1
        if int(st.state_hash) != py_hash or int(st.faults_rolled_back) != 4:
            oracle_mismatches += 1

    mutants = [
        ("MUTANT_BAD_MAT_COMPOSE", MUTANT_BAD_MAT_COMPOSE),
        ("MUTANT_DROP_CSR_NNZ", MUTANT_DROP_CSR_NNZ),
        ("MUTANT_SKIP_DELTA_ROLLBACK", MUTANT_SKIP_DELTA_ROLLBACK),
        ("MUTANT_BAD_SIMD_LANE", MUTANT_BAD_SIMD_LANE),
    ]
    killed = 0
    for _m_name, mid in mutants:
        st_m = rt.run(prof, MODE_SPARSE_GATE_DELTA, mutant_id=mid)
        if int(st_m.state_hash) != py_hash:
            killed += 1

    return {
        "sympy_proofs": sym_res,
        "oracle_checks": oracle_checks,
        "oracle_mismatches": oracle_mismatches,
        "mutants_total": len(mutants),
        "mutants_killed": killed,
    }


def main() -> None:
    rt = GnoV79Runtime()
    print("=== v7.9 GNO-SPARSE-MAT-CKPT: SymPy, Matrix-Ring Oracle & 4-Mutant Kill Verification ===")
    ver = verify_all(rt)
    print(f"SymPy proofs        : {ver['sympy_proofs']}")
    print(f"Python ring oracle  : {ver['oracle_mismatches']} / {ver['oracle_checks']} mismatches")
    print(f"Mutation kill rate  : {ver['mutants_killed']} / {ver['mutants_total']} killed")
    assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

    workloads = [
        ("mat_block_diag_sparse", "block_diag_sparse", 8),
        ("mat_medium_sparse",     "medium_sparse",     8),
        ("mat_dense_100pct",      "dense",             8),
        ("holdout_fillin_chain",  "fillin_chain",      8),
    ]
    modes = [
        ("M0_dense_step",        MODE_DENSE_STEP),
        ("M1_dense_compose",     MODE_DENSE_COMPOSE),
        ("M2_sparse_step",       MODE_SPARSE_STEP),
        ("M3_sparse_gate_delta", MODE_SPARSE_GATE_DELTA),
    ]

    raw_rows = []
    for seed in (8101, 8201):
        for wname, kind, steps in workloads:
            prof = build_mat_profile(wname, kind, steps, seed=seed)
            ref_h = int(rt.run(prof, MODE_DENSE_STEP).state_hash)
            for mname, mid in modes:
                rt.run(prof, mid)
                for _ in range(8):
                    st = rt.run(prof, mid)
                    assert int(st.state_hash) == ref_h
                    raw_rows.append(
                        {
                            "workload": wname, "mode": mname,
                            "total_us": float(st.total_us),
                            "ckpt_bytes": int(st.ckpt_bytes),
                            "nnz_steps": int(st.nnz_steps_total),
                            "nnz_comp": int(st.nnz_composed),
                            "nnz_exec": int(st.nnz_executed),
                            "gate": GATE_LABELS[int(st.gate_choice)],
                        }
                    )

    summary_rows = []
    print("\n=== Sparse Matrix-ISA Composition, Fill-In Gate & Delta Checkpoint (32x32, B=128, K=8, 16 samples/cell, physical_gpu_ready=false) ===")
    for wname, *_ in workloads:
        ref_p50 = float(np.median([r["total_us"] for r in raw_rows if r["workload"] == wname and r["mode"] == "M0_dense_step"]))
        ref_ck = int([r["ckpt_bytes"] for r in raw_rows if r["workload"] == wname and r["mode"] == "M0_dense_step"][0])
        m3_sub = [r for r in raw_rows if r["workload"] == wname and r["mode"] == "M3_sparse_gate_delta"][0]
        print(f"\nWorkload: {wname} (nnz_steps={m3_sub['nnz_steps']}, nnz_comp={m3_sub['nnz_comp']}, M0_dense P50={ref_p50:.2f} us)")
        for mname, _ in modes:
            sub = [r for r in raw_rows if r["workload"] == wname and r["mode"] == mname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50, p95 = [float(x) for x in np.percentile(lats, [50, 95])]
            sp = ref_p50 / p50
            ck = int(sub[0]["ckpt_bytes"])
            ck_red = float(ref_ck) / float(ck)
            summary_rows.append(
                {
                    "workload": wname, "mode": mname, "samples": len(sub),
                    "p50_us": round(p50, 2), "p95_us": round(p95, 2),
                    "speedup_vs_m0": round(sp, 2),
                    "ckpt_bytes": ck, "ckpt_reduction": round(ck_red, 2),
                    "nnz_executed": sub[0]["nnz_exec"], "gate": sub[0]["gate"],
                }
            )
            print(
                f"  {mname:22s} | P50={p50:7.2f} P95={p95:7.2f} us | {sp:6.2f}x "
                f"| ckpt={ck:6,d} B ({ck_red:4.2f}x) | nnz={sub[0]['nnz_exec']:4d} | gate={sub[0]['gate']}"
            )

    sum_csv = _DIR / "measurements_summary-v79.csv"
    with sum_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print("\n=== Metadata & SHA-256 Checksums ===")
    print(f"Host                : {platform.machine()} / {gcc_ver} / Python {platform.python_version()}")
    print(f"Cross-mode check    : 0 / {len(raw_rows)} mismatches")
    print(f"summary-v79.csv     : {_sha256_prefix(sum_csv)} ({len(summary_rows)} rows)")
    print(f"sparse_mat_ckpt.cu  : {_sha256_prefix(_DIR / 'gno_v79_sparse_mat_ckpt.cu')}")


if __name__ == "__main__":
    main()
