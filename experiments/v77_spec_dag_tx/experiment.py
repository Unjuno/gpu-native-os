"""v7.7 GNO-SPEC-DAG-TX: Speculative OCC Selective Re-Execution vs Wavefront DAG Benchmark."""

from __future__ import annotations

import csv
import hashlib
import platform
import subprocess
from pathlib import Path
from typing import Dict

import numpy as np

from .runtime import (
    MODE_AUTO_SPEC_GATE,
    MODE_DAG_WAVEFRONT,
    MODE_SEQ_REF,
    MODE_SPEC_COARSE_ABORT,
    MODE_SPEC_SELECTIVE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_BAD_WAVE_LEVEL,
    MUTANT_SKIP_RAW_CHECK,
    MUTANT_SKIP_WAW_ORDER,
    GnoV77Runtime,
    build_dag_profile,
    build_diamond_holdout_profile,
    python_dag_tx_oracle,
    run_sympy_dag_proofs,
)

_DIR = Path(__file__).resolve().parent
MODE_LABELS = {0: "SEQ", 1: "COARSE", 2: "SELECT", 3: "WAVE"}


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def verify_all(rt: GnoV77Runtime) -> Dict[str, object]:
    sym_res = run_sympy_dag_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    prof = build_diamond_holdout_profile("verify_diamond", num_tx=64, seed=977)
    py_hash = python_dag_tx_oracle(prof)

    oracle_checks, oracle_mismatches = 0, 0
    for m in (MODE_SEQ_REF, MODE_SPEC_COARSE_ABORT, MODE_SPEC_SELECTIVE, MODE_DAG_WAVEFRONT, MODE_AUTO_SPEC_GATE):
        st = rt.run(prof, m)
        oracle_checks += 1
        if int(st.state_hash) != py_hash:
            oracle_mismatches += 1

    mutant_cases = [
        ("MUTANT_SKIP_RAW_CHECK", MODE_SPEC_SELECTIVE, MUTANT_SKIP_RAW_CHECK),
        ("MUTANT_SKIP_WAW_ORDER", MODE_SPEC_SELECTIVE, MUTANT_SKIP_WAW_ORDER),
        ("MUTANT_BAD_WAVE_LEVEL", MODE_DAG_WAVEFRONT, MUTANT_BAD_WAVE_LEVEL),
        ("MUTANT_BAD_SIMD_LANE", MODE_DAG_WAVEFRONT, MUTANT_BAD_SIMD_LANE),
    ]
    killed = 0
    for _m_name, target_mode, mid in mutant_cases:
        st_m = rt.run(prof, target_mode, mutant_id=mid)
        if int(st_m.state_hash) != py_hash:
            killed += 1

    return {
        "sympy_proofs": sym_res,
        "oracle_checks": oracle_checks,
        "oracle_mismatches": oracle_mismatches,
        "mutants_total": len(mutant_cases),
        "mutants_killed": killed,
    }


def main() -> None:
    rt = GnoV77Runtime()
    print("=== v7.7 GNO-SPEC-DAG-TX: SymPy, Sequential Oracle & 4-Mutant Kill Verification ===")
    ver = verify_all(rt)
    print(f"SymPy proofs        : {ver['sympy_proofs']}")
    print(f"Python TX oracle    : {ver['oracle_mismatches']} / {ver['oracle_checks']} mismatches")
    print(f"Mutation kill rate  : {ver['mutants_killed']} / {ver['mutants_total']} killed")
    assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

    workloads = [
        ("dag_conflict_0pct",     "dag",     128, 0.00, 0.25),
        ("dag_conflict_5pct",     "dag",     128, 0.05, 0.25),
        ("dag_conflict_20pct",    "dag",     128, 0.20, 0.25),
        ("dag_conflict_50pct",    "dag",     128, 0.50, 0.25),
        ("dag_conflict_90pct",    "dag",     128, 0.90, 0.25),
        ("holdout_diamond_burst", "diamond", 128, 0.00, 0.25),
    ]
    modes = [
        ("M0_seq_ref",           MODE_SEQ_REF),
        ("M1_spec_coarse_abort", MODE_SPEC_COARSE_ABORT),
        ("M2_spec_selective",    MODE_SPEC_SELECTIVE),
        ("M3_dag_wavefront",     MODE_DAG_WAVEFRONT),
        ("M4_auto_spec_gate",    MODE_AUTO_SPEC_GATE),
    ]

    raw_rows = []
    for seed in (6101, 6201):
        for wname, kind, ntx, cprob, nlprob in workloads:
            prof = (
                build_diamond_holdout_profile(wname, ntx, seed)
                if kind == "diamond"
                else build_dag_profile(wname, ntx, cprob, nlprob, seed)
            )
            ref_h = int(rt.run(prof, MODE_SEQ_REF).state_hash)
            for mname, mid in modes:
                rt.run(prof, mid, conflict_gate_thresh=25.0)
                for _ in range(8):
                    st = rt.run(prof, mid, conflict_gate_thresh=25.0)
                    assert int(st.state_hash) == ref_h
                    raw_rows.append(
                        {
                            "workload": wname, "mode": mname,
                            "total_us": float(st.total_us),
                            "conflict_pct": float(st.conflict_density_pct),
                            "recomp_pct": float(st.recomputation_rate_pct),
                            "waves": int(st.num_wavefronts),
                            "sel": MODE_LABELS[int(st.selected_mode)],
                        }
                    )

    summary_rows = []
    print("\n=== Speculative OCC vs Wavefront DAG Sweep (128 Page TXs, 16 samples/cell, physical_gpu_ready=false) ===")
    for wname, *_ in workloads:
        ref_p50 = float(np.median([r["total_us"] for r in raw_rows if r["workload"] == wname and r["mode"] == "M0_seq_ref"]))
        cf_mean = float(np.mean([r["conflict_pct"] for r in raw_rows if r["workload"] == wname]))
        print(f"\nWorkload: {wname} (conflict_density={cf_mean:.1f}%, M0_seq P50={ref_p50:.2f} us)")
        for mname, _ in modes:
            sub = [r for r in raw_rows if r["workload"] == wname and r["mode"] == mname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50, p95 = [float(x) for x in np.percentile(lats, [50, 95])]
            sp = ref_p50 / p50
            rc_pct = float(np.mean([r["recomp_pct"] for r in sub]))
            wv = float(np.mean([r["waves"] for r in sub]))
            sel = sub[0]["sel"]
            summary_rows.append(
                {
                    "workload": wname, "mode": mname, "samples": len(sub),
                    "conflict_density_pct": round(cf_mean, 2),
                    "p50_us": round(p50, 2), "p95_us": round(p95, 2),
                    "speedup_vs_m0": round(sp, 2),
                    "recomputation_rate_pct": round(rc_pct, 2),
                    "mean_wavefronts": round(wv, 1),
                    "selected": sel,
                }
            )
            print(
                f"  {mname:22s} | P50={p50:6.2f} P95={p95:6.2f} us | {sp:5.2f}x "
                f"| recomp={rc_pct:5.1f}% | waves={wv:5.1f} | sel={sel}"
            )

    sum_csv = _DIR / "measurements_summary-v77.csv"
    with sum_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print("\n=== Metadata & SHA-256 Checksums ===")
    print(f"Host                : {platform.machine()} / {gcc_ver} / Python {platform.python_version()}")
    print(f"Cross-mode check    : 0 / {len(raw_rows)} mismatches")
    print(f"summary-v77.csv     : {_sha256_prefix(sum_csv)} ({len(summary_rows)} rows)")
    print(f"spec_dag_tx.cu      : {_sha256_prefix(_DIR / 'gno_v77_spec_dag_tx.cu')}")


if __name__ == "__main__":
    main()
