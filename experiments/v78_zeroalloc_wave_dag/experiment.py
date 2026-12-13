"""v7.8 GNO-ZEROALLOC-WAVE-DAG: Zero-Alloc CSR Direct-Write Wavefronts across 1-Round & 8-Round Regimes."""

from __future__ import annotations

import csv
import hashlib
import os
import platform
import subprocess
from pathlib import Path
from typing import Dict

import numpy as np

from .runtime import (
    MODE_CSR_DIRECT_1T,
    MODE_CSR_DIRECT_MT,
    MODE_SEQ_REF,
    MODE_V77_STAGING_WAVE,
    MUTANT_BAD_CSR_OFFSET,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_SKIP_WAR_CHECK,
    MUTANT_UNSAFE_SELFLOOP,
    GnoV78Runtime,
    build_dag_profile,
    build_selfloop_diamond_profile,
    python_wave_oracle,
    run_sympy_direct_wave_proofs,
)

_DIR = Path(__file__).resolve().parent


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def verify_all(rt: GnoV78Runtime) -> Dict[str, object]:
    sym_res = run_sympy_direct_wave_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    prof = build_selfloop_diamond_profile("verify_war_selfloop", num_tx=64, rounds=4, seed=978)
    py_hash = python_wave_oracle(prof)

    oracle_checks, oracle_mismatches = 0, 0
    for m in (MODE_SEQ_REF, MODE_V77_STAGING_WAVE, MODE_CSR_DIRECT_1T, MODE_CSR_DIRECT_MT):
        st = rt.run(prof, m, mt_work_gate=32)
        oracle_checks += 1
        if int(st.state_hash) != py_hash:
            oracle_mismatches += 1

    mutants = [
        ("MUTANT_SKIP_WAR_CHECK", MUTANT_SKIP_WAR_CHECK),
        ("MUTANT_UNSAFE_SELFLOOP", MUTANT_UNSAFE_SELFLOOP),
        ("MUTANT_BAD_CSR_OFFSET", MUTANT_BAD_CSR_OFFSET),
        ("MUTANT_BAD_SIMD_LANE", MUTANT_BAD_SIMD_LANE),
    ]
    killed = 0
    for _m_name, mid in mutants:
        st_m = rt.run(prof, MODE_CSR_DIRECT_1T, mutant_id=mid)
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
    hw_cpus = os.cpu_count() or 2
    nt = min(2, hw_cpus)
    rt = GnoV78Runtime(num_threads=nt)
    try:
        print("=== v7.8 GNO-ZEROALLOC-WAVE-DAG: SymPy, Oracle & 4-Mutant Kill Verification ===")
        ver = verify_all(rt)
        print(f"SymPy proofs        : {ver['sympy_proofs']}")
        print(f"Python TX oracle    : {ver['oracle_mismatches']} / {ver['oracle_checks']} mismatches")
        print(f"Mutation kill rate  : {ver['mutants_killed']} / {ver['mutants_total']} killed")
        assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

        # Test BOTH 1-round memory-bound regime (resolving v7.7 negative!) AND 8-round compute-bound regime
        workloads = [
            ("r1_conflict_0pct",        "dag",      128, 0.00, 0.25, 1),
            ("r1_conflict_50pct",       "dag",      128, 0.50, 0.25, 1),
            ("r1_holdout_war_selfloop", "selfloop", 128, 0.00, 0.25, 1),
            ("r8_conflict_0pct",        "dag",      128, 0.00, 0.25, 8),
            ("r8_conflict_50pct",       "dag",      128, 0.50, 0.25, 8),
            ("r8_holdout_war_selfloop", "selfloop", 128, 0.00, 0.25, 8),
        ]
        modes = [
            ("M0_seq_ref",          MODE_SEQ_REF),
            ("M1_v77_staging_wave", MODE_V77_STAGING_WAVE),
            ("M2_csr_direct_1t",    MODE_CSR_DIRECT_1T),
            ("M3_csr_direct_mt",    MODE_CSR_DIRECT_MT),
        ]

        raw_rows = []
        for seed in (7101, 7201):
            for wname, kind, ntx, cprob, nlprob, rnds in workloads:
                prof = (
                    build_selfloop_diamond_profile(wname, ntx, rnds, seed)
                    if kind == "selfloop"
                    else build_dag_profile(wname, ntx, cprob, nlprob, rnds, seed)
                )
                ref_h = int(rt.run(prof, MODE_SEQ_REF).state_hash)
                for mname, mid in modes:
                    rt.run(prof, mid, mt_work_gate=512)
                    for _ in range(8):
                        st = rt.run(prof, mid, mt_work_gate=512)
                        assert int(st.state_hash) == ref_h
                        raw_rows.append(
                            {
                                "workload": wname, "rounds": rnds, "mode": mname,
                                "total_us": float(st.total_us),
                                "staging_bytes": int(st.staging_memcpy_bytes),
                                "heap_allocs": int(st.heap_allocs),
                                "waves": int(st.num_wavefronts),
                                "par_waves": int(st.parallel_waves),
                            }
                        )

        summary_rows = []
        print(f"\n=== Zero-Alloc Direct-Write CSR Wavefront Study (128 Page TXs, {nt}T host, 16 samples/cell, physical_gpu_ready=false) ===")
        for wname, _k, _n, _c, _nl, rnds in workloads:
            ref_m0 = float(np.median([r["total_us"] for r in raw_rows if r["workload"] == wname and r["mode"] == "M0_seq_ref"]))
            ref_m1 = float(np.median([r["total_us"] for r in raw_rows if r["workload"] == wname and r["mode"] == "M1_v77_staging_wave"]))
            print(f"\nWorkload: {wname} (rounds={rnds}, M0_seq={ref_m0:.2f} us, M1_v77_staging={ref_m1:.2f} us)")
            for mname, _ in modes:
                sub = [r for r in raw_rows if r["workload"] == wname and r["mode"] == mname]
                lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
                p50, p95 = [float(x) for x in np.percentile(lats, [50, 95])]
                sp_m0 = ref_m0 / p50
                sp_m1 = ref_m1 / p50
                st_b = int(sub[0]["staging_bytes"])
                h_al = int(sub[0]["heap_allocs"])
                wv = float(np.mean([r["waves"] for r in sub]))
                pw = float(np.mean([r["par_waves"] for r in sub]))
                summary_rows.append(
                    {
                        "workload": wname, "rounds": rnds, "mode": mname, "samples": len(sub),
                        "p50_us": round(p50, 2), "p95_us": round(p95, 2),
                        "speedup_vs_m0": round(sp_m0, 2), "speedup_vs_v77": round(sp_m1, 2),
                        "staging_memcpy_bytes": st_b, "heap_allocs": h_al,
                        "mean_waves": round(wv, 1), "par_waves": round(pw, 1),
                    }
                )
                print(
                    f"  {mname:20s} | P50={p50:6.2f} P95={p95:6.2f} us | vsM0={sp_m0:5.2f}x vsV77={sp_m1:5.2f}x "
                    f"| stage={st_b:6,d} B alloc={h_al} | waves={wv:4.1f} (par={pw:3.1f})"
                )

        sum_csv = _DIR / "measurements_summary-v78.csv"
        with sum_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

        gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
        print("\n=== Metadata & SHA-256 Checksums ===")
        print(f"Host                : {platform.machine()} ({hw_cpus} CPUs) / {gcc_ver} / Python {platform.python_version()}")
        print(f"Cross-mode check    : 0 / {len(raw_rows)} mismatches")
        print(f"summary-v78.csv     : {_sha256_prefix(sum_csv)} ({len(summary_rows)} rows)")
        print(f"zeroalloc_wave.cu   : {_sha256_prefix(_DIR / 'gno_v78_zeroalloc_wave_dag.cu')}")
    finally:
        rt.close()


if __name__ == "__main__":
    main()
