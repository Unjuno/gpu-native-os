"""v7.0 GNO-COMM-REORDER: Dependence-Aware Commutative Reordering vs Naive Collapse & Tight-Coupling Limit."""

from __future__ import annotations

import csv
import platform
import subprocess
from pathlib import Path
from typing import Dict

import numpy as np

from .runtime import (
    BACK_NAIVE_COLLAPSE_1T,
    BACK_REORDER_COLLAPSE_1T,
    BACK_REORDER_SIMD_CTX,
    BACK_SCALAR_REF,
    MUTANT_BAD_SIMD_REG,
    MUTANT_DROP_MIX64,
    MUTANT_ILLEGAL_RAW_REORDER,
    GnoV70Runtime,
    build_multireg_program,
    python_multireg_oracle,
    run_sympy_commutation_proofs,
)

_DIR = Path(__file__).resolve().parent


def verify_all(rt: GnoV70Runtime) -> Dict[str, object]:
    sym_res = run_sympy_commutation_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    oracle_checks = 0
    oracle_mismatches = 0
    for idx_k, kind in enumerate(
        ("interleaved_pure_affine", "disjoint_25pct_nl", "disjoint_50pct_nl", "coupled_raw_chain")
    ):
        mp = build_multireg_program(kind, kind, prog_len=48, num_lanes=32, seed=500 + idx_k)
        py_out, py_hash = python_multireg_oracle(mp)
        for back in (BACK_SCALAR_REF, BACK_NAIVE_COLLAPSE_1T, BACK_REORDER_COLLAPSE_1T, BACK_REORDER_SIMD_CTX):
            out_s, st = rt.run(mp, back, tau_work=256)
            oracle_checks += 1
            if int(st.state_hash) != py_hash or [int(x) for x in out_s] != py_out:
                oracle_mismatches += 1

    mp_m = build_multireg_program("mut_raw", "coupled_raw_chain", prog_len=48, num_lanes=32, seed=888)
    _, py_hash_m = python_multireg_oracle(mp_m)
    mutants = [
        ("MUTANT_ILLEGAL_RAW_REORDER", MUTANT_ILLEGAL_RAW_REORDER, BACK_REORDER_COLLAPSE_1T),
        ("MUTANT_DROP_MIX64", MUTANT_DROP_MIX64, BACK_REORDER_COLLAPSE_1T),
        ("MUTANT_BAD_SIMD_REG", MUTANT_BAD_SIMD_REG, BACK_REORDER_SIMD_CTX),
    ]
    killed = 0
    for _m_name, m_id, back in mutants:
        _, st_m = rt.run(mp_m, back, tau_work=256, mutant_id=m_id)
        if int(st_m.state_hash) != py_hash_m:
            killed += 1

    return {
        "sympy_proofs": sym_res, "oracle_checks": oracle_checks, "oracle_mismatches": oracle_mismatches,
        "mutants_total": len(mutants), "mutants_killed": killed,
    }


def main() -> None:
    rt = GnoV70Runtime(sanitize=False)
    ver = verify_all(rt)
    assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

    regimes = ["interleaved_pure_affine", "disjoint_25pct_nl", "disjoint_50pct_nl", "coupled_raw_chain"]
    backends = [
        ("scalar_ref", BACK_SCALAR_REF), ("naive_collapse_1t", BACK_NAIVE_COLLAPSE_1T),
        ("reorder_collapse_1t", BACK_REORDER_COLLAPSE_1T), ("reorder_simd_ctx", BACK_REORDER_SIMD_CTX),
    ]

    raw_rows = []
    for s in (1501, 1601):
        for rname in regimes:
            mp = build_multireg_program(rname, rname, prog_len=512, num_lanes=1024, seed=s)
            _, st_ref = rt.run(mp, BACK_SCALAR_REF)
            ref_h = int(st_ref.state_hash)
            for bname, bid in backends:
                rt.run(mp, bid, tau_work=32768)
                for _ in range(6):
                    _, st = rt.run(mp, bid, tau_work=32768)
                    assert int(st.state_hash) == ref_h
                    raw_rows.append(
                        {
                            "regime": rname, "backend": bname,
                            "compile_us": float(st.compile_us), "total_us": float(st.total_us),
                            "orig_insts": int(st.orig_insts), "collapsed_insts": int(st.collapsed_insts),
                            "used_avx512": int(st.used_avx512), "used_2t": int(st.used_2t),
                        }
                    )

    summary_rows = []
    for rname in regimes:
        ref_p50 = float(np.median([r["total_us"] for r in raw_rows if r["regime"] == rname and r["backend"] == "scalar_ref"]))
        for bname, _ in backends:
            sub = [r for r in raw_rows if r["regime"] == rname and r["backend"] == bname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50, p95, p99 = [float(x) for x in np.percentile(lats, [50, 95, 99])]
            summary_rows.append(
                {
                    "regime": rname, "backend": bname, "samples": len(sub),
                    "orig_insts": sub[0]["orig_insts"], "collapsed_insts": sub[0]["collapsed_insts"],
                    "compile_p50_us": round(float(np.median([r["compile_us"] for r in sub])), 2),
                    "total_p50_us": round(p50, 2), "total_p95_us": round(p95, 2), "total_p99_us": round(p99, 2),
                    "speedup": round(ref_p50 / p50, 2),
                    "used_avx512": sub[0]["used_avx512"], "used_2t": sub[0]["used_2t"],
                }
            )

    with (_DIR / "measurements_summary-v70.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print(f"Done on {platform.machine()} / {gcc_ver} / Python {platform.python_version()}")


if __name__ == "__main__":
    main()
