"""v6.9 GNO-EXACT-POW: Affine-to-Nonlinear Phase Transition Spectrum, Formal Proofs & 3-Mutant Kill Suite."""

from __future__ import annotations

import csv
import platform
import subprocess
from pathlib import Path
from typing import Dict

import numpy as np

from .runtime import (
    BACK_COLLAPSE_1T,
    BACK_COLLAPSE_SIMD,
    BACK_SCALAR_REF,
    BACK_SIMD_ONLY,
    MUTANT_BAD_SEG_COMPOSE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_FUSE_ACROSS_NL,
    GnoV69Runtime,
    build_mixed_program,
    python_mixed_oracle,
    run_sympy_segment_proofs,
)

_DIR = Path(__file__).resolve().parent


def verify_all(rt: GnoV69Runtime) -> Dict[str, object]:
    sym_res = run_sympy_segment_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    oracle_checks = 0
    oracle_mismatches = 0
    for name, stride in (("pure_affine", 0), ("sparse_nl_16", 16), ("half_nl_2", 2), ("pure_nl", 1)):
        mp = build_mixed_program(name, prog_len=64, nl_stride=stride, num_words=64, seed=400 + stride)
        py_out, py_hash = python_mixed_oracle(mp)
        for back in (BACK_SCALAR_REF, BACK_SIMD_ONLY, BACK_COLLAPSE_1T, BACK_COLLAPSE_SIMD):
            out_s, st = rt.run(mp, back, tau_work=512)
            oracle_checks += 1
            if int(st.state_hash) != py_hash or [int(x) for x in out_s] != py_out:
                oracle_mismatches += 1

    mp_m = build_mixed_program("mut_mix", prog_len=64, nl_stride=8, num_words=64, seed=777)
    _, py_hash_m = python_mixed_oracle(mp_m)
    mutants = [
        ("MUTANT_FUSE_ACROSS_NL", MUTANT_FUSE_ACROSS_NL, BACK_COLLAPSE_SIMD),
        ("MUTANT_BAD_SIMD_LANE", MUTANT_BAD_SIMD_LANE, BACK_SIMD_ONLY),
        ("MUTANT_BAD_SEG_COMPOSE", MUTANT_BAD_SEG_COMPOSE, BACK_COLLAPSE_1T),
    ]
    killed = 0
    for _m_name, m_id, back in mutants:
        _, st_m = rt.run(mp_m, back, tau_work=512, mutant_id=m_id)
        if int(st_m.state_hash) != py_hash_m:
            killed += 1

    return {
        "sympy_proofs": sym_res,
        "oracle_checks": oracle_checks,
        "oracle_mismatches": oracle_mismatches,
        "mutants_total": len(mutants),
        "mutants_killed": killed,
    }


def main() -> None:
    rt = GnoV69Runtime(sanitize=False)
    ver = verify_all(rt)
    assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

    regimes = [
        ("nl_0.0pct_pure_affine", 0), ("nl_1.56pct_1per64", 64),
        ("nl_12.5pct_1per8", 8), ("nl_50.0pct_1per2", 2), ("nl_100.0pct_pure_mix64", 1),
    ]
    backends = [
        ("scalar_ref", BACK_SCALAR_REF), ("simd_only", BACK_SIMD_ONLY),
        ("collapse_1t", BACK_COLLAPSE_1T), ("collapse_simd_ctx", BACK_COLLAPSE_SIMD),
    ]

    raw_rows = []
    for s in (1301, 1401):
        for rname, stride in regimes:
            mp = build_mixed_program(rname, prog_len=512, nl_stride=stride, num_words=2048, seed=s + stride)
            _, st_ref = rt.run(mp, BACK_SCALAR_REF)
            ref_h = int(st_ref.state_hash)
            for bname, bid in backends:
                rt.run(mp, bid, tau_work=65536)
                for _ in range(6):
                    _, st = rt.run(mp, bid, tau_work=65536)
                    assert int(st.state_hash) == ref_h
                    raw_rows.append(
                        {
                            "regime": rname, "nl_density": round(mp.nl_density, 4), "backend": bname,
                            "compile_us": float(st.compile_us), "total_us": float(st.total_us),
                            "orig_insts": int(st.orig_insts), "collapsed_insts": int(st.collapsed_insts),
                            "used_avx512": int(st.used_avx512), "used_2t": int(st.used_2t),
                        }
                    )

    summary_rows = []
    for rname, _ in regimes:
        ref_p50 = float(np.median([r["total_us"] for r in raw_rows if r["regime"] == rname and r["backend"] == "scalar_ref"]))
        for bname, _ in backends:
            sub = [r for r in raw_rows if r["regime"] == rname and r["backend"] == bname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50, p95, p99 = [float(x) for x in np.percentile(lats, [50, 95, 99])]
            summary_rows.append(
                {
                    "regime": rname, "nl_density": sub[0]["nl_density"], "backend": bname,
                    "samples": len(sub), "orig_insts": sub[0]["orig_insts"],
                    "collapsed_insts": sub[0]["collapsed_insts"],
                    "compile_p50_us": round(float(np.median([r["compile_us"] for r in sub])), 2),
                    "total_p50_us": round(p50, 2), "total_p95_us": round(p95, 2), "total_p99_us": round(p99, 2),
                    "speedup": round(ref_p50 / p50, 2),
                    "used_avx512": sub[0]["used_avx512"], "used_2t": sub[0]["used_2t"],
                }
            )

    with (_DIR / "measurements_summary-v69.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print(f"Done on {platform.machine()} / {gcc_ver} / Python {platform.python_version()}")


if __name__ == "__main__":
    main()
