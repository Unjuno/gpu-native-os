"""v7.1 GNO-AUTOBOOT-E2E: Minimal-CPU Host Loop vs Autonomous Persistent GPU-Native OS Benchmark."""

from __future__ import annotations

import csv
import platform
import subprocess
from pathlib import Path
from typing import Dict

import numpy as np

from .runtime import (
    ARCH_GPU_AUTOBOOT,
    ARCH_MIN_CPU_COLLAPSE,
    ARCH_MIN_CPU_HOST,
    MUTANT_BAD_CKPT_RESTORE,
    MUTANT_LEAK_TO_SIBLING,
    MUTANT_SKIP_ROLLBACK,
    NO_FAULT,
    GnoV71Runtime,
    build_os_scenario,
    python_os_lifecycle_oracle,
    run_sympy_tx_proofs,
)

_DIR = Path(__file__).resolve().parent


def verify_all(rt: GnoV71Runtime) -> Dict[str, object]:
    sym_res = run_sympy_tx_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    sc = build_os_scenario("verify_os", 8, 64, 16, 64, 8, 2, 5, seed=601)
    py_out, py_hash = python_os_lifecycle_oracle(sc)

    oracle_checks = 0
    oracle_mismatches = 0
    for arch in (ARCH_MIN_CPU_HOST, ARCH_MIN_CPU_COLLAPSE, ARCH_GPU_AUTOBOOT):
        out_s, st = rt.run(sc, arch)
        oracle_checks += 1
        if int(st.state_hash) != py_hash or int(st.roundtrip_ok) != 1 or int(st.faults_trapped) != 2 or [int(x) for x in out_s] != py_out:
            oracle_mismatches += 1

    mutants = [
        ("MUTANT_LEAK_TO_SIBLING", MUTANT_LEAK_TO_SIBLING),
        ("MUTANT_SKIP_ROLLBACK", MUTANT_SKIP_ROLLBACK),
        ("MUTANT_BAD_CKPT_RESTORE", MUTANT_BAD_CKPT_RESTORE),
    ]
    killed = 0
    for _m_name, m_id in mutants:
        _, st_m = rt.run(sc, ARCH_GPU_AUTOBOOT, mutant_id=m_id)
        if int(st_m.state_hash) != py_hash or int(st_m.roundtrip_ok) != 1:
            killed += 1

    return {
        "sympy_proofs": sym_res, "oracle_checks": oracle_checks, "oracle_mismatches": oracle_mismatches,
        "mutants_total": len(mutants), "mutants_killed": killed,
    }


def main() -> None:
    rt = GnoV71Runtime(sanitize=False)
    ver = verify_all(rt)
    assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

    scenarios_spec = [
        ("os_steady_service", 16, 512, 64, 256, 0, NO_FAULT, NO_FAULT),
        ("os_fault_storm", 16, 512, 64, 256, 0, 5, 11),
        ("os_mixed_nonlinear", 16, 512, 64, 256, 8, 5, 11),
    ]
    archs = [
        ("min_cpu_host_loop", ARCH_MIN_CPU_HOST),
        ("min_cpu_collapsed", ARCH_MIN_CPU_COLLAPSE),
        ("gpu_autoboot_persist", ARCH_GPU_AUTOBOOT),
    ]

    raw_rows = []
    for s in (1701, 1801):
        for name, ticks, wpa, apa, plen, nl_s, fa, fb in scenarios_spec:
            sc = build_os_scenario(name, ticks, wpa, apa, plen, nl_s, fa, fb, seed=s)
            _, st_ref = rt.run(sc, ARCH_MIN_CPU_HOST)
            ref_h = int(st_ref.state_hash)
            for aname, aid in archs:
                rt.run(sc, aid)
                for _ in range(6):
                    _, st = rt.run(sc, aid)
                    assert int(st.state_hash) == ref_h and int(st.roundtrip_ok) == 1
                    raw_rows.append(
                        {
                            "scenario": name, "arch": aname, "total_us": float(st.total_us),
                            "host_roundtrips": int(st.host_roundtrips), "faults_trapped": int(st.faults_trapped),
                            "collapsed_insts": int(st.collapsed_insts), "total_ckpt_bytes": int(st.total_ckpt_bytes),
                            "used_avx512": int(st.used_avx512),
                        }
                    )

    summary_rows = []
    for name, *_ in scenarios_spec:
        ref_p50 = float(np.median([r["total_us"] for r in raw_rows if r["scenario"] == name and r["arch"] == "min_cpu_host_loop"]))
        ref_ck = int([r["total_ckpt_bytes"] for r in raw_rows if r["scenario"] == name and r["arch"] == "min_cpu_host_loop"][0])
        for aname, _ in archs:
            sub = [r for r in raw_rows if r["scenario"] == name and r["arch"] == aname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50, p95, p99 = [float(x) for x in np.percentile(lats, [50, 95, 99])]
            ck_b = int(sub[0]["total_ckpt_bytes"])
            summary_rows.append(
                {
                    "scenario": name, "arch": aname, "samples": len(sub),
                    "p50_us": round(p50, 2), "p95_us": round(p95, 2), "p99_us": round(p99, 2),
                    "speedup": round(ref_p50 / p50, 2),
                    "host_roundtrips": sub[0]["host_roundtrips"], "faults_trapped": sub[0]["faults_trapped"],
                    "collapsed_insts": sub[0]["collapsed_insts"], "total_ckpt_bytes": ck_b,
                    "ckpt_reduction": round(float(ref_ck) / float(ck_b), 2), "used_avx512": sub[0]["used_avx512"],
                }
            )

    with (_DIR / "measurements_summary-v71.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print(f"Done on {platform.machine()} / {gcc_ver} / Python {platform.python_version()}")


if __name__ == "__main__":
    main()
