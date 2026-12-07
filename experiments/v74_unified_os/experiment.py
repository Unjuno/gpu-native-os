"""v7.4 GNO-UNIFIED-OS: 5-Stage Full-Stack Cumulative Ablation Benchmark & 4-Mutant Kill Suite."""

from __future__ import annotations

import csv
import hashlib
import platform
import subprocess
from pathlib import Path
from typing import Dict

import numpy as np

from .runtime import (
    MUTANT_BAD_AFFINE_COMPOSE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_COW_LEAK,
    MUTANT_SKIP_TX_ROLLBACK,
    NO_FAULT,
    STAGE_S0_REF_FLAT,
    STAGE_S1_SPARSE_COW,
    STAGE_S2_COMM_COLLAPSE,
    STAGE_S3_AUTOBOOT_LOOP,
    STAGE_S4_UNIFIED_AVX512,
    GnoV74Runtime,
    build_unified_profile,
    python_unified_oracle,
    run_sympy_unified_proofs,
)

_DIR = Path(__file__).resolve().parent


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def verify_all(rt: GnoV74Runtime) -> Dict[str, object]:
    sym_res = run_sympy_unified_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    prof = build_unified_profile("verify_u", num_ticks=6, active_pages_per_asid=4,
                                 prog_len=48, nl_stride=6, fault_tick_a=2, fault_tick_b=4, seed=911)
    py_hash = python_unified_oracle(prof)

    oracle_checks, oracle_mismatches = 0, 0
    for stg in (STAGE_S0_REF_FLAT, STAGE_S1_SPARSE_COW, STAGE_S2_COMM_COLLAPSE, STAGE_S3_AUTOBOOT_LOOP, STAGE_S4_UNIFIED_AVX512):
        st = rt.run(prof, stg)
        oracle_checks += 1
        if int(st.state_hash) != py_hash or int(st.faults_trapped) != 2:
            oracle_mismatches += 1

    mutants = [
        ("MUTANT_COW_LEAK", MUTANT_COW_LEAK),
        ("MUTANT_SKIP_TX_ROLLBACK", MUTANT_SKIP_TX_ROLLBACK),
        ("MUTANT_BAD_AFFINE_COMPOSE", MUTANT_BAD_AFFINE_COMPOSE),
        ("MUTANT_BAD_SIMD_LANE", MUTANT_BAD_SIMD_LANE),
    ]
    killed = 0
    for _m_name, m_id in mutants:
        st_m = rt.run(prof, STAGE_S4_UNIFIED_AVX512, mutant_id=m_id)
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
    rt = GnoV74Runtime(sanitize=False)
    print("=== v7.4 GNO-UNIFIED-OS: SymPy, Full-Stack Oracle & 4-Mutant Kill Verification ===")
    ver = verify_all(rt)
    print(f"SymPy unified proofs: {ver['sympy_proofs']}")
    print(f"Python VM OS oracle : {ver['oracle_mismatches']} / {ver['oracle_checks']} mismatches")
    print(f"Mutation kill rate  : {ver['mutants_killed']} / {ver['mutants_total']} killed")
    assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

    profiles_spec = [
        ("os_sparse_service", 16, 16, 256, 0, NO_FAULT, NO_FAULT),
        ("os_fault_storm", 16, 16, 256, 0, 5, 11),
        ("os_mixed_dense_nl", 16, 64, 256, 8, 5, 11),
    ]
    stages = [
        ("S0_ref_flat_cpu", STAGE_S0_REF_FLAT),
        ("S1_plus_sparse_cow", STAGE_S1_SPARSE_COW),
        ("S2_plus_comm_collapse", STAGE_S2_COMM_COLLAPSE),
        ("S3_plus_autoboot", STAGE_S3_AUTOBOOT_LOOP),
        ("S4_unified_avx512", STAGE_S4_UNIFIED_AVX512),
    ]

    raw_rows = []
    for s in (2301, 2401):
        for pname, ticks, ap, plen, nl_s, fa, fb in profiles_spec:
            prof = build_unified_profile(pname, ticks, ap, plen, nl_s, fa, fb, seed=s)
            st_ref = rt.run(prof, STAGE_S0_REF_FLAT)
            ref_h = int(st_ref.state_hash)
            for sname, sid in stages:
                rt.run(prof, sid)  # warmup
                for _ in range(6):
                    st = rt.run(prof, sid)
                    assert int(st.state_hash) == ref_h
                    raw_rows.append(
                        {
                            "profile": pname, "stage": sname,
                            "total_us": float(st.total_us),
                            "phys_bytes": int(st.phys_bytes_peak),
                            "host_rt": int(st.host_roundtrips),
                            "faults": int(st.faults_trapped),
                            "collapsed_insts": int(st.collapsed_insts),
                            "used_avx512": int(st.used_avx512),
                        }
                    )

    summary_rows = []
    print("\n=== 5-Stage Cumulative Full-Stack Ablation (16 ticks, 512 KiB Virt Space, 12 samples/cell, physical_gpu_ready=false) ===")
    for pname, *_ in profiles_spec:
        ref_p50 = float(np.median([r["total_us"] for r in raw_rows if r["profile"] == pname and r["stage"] == "S0_ref_flat_cpu"]))
        ref_mem = int([r["phys_bytes"] for r in raw_rows if r["profile"] == pname and r["stage"] == "S0_ref_flat_cpu"][0])
        print(f"\nProfile: {pname} (S0 P50 = {ref_p50:.1f} us, mem = {ref_mem:,} B)")
        for sname, _ in stages:
            sub = [r for r in raw_rows if r["profile"] == pname and r["stage"] == sname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50, p95, p99 = [float(x) for x in np.percentile(lats, [50, 95, 99])]
            mem = int(sub[0]["phys_bytes"])
            sp = ref_p50 / p50
            mr = float(ref_mem) / float(mem)
            summary_rows.append(
                {
                    "profile": pname, "stage": sname, "samples": len(sub),
                    "p50_us": round(p50, 2), "p95_us": round(p95, 2), "p99_us": round(p99, 2),
                    "speedup": round(sp, 2), "phys_bytes": mem, "mem_reduction": round(mr, 2),
                    "host_rt": sub[0]["host_rt"], "faults": sub[0]["faults"],
                    "collapsed_insts": sub[0]["collapsed_insts"], "used_avx512": sub[0]["used_avx512"],
                }
            )
            print(
                f"  {sname:22s} | P50={p50:7.2f} P95={p95:7.2f} us | {sp:6.2f}x "
                f"| mem={mem:9,d} B ({mr:5.2f}x) | rt={sub[0]['host_rt']:2d} ir={sub[0]['collapsed_insts']:3d}"
            )

    sum_csv = _DIR / "measurements_summary-v74.csv"
    with sum_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print("\n=== Metadata & SHA-256 Checksums ===")
    print(f"Host                : {platform.machine()} / {gcc_ver} / Python {platform.python_version()}")
    print(f"Cross-stage check   : 0 / {len(raw_rows)} mismatches")
    print(f"summary-v74.csv     : {_sha256_prefix(sum_csv)} ({len(summary_rows)} rows)")
    print(f"unified_os.cu       : {_sha256_prefix(_DIR / 'gno_v74_unified_os.cu')}")


if __name__ == "__main__":
    main()
