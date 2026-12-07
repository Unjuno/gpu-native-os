"""v7.5 GNO-EPOCH-STEAL-OS: Zero-Copy Dual-Gen Slab, Lock-Free Work-Stealing & Holdout Search Study."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import platform
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .runtime import (
    MODE_EPOCH_ZEROCOPY_1T,
    MODE_STATIC_ASID_MT,
    MODE_STEAL_MT,
    MODE_V74_COMPACT_1T,
    MUTANT_BAD_AFFINE_COMPOSE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_GEN_CORRUPT,
    MUTANT_SKIP_FAULT_ROLLBACK,
    NO_FAULT,
    EpochOsProfile,
    GnoV75Runtime,
    build_epoch_profile,
    python_epoch_oracle,
    run_sympy_epoch_proofs,
)

_DIR = Path(__file__).resolve().parent


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def verify_all(rt: GnoV75Runtime) -> Dict[str, object]:
    sym_res = run_sympy_epoch_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    # Deliberately skewed & unsorted active pages + nonlinear mix64 + 2 fault ticks
    prof = build_epoch_profile(
        "verify_skew", num_ticks=6, ap_counts=(12, 5, 3, 2), prog_len=48,
        nl_strides=(4, 6, 0, 5), fault_tick_a=2, fault_tick_b=4, seed=975, unsorted_pages=True,
    )
    py_hash = python_epoch_oracle(prof)

    modes_to_check = [
        (MODE_V74_COMPACT_1T, 1, 1),
        (MODE_EPOCH_ZEROCOPY_1T, 1, 1),
        (MODE_STATIC_ASID_MT, 2, 1),
        (MODE_STEAL_MT, 2, 1),
        (MODE_STEAL_MT, 2, 4),
    ]
    oracle_checks, oracle_mismatches = 0, 0
    for m_id, nt, b in modes_to_check:
        st = rt.run(prof, m_id, num_threads=nt, steal_batch=b)
        oracle_checks += 1
        if int(st.state_hash) != py_hash or int(st.faults_trapped) != 2:
            oracle_mismatches += 1

    mutants = [
        ("MUTANT_GEN_CORRUPT", MUTANT_GEN_CORRUPT),
        ("MUTANT_SKIP_FAULT_ROLLBACK", MUTANT_SKIP_FAULT_ROLLBACK),
        ("MUTANT_BAD_AFFINE_COMPOSE", MUTANT_BAD_AFFINE_COMPOSE),
        ("MUTANT_BAD_SIMD_LANE", MUTANT_BAD_SIMD_LANE),
    ]
    killed = 0
    for _m_name, mid in mutants:
        st_m = rt.run(prof, MODE_STEAL_MT, num_threads=2, steal_batch=4, mutant_id=mid)
        if int(st_m.state_hash) != py_hash:
            killed += 1

    return {
        "sympy_proofs": sym_res,
        "oracle_checks": oracle_checks,
        "oracle_mismatches": oracle_mismatches,
        "mutants_total": len(mutants),
        "mutants_killed": killed,
    }


def _eval_config_median(
    rt: GnoV75Runtime, profs: List[EpochOsProfile], cfg: Tuple[str, int, int, int, int], reps: int = 3
) -> float:
    _cname, mode, nt, b, avx = cfg
    vals = []
    for p in profs:
        rt.run(p, mode, num_threads=nt, steal_batch=b, use_avx512=avx)
        lats = [float(rt.run(p, mode, num_threads=nt, steal_batch=b, use_avx512=avx).total_us) for _ in range(reps)]
        vals.append(float(np.median(lats)))
    return float(np.mean(vals))


def run_search_comparison(
    rt: GnoV75Runtime, train_profs: List[EpochOsProfile], holdout_prof: EpochOsProfile
) -> List[Dict[str, object]]:
    """Compare Random vs Evolutionary (1+1)-ES vs UCB1 Bandit over discrete architecture configs."""
    space: List[Tuple[str, int, int, int, int]] = []
    for avx in (0, 1):
        space.append((f"M0_compact_1t_avx{avx}", MODE_V74_COMPACT_1T, 1, 1, avx))
        space.append((f"M1_epoch_1t_avx{avx}", MODE_EPOCH_ZEROCOPY_1T, 1, 1, avx))
        space.append((f"M2_static_2t_avx{avx}", MODE_STATIC_ASID_MT, 2, 1, avx))
        for b in (1, 4, 16, 64):
            space.append((f"M3_steal_2t_b{b}_avx{avx}", MODE_STEAL_MT, 2, b, avx))

    # Ground-truth cache on train & strictly unseen holdout for fair budgeted search comparison
    budget = 10
    results = []
    for algo in ("random", "evo_es", "ucb1_bandit"):
        train_scores = []
        holdout_scores = []
        best_names = []
        for trial_seed in (101, 202, 303):
            rng = np.random.default_rng(trial_seed)
            n = len(space)
            if algo == "random":
                idxs = rng.choice(n, size=budget, replace=False)
                scored = [(i, _eval_config_median(rt, train_profs, space[int(i)], reps=2)) for i in idxs]
                best_i, best_tr = min(scored, key=lambda x: x[1])
            elif algo == "evo_es":
                # (1+1)-ES with discrete neighborhood mutation over index space
                cur = int(rng.integers(0, n))
                cur_val = _eval_config_median(rt, train_profs, space[cur], reps=2)
                seen = {cur: cur_val}
                for _ in range(budget - 1):
                    step = int(rng.choice([-4, -2, -1, 1, 2, 4, 7]))
                    cand = (cur + step) % n
                    if cand not in seen:
                        seen[cand] = _eval_config_median(rt, train_profs, space[cand], reps=2)
                    if seen[cand] < cur_val:
                        cur, cur_val = cand, seen[cand]
                best_i, best_tr = cur, cur_val
            else:
                # UCB1 bandit maximizing reward = 1 / latency_us
                counts = np.zeros(n, dtype=np.int64)
                rewards = np.zeros(n, dtype=np.float64)
                # Initial probe of 4 evenly spaced arms
                init_arms = [0, 4, 9, 13]
                for step_t in range(budget):
                    if step_t < len(init_arms):
                        arm = init_arms[step_t]
                    else:
                        ucb = np.full(n, 1e9, dtype=np.float64)
                        for a in range(n):
                            if counts[a] > 0:
                                ucb[a] = (rewards[a] / counts[a]) + 0.002 * math.sqrt(math.log(step_t + 1) / counts[a])
                        arm = int(np.argmax(ucb))
                    lat = _eval_config_median(rt, train_profs, space[arm], reps=2)
                    counts[arm] += 1
                    rewards[arm] += 1.0 / max(lat, 1.0)
                tried = [a for a in range(n) if counts[a] > 0]
                best_i = max(tried, key=lambda a: rewards[a] / counts[a])
                best_tr = _eval_config_median(rt, train_profs, space[best_i], reps=2)

            ho_lat = _eval_config_median(rt, [holdout_prof], space[int(best_i)], reps=4)
            train_scores.append(best_tr)
            holdout_scores.append(ho_lat)
            best_names.append(space[int(best_i)][0])

        results.append(
            {
                "algorithm": algo,
                "budget_evals": budget,
                "trials": 3,
                "mean_train_us": round(float(np.mean(train_scores)), 2),
                "mean_holdout_us": round(float(np.mean(holdout_scores)), 2),
                "best_cfg_example": best_names[0],
            }
        )
    return results


def main() -> None:
    rt = GnoV75Runtime(sanitize=False)
    hw_cpus = os.cpu_count() or 2
    nt = min(2, hw_cpus)

    print("=== v7.5 GNO-EPOCH-STEAL-OS: SymPy, Oracle & 4-Mutant Kill Verification ===")
    ver = verify_all(rt)
    print(f"SymPy proofs        : {ver['sympy_proofs']}")
    print(f"Python VM OS oracle : {ver['oracle_mismatches']} / {ver['oracle_checks']} mismatches")
    print(f"Mutation kill rate  : {ver['mutants_killed']} / {ver['mutants_total']} killed")
    assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

    profiles_spec = [
        ("os_sparse_service", (16, 16, 16, 16), 256, (0, 0, 0, 0), NO_FAULT, NO_FAULT),
        ("os_mixed_dense_nl", (64, 64, 64, 64), 256, (8, 8, 8, 8), 5, 11),
        ("os_skewed_straggler_nl", (224, 16, 16, 16), 256, (4, 0, 0, 0), 5, 11),
        ("holdout_bursty_skew", (16, 192, 32, 8), 256, (0, 4, 8, 0), 4, 13),
    ]
    configs = [
        ("M0_v74_compact_1t", MODE_V74_COMPACT_1T, 1, 1),
        ("M1_epoch_zerocopy_1t", MODE_EPOCH_ZEROCOPY_1T, 1, 1),
        ("M2_static_asid_2t", MODE_STATIC_ASID_MT, nt, 1),
        ("M3_steal_2t_b1", MODE_STEAL_MT, nt, 1),
        ("M3_steal_2t_b4", MODE_STEAL_MT, nt, 4),
        ("M3_steal_2t_b16", MODE_STEAL_MT, nt, 16),
        ("M3_steal_2t_b64", MODE_STEAL_MT, nt, 64),
    ]

    raw_rows = []
    for seed in (3101, 3201):
        for pname, ap_c, plen, nl_s, fa, fb in profiles_spec:
            prof = build_epoch_profile(pname, 16, ap_c, plen, nl_s, fa, fb, seed=seed)
            st_ref = rt.run(prof, MODE_V74_COMPACT_1T, num_threads=1, steal_batch=1)
            ref_h = int(st_ref.state_hash)
            for cname, mid, c_nt, c_b in configs:
                rt.run(prof, mid, num_threads=c_nt, steal_batch=c_b)  # warmup
                for _ in range(6):
                    st = rt.run(prof, mid, num_threads=c_nt, steal_batch=c_b)
                    assert int(st.state_hash) == ref_h
                    raw_rows.append(
                        {
                            "profile": pname, "config": cname,
                            "total_us": float(st.total_us),
                            "phys_bytes": int(st.phys_bytes_peak),
                            "memcpy_bytes": int(st.memcpy_bytes_total),
                            "atomic_ops": int(st.atomic_steal_ops),
                            "faults": int(st.faults_trapped),
                        }
                    )

    summary_rows = []
    print(f"\n=== Zero-Copy Dual-Gen Slab & Lock-Free Stealing Ablation (16 ticks, {nt}T host, 12 samples/cell, physical_gpu_ready=false) ===")
    for pname, *_ in profiles_spec:
        ref_p50 = float(np.median([r["total_us"] for r in raw_rows if r["profile"] == pname and r["config"] == "M0_v74_compact_1t"]))
        print(f"\nProfile: {pname} (M0 v7.4-compact P50 = {ref_p50:.2f} us)")
        for cname, *_ in configs:
            sub = [r for r in raw_rows if r["profile"] == pname and r["config"] == cname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50, p95, p99 = [float(x) for x in np.percentile(lats, [50, 95, 99])]
            sp = ref_p50 / p50
            mem = int(sub[0]["phys_bytes"])
            mcpy = int(sub[0]["memcpy_bytes"])
            aops = int(sub[0]["atomic_ops"])
            summary_rows.append(
                {
                    "profile": pname, "config": cname, "samples": len(sub),
                    "p50_us": round(p50, 2), "p95_us": round(p95, 2), "p99_us": round(p99, 2),
                    "speedup_vs_m0": round(sp, 2), "phys_bytes": mem,
                    "memcpy_bytes_total": mcpy, "atomic_steal_ops": aops,
                }
            )
            print(
                f"  {cname:22s} | P50={p50:7.2f} P95={p95:7.2f} us | {sp:5.2f}x "
                f"| mem={mem:7,d} B | memcpy={mcpy:9,d} B | atomics={aops:4d}"
            )

    # Search comparison on 3 train profiles -> strictly unseen holdout
    train_profs = [
        build_epoch_profile(p[0], 16, p[1], p[2], p[3], p[4], p[5], seed=4101)
        for p in profiles_spec[:3]
    ]
    holdout_prof = build_epoch_profile(
        profiles_spec[3][0], 16, profiles_spec[3][1], profiles_spec[3][2],
        profiles_spec[3][3], profiles_spec[3][4], profiles_spec[3][5], seed=4999,
    )
    search_rows = run_search_comparison(rt, train_profs, holdout_prof)
    print("\n=== Search-Method Comparison (Budget=10, 3 trials, Train -> Strictly Unseen Holdout) ===")
    for sr in search_rows:
        print(
            f"  {sr['algorithm']:12s} | train_mean={sr['mean_train_us']:7.2f} us "
            f"| holdout_mean={sr['mean_holdout_us']:7.2f} us | ex={sr['best_cfg_example']}"
        )

    sum_csv = _DIR / "measurements_summary-v75.csv"
    with sum_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    srch_csv = _DIR / "search_holdout-v75.csv"
    with srch_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print("\n=== Metadata & SHA-256 Checksums ===")
    print(f"Host                : {platform.machine()} ({hw_cpus} CPUs) / {gcc_ver} / Python {platform.python_version()}")
    print(f"Cross-mode check    : 0 / {len(raw_rows)} mismatches")
    print(f"summary-v75.csv     : {_sha256_prefix(sum_csv)} ({len(summary_rows)} rows)")
    print(f"search_holdout.csv  : {_sha256_prefix(srch_csv)} ({len(search_rows)} rows)")
    print(f"epoch_steal_os.cu   : {_sha256_prefix(_DIR / 'gno_v75_epoch_steal_os.cu')}")


if __name__ == "__main__":
    main()
