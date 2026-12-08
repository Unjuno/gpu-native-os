"""v7.6 GNO-PERSISTENT-GATE-OS: Persistent Pool, Autonomous (W, S) Gate & Unseen Holdout Regret Study."""

from __future__ import annotations

import csv
import hashlib
import os
import platform
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .runtime import (
    MODE_AUTO_GATE,
    MODE_ONLINE_ADAPT_GATE,
    MODE_EPHEMERAL_STEAL,
    MODE_PERSIST_STATIC_MT,
    MODE_PERSIST_STEAL_MT,
    MODE_ZEROCOPY_1T,
    MUTANT_BAD_AFFINE_COMPOSE,
    MUTANT_BAD_SIMD_LANE,
    MUTANT_GEN_CORRUPT,
    MUTANT_SKIP_FAULT_ROLLBACK,
    NO_FAULT,
    GateOsProfile,
    GnoV76Runtime,
    build_gate_profile,
    python_gate_oracle,
    run_sympy_gate_proofs,
)

_DIR = Path(__file__).resolve().parent
BRANCH_NAMES = {0: "1T", 1: "STATIC", 2: "STEAL", 3: "1T_SHED"}


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def verify_all(rt: GnoV76Runtime) -> Dict[str, object]:
    sym_res = run_sympy_gate_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    prof = build_gate_profile(
        "verify_gate", num_ticks=6, ap_counts=(12, 5, 3, 2), prog_len=48,
        nl_strides=(4, 6, 0, 5), fault_tick_a=2, fault_tick_b=4, seed=976, unsorted_pages=True,
    )
    py_hash = python_gate_oracle(prof)

    oracle_checks, oracle_mismatches = 0, 0
    for mode in (MODE_ZEROCOPY_1T, MODE_EPHEMERAL_STEAL, MODE_PERSIST_STATIC_MT, MODE_PERSIST_STEAL_MT, MODE_AUTO_GATE, MODE_ONLINE_ADAPT_GATE):
        st = rt.run(prof, mode, steal_batch=4 if mode == MODE_PERSIST_STEAL_MT else 0)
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
        st_m = rt.run(prof, MODE_AUTO_GATE, mutant_id=mid)
        if int(st_m.state_hash) != py_hash:
            killed += 1

    return {
        "sympy_proofs": sym_res,
        "oracle_checks": oracle_checks,
        "oracle_mismatches": oracle_mismatches,
        "mutants_total": len(mutants),
        "mutants_killed": killed,
    }


def _eval_gate_regret(
    rt: GnoV76Runtime,
    profs: List[GateOsProfile],
    oracle_p50: Dict[str, float],
    tw: float,
    ts: float,
    reps: int = 3,
) -> float:
    ratios = []
    for p in profs:
        rt.run(p, MODE_AUTO_GATE, gate_work_thresh=tw, gate_skew_thresh=ts)
        med = float(np.median([
            float(rt.run(p, MODE_AUTO_GATE, gate_work_thresh=tw, gate_skew_thresh=ts).total_us)
            for _ in range(reps)
        ]))
        ratios.append(med / oracle_p50[p.name])
    return float(np.mean(ratios) - 1.0) * 100.0  # % mean regret vs oracle best


def run_threshold_search(
    rt: GnoV76Runtime,
    train_profs: List[GateOsProfile],
    holdout_profs: List[GateOsProfile],
    oracle_p50: Dict[str, float],
) -> Tuple[List[Dict[str, object]], Tuple[float, float]]:
    """Optimize (theta_W, theta_S) via Random vs (1+1)-ES on train profiles; evaluate on 3 unseen holdouts."""
    w_grid = [50.0, 200.0, 500.0, 1500.0, 5000.0, 20000.0]
    s_grid = [1.05, 1.25, 1.50, 2.00, 3.00]
    candidates = [(w, s) for w in w_grid for s in s_grid]
    n = len(candidates)
    budget = 8

    rows = []
    best_overall = (500.0, 1.50)
    best_overall_ho = 1e9

    for algo in ("random", "evo_es"):
        tr_regs, ho_regs, chosen_list = [], [], []
        for seed in (501, 602, 703):
            rng = np.random.default_rng(seed)
            if algo == "random":
                idxs = rng.choice(n, size=budget, replace=False)
                scored = [(int(i), _eval_gate_regret(rt, train_profs, oracle_p50, *candidates[int(i)], reps=2)) for i in idxs]
                best_i, best_tr = min(scored, key=lambda x: x[1])
            else:
                cur = int(rng.integers(0, n))
                cur_val = _eval_gate_regret(rt, train_profs, oracle_p50, *candidates[cur], reps=2)
                seen = {cur: cur_val}
                for _ in range(budget - 1):
                    step = int(rng.choice([-6, -5, -1, 1, 5, 6]))
                    cand = (cur + step) % n
                    if cand not in seen:
                        seen[cand] = _eval_gate_regret(rt, train_profs, oracle_p50, *candidates[cand], reps=2)
                    if seen[cand] < cur_val:
                        cur, cur_val = cand, seen[cand]
                best_i, best_tr = cur, cur_val

            tw, ts = candidates[best_i]
            ho_reg = _eval_gate_regret(rt, holdout_profs, oracle_p50, tw, ts, reps=4)
            tr_regs.append(best_tr)
            ho_regs.append(ho_reg)
            chosen_list.append((tw, ts))
            if ho_reg < best_overall_ho:
                best_overall_ho = ho_reg
                best_overall = (tw, ts)

        rows.append(
            {
                "algorithm": algo,
                "budget_evals": budget,
                "trials": 3,
                "mean_train_regret_pct": round(float(np.mean(tr_regs)), 2),
                "mean_holdout_regret_pct": round(float(np.mean(ho_regs)), 2),
                "example_theta_W": chosen_list[0][0],
                "example_theta_S": chosen_list[0][1],
            }
        )
    return rows, best_overall


def main() -> None:
    hw_cpus = os.cpu_count() or 2
    nt = min(2, hw_cpus)
    rt = GnoV76Runtime(num_threads=nt)
    try:
        print("=== v7.6 GNO-PERSISTENT-GATE-OS: SymPy, Oracle & 4-Mutant Kill Verification ===")
        ver = verify_all(rt)
        print(f"SymPy proofs        : {ver['sympy_proofs']}")
        print(f"Python VM OS oracle : {ver['oracle_mismatches']} / {ver['oracle_checks']} mismatches")
        print(f"Mutation kill rate  : {ver['mutants_killed']} / {ver['mutants_total']} killed")
        assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

        # 3 Train + 3 Strictly Unseen Holdout profiles spanning all 3 regimes
        profiles_spec = [
            ("train_sparse_service",    (16, 16, 16, 16), 256, (0, 0, 0, 0), NO_FAULT, NO_FAULT, "train"),
            ("train_balanced_dense_nl", (64, 64, 64, 64), 256, (8, 8, 8, 8), 5, 11, "train"),
            ("train_straggler_skew_nl", (224, 16, 16, 16), 256, (4, 0, 0, 0), 5, 11, "train"),
            ("holdout_micro_faults",    (8, 12, 8, 4),    256, (0, 0, 0, 0), 3, 10, "holdout"),
            ("holdout_balanced_heavy",  (80, 72, 80, 72), 256, (6, 6, 6, 6), 5, 12, "holdout"),
            ("holdout_dual_straggler",  (16, 192, 32, 8), 256, (0, 4, 8, 0), 4, 13, "holdout"),
        ]
        strategies = [
            ("M0_zerocopy_1t",       MODE_ZEROCOPY_1T,       0),
            ("M1_ephemeral_steal",   MODE_EPHEMERAL_STEAL,  16),
            ("M2_persist_static_2t", MODE_PERSIST_STATIC_MT, 0),
            ("M3_persist_steal_2t",  MODE_PERSIST_STEAL_MT, 16),
            ("M4_static_gate",       MODE_AUTO_GATE,         0),
            ("M5_online_adapt_gate", MODE_ONLINE_ADAPT_GATE, 0),
        ]

        raw_rows = []
        for seed in (4101, 4201):
            for pname, ap_c, plen, nl_s, fa, fb, split in profiles_spec:
                prof = build_gate_profile(pname, 16, ap_c, plen, nl_s, fa, fb, seed=seed)
                ref_h = int(rt.run(prof, MODE_ZEROCOPY_1T).state_hash)
                for sname, mid, sb in strategies:
                    rt.run(prof, mid, steal_batch=sb, gate_work_thresh=500.0, gate_skew_thresh=1.35)
                    if mid == MODE_ONLINE_ADAPT_GATE:
                        rt.run(prof, mid, steal_batch=sb, gate_work_thresh=500.0, gate_skew_thresh=1.35)
                    for _ in range(6):
                        st = rt.run(prof, mid, steal_batch=sb, gate_work_thresh=500.0, gate_skew_thresh=1.35)
                        assert int(st.state_hash) == ref_h
                        raw_rows.append(
                            {
                                "profile": pname, "split": split, "strategy": sname,
                                "total_us": float(st.total_us),
                                "work_vol": float(st.work_volume),
                                "skew": float(st.skew_ratio),
                                "branch": BRANCH_NAMES[int(st.selected_branch)],
                                "batch": int(st.selected_batch),
                                "atomics": int(st.atomic_steal_ops),
                            }
                        )

        summary_rows = []
        oracle_p50: Dict[str, float] = {}
        print(f"\n=== Persistent Pool & Autonomous (W, S) Gate Study (16 ticks, {nt}T host, 12 samples/cell, physical_gpu_ready=false) ===")
        for pname, *_rest, split in profiles_spec:
            strat_p50s = {}
            for sname, *_ in strategies:
                sub = [r for r in raw_rows if r["profile"] == pname and r["strategy"] == sname]
                strat_p50s[sname] = float(np.median([r["total_us"] for r in sub]))
            best_fixed = min(strat_p50s[s[0]] for s in strategies[:4])
            oracle_p50[pname] = best_fixed
            w_v = [r for r in raw_rows if r["profile"] == pname][0]["work_vol"]
            sk_v = [r for r in raw_rows if r["profile"] == pname][0]["skew"]
            print(f"\nProfile: {pname} [{split}] (W={w_v:.0f}, S={sk_v:.2f}, oracle_best={best_fixed:.2f} us)")
            for sname, *_ in strategies:
                sub = [r for r in raw_rows if r["profile"] == pname and r["strategy"] == sname]
                lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
                p50, p95 = [float(x) for x in np.percentile(lats, [50, 95])]
                regret_pct = (p50 / best_fixed - 1.0) * 100.0
                br = sub[0]["branch"]
                summary_rows.append(
                    {
                        "profile": pname, "split": split, "strategy": sname, "samples": len(sub),
                        "work_vol": round(w_v, 1), "skew_ratio": round(sk_v, 2),
                        "p50_us": round(p50, 2), "p95_us": round(p95, 2),
                        "regret_vs_oracle_pct": round(regret_pct, 2),
                        "branch": br, "atomics": sub[0]["atomics"],
                    }
                )
                print(
                    f"  {sname:22s} | P50={p50:7.2f} P95={p95:7.2f} us | regret={regret_pct:+6.1f}% "
                    f"| branch={br:6s} | atomics={sub[0]['atomics']:4d}"
                )

        # Print overall mean regret per strategy across all 6 workloads & across 3 unseen holdouts
        print("\n=== Mean Regret vs Oracle-Best-Per-Workload (Lower is Better) ===")
        for sname, *_ in strategies:
            all_r = [r["regret_vs_oracle_pct"] for r in summary_rows if r["strategy"] == sname]
            ho_r = [r["regret_vs_oracle_pct"] for r in summary_rows if r["strategy"] == sname and r["split"] == "holdout"]
            print(f"  {sname:22s} | All-6 Mean Regret={np.mean(all_r):+6.1f}% | Unseen-Holdout-3 Mean Regret={np.mean(ho_r):+6.1f}%")

        # Search over (theta_W, theta_S) on 3 train -> 3 strictly unseen holdouts
        train_profs = [build_gate_profile(p[0], 16, p[1], p[2], p[3], p[4], p[5], seed=5101) for p in profiles_spec if p[6] == "train"]
        holdout_profs = [build_gate_profile(p[0], 16, p[1], p[2], p[3], p[4], p[5], seed=5999) for p in profiles_spec if p[6] == "holdout"]
        gate_rows, _best_th = run_threshold_search(rt, train_profs, holdout_profs, oracle_p50)
        print("\n=== Gate Threshold Search (Budget=8, 3 trials, Train-3 -> Unseen Holdout-3) ===")
        for gr in gate_rows:
            print(
                f"  {gr['algorithm']:10s} | train_regret={gr['mean_train_regret_pct']:+6.2f}% "
                f"| holdout_regret={gr['mean_holdout_regret_pct']:+6.2f}% "
                f"| ex=(W={gr['example_theta_W']}, S={gr['example_theta_S']})"
            )

        sum_csv = _DIR / "measurements_summary-v76.csv"
        with sum_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)

        gate_csv = _DIR / "gate_holdout-v76.csv"
        with gate_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(gate_rows[0].keys()))
            w.writeheader()
            w.writerows(gate_rows)

        gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
        print("\n=== Metadata & SHA-256 Checksums ===")
        print(f"Host                : {platform.machine()} ({hw_cpus} CPUs) / {gcc_ver} / Python {platform.python_version()}")
        print(f"Cross-strategy check: 0 / {len(raw_rows)} mismatches")
        print(f"summary-v76.csv     : {_sha256_prefix(sum_csv)} ({len(summary_rows)} rows)")
        print(f"gate_holdout.csv    : {_sha256_prefix(gate_csv)} ({len(gate_rows)} rows)")
        print(f"persistent_gate.cu  : {_sha256_prefix(_DIR / 'gno_v76_persistent_gate_os.cu')}")
    finally:
        rt.close()


if __name__ == "__main__":
    main()
