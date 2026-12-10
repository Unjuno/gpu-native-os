"""Paired interleaved A/B crossover benchmark and equal-budget 4-way CVaR vs. Geomean
policy search for v8.7 GNO-PATH-TAINT-CVAR-ISA.

Outputs:
  - experiments/v87_path_taint_cvar/crossover-v87.csv
  - experiments/v87_path_taint_cvar/search-compare-v87.csv
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

from experiments.v87_path_taint_cvar.runtime import (
    ALL_MODES,
    MODE_AUTO,
    MODE_NAMES,
    MODE_OCC_FIXED_FULL,
    MODE_OCC_INDEP_V86,
    MODE_OCC_PATH_TAINT,
    MODE_OCC_PREFIX_V85,
    MODE_SCALAR_SERIAL,
    PolicyV87,
    WorkloadSpec,
    build_and_load_lib_v87,
    build_atomic_min_max_watermark,
    build_cas_lockfree_claim,
    build_cycle3_untainted,
    build_kv_cold_tainted_mixed,
    build_kv_post_load_compute_branch,
    build_kv_tainted_mem_branch,
    build_kv_untainted,
    run_python_oracle_v87,
    run_workload_v87,
)

HERE = Path(__file__).resolve().parent


def exact_sign_test_p(wins: int, n: int) -> float:
    """Exact two-sided binomial sign-test p-value under p0 = 0.5."""
    if n <= 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def geomean(vals: Sequence[float]) -> float:
    if not vals:
        return 1.0
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def build_crossover_workloads(batch_size: int = 1024) -> List[Tuple[str, WorkloadSpec]]:
    return [
        ("kv_untainted_hot64", build_kv_untainted(64, batch_size, 871)),
        ("kv_untainted_low8192", build_kv_untainted(8192, batch_size, 872)),
        ("kv_post_load_compute_br_256", build_kv_post_load_compute_branch(256, batch_size, 873)),
        ("kv_tainted_mem_br_256", build_kv_tainted_mem_branch(256, batch_size, 874)),
        ("kv_cold_tainted_mixed_256", build_kv_cold_tainted_mixed(256, batch_size, 875)),
        ("atomic_min_max_watermark_16", build_atomic_min_max_watermark(16, batch_size, 876)),
        ("cas_lockfree_claim_256", build_cas_lockfree_claim(256, batch_size, 877)),
        ("cas_lockfree_claim_4096", build_cas_lockfree_claim(4096, batch_size, 879)),
        ("cycle3_untainted_256", build_cycle3_untainted(256, batch_size, 878)),
    ]


def run_crossover_benchmark(
    batch_size: int = 1024,
    reps: int = 15,
    out_csv: Path = HERE / "crossover-v87.csv",
) -> List[Dict[str, object]]:
    lib = build_and_load_lib_v87(("-march=native",), tag="native")
    policy = PolicyV87()
    workloads = build_crossover_workloads(batch_size=batch_size)
    rows: List[Dict[str, object]] = []

    print(f"=== v8.7 Paired Interleaved A/B Crossover (B={batch_size}, reps={reps}) ===")
    for label, wl in workloads:
        # 1) Independent Pure-Python oracle check on a small verification slice (B=32)
        wl_small = WorkloadSpec(
            name=wl.name,
            blocks=wl.blocks,
            init_pc=wl.init_pc[:32],
            mem_words=wl.mem_words,
            max_steps=wl.max_steps,
            init_loop_cnt=wl.init_loop_cnt[:32] if wl.init_loop_cnt is not None else None,
            seed=wl.seed,
        )
        py_hash = run_python_oracle_v87(
            blocks=wl_small.blocks,
            init_pc=wl_small.init_pc,
            mem_words=wl_small.mem_words,
            max_steps=wl_small.max_steps,
            init_loop_cnt=wl_small.init_loop_cnt,
            seed=wl_small.seed,
        )
        for m in ALL_MODES:
            r_small = run_workload_v87(wl_small, mode=m, policy=policy, lib=lib)
            if int(r_small.state_xor_64) != py_hash:
                raise AssertionError(
                    f"Oracle mismatch on {label} mode={MODE_NAMES[m]}: "
                    f"got {hex(r_small.state_xor_64)} != py {hex(py_hash)}"
                )

        # 2) Warmup + full-batch bit-exact parity across all 6 modes
        ref_res = run_workload_v87(wl, mode=MODE_SCALAR_SERIAL, policy=policy, lib=lib)
        ref_hash = int(ref_res.state_xor_64)
        for m in ALL_MODES:
            rm = run_workload_v87(wl, mode=m, policy=policy, lib=lib)
            if int(rm.state_xor_64) != ref_hash:
                raise AssertionError(
                    f"Full-batch hash mismatch on {label} mode={MODE_NAMES[m]}: "
                    f"got {hex(rm.state_xor_64)} != ref {hex(ref_hash)}"
                )

        # 3) Paired interleaved timing across all 6 modes
        times_by_mode: Dict[int, List[float]] = {m: [] for m in ALL_MODES}
        last_res: Dict[int, object] = {}
        for r in range(reps):
            order = list(ALL_MODES) if (r % 2 == 0) else list(reversed(ALL_MODES))
            for m in order:
                res = run_workload_v87(wl, mode=m, policy=policy, lib=lib)
                times_by_mode[m].append(float(res.total_us))
                last_res[m] = res

        serial_times = times_by_mode[MODE_SCALAR_SERIAL]
        v86_times = times_by_mode[MODE_OCC_INDEP_V86]
        serial_med = statistics.median(serial_times)
        v86_med = statistics.median(v86_times)

        for m in ALL_MODES:
            t_list = times_by_mode[m]
            med_us = statistics.median(t_list)
            spd_vs_serial = serial_med / med_us if med_us > 0 else 0.0
            spd_vs_v86 = v86_med / med_us if med_us > 0 else 0.0
            wins_serial = sum(1 for a, b in zip(t_list, serial_times) if a < b)
            wins_v86 = sum(1 for a, b in zip(t_list, v86_times) if a < b)
            p_serial = exact_sign_test_p(wins_serial, reps) if m != MODE_SCALAR_SERIAL else 1.0
            p_v86 = exact_sign_test_p(wins_v86, reps) if m != MODE_OCC_INDEP_V86 else 1.0
            res = last_res[m]
            row = {
                "workload": label,
                "batch_size": batch_size,
                "mem_words": wl.mem_words,
                "mode_id": m,
                "mode": MODE_NAMES[m],
                "mode_selected": int(res.mode_selected),
                "median_us": round(med_us, 3),
                "speedup_vs_serial": round(spd_vs_serial, 4),
                "speedup_vs_v86": round(spd_vs_v86, 4),
                "wins_vs_serial": wins_serial,
                "p_vs_serial": round(p_serial, 6),
                "wins_vs_v86": wins_v86,
                "p_vs_v86": round(p_v86, 6),
                "static_taint_v86": int(res.static_taint_v86),
                "static_taint_refined": int(res.static_taint_refined),
                "used_indep_set": int(res.used_indep_set),
                "used_path_taint": int(res.used_path_taint),
                "used_blind_fastpath": int(res.used_blind_fastpath),
                "used_direct_serial_gate": int(res.used_direct_serial_gate),
                "tainted_barriers_hit": int(res.tainted_barriers_hit),
                "waves": int(res.waves),
                "ooo_commits": int(res.ooo_commits),
                "serial_fallback_tx": int(res.serial_fallback_tx),
                "recompute_ratio": round(float(res.recompute_ratio), 4),
                "m_committed_tx_per_sec": round(float(res.m_committed_tx_per_sec), 4),
                "oracle_mismatches": 0,
            }
            rows.append(row)

        # Print concise workload summary
        r_ser = next(x for x in rows if x["workload"] == label and x["mode_id"] == MODE_SCALAR_SERIAL)
        r_v86 = next(x for x in rows if x["workload"] == label and x["mode_id"] == MODE_OCC_INDEP_V86)
        r_pt = next(x for x in rows if x["workload"] == label and x["mode_id"] == MODE_OCC_PATH_TAINT)
        r_auto = next(x for x in rows if x["workload"] == label and x["mode_id"] == MODE_AUTO)
        print(
            f"  {label:30s} | ser={r_ser['median_us']:8.1f}us | "
            f"v86={r_v86['speedup_vs_serial']:6.3f}x | "
            f"pt={r_pt['speedup_vs_serial']:6.3f}x (ooo={r_pt['ooo_commits']:4d}, bar={r_pt['tainted_barriers_hit']:2d}) | "
            f"auto={r_auto['speedup_vs_serial']:6.3f}x (p_v86={r_auto['p_vs_v86']:.4f}, "
            f"gate={r_auto['used_direct_serial_gate']}, blind={r_auto['used_blind_fastpath']}, "
            f"st86={r_auto['static_taint_v86']}->st87={r_auto['static_taint_refined']})"
        )

    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_csv} ({len(rows)} rows)")
    return rows


# ---------------------------------------------------------------------------
# Equal-budget 4-way CVaR vs. Geomean Policy Search (Train vs. Held-Out Test)
# ---------------------------------------------------------------------------

SEARCH_SPACE: Dict[str, List[int]] = {
    "init_window": [32, 64, 128, 256],
    "serial_fallback_thresh": [0, 8, 12, 24],
    "indep_init_window": [128, 256, 512, 1024],
    "indep_shrink_permille": [250, 400, 600],
    "direct_serial_mem_thresh": [0, 32, 64, 128],
    "enable_path_taint": [0, 1],
    "enable_blind_fastpath": [0, 1],
}


def build_train_test_suites(
    batch_size: int = 1024,
) -> Tuple[List[Tuple[str, WorkloadSpec]], List[Tuple[str, WorkloadSpec]]]:
    train = [
        ("tr_kv_untainted_256", build_kv_untainted(256, batch_size, 901)),
        ("tr_kv_post_load_512", build_kv_post_load_compute_branch(512, batch_size, 902)),
        ("tr_kv_tainted_mem_512", build_kv_tainted_mem_branch(512, batch_size, 903)),
        ("tr_cycle3_512", build_cycle3_untainted(512, batch_size, 904)),
    ]
    test = [
        ("te_kv_hot64", build_kv_untainted(64, batch_size, 911)),
        ("te_cold_tainted_512", build_kv_cold_tainted_mixed(512, batch_size, 912)),
        ("te_cas_128", build_cas_lockfree_claim(128, batch_size, 913)),
        ("te_watermark_32", build_atomic_min_max_watermark(32, batch_size, 914)),
    ]
    return train, test


def eval_policy_on_suite(
    pol: PolicyV87,
    suite: Sequence[Tuple[str, WorkloadSpec]],
    serial_baselines: Dict[str, float],
    reps: int,
    lib,
) -> Tuple[float, float, Dict[str, float]]:
    ratios: Dict[str, float] = {}
    for label, wl in suite:
        t_list = [
            float(run_workload_v87(wl, mode=MODE_AUTO, policy=pol, lib=lib).total_us)
            for _ in range(reps)
        ]
        med = statistics.median(t_list)
        ratios[label] = serial_baselines[label] / med if med > 0 else 0.0
    gm = geomean(list(ratios.values()))
    worst = min(ratios.values())
    return gm, worst, ratios


def policy_key(pol: PolicyV87) -> Tuple[int, ...]:
    return tuple(getattr(pol, k) for k in SEARCH_SPACE)


def score_geomean(gm: float, worst: float) -> float:
    return gm


def score_cvar_minimax(gm: float, worst: float) -> float:
    """Distribution-robust CVaR-minimax objective: penalizes tail regressions strongly."""
    penalty = 0.0 if worst >= 0.98 else 2.0 * (0.98 - worst)
    return 0.5 * gm + 0.5 * worst - penalty


def run_policy_search_comparison(
    batch_size: int = 1024,
    reps: int = 5,
    budget: int = 16,
    out_csv: Path = HERE / "search-compare-v87.csv",
) -> List[Dict[str, object]]:
    lib = build_and_load_lib_v87(("-march=native",), tag="native")
    train_suite, test_suite = build_train_test_suites(batch_size=batch_size)
    default_pol = PolicyV87()

    # Measure stable serial baselines for Train and Held-Out Test
    serial_train: Dict[str, float] = {}
    for label, wl in train_suite:
        _ = run_workload_v87(wl, mode=MODE_SCALAR_SERIAL, policy=default_pol, lib=lib)
        serial_train[label] = statistics.median(
            float(run_workload_v87(wl, mode=MODE_SCALAR_SERIAL, policy=default_pol, lib=lib).total_us)
            for _ in range(reps + 2)
        )
    serial_test: Dict[str, float] = {}
    for label, wl in test_suite:
        _ = run_workload_v87(wl, mode=MODE_SCALAR_SERIAL, policy=default_pol, lib=lib)
        serial_test[label] = statistics.median(
            float(run_workload_v87(wl, mode=MODE_SCALAR_SERIAL, policy=default_pol, lib=lib).total_us)
            for _ in range(reps + 2)
        )

    eval_cache: Dict[Tuple[int, ...], Tuple[float, float, Dict[str, float]]] = {}

    def eval_train(pol: PolicyV87) -> Tuple[float, float, Dict[str, float]]:
        k = policy_key(pol)
        if k not in eval_cache:
            eval_cache[k] = eval_policy_on_suite(pol, train_suite, serial_train, reps, lib)
        return eval_cache[k]

    def random_sample(rng: random.Random) -> PolicyV87:
        kw = {k: rng.choice(vals) for k, vals in SEARCH_SPACE.items()}
        return replace(default_pol, **kw)

    def run_random(seed: int, score_fn: Callable[[float, float], float]) -> Tuple[PolicyV87, int]:
        rng = random.Random(seed)
        best_pol = default_pol
        gm, worst, _ = eval_train(best_pol)
        best_score = score_fn(gm, worst)
        evals = 1
        while evals < budget:
            cand = random_sample(rng)
            cgm, cworst, _ = eval_train(cand)
            sc = score_fn(cgm, cworst)
            evals += 1
            if sc > best_score:
                best_score = sc
                best_pol = cand
        return best_pol, evals

    def run_coord(seed: int, score_fn: Callable[[float, float], float]) -> Tuple[PolicyV87, int]:
        rng = random.Random(seed)
        best_pol = default_pol
        gm, worst, _ = eval_train(best_pol)
        best_score = score_fn(gm, worst)
        evals = 1
        keys = list(SEARCH_SPACE.keys())
        rng.shuffle(keys)
        for k in keys:
            if evals >= budget:
                break
            cur_val = getattr(best_pol, k)
            for v in SEARCH_SPACE[k]:
                if v == cur_val:
                    continue
                if evals >= budget:
                    break
                cand = replace(best_pol, **{k: v})
                cgm, cworst, _ = eval_train(cand)
                sc = score_fn(cgm, cworst)
                evals += 1
                if sc > best_score:
                    best_score = sc
                    best_pol = cand
                    cur_val = v
        return best_pol, evals

    def run_evo(seed: int, score_fn: Callable[[float, float], float]) -> Tuple[PolicyV87, int]:
        rng = random.Random(seed)
        pop: List[Tuple[float, PolicyV87]] = []
        gm0, w0, _ = eval_train(default_pol)
        pop.append((score_fn(gm0, w0), default_pol))
        evals = 1
        # Initial diverse population (4 individuals)
        while len(pop) < 4 and evals < budget:
            cand = random_sample(rng)
            cgm, cw, _ = eval_train(cand)
            pop.append((score_fn(cgm, cw), cand))
            evals += 1
        keys = list(SEARCH_SPACE.keys())
        while evals < budget:
            pop.sort(key=lambda x: x[0], reverse=True)
            parent = pop[0][1] if rng.random() < 0.7 else pop[1][1]
            # Mutate 1 or 2 knobs
            n_mut = 1 if rng.random() < 0.65 else 2
            mut_keys = rng.sample(keys, n_mut)
            kw = {mk: rng.choice(SEARCH_SPACE[mk]) for mk in mut_keys}
            cand = replace(parent, **kw)
            cgm, cw, _ = eval_train(cand)
            pop.append((score_fn(cgm, cw), cand))
            evals += 1
        pop.sort(key=lambda x: x[0], reverse=True)
        return pop[0][1], evals

    methods = [
        ("v87_auto_default", "default", lambda: (default_pol, 1)),
        ("random_geomean_b16", "geomean", lambda: run_random(8701, score_geomean)),
        ("coord_geomean_b16", "geomean", lambda: run_coord(8702, score_geomean)),
        ("evo_cvar_b16", "cvar_minimax", lambda: run_evo(8703, score_cvar_minimax)),
        ("coord_cvar_b16", "cvar_minimax", lambda: run_coord(8704, score_cvar_minimax)),
    ]

    print(f"\n=== v8.7 Equal-Budget Policy Search (budget={budget}, B={batch_size}, reps={reps}) ===")
    rows: List[Dict[str, object]] = []
    for name, obj, fn in methods:
        best_pol, evals_used = fn()
        tr_gm, tr_worst, tr_ratios = eval_policy_on_suite(best_pol, train_suite, serial_train, reps, lib)
        te_gm, te_worst, te_ratios = eval_policy_on_suite(best_pol, test_suite, serial_test, reps, lib)
        row = {
            "method": name,
            "objective": obj,
            "budget_used": evals_used,
            "train_geomean": round(tr_gm, 4),
            "train_worst_ratio": round(tr_worst, 4),
            "test_geomean": round(te_gm, 4),
            "test_worst_ratio": round(te_worst, 4),
            "init_window": best_pol.init_window,
            "serial_fallback_thresh": best_pol.serial_fallback_thresh,
            "indep_init_window": best_pol.indep_init_window,
            "indep_shrink_permille": best_pol.indep_shrink_permille,
            "direct_serial_mem_thresh": best_pol.direct_serial_mem_thresh,
            "enable_path_taint": best_pol.enable_path_taint,
            "enable_blind_fastpath": best_pol.enable_blind_fastpath,
            "te_kv_hot64": round(te_ratios["te_kv_hot64"], 4),
            "te_cold_tainted_512": round(te_ratios["te_cold_tainted_512"], 4),
            "te_cas_128": round(te_ratios["te_cas_128"], 4),
            "te_watermark_32": round(te_ratios["te_watermark_32"], 4),
        }
        rows.append(row)
        print(
            f"  {name:20s} | tr_gm={tr_gm:6.3f}x tr_min={tr_worst:6.3f}x | "
            f"te_gm={te_gm:6.3f}x te_min={te_worst:6.3f}x | "
            f"hot64={te_ratios['te_kv_hot64']:5.3f}x cold={te_ratios['te_cold_tainted_512']:5.3f}x "
            f"cas={te_ratios['te_cas_128']:5.3f}x wm={te_ratios['te_watermark_32']:5.3f}x | "
            f"gate={best_pol.direct_serial_mem_thresh} fb={best_pol.serial_fallback_thresh} "
            f"pt={best_pol.enable_path_taint}"
        )

    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {out_csv} ({len(rows)} rows)")
    return rows


def run_all_v87(batch_size: int = 1024, reps: int = 15, search_budget: int = 16) -> None:
    run_crossover_benchmark(batch_size=batch_size, reps=reps)
    run_policy_search_comparison(batch_size=batch_size, reps=5, budget=search_budget)


if __name__ == "__main__":
    run_all_v87()
