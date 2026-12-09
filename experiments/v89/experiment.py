"""v8.9 GNO-SCC-ADAPTIVE-DISPATCH-IR ablation, boundary, and 3-way policy search harness."""

from __future__ import annotations

import csv
import math
import random
import statistics
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from experiments.v87.experiment import (
    _build_calibration_cases,
    build_dyncfg_os_program,
    build_short_barrier_heavy_program,
)
from experiments.v87.runtime import SegmentSpecV87
from experiments.v88.experiment import _build_uniform_only_program

from .runtime import (
    CostPolicyV89,
    MODE_DIRECT_DIV,
    MODE_SCC_BUCKET_ADAPT,
    MODE_SCC_DYADIC_ADAPT,
    MODE_SIMT_PRED,
    MODE_V87_CACHED,
    MODE_V88_FULL,
    MODE_V89_AMP_ONLY,
    MODE_V89_FULL,
    MODE_V89_GATE_ONLY,
    run_multi_epoch_v89,
)


def measure_modes_paired_v89(
    segments: Sequence[SegmentSpecV87],
    batch_size: int,
    n_epochs: int,
    modes: Sequence[int],
    reps: int = 9,
    tx_abort_every: int = 10,
    seed: int = 42,
    policy: CostPolicyV89 | None = None,
) -> Dict[int, Dict[str, object]]:
    timings: Dict[int, List[float]] = {m: [] for m in modes}
    compile_ts: Dict[int, List[float]] = {m: [] for m in modes}
    exec_ts: Dict[int, List[float]] = {m: [] for m in modes}
    last_res: Dict[int, Dict[str, object]] = {}

    for m in modes:
        last_res[m] = run_multi_epoch_v89(segments, batch_size, n_epochs, m, tx_abort_every, seed, policy)

    for rep in range(reps):
        order = list(modes) if (rep % 2 == 0) else list(reversed(modes))
        for m in order:
            r = run_multi_epoch_v89(segments, batch_size, n_epochs, m, tx_abort_every, seed, policy)
            timings[m].append(float(r["total_us"]))
            compile_ts[m].append(float(r["compile_us"]))
            exec_ts[m].append(float(r["exec_us"]))
            last_res[m] = r

    ref_hash = int(last_res[modes[0]]["state_xor_64"])
    for m in modes[1:]:
        if int(last_res[m]["state_xor_64"]) != ref_hash:
            raise AssertionError(f"State hash mismatch between mode {modes[0]} and {m}")

    out: Dict[int, Dict[str, object]] = {}
    for m in modes:
        med_total = statistics.median(timings[m])
        med_comp = statistics.median(compile_ts[m])
        med_exec = statistics.median(exec_ts[m])
        r = dict(last_res[m])
        r["total_us"] = med_total
        r["compile_us"] = med_comp
        r["exec_us"] = med_exec
        r["g_eff_ops_per_sec"] = (float(r["sum_eff_ops"]) / (med_total * 1e3)) if med_total > 0 else 0.0
        out[m] = r
    return out


def run_ablation_benchmarks_v89(
    batch_size: int = 1024,
    reps: int = 9,
    policy: CostPolicyV89 | None = None,
) -> List[Dict[str, object]]:
    pol = policy or CostPolicyV89()
    modes = [MODE_V87_CACHED, MODE_V88_FULL, MODE_V89_AMP_ONLY, MODE_V89_GATE_ONLY, MODE_V89_FULL]
    scenarios = [
        ("pipelines_dyncfg_e16", build_dyncfg_os_program("pipelines_4x_8to8_d63", False, 101), 16),
        ("wcc_dyncfg_e16", build_dyncfg_os_program("wcc_8x8_d63", False, 102), 16),
        ("fanout_dyncfg_e16", build_dyncfg_os_program("fanout_1x8_to_7x8_d63", False, 103), 16),
        ("chain_dyncfg_e16", build_dyncfg_os_program("chain_8x8_d63", False, 104), 16),
        ("mono_dyncfg_e16", build_dyncfg_os_program("mono_1x63_d63", False, 105), 16),
        ("branch_skip_dyncfg_e16", build_dyncfg_os_program("pipelines_4x_8to8_d63", True, 106), 16),
        ("mono_short_barrier_heavy_e16", build_short_barrier_heavy_program(batch_size, seed=303), 16),
        ("pipelines_uniform_only_e16", _build_uniform_only_program("pipelines_4x_8to8_d63", 901), 16),
        ("pipelines_dyncfg_e1_cold", build_dyncfg_os_program("pipelines_4x_8to8_d63", False, 101), 1),
        ("pipelines_dyncfg_e2_warmup", build_dyncfg_os_program("pipelines_4x_8to8_d63", False, 101), 2),
    ]

    rows: List[Dict[str, object]] = []
    for name, segs, n_ep in scenarios:
        res = measure_modes_paired_v89(segs, batch_size, n_ep, modes, reps=reps, tx_abort_every=10, seed=42, policy=pol)
        t87 = float(res[MODE_V87_CACHED]["total_us"])
        t88 = float(res[MODE_V88_FULL]["total_us"])
        tamp = float(res[MODE_V89_AMP_ONLY]["total_us"])
        tgate = float(res[MODE_V89_GATE_ONLY]["total_us"])
        t89 = float(res[MODE_V89_FULL]["total_us"])
        r87 = res[MODE_V87_CACHED]
        r88 = res[MODE_V88_FULL]
        r89 = res[MODE_V89_FULL]
        rows.append({
            "program": name,
            "epochs": n_ep,
            "rho": round(float(r89["gather_amp_milli"]) / 1000.0, 2),
            "v87_us": round(t87, 2),
            "v88_us": round(t88, 2),
            "v89_amp_us": round(tamp, 2),
            "v89_gate_us": round(tgate, 2),
            "v89_full_us": round(t89, 2),
            "v89_vs_v87": round(t87 / t89, 3),
            "v89_vs_v88": round(t88 / t89, 3),
            "amp_vs_v88": round(t88 / tamp, 3),
            "gate_vs_v88": round(t88 / tgate, 3),
            "fused_staged": f"{r89['n_apply_fused']}/{r89['n_apply_staged']}",
            "bcache_allocs_88_89": f"{r88['bucket_cache_allocs']}->{r89['bucket_cache_allocs']}",
            "bmuls_87_88_89": f"{r87['bucket_muls_executed']}->{r88['bucket_muls_executed']}->{r89['bucket_muls_executed']}",
            "hits_89": int(r89["bucket_mat_hits"]),
            "v89_full_gops": round(float(r89["g_eff_ops_per_sec"]), 2),
        })
    return rows


def _eval_policy_v89(
    cases: Sequence[Dict[str, object]],
    oracle_table: Dict[str, Dict[int, float]],
    batch_size: int,
    reps: int,
    mode: int,
    policy: CostPolicyV89,
) -> Dict[str, float]:
    ratios_direct = []
    ratios_oracle = []
    no_regress = 0
    near_oracle = 0
    for c in cases:
        name = str(c["name"])
        segs = c["segments"]
        n_ep = int(c["n_epochs"])
        ts = []
        for _ in range(reps):
            r = run_multi_epoch_v89(segs, batch_size, n_ep, mode, 10, 42, policy)
            ts.append(float(r["total_us"]))
        t_pol = statistics.median(ts)
        t_dir = oracle_table[name][MODE_DIRECT_DIV]
        t_best = min(oracle_table[name].values())
        sp_dir = t_dir / t_pol if t_pol > 0 else 1.0
        rat_or = t_best / t_pol if t_pol > 0 else 1.0
        ratios_direct.append(sp_dir)
        ratios_oracle.append(rat_or)
        if sp_dir >= 0.95:
            no_regress += 1
        if rat_or >= 0.90:
            near_oracle += 1

    gmean_dir = math.exp(sum(math.log(max(x, 1e-9)) for x in ratios_direct) / len(ratios_direct))
    gmean_or = math.exp(sum(math.log(max(x, 1e-9)) for x in ratios_oracle) / len(ratios_oracle))
    return {
        "n_cases": len(cases),
        "no_regress": no_regress,
        "near_oracle": near_oracle,
        "gmean_vs_direct": gmean_dir,
        "worst_vs_direct": min(ratios_direct),
        "gmean_vs_oracle": gmean_or,
        "worst_vs_oracle": min(ratios_oracle),
        "score": gmean_or - 0.15 * max(0.0, 0.95 - min(ratios_direct)),
    }


def run_search_comparison_v89(
    batch_size: int = 1024,
    cal_reps: int = 5,
    budget: int = 24,
    seed: int = 2029,
) -> List[Dict[str, object]]:
    train_cases, test_cases = _build_calibration_cases(batch_size)
    tier_modes = [MODE_DIRECT_DIV, MODE_SIMT_PRED, MODE_SCC_DYADIC_ADAPT, MODE_SCC_BUCKET_ADAPT]
    default_pol = CostPolicyV89()

    train_oracle: Dict[str, Dict[int, float]] = {}
    for c in train_cases:
        res = measure_modes_paired_v89(c["segments"], batch_size, int(c["n_epochs"]), tier_modes, reps=cal_reps, policy=default_pol)
        train_oracle[str(c["name"])] = {m: float(res[m]["total_us"]) for m in tier_modes}

    test_oracle: Dict[str, Dict[int, float]] = {}
    for c in test_cases:
        res = measure_modes_paired_v89(c["segments"], batch_size, int(c["n_epochs"]), tier_modes, reps=cal_reps, policy=default_pol)
        test_oracle[str(c["name"])] = {m: float(res[m]["total_us"]) for m in tier_modes}

    grid_simt = [125, 160, 220]
    grid_sq = [450, 600, 800]
    grid_app = [160, 200, 260]
    grid_gath = [120, 160, 200]
    grid_u = [32, 48]
    grid_amp = [1500, 2200, 2500, 3500, 6000]

    eval_cache: Dict[Tuple[int, int, int, int, int, int], Dict[str, float]] = {}

    def eval_train(pol: CostPolicyV89) -> Dict[str, float]:
        k = pol.as_tuple()
        if k not in eval_cache:
            eval_cache[k] = _eval_policy_v89(train_cases, train_oracle, batch_size, cal_reps, MODE_V89_FULL, pol)
        return eval_cache[k]

    # 1. Random Search
    rng = random.Random(seed)
    rand_best = default_pol
    rand_best_m = eval_train(rand_best)
    for _ in range(budget - 1):
        cand = CostPolicyV89(
            rng.choice(grid_simt), rng.choice(grid_sq), rng.choice(grid_app),
            rng.choice(grid_gath), rng.choice(grid_u), rng.choice(grid_amp),
        )
        m = eval_train(cand)
        if m["score"] > rand_best_m["score"] + 1e-4:
            rand_best, rand_best_m = cand, m

    # 2. Coordinate Ascent
    ca_best = default_pol
    ca_best_m = eval_train(ca_best)
    ca_evals = 1
    dims = [
        ("max_gather_amp_milli", grid_amp),
        ("w_simt_milli", grid_simt),
        ("w_sq_milli", grid_sq),
        ("w_apply_milli", grid_app),
        ("w_gather_milli", grid_gath),
        ("max_bucket_u", grid_u),
    ]
    for field, vals in dims:
        for v in vals:
            if ca_evals >= budget:
                break
            d = dict(
                w_simt_milli=ca_best.w_simt_milli,
                w_sq_milli=ca_best.w_sq_milli,
                w_apply_milli=ca_best.w_apply_milli,
                w_gather_milli=ca_best.w_gather_milli,
                max_bucket_u=ca_best.max_bucket_u,
                max_gather_amp_milli=ca_best.max_gather_amp_milli,
            )
            if d[field] == v:
                continue
            d[field] = v
            cand = CostPolicyV89(**d)
            ca_evals += 1
            m = eval_train(cand)
            if m["score"] > ca_best_m["score"] + 1e-4:
                ca_best, ca_best_m = cand, m

    # 3. (mu+lambda) EA
    rng_ea = random.Random(seed + 77)
    pop: List[Tuple[float, CostPolicyV89]] = [(eval_train(default_pol)["score"], default_pol)]
    ea_evals = 1
    while ea_evals < min(6, budget):
        cand = CostPolicyV89(
            rng_ea.choice(grid_simt), rng_ea.choice(grid_sq), rng_ea.choice(grid_app),
            rng_ea.choice(grid_gath), rng_ea.choice(grid_u), rng_ea.choice(grid_amp),
        )
        pop.append((eval_train(cand)["score"], cand))
        ea_evals += 1
    while ea_evals < budget:
        pop.sort(key=lambda x: x[0], reverse=True)
        parents = [p for _, p in pop[:3]]
        p1 = rng_ea.choice(parents)
        d = dict(
            w_simt_milli=p1.w_simt_milli,
            w_sq_milli=p1.w_sq_milli,
            w_apply_milli=p1.w_apply_milli,
            w_gather_milli=p1.w_gather_milli,
            max_bucket_u=p1.max_bucket_u,
            max_gather_amp_milli=p1.max_gather_amp_milli,
        )
        mut_field, mut_grid = rng_ea.choice(dims)
        d[mut_field] = rng_ea.choice(mut_grid)
        cand = CostPolicyV89(**d)
        pop.append((eval_train(cand)["score"], cand))
        ea_evals += 1
    pop.sort(key=lambda x: x[0], reverse=True)
    ea_best = pop[0][1]

    rows: List[Dict[str, object]] = []
    entries = [
        ("v87_cached_baseline", 0, MODE_V87_CACHED, default_pol),
        ("v88_full_baseline", 0, MODE_V88_FULL, default_pol),
        ("v89_amp_only", 0, MODE_V89_AMP_ONLY, default_pol),
        ("v89_gate_only", 0, MODE_V89_GATE_ONLY, default_pol),
        ("v89_full_default", 1, MODE_V89_FULL, default_pol),
        ("random_search_b24", budget, MODE_V89_FULL, rand_best),
        ("coord_ascent_b24", budget, MODE_V89_FULL, ca_best),
        ("evo_search_b24", budget, MODE_V89_FULL, ea_best),
    ]
    for label, b_used, mode, pol in entries:
        tr = _eval_policy_v89(train_cases, train_oracle, batch_size, cal_reps, mode, pol)
        te = _eval_policy_v89(test_cases, test_oracle, batch_size, cal_reps, mode, pol)
        for split_name, met in [("train", tr), ("held_out_test", te)]:
            rows.append({
                "method": label,
                "split": split_name,
                "budget": b_used,
                "policy": str(pol.as_tuple()),
                "n_cases": int(met["n_cases"]),
                "no_regress": int(met["no_regress"]),
                "near_oracle": int(met["near_oracle"]),
                "gmean_vs_direct": round(float(met["gmean_vs_direct"]), 3),
                "worst_vs_direct": round(float(met["worst_vs_direct"]), 3),
                "gmean_vs_oracle": round(float(met["gmean_vs_oracle"]), 3),
                "worst_vs_oracle": round(float(met["worst_vs_oracle"]), 3),
            })
    return rows


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
