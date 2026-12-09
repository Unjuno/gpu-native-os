"""Equal-budget 3-way search comparison + 4-tier divergent & mixed-IR benchmarks for v8.6 GNO-SCC-HYBRID4-IR."""

from __future__ import annotations

import csv
import math
import pathlib
import random
import statistics
from typing import Dict, List, Sequence, Tuple

from experiments.v85.runtime import (
    build_chain_dag,
    build_fanout_dag,
    build_monolithic_scc,
    build_pipelines_dag,
    build_tree_dag,
    build_wcc_blocks,
    gen_trip_counts,
)
from experiments.v86.runtime import (
    GnoV86CostModel,
    GnoV86Runtime,
    MODE_AUTO3_V85,
    MODE_AUTO4,
    MODE_DIRECT_DIV,
    MODE_MONO_DYADIC,
    MODE_NAMES,
    MODE_SCC_BUCKET,
    MODE_SCC_DYADIC,
    MODE_SIMT_PRED,
    build_mixed_os_program,
)


def _median(vals: Sequence[float]) -> float:
    return float(statistics.median(vals))


def _gmean(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def run_paired_single(
    rt: GnoV86Runtime,
    body,
    trips,
    modes: Sequence[int],
    reps: int = 15,
    tx_abort_every: int = 10,
    seed: int = 42,
    cost_model: GnoV86CostModel | None = None,
) -> Dict[int, dict]:
    ref_xor = None
    for m in modes:
        r = rt.run_divergent_bench(
            body, trips, mode=m, tx_abort_every=tx_abort_every, seed=seed, cost_model=cost_model
        )
        if ref_xor is None:
            ref_xor = r.state_xor_64
        elif r.state_xor_64 != ref_xor:
            raise AssertionError(f"Mismatch warmup mode={m}")

    samples: Dict[int, List[Tuple[float, float, float, float]]] = {m: [] for m in modes}
    last_meta = {}
    for rep in range(reps):
        order = modes if (rep % 2 == 0) else list(reversed(modes))
        for m in order:
            r = rt.run_divergent_bench(
                body, trips, mode=m, tx_abort_every=tx_abort_every, seed=seed, cost_model=cost_model
            )
            if r.state_xor_64 != ref_xor:
                raise AssertionError(f"Mismatch rep={rep} mode={m}")
            samples[m].append((r.total_us, r.compile_us, r.exec_us, r.g_eff_ops_per_sec))
            last_meta[m] = r

    out = {}
    for m in modes:
        r = last_meta[m]
        out[m] = {
            "mode_selected": int(r.mode_selected),
            "mode_selected_name": MODE_NAMES[int(r.mode_selected)],
            "total_us": _median([x[0] for x in samples[m]]),
            "compile_us": _median([x[1] for x in samples[m]]),
            "exec_us": _median([x[2] for x in samples[m]]),
            "g_eff_ops_per_sec": _median([x[3] for x in samples[m]]),
            "state_xor_64": f"0x{int(r.state_xor_64):016x}",
            "avx512_active": int(r.avx512_active),
        }
    return out


def run_paired_mixed(
    rt: GnoV86Runtime,
    segs,
    batch_size: int,
    modes: Sequence[int],
    reps: int = 15,
    tx_abort_every: int = 10,
    seed: int = 42,
    cost_model: GnoV86CostModel | None = None,
) -> Dict[int, dict]:
    ref_xor = None
    for m in modes:
        r = rt.run_mixed_program(
            segs, batch_size=batch_size, mode=m, tx_abort_every=tx_abort_every, seed=seed, cost_model=cost_model
        )
        if ref_xor is None:
            ref_xor = r.state_xor_64
        elif r.state_xor_64 != ref_xor:
            raise AssertionError(f"Mixed mismatch warmup mode={m}")

    samples: Dict[int, List[Tuple[float, float, float, float]]] = {m: [] for m in modes}
    last_meta = {}
    for rep in range(reps):
        order = modes if (rep % 2 == 0) else list(reversed(modes))
        for m in order:
            r = rt.run_mixed_program(
                segs, batch_size=batch_size, mode=m, tx_abort_every=tx_abort_every, seed=seed, cost_model=cost_model
            )
            if r.state_xor_64 != ref_xor:
                raise AssertionError(f"Mixed mismatch rep={rep} mode={m}")
            samples[m].append((r.total_us, r.compile_us, r.exec_us, r.g_eff_ops_per_sec))
            last_meta[m] = r

    out = {}
    for m in modes:
        r = last_meta[m]
        out[m] = {
            "n_segments": int(r.n_segments),
            "n_linear_segments": int(r.n_linear_segments),
            "n_tier_direct": int(r.n_tier_direct),
            "n_tier_simt": int(r.n_tier_simt),
            "n_tier_dyadic": int(r.n_tier_dyadic),
            "n_tier_bucket": int(r.n_tier_bucket),
            "total_us": _median([x[0] for x in samples[m]]),
            "compile_us": _median([x[1] for x in samples[m]]),
            "exec_us": _median([x[2] for x in samples[m]]),
            "g_eff_ops_per_sec": _median([x[3] for x in samples[m]]),
            "state_xor_64": f"0x{int(r.state_xor_64):016x}",
            "avx512_active": int(r.avx512_active),
        }
    return out


# ---------------------------------------------------------------------------
# Equal-budget 3-way search comparison: Random vs Coordinate Ascent vs (mu+lambda) EA
# ---------------------------------------------------------------------------

PARAM_DOMAINS = {
    "w_simt_milli": [50, 80, 125, 180, 250, 400],
    "w_sq_milli": [300, 450, 600, 900, 1200, 1800],
    "w_apply_milli": [100, 150, 200, 300, 450, 650],
    "w_gather_milli": [150, 250, 400, 600, 900],
    "max_bucket_u": [8, 16, 24, 32, 48],
}


def run_search_comparison(
    rt: GnoV86Runtime,
    out_csv: pathlib.Path,
    reps: int = 7,
    batch_size: int = 1024,
    budget: int = 24,
) -> GnoV86CostModel:
    """Compare Random Search, Coordinate Ascent, and (mu+lambda) EA at equal Train budget,
    then evaluate frozen winners on independent Held-Out Test split.
    """
    train_topos = [
        ("fanout_1x8_to_7x8_d63", build_fanout_dag(7, 8, seed=101, scramble_seed=11)),
        ("chain_8x8_d63", build_chain_dag(8, 8, seed=102, scramble_seed=12)),
        ("wcc_8x8_d63", build_wcc_blocks(8, 8, seed=105, scramble_seed=13)),
        ("mono_1x63_d63", build_monolithic_scc(63, seed=106, scramble_seed=14)),
    ]
    train_dists = [
        "tiny_t0_3",
        "prio4_highpop",
        "bimodal_2_1023",
        "heavy_tail_5pct",
        "zipf_1_1024",
        "uniform_1_1023",
    ]
    test_topos = [
        ("pipelines_4x_8to8_d63", build_pipelines_dag(4, 8, seed=103, scramble_seed=21)),
        ("tree_2_2_4_d63", build_tree_dag(seed=104, scramble_seed=22)),
        ("fanout_1x4_to_5x4_d24", build_fanout_dag(5, 4, seed=201, scramble_seed=23)),
        ("mono_1x32_d32", build_monolithic_scc(32, seed=206, scramble_seed=24)),
    ]
    test_dists = [
        "tiny_t0_3",
        "prio8_highpop",
        "uniform_0_63",
        "sparse_zero_50pct",
        "high_t_4095",
    ]

    tiers = (MODE_DIRECT_DIV, MODE_SIMT_PRED, MODE_SCC_DYADIC, MODE_SCC_BUCKET)

    def measure_split(topos, dists, seed_base: int) -> List[dict]:
        cases = []
        idx = 0
        for tname, body in topos:
            for dname in dists:
                trips = gen_trip_counts(dname, batch_size=batch_size, seed=seed_base + idx)
                res = run_paired_single(
                    rt, body, trips, modes=tiers, reps=reps, tx_abort_every=10, seed=seed_base + idx
                )
                best_m = min(tiers, key=lambda m: res[m]["total_us"])
                cases.append(
                    {
                        "topology": tname,
                        "dist": dname,
                        "body": body,
                        "trips": trips,
                        "seed": seed_base + idx,
                        "direct_us": res[MODE_DIRECT_DIV]["total_us"],
                        "best_us": res[best_m]["total_us"],
                        "best_mode": best_m,
                        "res": res,
                    }
                )
                idx += 1
        return cases

    train_cases = measure_split(train_topos, train_dists, seed_base=6100)
    test_cases = measure_split(test_topos, test_dists, seed_base=6200)

    def eval_policy(cm: GnoV86CostModel, mode: int, cases: Sequence[dict]) -> dict:
        sp_dir_list = []
        sp_ora_list = []
        no_reg = 0
        near_ora = 0
        for c in cases:
            r = rt.run_divergent_bench(
                c["body"], c["trips"], mode=mode, tx_abort_every=10, seed=c["seed"], cost_model=cm
            )
            sel = int(r.mode_selected)
            sel_us = c["res"][sel]["total_us"]
            sp_d = c["direct_us"] / sel_us
            sp_o = c["best_us"] / sel_us
            sp_dir_list.append(sp_d)
            sp_ora_list.append(sp_o)
            if sp_d >= 0.95:
                no_reg += 1
            if sel == c["best_mode"] or sp_o >= 0.95:
                near_ora += 1
        return {
            "n_cases": len(cases),
            "no_regress_ge_095": no_reg,
            "near_oracle_ge_095": near_ora,
            "gmean_vs_direct": _gmean(sp_dir_list),
            "worst_vs_direct": min(sp_dir_list),
            "gmean_vs_oracle": _gmean(sp_ora_list),
            "worst_vs_oracle": min(sp_ora_list),
        }

    def score_of(m: dict) -> Tuple[int, float, float]:
        return (m["no_regress_ge_095"], m["gmean_vs_oracle"], m["worst_vs_oracle"])

    # Cache evaluations on Train so budget counts distinct policy evaluations cleanly
    def make_cm(d: dict) -> GnoV86CostModel:
        return GnoV86CostModel(
            w_simt_milli=d["w_simt_milli"],
            w_sq_milli=d["w_sq_milli"],
            w_apply_milli=d["w_apply_milli"],
            w_gather_milli=d["w_gather_milli"],
            max_bucket_u=d["max_bucket_u"],
        )

    def rand_cm(rng: random.Random) -> GnoV86CostModel:
        return make_cm({k: rng.choice(v) for k, v in PARAM_DOMAINS.items()})

    # 1. Random Search (budget = 24)
    rng_rand = random.Random(8601)
    best_rand_cm = GnoV86CostModel()
    best_rand_m = eval_policy(best_rand_cm, MODE_AUTO4, train_cases)
    for _ in range(budget - 1):
        cand = rand_cm(rng_rand)
        m = eval_policy(cand, MODE_AUTO4, train_cases)
        if score_of(m) > score_of(best_rand_m):
            best_rand_cm, best_rand_m = cand, m

    # 2. Coordinate Ascent (budget = 24)
    cur_cm = GnoV86CostModel()
    cur_m = eval_policy(cur_cm, MODE_AUTO4, train_cases)
    evals_used = 1
    keys = list(PARAM_DOMAINS.keys())
    while evals_used < budget:
        improved = False
        for k in keys:
            if evals_used >= budget:
                break
            cur_val = getattr(cur_cm, k)
            dom = PARAM_DOMAINS[k]
            idx_v = dom.index(cur_val)
            for delta in (-1, 1):
                ni = idx_v + delta
                if 0 <= ni < len(dom) and evals_used < budget:
                    d = {kk: getattr(cur_cm, kk) for kk in keys}
                    d[k] = dom[ni]
                    cand = make_cm(d)
                    m = eval_policy(cand, MODE_AUTO4, train_cases)
                    evals_used += 1
                    if score_of(m) > score_of(cur_m):
                        cur_cm, cur_m = cand, m
                        improved = True
        if not improved:
            # Fill remaining budget with wider jumps along coordinates
            rng_ca = random.Random(8602 + evals_used)
            cand = rand_cm(rng_ca)
            m = eval_policy(cand, MODE_AUTO4, train_cases)
            evals_used += 1
            if score_of(m) > score_of(cur_m):
                cur_cm, cur_m = cand, m
    best_ca_cm, best_ca_m = cur_cm, cur_m

    # 3. (mu=4 + lambda=4) Evolutionary Search (4 init + 5 gens * 4 = 24 evals)
    rng_ea = random.Random(8603)
    pop: List[Tuple[Tuple[int, float, float], GnoV86CostModel, dict]] = []
    init_cands = [GnoV86CostModel(), rand_cm(rng_ea), rand_cm(rng_ea), rand_cm(rng_ea)]
    for cand in init_cands:
        m = eval_policy(cand, MODE_AUTO4, train_cases)
        pop.append((score_of(m), cand, m))
    ea_evals = len(init_cands)
    while ea_evals < budget:
        pop.sort(key=lambda x: x[0], reverse=True)
        parents = [x[1] for x in pop[:4]]
        children = []
        for _ in range(min(4, budget - ea_evals)):
            p1, p2 = rng_ea.sample(parents, 2)
            d = {}
            for k in keys:
                val = getattr(p1 if rng_ea.random() < 0.5 else p2, k)
                if rng_ea.random() < 0.35:
                    val = rng_ea.choice(PARAM_DOMAINS[k])
                d[k] = val
            children.append(make_cm(d))
        for cand in children:
            m = eval_policy(cand, MODE_AUTO4, train_cases)
            ea_evals += 1
            pop.append((score_of(m), cand, m))
    pop.sort(key=lambda x: x[0], reverse=True)
    _, best_ea_cm, best_ea_m = pop[0]

    # Collect all methods on Train and Held-Out Test
    v85_cm = GnoV86CostModel(125, 600, 200, 250, 32)
    methods = [
        ("v85_auto3_baseline", MODE_AUTO3_V85, v85_cm, 0),
        ("v86_auto4_default", MODE_AUTO4, GnoV86CostModel(), 1),
        ("random_search_b24", MODE_AUTO4, best_rand_cm, budget),
        ("coord_ascent_b24", MODE_AUTO4, best_ca_cm, budget),
        ("evo_search_b24", MODE_AUTO4, best_ea_cm, budget),
    ]

    rows = []
    overall_best_cm = GnoV86CostModel()
    overall_best_score = (-1, -1.0, -1.0)
    for name, mode, cm, b_used in methods:
        tr = eval_policy(cm, mode, train_cases)
        te = eval_policy(cm, mode, test_cases)
        if mode == MODE_AUTO4 and score_of(tr) > overall_best_score:
            overall_best_score = score_of(tr)
            overall_best_cm = cm
        for split_name, metrics in (("train", tr), ("held_out_test", te)):
            rows.append(
                {
                    "method": name,
                    "split": split_name,
                    "budget": b_used,
                    "w_simt_milli": cm.w_simt_milli,
                    "w_sq_milli": cm.w_sq_milli,
                    "w_apply_milli": cm.w_apply_milli,
                    "w_gather_milli": cm.w_gather_milli,
                    "max_bucket_u": cm.max_bucket_u,
                    **metrics,
                }
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    return overall_best_cm


def run_loops_benchmark(
    rt: GnoV86Runtime,
    out_csv: pathlib.Path,
    cost_model: GnoV86CostModel,
    reps: int = 15,
    batch_size: int = 1024,
) -> List[dict]:
    """Paired AB/BA benchmark comparing AUTO4 vs AUTO3 (v8.5) across key distributions."""
    topos = [
        ("fanout_1x8_to_7x8_d63", build_fanout_dag(7, 8, seed=101, scramble_seed=101)),
        ("chain_8x8_d63", build_chain_dag(8, 8, seed=102, scramble_seed=102)),
        ("pipelines_4x_8to8_d63", build_pipelines_dag(4, 8, seed=103, scramble_seed=103)),
        ("tree_2_2_4_d63", build_tree_dag(seed=104, scramble_seed=104)),
        ("wcc_8x8_d63", build_wcc_blocks(8, 8, seed=105, scramble_seed=105)),
        ("mono_1x63_d63", build_monolithic_scc(63, seed=106, scramble_seed=106)),
    ]
    dists = ["tiny_t0_3", "prio4_highpop", "heavy_tail_5pct", "uniform_1_1023"]
    modes = (MODE_DIRECT_DIV, MODE_SIMT_PRED, MODE_MONO_DYADIC, MODE_AUTO3_V85, MODE_AUTO4)

    rows = []
    idx = 0
    for tname, body in topos:
        for dname in dists:
            trips = gen_trip_counts(dname, batch_size=batch_size, seed=8100 + idx)
            res = run_paired_single(
                rt, body, trips, modes=modes, reps=reps, tx_abort_every=10, seed=8100 + idx, cost_model=cost_model
            )
            d_us = res[MODE_DIRECT_DIV]["total_us"]
            p_us = res[MODE_SIMT_PRED]["total_us"]
            m_us = res[MODE_MONO_DYADIC]["total_us"]
            a3_us = res[MODE_AUTO3_V85]["total_us"]
            a4_us = res[MODE_AUTO4]["total_us"]
            rows.append(
                {
                    "topology": tname,
                    "dist": dname,
                    "batch_size": batch_size,
                    "direct_div_us": round(d_us, 3),
                    "simt_pred_us": round(p_us, 3),
                    "mono_dyadic_us": round(m_us, 3),
                    "auto3_v85_us": round(a3_us, 3),
                    "auto3_selected": res[MODE_AUTO3_V85]["mode_selected_name"],
                    "auto4_us": round(a4_us, 3),
                    "auto4_selected": res[MODE_AUTO4]["mode_selected_name"],
                    "auto4_vs_direct": round(d_us / a4_us, 3),
                    "auto4_vs_auto3": round(a3_us / a4_us, 3),
                    "auto4_vs_mono": round(m_us / a4_us, 3),
                    "auto4_gops": round(res[MODE_AUTO4]["g_eff_ops_per_sec"], 2),
                    "state_xor_64": res[MODE_AUTO4]["state_xor_64"],
                }
            )
            idx += 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return rows


def run_mixed_benchmark(
    rt: GnoV86Runtime,
    out_csv: pathlib.Path,
    cost_model: GnoV86CostModel,
    reps: int = 15,
    batch_size: int = 1024,
) -> List[dict]:
    """Paired AB/BA benchmark on 6 multi-segment mixed linear/non-linear divergent OS programs."""
    prog_names = [
        "fanout_mixed",
        "pipelines_mixed",
        "wcc_mixed",
        "chain_mixed",
        "mono_mixed",
        "mono_short_barrier_heavy",
    ]
    modes = (MODE_DIRECT_DIV, MODE_SIMT_PRED, MODE_MONO_DYADIC, MODE_AUTO3_V85, MODE_AUTO4)
    rows = []
    for idx, pname in enumerate(prog_names):
        segs = build_mixed_os_program(pname, batch_size=batch_size, seed=9000 + idx * 100)
        res = run_paired_mixed(
            rt, segs, batch_size=batch_size, modes=modes, reps=reps, tx_abort_every=10, seed=9500 + idx, cost_model=cost_model
        )
        d_us = res[MODE_DIRECT_DIV]["total_us"]
        p_us = res[MODE_SIMT_PRED]["total_us"]
        m_us = res[MODE_MONO_DYADIC]["total_us"]
        a3_us = res[MODE_AUTO3_V85]["total_us"]
        a4_us = res[MODE_AUTO4]["total_us"]
        r4 = res[MODE_AUTO4]
        rows.append(
            {
                "program": pname,
                "batch_size": batch_size,
                "n_segments": r4["n_segments"],
                "n_linear_segments": r4["n_linear_segments"],
                "direct_div_us": round(d_us, 3),
                "simt_pred_us": round(p_us, 3),
                "mono_dyadic_us": round(m_us, 3),
                "auto3_v85_us": round(a3_us, 3),
                "auto4_us": round(a4_us, 3),
                "auto4_compile_us": round(r4["compile_us"], 3),
                "auto4_tiers_d_s_y_b": f"{r4['n_tier_direct']}/{r4['n_tier_simt']}/{r4['n_tier_dyadic']}/{r4['n_tier_bucket']}",
                "auto4_vs_direct": round(d_us / a4_us, 3),
                "auto4_vs_simt": round(p_us / a4_us, 3),
                "auto4_vs_mono": round(m_us / a4_us, 3),
                "auto4_vs_auto3": round(a3_us / a4_us, 3),
                "auto4_gops": round(r4["g_eff_ops_per_sec"], 2),
                "state_xor_64": r4["state_xor_64"],
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return rows
