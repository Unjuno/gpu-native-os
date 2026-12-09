"""Paired AB/BA benchmark and Train/Held-Out Test 3-tier cost-model calibration for v8.5 GNO-SCC-DYADIC-IR."""

from __future__ import annotations

import csv
import math
import pathlib
import statistics
from typing import Dict, List, Sequence, Tuple

from experiments.v85.runtime import (
    GnoV85CostModel,
    GnoV85Runtime,
    MODE_AUTO,
    MODE_DIRECT_DIV,
    MODE_MONO_DYADIC,
    MODE_NAMES,
    MODE_SCC_BUCKET,
    MODE_SCC_DYADIC,
    MODE_SIMT_PRED,
    build_chain_dag,
    build_fanout_dag,
    build_monolithic_scc,
    build_pipelines_dag,
    build_tree_dag,
    build_wcc_blocks,
    gen_trip_counts,
)


def _median(vals: Sequence[float]) -> float:
    return float(statistics.median(vals))


def _gmean(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    return math.exp(sum(math.log(max(v, 1e-12)) for v in vals) / len(vals))


def run_paired_modes(
    rt: GnoV85Runtime,
    body: Sequence[Tuple[int, int, int, int]],
    trip_counts: Sequence[int],
    modes: Sequence[int],
    reps: int = 15,
    tx_abort_every: int = 10,
    seed: int = 42,
    cost_model: GnoV85CostModel | None = None,
) -> Dict[int, dict]:
    """Run modes in alternating forward/reverse paired order (AB/BA) and verify bit-exactness."""
    # Warmup once per mode
    ref_xor = None
    for m in modes:
        r = rt.run_divergent_bench(
            body, trip_counts, mode=m, tx_abort_every=tx_abort_every, seed=seed, cost_model=cost_model
        )
        if ref_xor is None:
            ref_xor = r.state_xor_64
        elif r.state_xor_64 != ref_xor:
            raise AssertionError(
                f"Bit-exact mismatch during warmup: mode={m} xor=0x{r.state_xor_64:016x} != 0x{ref_xor:016x}"
            )

    samples: Dict[int, List[Tuple[float, float, float, float]]] = {m: [] for m in modes}
    last_meta: Dict[int, object] = {}

    for rep in range(reps):
        order = modes if (rep % 2 == 0) else list(reversed(modes))
        for m in order:
            r = rt.run_divergent_bench(
                body,
                trip_counts,
                mode=m,
                tx_abort_every=tx_abort_every,
                seed=seed,
                cost_model=cost_model,
            )
            if r.state_xor_64 != ref_xor:
                raise AssertionError(
                    f"Bit-exact mismatch rep={rep} mode={m}: 0x{r.state_xor_64:016x} != 0x{ref_xor:016x}"
                )
            samples[m].append((r.total_us, r.compile_us, r.exec_us, r.g_eff_ops_per_sec))
            last_meta[m] = r

    out: Dict[int, dict] = {}
    for m in modes:
        r = last_meta[m]
        tot = [x[0] for x in samples[m]]
        cmp_ = [x[1] for x in samples[m]]
        exc = [x[2] for x in samples[m]]
        gops = [x[3] for x in samples[m]]
        out[m] = {
            "mode": m,
            "mode_name": MODE_NAMES[m],
            "mode_selected": int(r.mode_selected),
            "mode_selected_name": MODE_NAMES[int(r.mode_selected)],
            "n_instr": int(r.n_instr),
            "batch_size": int(r.batch_size),
            "active_dim": int(r.active_dim),
            "n_sccs": int(r.n_sccs),
            "max_scc_dim": int(r.max_scc_dim),
            "n_reach_blocks": int(r.n_reach_blocks),
            "t_max": int(r.t_max),
            "n_unique_t": int(r.n_unique_t),
            "sum_t": int(r.sum_t),
            "sum_popcount_t": int(r.sum_popcount_t),
            "total_us": _median(tot),
            "compile_us": _median(cmp_),
            "exec_us": _median(exc),
            "g_eff_ops_per_sec": _median(gops),
            "state_xor_64": f"0x{int(r.state_xor_64):016x}",
            "avx512_active": int(r.avx512_active),
        }
    return out


def run_calibration(
    rt: GnoV85Runtime,
    out_csv: pathlib.Path,
    reps: int = 7,
    batch_size: int = 1024,
) -> GnoV85CostModel:
    """Calibrate 3-tier AUTO cost model on Train split, then verify on independent Held-Out Test split."""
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

    # Pre-measure ground-truth 3-tier medians for all Train and Test cases
    tiers = (MODE_DIRECT_DIV, MODE_SCC_DYADIC, MODE_SCC_BUCKET)

    def measure_split(split_name: str, topos, dists, seed_base: int) -> List[dict]:
        cases = []
        idx = 0
        for tname, body in topos:
            for dname in dists:
                trips = gen_trip_counts(dname, batch_size=batch_size, seed=seed_base + idx)
                res = run_paired_modes(
                    rt, body, trips, modes=tiers, reps=reps, tx_abort_every=10, seed=seed_base + idx
                )
                d_us = res[MODE_DIRECT_DIV]["total_us"]
                s_us = res[MODE_SCC_DYADIC]["total_us"]
                b_us = res[MODE_SCC_BUCKET]["total_us"]
                best_mode = min(tiers, key=lambda m: res[m]["total_us"])
                cases.append(
                    {
                        "split": split_name,
                        "topology": tname,
                        "dist": dname,
                        "body": body,
                        "trips": trips,
                        "seed": seed_base + idx,
                        "direct_us": d_us,
                        "dyadic_us": s_us,
                        "bucket_us": b_us,
                        "best_us": res[best_mode]["total_us"],
                        "best_mode": best_mode,
                        "res": res,
                    }
                )
                idx += 1
        return cases

    train_cases = measure_split("train", train_topos, train_dists, seed_base=3000)
    test_cases = measure_split("held_out_test", test_topos, test_dists, seed_base=4000)

    candidates: List[Tuple[str, GnoV85CostModel]] = [
        ("default_1800_650_500_u32", GnoV85CostModel(1800, 650, 500, 32)),
        ("grid_1200_400_400_u32", GnoV85CostModel(1200, 400, 400, 32)),
        ("grid_900_300_300_u32", GnoV85CostModel(900, 300, 300, 32)),
        ("grid_600_200_250_u32", GnoV85CostModel(600, 200, 250, 32)),
        ("grid_450_150_200_u32", GnoV85CostModel(450, 150, 200, 32)),
        ("grid_300_100_150_u32", GnoV85CostModel(300, 100, 150, 32)),
        ("grid_600_200_400_u16", GnoV85CostModel(600, 200, 400, 16)),
        ("grid_450_150_300_u16", GnoV85CostModel(450, 150, 300, 16)),
        ("grid_900_250_500_u24", GnoV85CostModel(900, 250, 500, 24)),
        ("grid_1500_500_600_u24", GnoV85CostModel(1500, 500, 600, 24)),
    ]

    def eval_candidate(cm: GnoV85CostModel, cases: Sequence[dict]) -> dict:
        speedups_vs_direct = []
        oracle_ratios = []
        hits_best = 0
        no_regress = 0
        for c in cases:
            r = rt.run_divergent_bench(
                c["body"], c["trips"], mode=MODE_AUTO, tx_abort_every=10, seed=c["seed"], cost_model=cm
            )
            sel = int(r.mode_selected)
            sel_us = c["res"][sel]["total_us"]
            sp_dir = c["direct_us"] / sel_us
            sp_ora = c["best_us"] / sel_us  # <= 1.0, closer to 1.0 is better
            speedups_vs_direct.append(sp_dir)
            oracle_ratios.append(sp_ora)
            if sel == c["best_mode"] or sp_ora >= 0.95:
                hits_best += 1
            if sp_dir >= 0.95:
                no_regress += 1
        return {
            "n_cases": len(cases),
            "no_regress_ge_095": no_regress,
            "near_oracle_ge_095": hits_best,
            "gmean_vs_direct": _gmean(speedups_vs_direct),
            "worst_vs_direct": min(speedups_vs_direct),
            "gmean_vs_oracle": _gmean(oracle_ratios),
            "worst_vs_oracle": min(oracle_ratios),
        }

    rows = []
    best_name = ""
    best_cm = candidates[0][1]
    best_score = (-1, -1.0, -1.0)

    for cname, cm in candidates:
        tr = eval_candidate(cm, train_cases)
        score = (tr["no_regress_ge_095"], tr["gmean_vs_oracle"], tr["worst_vs_oracle"])
        if score > best_score:
            best_score = score
            best_name = cname
            best_cm = cm
        rows.append(
            {
                "candidate": cname,
                "split": "train",
                "w_sq_milli": cm.w_sq_milli,
                "w_apply_milli": cm.w_apply_milli,
                "w_gather_milli": cm.w_gather_milli,
                "max_bucket_u": cm.max_bucket_u,
                **tr,
            }
        )

    # Evaluate ONLY the frozen Train-selected winner + default on Held-Out Test
    for cname, cm in [("default_1800_650_500_u32", candidates[0][1]), (f"WINNER_{best_name}", best_cm)]:
        te = eval_candidate(cm, test_cases)
        rows.append(
            {
                "candidate": cname,
                "split": "held_out_test",
                "w_sq_milli": cm.w_sq_milli,
                "w_apply_milli": cm.w_apply_milli,
                "w_gather_milli": cm.w_gather_milli,
                "max_bucket_u": cm.max_bucket_u,
                **te,
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "candidate",
        "split",
        "w_sq_milli",
        "w_apply_milli",
        "w_gather_milli",
        "max_bucket_u",
        "n_cases",
        "no_regress_ge_095",
        "near_oracle_ge_095",
        "gmean_vs_direct",
        "worst_vs_direct",
        "gmean_vs_oracle",
        "worst_vs_oracle",
    ]
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    return best_cm


def run_main_benchmark(
    rt: GnoV85Runtime,
    out_csv: pathlib.Path,
    cost_model: GnoV85CostModel,
    reps: int = 15,
    batch_size: int = 1024,
) -> List[dict]:
    """Run full paired AB/BA divergent benchmark across 6 topologies x 6 distributions."""
    topos = [
        ("fanout_1x8_to_7x8_d63", build_fanout_dag(7, 8, seed=101, scramble_seed=101)),
        ("chain_8x8_d63", build_chain_dag(8, 8, seed=102, scramble_seed=102)),
        ("pipelines_4x_8to8_d63", build_pipelines_dag(4, 8, seed=103, scramble_seed=103)),
        ("tree_2_2_4_d63", build_tree_dag(seed=104, scramble_seed=104)),
        ("wcc_8x8_d63", build_wcc_blocks(8, 8, seed=105, scramble_seed=105)),
        ("mono_1x63_d63", build_monolithic_scc(63, seed=106, scramble_seed=106)),
    ]
    dists = [
        "tiny_t0_3",
        "prio4_highpop",
        "bimodal_2_1023",
        "heavy_tail_5pct",
        "zipf_1_1024",
        "uniform_1_1023",
    ]
    modes = (
        MODE_DIRECT_DIV,
        MODE_SIMT_PRED,
        MODE_MONO_DYADIC,
        MODE_SCC_DYADIC,
        MODE_SCC_BUCKET,
        MODE_AUTO,
    )

    rows: List[dict] = []
    idx = 0
    for tname, body in topos:
        for dname in dists:
            trips = gen_trip_counts(dname, batch_size=batch_size, seed=5000 + idx)
            res = run_paired_modes(
                rt,
                body,
                trips,
                modes=modes,
                reps=reps,
                tx_abort_every=10,
                seed=5000 + idx,
                cost_model=cost_model,
            )
            d_us = res[MODE_DIRECT_DIV]["total_us"]
            p_us = res[MODE_SIMT_PRED]["total_us"]
            m_us = res[MODE_MONO_DYADIC]["total_us"]
            s_us = res[MODE_SCC_DYADIC]["total_us"]
            b_us = res[MODE_SCC_BUCKET]["total_us"]
            a_us = res[MODE_AUTO]["total_us"]
            row = {
                "topology": tname,
                "dist": dname,
                "batch_size": batch_size,
                "n_instr": res[MODE_SCC_DYADIC]["n_instr"],
                "active_dim": res[MODE_SCC_DYADIC]["active_dim"],
                "n_sccs": res[MODE_SCC_DYADIC]["n_sccs"],
                "max_scc_dim": res[MODE_SCC_DYADIC]["max_scc_dim"],
                "n_reach_blocks": res[MODE_SCC_DYADIC]["n_reach_blocks"],
                "t_max": res[MODE_SCC_DYADIC]["t_max"],
                "n_unique_t": res[MODE_SCC_BUCKET]["n_unique_t"],
                "sum_t": res[MODE_SCC_DYADIC]["sum_t"],
                "sum_popcount_t": res[MODE_SCC_DYADIC]["sum_popcount_t"],
                "direct_div_us": round(d_us, 3),
                "simt_pred_us": round(p_us, 3),
                "mono_dyadic_us": round(m_us, 3),
                "scc_dyadic_us": round(s_us, 3),
                "scc_dyadic_compile_us": round(res[MODE_SCC_DYADIC]["compile_us"], 3),
                "scc_bucket_us": round(b_us, 3),
                "scc_bucket_compile_us": round(res[MODE_SCC_BUCKET]["compile_us"], 3),
                "auto_us": round(a_us, 3),
                "auto_selected": res[MODE_AUTO]["mode_selected_name"],
                "scc_dyadic_vs_direct": round(d_us / s_us, 3),
                "scc_dyadic_vs_simt": round(p_us / s_us, 3),
                "scc_dyadic_vs_mono": round(m_us / s_us, 3),
                "scc_bucket_vs_dyadic": round(s_us / b_us, 3),
                "auto_vs_direct": round(d_us / a_us, 3),
                "auto_vs_mono": round(m_us / a_us, 3),
                "auto_gops": round(res[MODE_AUTO]["g_eff_ops_per_sec"], 2),
                "avx512_active": res[MODE_AUTO]["avx512_active"],
                "state_xor_64": res[MODE_AUTO]["state_xor_64"],
            }
            rows.append(row)
            idx += 1

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for row in rows:
            w.writerow(row)
    return rows
