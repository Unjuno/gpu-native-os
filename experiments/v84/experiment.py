"""Paired AB/BA benchmarks and Train/Held-Out Test cost-model calibration for v8.4 GNO-SCC-TRIANGULAR-IR."""

from __future__ import annotations

import csv
import math
import pathlib
import statistics
import time
from typing import Dict, List, Sequence, Tuple

from .runtime import (
    GnoV84CostModel,
    GnoV84Runtime,
    MODE_AUTO,
    MODE_DIRECT,
    MODE_SCC_TRI,
    MODE_V83_WCC,
    make_directed_dag_loop,
    make_mixed_dag_program,
)

OUT_DIR = pathlib.Path(__file__).resolve().parent


def _median_paired_loop(
    rt: GnoV84Runtime,
    prog: Sequence[Tuple[int, int, int, int]],
    iters: int,
    batch_size: int,
    modes: Sequence[int],
    reps: int,
    tx_abort_every: int,
    seed: int,
    cost_model: GnoV84CostModel | None = None,
) -> Dict[int, dict]:
    """Run interleaved AB/BA paired repetitions across modes and verify identical state_xor_64."""
    samples: Dict[int, List[float]] = {m: [] for m in modes}
    compile_samples: Dict[int, List[float]] = {m: [] for m in modes}
    last_res: Dict[int, object] = {}

    # Warmup
    for m in modes:
        rt.run_loop(prog, iters, batch_size, m, tx_abort_every, seed, cost_model)

    for rep in range(reps):
        order = list(modes) if (rep % 2 == 0) else list(reversed(modes))
        xors = set()
        for m in order:
            r = rt.run_loop(prog, iters, batch_size, m, tx_abort_every, seed, cost_model)
            samples[m].append(r.total_us)
            compile_samples[m].append(r.compile_us)
            last_res[m] = r
            xors.add(r.state_xor_64)
        if len(xors) != 1:
            raise AssertionError(f"Bit-exact mismatch across modes at T={iters}, rep={rep}: {xors}")

    out: Dict[int, dict] = {}
    for m in modes:
        r = last_res[m]
        med = statistics.median(samples[m])
        p95 = sorted(samples[m])[min(len(samples[m]) - 1, int(0.95 * len(samples[m])))]
        out[m] = {
            "median_us": med,
            "p95_us": p95,
            "compile_us": statistics.median(compile_samples[m]),
            "selected": r.mode_selected,
            "active_dim": r.active_dim,
            "n_sccs": r.n_sccs,
            "max_scc_dim": r.max_scc_dim,
            "n_reach_blocks": r.n_reach_blocks,
            "g_eff_ops_per_sec": (len(prog) * iters * batch_size) / (med * 1e3),
            "state_xor_64": f"{r.state_xor_64:016x}",
            "avx512_active": r.avx512_active,
        }
    return out


def _median_paired_mixed(
    rt: GnoV84Runtime,
    prog: Sequence[Tuple[int, int, int, int]],
    batch_size: int,
    modes: Sequence[int],
    reps: int,
    tx_abort_every: int,
    seed: int,
    cost_model: GnoV84CostModel | None = None,
) -> Dict[int, dict]:
    samples: Dict[int, List[float]] = {m: [] for m in modes}
    last_res: Dict[int, object] = {}

    for m in modes:
        rt.run_mixed_ir(prog, batch_size, m, tx_abort_every, seed, cost_model)

    for rep in range(reps):
        order = list(modes) if (rep % 2 == 0) else list(reversed(modes))
        xors = set()
        for m in order:
            r = rt.run_mixed_ir(prog, batch_size, m, tx_abort_every, seed, cost_model)
            samples[m].append(r.total_us)
            last_res[m] = r
            xors.add(r.state_xor_64)
        if len(xors) != 1:
            raise AssertionError(f"Mixed IR bit-exact mismatch at rep={rep}: {xors}")

    out: Dict[int, dict] = {}
    for m in modes:
        r = last_res[m]
        med = statistics.median(samples[m])
        out[m] = {
            "median_us": med,
            "n_sccs": r.n_sccs,
            "n_reach_blocks": r.n_reach_blocks,
            "n_fused": r.n_fused_segments,
            "n_skipped": r.n_gate_skipped,
            "state_xor_64": f"{r.state_xor_64:016x}",
        }
    return out


def calibrate_cost_model(rt: GnoV84Runtime, batch_size: int = 1024, reps: int = 7) -> Tuple[GnoV84CostModel, List[dict]]:
    """Train vs. Held-Out Test calibration of (w_sq_milli, w_apply_milli, w_compile_milli)."""
    train_specs = [
        ("fanout_1x8_to_7x8_d63", [8, 8, 8, 8, 8, 8, 8, 7], [(0, i) for i in range(1, 8)], 128, 301),
        ("chain_8x8_d63", [8, 8, 8, 8, 8, 8, 8, 7], [(i, i + 1) for i in range(7)], 128, 302),
        ("pipelines_4x_8to8_d63", [8, 8, 8, 8, 8, 8, 8, 7], [(0, 1), (2, 3), (4, 5), (6, 7)], 128, 303),
        ("wcc_8x8_d63", [8, 8, 8, 8, 8, 8, 8, 7], [], 128, 304),
        ("mono_1x32_d32", [32], [], 64, 305),
    ]
    test_specs = [
        ("tree_2_2_4_d63", [8, 8, 8, 8, 8, 8, 8, 7], [(0, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)], 128, 401),
        (
            "diamond_8x8_d63",
            [7, 8, 8, 8, 8, 8, 8, 8],
            [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6), (6, 7)],
            128,
            402,
        ),
        ("wcc_4x16_d63", [16, 16, 16, 15], [], 128, 403),
        ("mono_1x63_d63", [63], [], 128, 404),
    ]
    horizons = [4, 16, 64, 256]

    def measure_split(specs):
        data = []
        for name, sizes, edges, n_instr, seed in specs:
            prog = make_directed_dag_loop(sizes, edges, n_instr=n_instr, seed=seed)
            for T in horizons:
                res = _median_paired_loop(rt, prog, T, batch_size, [MODE_DIRECT, MODE_SCC_TRI], reps, 10, seed)
                data.append((name, prog, T, res[MODE_DIRECT]["median_us"], res[MODE_SCC_TRI]["median_us"]))
        return data

    train_data = measure_split(train_specs)
    test_data = measure_split(test_specs)

    # Candidate grid (plus v8.3 heuristic proxy for comparison)
    candidates: List[Tuple[str, GnoV84CostModel]] = [
        ("v83_proxy", GnoV84CostModel(w_sq_milli=500, w_apply_milli=333, w_compile_milli=500)),
    ]
    for w_sq in (1000, 1800, 2800, 4000):
        for w_ap in (450, 650, 900):
            candidates.append((f"grid_{w_sq}_{w_ap}", GnoV84CostModel(w_sq, w_ap, 600)))

    def eval_candidate(cm: GnoV84CostModel, split_data) -> Tuple[float, float, int]:
        ratios_vs_direct = []
        worst_vs_direct = 999.0
        n_correct = 0
        for _name, prog, T, t_dir, t_scc in split_data:
            r = rt.run_loop(prog, T, batch_size, MODE_AUTO, 10, 42, cm)
            chosen_us = t_scc if r.mode_selected == MODE_SCC_TRI else t_dir
            oracle_best_mode = MODE_SCC_TRI if t_scc < t_dir else MODE_DIRECT
            if r.mode_selected == oracle_best_mode:
                n_correct += 1
            spd = t_dir / chosen_us
            ratios_vs_direct.append(spd)
            if spd < worst_vs_direct:
                worst_vs_direct = spd
        gmean = math.exp(sum(math.log(x) for x in ratios_vs_direct) / len(ratios_vs_direct))
        return gmean, worst_vs_direct, n_correct

    rows: List[dict] = []
    best_cm = candidates[0][1]
    best_score = (-1.0, -1.0)
    for label, cm in candidates:
        tr_gmean, tr_worst, tr_acc = eval_candidate(cm, train_data)
        te_gmean, te_worst, te_acc = eval_candidate(cm, test_data)
        rows.append(
            {
                "candidate": label,
                "w_sq_milli": cm.w_sq_milli,
                "w_apply_milli": cm.w_apply_milli,
                "w_compile_milli": cm.w_compile_milli,
                "train_gmean_vs_direct": f"{tr_gmean:.4f}",
                "train_worst_vs_direct": f"{tr_worst:.4f}",
                "train_oracle_acc": f"{tr_acc}/{len(train_data)}",
                "test_gmean_vs_direct": f"{te_gmean:.4f}",
                "test_worst_vs_direct": f"{te_worst:.4f}",
                "test_oracle_acc": f"{te_acc}/{len(test_data)}",
            }
        )
        # Strictly select on Train metrics only (zero leakage from Held-Out Test)
        if label != "v83_proxy":
            score = (1.0 if tr_worst >= 0.95 else tr_worst, tr_gmean)
            if score > best_score:
                best_score = score
                best_cm = cm

    csv_path = OUT_DIR / "cost-model-calibration-v84.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return best_cm, rows


def run_all_benchmarks(batch_size: int = 1024, reps: int = 15) -> dict:
    t0 = time.perf_counter()
    rt = GnoV84Runtime()

    best_cm, cal_rows = calibrate_cost_model(rt, batch_size=batch_size, reps=7)

    # 1. Loop matpow benchmarks (H1, H3, H4)
    loop_specs = [
        ("fanout_1x8_to_7x8_d63", [8, 8, 8, 8, 8, 8, 8, 7], [(0, i) for i in range(1, 8)], 128, 501),
        ("chain_8x8_d63", [8, 8, 8, 8, 8, 8, 8, 7], [(i, i + 1) for i in range(7)], 128, 502),
        ("pipelines_4x_8to8_d63", [8, 8, 8, 8, 8, 8, 8, 7], [(0, 1), (2, 3), (4, 5), (6, 7)], 128, 503),
        ("tree_2_2_4_d63", [8, 8, 8, 8, 8, 8, 8, 7], [(0, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)], 128, 504),
        ("wcc_8x8_d63", [8, 8, 8, 8, 8, 8, 8, 7], [], 128, 505),
        ("wcc_4x16_d63", [16, 16, 16, 15], [], 128, 506),
        ("mono_1x63_d63", [63], [], 128, 507),
    ]
    horizons = [4, 16, 64, 256, 1024]
    loop_rows: List[dict] = []

    for name, sizes, edges, n_instr, seed in loop_specs:
        prog = make_directed_dag_loop(sizes, edges, n_instr=n_instr, seed=seed)
        for T in horizons:
            res = _median_paired_loop(
                rt,
                prog,
                T,
                batch_size,
                [MODE_DIRECT, MODE_V83_WCC, MODE_SCC_TRI, MODE_AUTO],
                reps,
                10,
                seed,
                best_cm,
            )
            d_us = res[MODE_DIRECT]["median_us"]
            w_us = res[MODE_V83_WCC]["median_us"]
            s_us = res[MODE_SCC_TRI]["median_us"]
            a_us = res[MODE_AUTO]["median_us"]
            loop_rows.append(
                {
                    "workload": name,
                    "T": T,
                    "d": res[MODE_SCC_TRI]["active_dim"],
                    "wcc_blocks": res[MODE_V83_WCC]["n_sccs"],
                    "scc_blocks": res[MODE_SCC_TRI]["n_sccs"],
                    "reach_blocks": res[MODE_SCC_TRI]["n_reach_blocks"],
                    "direct_us": f"{d_us:.2f}",
                    "v83_wcc_us": f"{w_us:.2f}",
                    "scc_tri_us": f"{s_us:.2f}",
                    "auto_us": f"{a_us:.2f}",
                    "auto_sel": "scc_tri" if res[MODE_AUTO]["selected"] == MODE_SCC_TRI else "direct",
                    "scc_vs_direct": f"{d_us / s_us:.2f}x",
                    "scc_vs_v83": f"{w_us / s_us:.2f}x",
                    "auto_vs_direct": f"{d_us / a_us:.2f}x",
                    "auto_vs_v83": f"{w_us / a_us:.2f}x",
                    "auto_gops": f"{res[MODE_AUTO]['g_eff_ops_per_sec']:.2f}",
                    "xor_64": res[MODE_AUTO]["state_xor_64"],
                }
            )

    loop_csv = OUT_DIR / "scc-matpow-v84.csv"
    with loop_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(loop_rows[0].keys()))
        writer.writeheader()
        writer.writerows(loop_rows)

    # 2. Mixed IR benchmarks (H2)
    mixed_specs = [
        ("mixed_fanout_L1024", [8, 8, 8, 8, 8, 8, 8, 7], [(0, i) for i in range(1, 8)], 256, 4, 601),
        ("mixed_fanout_L4096", [8, 8, 8, 8, 8, 8, 8, 7], [(0, i) for i in range(1, 8)], 1024, 4, 611),
        ("mixed_pipes_L4096", [8, 8, 8, 8, 8, 8, 8, 7], [(0, 1), (2, 3), (4, 5), (6, 7)], 1024, 4, 612),
        ("mixed_chain_L4096", [8, 8, 8, 8, 8, 8, 8, 7], [(i, i + 1) for i in range(7)], 1024, 4, 613),
        ("mixed_wcc8x8_L4096", [8, 8, 8, 8, 8, 8, 8, 7], [], 1024, 4, 614),
        ("mixed_mono_L4096", [63], [], 2048, 2, 615),
    ]
    mixed_rows: List[dict] = []
    for name, sizes, edges, span_len, n_spans, seed in mixed_specs:
        prog = make_mixed_dag_program(sizes, edges, span_len=span_len, n_spans=n_spans, seed=seed)
        res = _median_paired_mixed(
            rt,
            prog,
            batch_size,
            [MODE_DIRECT, MODE_V83_WCC, MODE_SCC_TRI, MODE_AUTO],
            reps,
            10,
            seed,
            best_cm,
        )
        d_us = res[MODE_DIRECT]["median_us"]
        w_us = res[MODE_V83_WCC]["median_us"]
        s_us = res[MODE_SCC_TRI]["median_us"]
        a_us = res[MODE_AUTO]["median_us"]
        mixed_rows.append(
            {
                "workload": name,
                "wcc_blocks": res[MODE_V83_WCC]["n_sccs"],
                "scc_blocks": res[MODE_SCC_TRI]["n_sccs"],
                "reach_blocks": res[MODE_SCC_TRI]["n_reach_blocks"],
                "direct_us": f"{d_us:.2f}",
                "v83_wcc_us": f"{w_us:.2f}",
                "scc_tri_us": f"{s_us:.2f}",
                "auto_us": f"{a_us:.2f}",
                "auto_fused": res[MODE_AUTO]["n_fused"],
                "auto_skipped": res[MODE_AUTO]["n_skipped"],
                "auto_vs_direct": f"{d_us / a_us:.2f}x",
                "auto_vs_v83": f"{w_us / a_us:.2f}x",
                "xor_64": res[MODE_AUTO]["state_xor_64"],
            }
        )

    mixed_csv = OUT_DIR / "mixed-ir-v84.csv"
    with mixed_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(mixed_rows[0].keys()))
        writer.writeheader()
        writer.writerows(mixed_rows)

    elapsed = time.perf_counter() - t0
    return {
        "best_cost_model": best_cm,
        "calibration_rows": cal_rows,
        "loop_rows": loop_rows,
        "mixed_rows": mixed_rows,
        "elapsed_s": elapsed,
    }
