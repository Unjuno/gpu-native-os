"""Paired interleaved A/B benchmark suite and Train/Held-Out-Test policy search
(comparing Coordinate Search vs. Evolutionary Search) for v8.2 GNO-DIVERGENT-TENSOR-ISA.
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from experiments.v82.runtime import (
    MODE_AUTO,
    MODE_BUCKET_UNIQUE,
    MODE_DYADIC_COMPACT,
    MODE_DYADIC_MASKED,
    MODE_NAMES,
    MODE_SCALAR_DIV,
    MODE_SIMT_PRED,
    PolicyV82,
    build_and_load_lib_v82,
    emit_cuda_v82_megakernel,
    gen_affine_body,
    gen_trips_heavy_tail,
    gen_trips_quantized_classes,
    gen_trips_uniform,
    gen_trips_zipf,
    run_v82_divergent,
)


@dataclass(frozen=True)
class DivergentWorkload:
    name: str
    category: str
    instrs: List[Tuple[int, int, int, int]]
    trip_counts: List[int]
    tx_abort_every: int
    seed: int


def build_v82_workloads(B: int = 1024) -> List[DivergentWorkload]:
    return [
        # 1. Heavy-tailed OS interrupt/GC workloads (H2: DYADIC_COMPACT shines)
        DivergentWorkload(
            "heavy_tail_5pct_hot16", "heavy_tail",
            gen_affine_body(128, active_regs=16, seed=101),
            gen_trips_heavy_tail(B, tail_frac=0.05, short_hi=4, tail_lo=128, tail_hi=255, seed=201),
            10, 42,
        ),
        DivergentWorkload(
            "heavy_tail_5pct_dense", "heavy_tail",
            gen_affine_body(128, active_regs=63, seed=102),
            gen_trips_heavy_tail(B, tail_frac=0.05, short_hi=4, tail_lo=128, tail_hi=255, seed=202),
            10, 42,
        ),
        DivergentWorkload(
            "zipf_255_hot16", "zipf",
            gen_affine_body(128, active_regs=16, seed=103),
            gen_trips_zipf(B, t_max=255, alpha=1.6, seed=203),
            10, 42,
        ),
        DivergentWorkload(
            "uniform_255_hot16", "uniform",
            gen_affine_body(128, active_regs=16, seed=104),
            gen_trips_uniform(B, t_lo=0, t_hi=255, seed=204),
            10, 42,
        ),
        DivergentWorkload(
            "uniform_255_dense", "uniform",
            gen_affine_body(128, active_regs=63, seed=105),
            gen_trips_uniform(B, t_lo=0, t_hi=255, seed=205),
            10, 42,
        ),
        # 2. Quantized / Bimodal OS priority classes (H3: BUCKET_UNIQUE shines)
        DivergentWorkload(
            "bimodal_2_200_hot16", "quantized",
            gen_affine_body(128, active_regs=16, seed=106),
            gen_trips_quantized_classes(B, [2, 200], [0.90, 0.10], seed=206),
            10, 42,
        ),
        DivergentWorkload(
            "prio4_classes_hot16", "quantized",
            gen_affine_body(128, active_regs=16, seed=107),
            gen_trips_quantized_classes(B, [4, 16, 64, 256], [0.50, 0.25, 0.15, 0.10], seed=207),
            10, 42,
        ),
        DivergentWorkload(
            "prio4_classes_dense", "quantized",
            gen_affine_body(128, active_regs=63, seed=108),
            gen_trips_quantized_classes(B, [4, 16, 64, 256], [0.50, 0.25, 0.15, 0.10], seed=208),
            10, 42,
        ),
        # 3. Adversarial tiny-T workload (H4: AUTO must fall back to SCALAR_DIV)
        DivergentWorkload(
            "tiny_t0_2_adv", "adversarial",
            gen_affine_body(32, active_regs=16, seed=109),
            gen_trips_uniform(B, t_lo=0, t_hi=2, seed=209),
            10, 42,
        ),
    ]


def exact_two_sided_sign_p(wins: int, n: int) -> float:
    if n == 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def run_v82_crossover(reps: int = 15, B: int = 1024, out_csv: Path | None = None) -> List[Dict[str, object]]:
    lib = build_and_load_lib_v82()
    workloads = build_v82_workloads(B=B)
    modes = [MODE_SCALAR_DIV, MODE_SIMT_PRED, MODE_DYADIC_MASKED, MODE_DYADIC_COMPACT, MODE_BUCKET_UNIQUE, MODE_AUTO]
    pol = PolicyV82()

    rows: List[Dict[str, object]] = []
    for wl in workloads:
        for m in modes:
            run_v82_divergent(wl.instrs, wl.trip_counts, mode=m, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib)

        samples: Dict[int, List[Tuple[float, float, float, float, float, float, int, int, int, int]]] = {m: [] for m in modes}
        digests: Dict[int, int] = {}

        for r in range(reps):
            order = modes[r % len(modes):] + modes[:r % len(modes)]
            for m in order:
                res = run_v82_divergent(wl.instrs, wl.trip_counts, mode=m, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib)
                digests[m] = res.state_xor_64
                samples[m].append((
                    res.total_us,
                    res.compile_us,
                    res.exec_us,
                    res.tx_abort_us,
                    res.eff_passes,
                    res.g_eff_ops_per_sec,
                    res.mode_selected,
                    res.t_max,
                    res.n_unique_t,
                    res.mat_muls_basis,
                ))

        ref_dg = digests[MODE_SCALAR_DIV]
        for m, dg in digests.items():
            if dg != ref_dg:
                raise AssertionError(f"Digest mismatch on {wl.name}: scalar=0x{ref_dg:016x} vs {MODE_NAMES[m]}=0x{dg:016x}")

        sc_med = statistics.median(s[0] for s in samples[MODE_SCALAR_DIV])
        simt_med = statistics.median(s[0] for s in samples[MODE_SIMT_PRED])
        masked_med = statistics.median(s[0] for s in samples[MODE_DYADIC_MASKED])

        auto_vs_sc_wins = sum(1 for a, b in zip(samples[MODE_AUTO], samples[MODE_SCALAR_DIV]) if a[0] < b[0])
        auto_vs_sc_p = exact_two_sided_sign_p(auto_vs_sc_wins, reps)
        auto_vs_masked_wins = sum(1 for a, b in zip(samples[MODE_AUTO], samples[MODE_DYADIC_MASKED]) if a[0] < b[0])
        auto_vs_masked_p = exact_two_sided_sign_p(auto_vs_masked_wins, reps)

        for m in modes:
            sc = samples[m]
            tot_med = statistics.median(s[0] for s in sc)
            comp_med = statistics.median(s[1] for s in sc)
            exec_med = statistics.median(s[2] for s in sc)
            abort_med = statistics.median(s[3] for s in sc)
            eff_p = statistics.median(s[4] for s in sc)
            gops = statistics.median(s[5] for s in sc)
            rows.append({
                "workload": wl.name,
                "category": wl.category,
                "n_instr": len(wl.instrs),
                "batch_size": B,
                "t_max": sc[0][7],
                "n_unique_t": sc[0][8],
                "mode": MODE_NAMES[m],
                "mode_selected": MODE_NAMES[sc[0][6]],
                "mat_muls_basis": sc[0][9],
                "eff_passes": round(eff_p, 3),
                "compile_us": round(comp_med, 2),
                "exec_us": round(exec_med, 2),
                "tx_abort_us": round(abort_med, 2),
                "total_us": round(tot_med, 2),
                "speedup_vs_scalar": round(sc_med / tot_med, 3),
                "speedup_vs_simt": round(simt_med / tot_med, 3),
                "speedup_vs_masked": round(masked_med / tot_med, 3),
                "auto_vs_sc_wins": auto_vs_sc_wins if m == MODE_AUTO else "",
                "auto_vs_sc_p": round(auto_vs_sc_p, 6) if m == MODE_AUTO else "",
                "auto_vs_masked_wins": auto_vs_masked_wins if m == MODE_AUTO else "",
                "auto_vs_masked_p": round(auto_vs_masked_p, 6) if m == MODE_AUTO else "",
                "g_eff_ops_per_sec": round(gops, 3),
                "state_xor_64": f"0x{ref_dg:016x}",
            })

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows


def run_v82_policy_search(reps: int = 5, B: int = 1024, out_csv: Path | None = None) -> List[Dict[str, object]]:
    """Compare Random Search vs. Evolutionary Search on strictly disjoint Train / Held-Out Test suites."""
    lib = build_and_load_lib_v82()

    train_suite = [
        DivergentWorkload("tr_tail", "train", gen_affine_body(96, 16, 1101), gen_trips_heavy_tail(B, 0.06, 4, 96, 220, 1201), 10, 77),
        DivergentWorkload("tr_zipf", "train", gen_affine_body(96, 24, 1102), gen_trips_zipf(B, 192, 1.5, 1202), 10, 77),
        DivergentWorkload("tr_unif", "train", gen_affine_body(96, 16, 1103), gen_trips_uniform(B, 0, 192, 1203), 10, 77),
        DivergentWorkload("tr_prio", "train", gen_affine_body(96, 32, 1104), gen_trips_quantized_classes(B, [2, 16, 64, 192], [0.5, 0.25, 0.15, 0.1], 1204), 10, 77),
        DivergentWorkload("tr_tiny", "train", gen_affine_body(32, 16, 1105), gen_trips_uniform(B, 0, 2, 1205), 10, 77),
    ]
    test_suite = [
        DivergentWorkload("te_tail", "test", gen_affine_body(144, 16, 2101), gen_trips_heavy_tail(B, 0.04, 3, 128, 255, 2201), 10, 99),
        DivergentWorkload("te_zipf", "test", gen_affine_body(144, 20, 2102), gen_trips_zipf(B, 255, 1.7, 2202), 10, 99),
        DivergentWorkload("te_unif", "test", gen_affine_body(144, 48, 2103), gen_trips_uniform(B, 0, 255, 2203), 10, 99),
        DivergentWorkload("te_prio", "test", gen_affine_body(144, 16, 2104), gen_trips_quantized_classes(B, [4, 32, 128, 255], [0.45, 0.25, 0.2, 0.1], 2204), 10, 99),
        DivergentWorkload("te_tiny", "test", gen_affine_body(48, 16, 2105), gen_trips_uniform(B, 0, 2, 2205), 10, 99),
    ]

    def eval_suite(suite: Sequence[DivergentWorkload], mode: int, pol: PolicyV82) -> float:
        meds = []
        for wl in suite:
            run_v82_divergent(wl.instrs, wl.trip_counts, mode=mode, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib)
            ts = [
                run_v82_divergent(wl.instrs, wl.trip_counts, mode=mode, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib).total_us
                for _ in range(reps)
            ]
            meds.append(statistics.median(ts))
        return math.exp(sum(math.log(v) for v in meds) / len(meds))

    # Baselines + Structured Policy Candidates
    candidates = [
        ("scalar_baseline", MODE_SCALAR_DIV, PolicyV82()),
        ("dyadic_masked_only", MODE_DYADIC_MASKED, PolicyV82()),
        ("dyadic_compact_only", MODE_DYADIC_COMPACT, PolicyV82()),
        ("v82_auto_default", MODE_AUTO, PolicyV82(350, 650, 8, 4, 1)),
        ("v82_compact_eager", MODE_AUTO, PolicyV82(350, 850, 8, 4, 1)),
        ("v82_compact_strict", MODE_AUTO, PolicyV82(350, 350, 8, 4, 1)),
        ("v82_bucket_off", MODE_AUTO, PolicyV82(350, 650, 0, 4, 1)),
        ("v82_no_delta", MODE_AUTO, PolicyV82(350, 650, 8, 4, 0)),
    ]

    # Simple Evolutionary Search (2 generations x 4 offspring mutated from best on Train only)
    rng = random.Random(2026)
    best_pol = PolicyV82(350, 650, 8, 4, 1)
    best_tr = eval_suite(train_suite, MODE_AUTO, best_pol)
    for _gen in range(2):
        pop = []
        for _ in range(4):
            cand = PolicyV82(
                density_thresh_permille=max(150, min(650, best_pol.density_thresh_permille + rng.choice([-100, 0, 100]))),
                compact_thresh_permille=max(250, min(950, best_pol.compact_thresh_permille + rng.choice([-150, 0, 150]))),
                bucket_max_unique=max(0, min(16, best_pol.bucket_max_unique + rng.choice([-4, 0, 4]))),
                min_mean_t_for_dyadic=max(2, min(8, best_pol.min_mean_t_for_dyadic + rng.choice([-2, 0, 2]))),
                delta_rollback=1,
            )
            pop.append((eval_suite(train_suite, MODE_AUTO, cand), cand))
        pop.sort(key=lambda x: x[0])
        if pop[0][0] < best_tr:
            best_tr, best_pol = pop[0]
    candidates.append(("v82_evo_best", MODE_AUTO, best_pol))

    rows: List[Dict[str, object]] = []
    tr_base = None
    te_base = None
    for name, mode, pol in candidates:
        tr_gm = eval_suite(train_suite, mode, pol)
        te_gm = eval_suite(test_suite, mode, pol)
        if name == "scalar_baseline":
            tr_base, te_base = tr_gm, te_gm
        rows.append({
            "candidate": name,
            "density_thresh_permille": pol.density_thresh_permille,
            "compact_thresh_permille": pol.compact_thresh_permille,
            "bucket_max_unique": pol.bucket_max_unique,
            "min_mean_t_for_dyadic": pol.min_mean_t_for_dyadic,
            "delta_rollback": pol.delta_rollback,
            "train_geomean_us": round(tr_gm, 2),
            "test_geomean_us": round(te_gm, 2),
            "train_vs_scalar": round((tr_base or tr_gm) / tr_gm, 3),
            "test_vs_scalar": round((te_base or te_gm) / te_gm, 3),
        })

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows


def main() -> None:
    here = Path(__file__).resolve().parent
    cu = emit_cuda_v82_megakernel(here / "gno_v82_divergent_megakernel.cu")
    print(f"Emitted CUDA reference megakernel: {cu}")

    print("\n=== v8.2 Divergent Tensor-ISA A/B Benchmark (B=1024, reps=15) ===")
    rows = run_v82_crossover(reps=15, B=1024, out_csv=here / "crossover-v82.csv")
    for r in rows:
        if r["mode"] in ("scalar_div", "simt_pred", "dyadic_masked", "dyadic_compact", "bucket_unique", "auto"):
            print(
                f"{r['workload']:<22} {r['mode']:<15} sel={r['mode_selected']:<14} "
                f"pass={r['eff_passes']:>6.2f} tot={r['total_us']:>8.2f}us "
                f"vs_sc={r['speedup_vs_scalar']:>6.2f}x vs_simt={r['speedup_vs_simt']:>7.2f}x vs_msk={r['speedup_vs_masked']:>5.2f}x"
            )

    print("\n=== v8.2 Train vs Held-Out Test Policy Search (B=1024, reps=5) ===")
    evo = run_v82_policy_search(reps=5, B=1024, out_csv=here / "evolution-v82.csv")
    for r in evo:
        print(
            f"{r['candidate']:<20} train={r['train_geomean_us']:>7.2f}us ({r['train_vs_scalar']:>5.2f}x) "
            f"test={r['test_geomean_us']:>7.2f}us ({r['test_vs_scalar']:>5.2f}x)"
        )


if __name__ == "__main__":
    main()
