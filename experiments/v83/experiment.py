"""Paired interleaved A/B benchmark suite and equal-budget 3-way search method
comparison (Random Search vs. Coordinate Ascent vs. Evolutionary Search) on
strictly disjoint Train / Held-Out Test suites for v8.3 GNO-CFG-TENSOR-ISA.
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from experiments.v83.runtime import (
    HALT_PC,
    MODE_AUTO,
    MODE_CFG_DYADIC,
    MODE_CFG_PC_COMPACT,
    MODE_NAMES,
    MODE_SCALAR_CFG,
    MODE_SIMT_DIVERGENT,
    TERM_BRANCH_BIT,
    TERM_BRANCH_LT,
    TERM_HALT,
    TERM_JUMP,
    TERM_LOOP_DEC,
    BlockSpec,
    PolicyV83,
    build_and_load_lib_v83,
    emit_cuda_v83_megakernel,
    gen_affine_slice,
    gen_nonlin_epilogue,
    run_v83_cfg,
)


@dataclass(frozen=True)
class CFGWorkload:
    name: str
    category: str
    blocks: List[BlockSpec]
    init_pc: List[int]
    init_loop_cnt: Optional[List[int]]
    max_steps: int
    tx_abort_every: int
    seed: int


def _gen_heavy_tail(B: int, tail_frac: float, short_hi: int, tail_lo: int, tail_hi: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    return [rng.randint(tail_lo, tail_hi) if rng.random() < tail_frac else rng.randint(1, short_hi) for _ in range(B)]


def _gen_zipf(B: int, t_max: int, alpha: float, seed: int) -> List[int]:
    rng = random.Random(seed)
    weights = [1.0 / ((k + 1) ** alpha) for k in range(t_max + 1)]
    return rng.choices(range(t_max + 1), weights=weights, k=B)


def _gen_uniform(B: int, lo: int, hi: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    return [rng.randint(lo, hi) for _ in range(B)]


def make_packet_router_cfg(B: int, blk_ins: int = 64, seed: int = 100) -> CFGWorkload:
    """8-block data-dependent packet/syscall classification tree with hybrid affine+nonlin blocks."""
    blocks = [
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 0) + gen_nonlin_epilogue(4, 1, 17, seed + 10), TERM_BRANCH_BIT, cond_reg=1, cond_shift=0, target_true=1, target_false=2),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 1) + gen_nonlin_epilogue(4, 1, 17, seed + 11), TERM_BRANCH_BIT, cond_reg=2, cond_shift=1, target_true=3, target_false=4),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 2) + gen_nonlin_epilogue(4, 1, 17, seed + 12), TERM_BRANCH_BIT, cond_reg=3, cond_shift=2, target_true=5, target_false=6),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 3), TERM_HALT),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 4), TERM_JUMP, target_true=7),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 5), TERM_HALT),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 6), TERM_JUMP, target_true=7),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 7) + gen_nonlin_epilogue(4, 1, 17, seed + 17), TERM_HALT),
    ]
    return CFGWorkload("packet_router_8blk", "branch_cfg", blocks, [0] * B, None, 16, 10, seed)


def make_syscall_fsm_cfg(B: int, blk_ins: int = 48, seed: int = 200) -> CFGWorkload:
    """6-block cyclic hybrid affine/non-linear OS state machine with early exits."""
    blocks = [
        BlockSpec(gen_affine_slice(blk_ins, 1, 20, seed + 0) + gen_nonlin_epilogue(4, 1, 20, seed + 10), TERM_BRANCH_BIT, cond_reg=1, cond_shift=0, target_true=1, target_false=2),
        BlockSpec(gen_affine_slice(blk_ins, 1, 20, seed + 1) + gen_nonlin_epilogue(4, 1, 20, seed + 11), TERM_BRANCH_BIT, cond_reg=2, cond_shift=1, target_true=3, target_false=4),
        BlockSpec(gen_affine_slice(blk_ins, 1, 20, seed + 2), TERM_BRANCH_LT, cond_reg=3, target_true=5, target_false=1, cond_imm=(1 << 62)),
        BlockSpec(gen_affine_slice(blk_ins, 1, 20, seed + 3), TERM_BRANCH_BIT, cond_reg=4, cond_shift=2, target_true=0, target_false=5),
        BlockSpec(gen_affine_slice(blk_ins, 1, 20, seed + 4) + gen_nonlin_epilogue(4, 1, 20, seed + 14), TERM_HALT),
        BlockSpec(gen_affine_slice(blk_ins, 1, 20, seed + 5), TERM_HALT),
    ]
    return CFGWorkload("syscall_fsm_6blk_hybrid", "branch_cfg", blocks, [0] * B, None, 12, 10, seed)


def make_loop_cfg(name: str, B: int, reg_hi: int, blk_ins: int, loop_cnts: List[int], seed: int) -> CFGWorkload:
    """Multi-block CFG: bounded affine self-loop -> non-linear TLB/hash epilogue -> branch to hit/miss handler."""
    blocks = [
        BlockSpec(gen_affine_slice(blk_ins, 1, reg_hi, seed + 0), TERM_LOOP_DEC, cond_reg=0, target_true=0, target_false=1),
        BlockSpec(gen_nonlin_epilogue(6, 1, reg_hi, seed + 1) + gen_affine_slice(32, 1, reg_hi, seed + 2), TERM_BRANCH_BIT, cond_reg=1, cond_shift=0, target_true=2, target_false=3),
        BlockSpec(gen_affine_slice(32, 1, reg_hi, seed + 3), TERM_HALT),
        BlockSpec(gen_affine_slice(24, 1, reg_hi, seed + 4), TERM_HALT),
    ]
    return CFGWorkload(name, "loop_cfg", blocks, [0] * B, loop_cnts, 300, 10, seed)


def make_tiny_branch_adv(B: int, seed: int = 900) -> CFGWorkload:
    blocks = [
        BlockSpec(gen_affine_slice(4, 1, 10, seed + 0), TERM_BRANCH_BIT, cond_reg=1, cond_shift=0, target_true=1, target_false=HALT_PC),
        BlockSpec(gen_affine_slice(4, 1, 10, seed + 1), TERM_HALT),
    ]
    return CFGWorkload("tiny_branch_adv", "adversarial", blocks, [0] * B, None, 2, 10, seed)


def build_v83_workloads(B: int = 1024) -> List[CFGWorkload]:
    return [
        make_packet_router_cfg(B, blk_ins=64, seed=101),
        make_syscall_fsm_cfg(B, blk_ins=48, seed=201),
        make_loop_cfg("pagewalk_heavy_tail_hot16", B, 17, 96, _gen_heavy_tail(B, 0.05, 4, 128, 255, 301), 301),
        make_loop_cfg("pagewalk_zipf_hot16", B, 17, 96, _gen_zipf(B, 255, 1.6, 302), 302),
        make_loop_cfg("retry_uniform_hot16", B, 17, 96, _gen_uniform(B, 0, 255, 303), 303),
        make_loop_cfg("retry_uniform_dense", B, 63, 96, _gen_uniform(B, 0, 255, 304), 304),
        make_tiny_branch_adv(B, seed=901),
    ]


def exact_two_sided_sign_p(wins: int, n: int) -> float:
    if n == 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


def run_v83_crossover(reps: int = 15, B: int = 1024, out_csv: Optional[Path] = None) -> List[Dict[str, object]]:
    lib = build_and_load_lib_v83()
    workloads = build_v83_workloads(B=B)
    modes = [MODE_SCALAR_CFG, MODE_SIMT_DIVERGENT, MODE_CFG_PC_COMPACT, MODE_CFG_DYADIC, MODE_AUTO]
    pol = PolicyV83()

    rows: List[Dict[str, object]] = []
    for wl in workloads:
        for m in modes:
            run_v83_cfg(wl.blocks, wl.init_pc, wl.max_steps, wl.init_loop_cnt, mode=m, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib)

        samples: Dict[int, List[Tuple[float, float, float, float, float, int, int, int]]] = {m: [] for m in modes}
        digests: Dict[int, int] = {}

        for r in range(reps):
            order = modes[r % len(modes):] + modes[:r % len(modes)]
            for m in order:
                res = run_v83_cfg(wl.blocks, wl.init_pc, wl.max_steps, wl.init_loop_cnt, mode=m, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib)
                digests[m] = res.state_xor_64
                samples[m].append((
                    res.total_us,
                    res.compile_us,
                    res.exec_us,
                    res.tx_abort_us,
                    res.g_eff_ops_per_sec,
                    res.mode_selected,
                    res.supersteps,
                    res.dyadic_collapses,
                ))

        ref_dg = digests[MODE_SCALAR_CFG]
        for m, dg in digests.items():
            if dg != ref_dg:
                raise AssertionError(f"Digest mismatch on {wl.name}: scalar=0x{ref_dg:016x} vs {MODE_NAMES[m]}=0x{dg:016x}")

        sc_med = statistics.median(s[0] for s in samples[MODE_SCALAR_CFG])
        simt_med = statistics.median(s[0] for s in samples[MODE_SIMT_DIVERGENT])
        pc_med = statistics.median(s[0] for s in samples[MODE_CFG_PC_COMPACT])

        auto_vs_sc_wins = sum(1 for a, b in zip(samples[MODE_AUTO], samples[MODE_SCALAR_CFG]) if a[0] < b[0])
        auto_vs_sc_p = exact_two_sided_sign_p(auto_vs_sc_wins, reps)
        auto_vs_pc_wins = sum(1 for a, b in zip(samples[MODE_AUTO], samples[MODE_CFG_PC_COMPACT]) if a[0] < b[0])
        auto_vs_pc_p = exact_two_sided_sign_p(auto_vs_pc_wins, reps)

        for m in modes:
            sc = samples[m]
            tots = [s[0] for s in sc]
            tot_p50 = statistics.median(tots)
            tot_p95 = percentile(tots, 0.95)
            rows.append({
                "workload": wl.name,
                "category": wl.category,
                "n_blocks": len(wl.blocks),
                "batch_size": B,
                "mode": MODE_NAMES[m],
                "mode_selected": MODE_NAMES[sc[0][5]],
                "supersteps": sc[0][6],
                "dyadic_collapses": sc[0][7],
                "compile_us": round(statistics.median(s[1] for s in sc), 2),
                "exec_us": round(statistics.median(s[2] for s in sc), 2),
                "tx_abort_us": round(statistics.median(s[3] for s in sc), 2),
                "p50_total_us": round(tot_p50, 2),
                "p95_total_us": round(tot_p95, 2),
                "speedup_vs_scalar": round(sc_med / tot_p50, 3),
                "speedup_vs_simt": round(simt_med / tot_p50, 3),
                "speedup_vs_pc_compact": round(pc_med / tot_p50, 3),
                "auto_vs_sc_wins": auto_vs_sc_wins if m == MODE_AUTO else "",
                "auto_vs_sc_p": round(auto_vs_sc_p, 6) if m == MODE_AUTO else "",
                "auto_vs_pc_wins": auto_vs_pc_wins if m == MODE_AUTO else "",
                "auto_vs_pc_p": round(auto_vs_pc_p, 6) if m == MODE_AUTO else "",
                "g_eff_ops_per_sec": round(statistics.median(s[4] for s in sc), 3),
                "state_xor_64": f"0x{ref_dg:016x}",
            })

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows


def run_v83_search_comparison(reps: int = 5, B: int = 1024, budget: int = 16, out_csv: Optional[Path] = None) -> List[Dict[str, object]]:
    """Equal-budget comparison of Random Search vs. Coordinate Ascent vs. Evolutionary Search on disjoint Train/Test."""
    lib = build_and_load_lib_v83()

    train_suite = [
        make_packet_router_cfg(B, blk_ins=48, seed=1101),
        make_syscall_fsm_cfg(B, blk_ins=36, seed=1102),
        make_loop_cfg("tr_tail", B, 17, 72, _gen_heavy_tail(B, 0.06, 4, 96, 200, 1103), 1103),
        make_loop_cfg("tr_unif", B, 32, 72, _gen_uniform(B, 0, 180, 1104), 1104),
    ]
    test_suite = [
        make_packet_router_cfg(B, blk_ins=72, seed=2101),
        make_syscall_fsm_cfg(B, blk_ins=56, seed=2102),
        make_loop_cfg("te_zipf", B, 17, 108, _gen_zipf(B, 255, 1.5, 2103), 2103),
        make_loop_cfg("te_unif_dense", B, 48, 108, _gen_uniform(B, 0, 255, 2104), 2104),
    ]

    def eval_suite(suite: Sequence[CFGWorkload], mode: int, pol: PolicyV83) -> float:
        meds = []
        for wl in suite:
            run_v83_cfg(wl.blocks, wl.init_pc, wl.max_steps, wl.init_loop_cnt, mode=mode, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib)
            ts = [
                run_v83_cfg(wl.blocks, wl.init_pc, wl.max_steps, wl.init_loop_cnt, mode=mode, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib).total_us
                for _ in range(reps)
            ]
            meds.append(statistics.median(ts))
        return math.exp(sum(math.log(v) for v in meds) / len(meds))

    dens_grid = [150, 250, 350, 450, 550, 650]
    comp_grid = [350, 500, 650, 800, 950]
    fuse_grid = [4, 8, 16, 32]
    mint_grid = [2, 4, 8, 16]

    # 1. Random Search (exact budget = 16)
    rng_r = random.Random(20261)
    best_rand_pol, best_rand_tr = PolicyV83(), float("inf")
    for _ in range(budget):
        cand = PolicyV83(rng_r.choice(dens_grid), rng_r.choice(comp_grid), rng_r.choice(fuse_grid), rng_r.choice(mint_grid), 1)
        val = eval_suite(train_suite, MODE_AUTO, cand)
        if val < best_rand_tr:
            best_rand_tr, best_rand_pol = val, cand

    # 2. Coordinate Ascent (exact budget = 16)
    cur_pol = PolicyV83(350, 700, 8, 4, 1)
    best_coord_tr = eval_suite(train_suite, MODE_AUTO, cur_pol)
    evals_used = 1
    coord_specs = [
        ("density_thresh_permille", dens_grid),
        ("compact_thresh_permille", comp_grid),
        ("min_blk_instr_for_fuse", fuse_grid),
        ("min_t_for_dyadic", mint_grid),
    ]
    for attr, grid in coord_specs:
        for v in grid:
            if evals_used >= budget:
                break
            if getattr(cur_pol, attr) == v:
                continue
            kw = {
                "density_thresh_permille": cur_pol.density_thresh_permille,
                "compact_thresh_permille": cur_pol.compact_thresh_permille,
                "min_blk_instr_for_fuse": cur_pol.min_blk_instr_for_fuse,
                "min_t_for_dyadic": cur_pol.min_t_for_dyadic,
                "delta_rollback": 1,
            }
            kw[attr] = v
            cand = PolicyV83(**kw)
            val = eval_suite(train_suite, MODE_AUTO, cand)
            evals_used += 1
            if val < best_coord_tr:
                best_coord_tr, cur_pol = val, cand
    best_coord_pol = cur_pol

    # 3. Evolutionary Search (4 generations x 4 offspring = exact budget 16)
    rng_e = random.Random(20262)
    best_evo_pol = PolicyV83(350, 700, 8, 4, 1)
    best_evo_tr = float("inf")
    for _gen in range(4):
        pop = []
        for _ in range(4):
            cand = PolicyV83(
                density_thresh_permille=max(150, min(650, best_evo_pol.density_thresh_permille + rng_e.choice([-100, 0, 100]))),
                compact_thresh_permille=max(350, min(950, best_evo_pol.compact_thresh_permille + rng_e.choice([-150, 0, 150]))),
                min_blk_instr_for_fuse=rng_e.choice(fuse_grid),
                min_t_for_dyadic=rng_e.choice(mint_grid),
                delta_rollback=1,
            )
            pop.append((eval_suite(train_suite, MODE_AUTO, cand), cand))
        pop.sort(key=lambda x: x[0])
        if pop[0][0] < best_evo_tr:
            best_evo_tr, best_evo_pol = pop[0]

    candidates = [
        ("scalar_baseline", MODE_SCALAR_CFG, PolicyV83(), 0),
        ("cfg_pc_compact_only", MODE_CFG_PC_COMPACT, PolicyV83(), 0),
        ("v83_auto_default", MODE_AUTO, PolicyV83(), 0),
        ("v83_no_delta", MODE_AUTO, PolicyV83(delta_rollback=0), 0),
        ("random_search_b16", MODE_AUTO, best_rand_pol, budget),
        ("coord_ascent_b16", MODE_AUTO, best_coord_pol, evals_used),
        ("evo_search_b16", MODE_AUTO, best_evo_pol, budget),
    ]

    rows: List[Dict[str, object]] = []
    tr_base, te_base = None, None
    for name, mode, pol, ev in candidates:
        tr_gm = eval_suite(train_suite, mode, pol)
        te_gm = eval_suite(test_suite, mode, pol)
        if name == "scalar_baseline":
            tr_base, te_base = tr_gm, te_gm
        rows.append({
            "method": name,
            "eval_budget": ev,
            "density_thresh_permille": pol.density_thresh_permille,
            "compact_thresh_permille": pol.compact_thresh_permille,
            "min_blk_instr_for_fuse": pol.min_blk_instr_for_fuse,
            "min_t_for_dyadic": pol.min_t_for_dyadic,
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
    cu = emit_cuda_v83_megakernel(here / "gno_v83_cfg_megakernel.cu")
    print(f"Emitted CUDA reference megakernel: {cu}")

    print("\n=== v8.3 CFG Tensor-ISA A/B Benchmark (B=1024, reps=15) ===")
    rows = run_v83_crossover(reps=15, B=1024, out_csv=here / "crossover-v83.csv")
    for r in rows:
        print(
            f"{r['workload']:<26} {r['mode']:<15} sel={r['mode_selected']:<14} "
            f"ss={r['supersteps']:>3} col={r['dyadic_collapses']:>2} "
            f"p50={r['p50_total_us']:>8.2f}us p95={r['p95_total_us']:>8.2f}us "
            f"vs_sc={r['speedup_vs_scalar']:>6.2f}x vs_simt={r['speedup_vs_simt']:>7.2f}x vs_pc={r['speedup_vs_pc_compact']:>6.2f}x"
        )

    print("\n=== v8.3 Equal-Budget Search Comparison (Train vs Held-Out Test, B=1024, reps=5, budget=16) ===")
    srows = run_v83_search_comparison(reps=5, B=1024, budget=16, out_csv=here / "search-compare-v83.csv")
    for r in srows:
        print(
            f"{r['method']:<22} bgt={r['eval_budget']:>2} "
            f"train={r['train_geomean_us']:>7.2f}us ({r['train_vs_scalar']:>5.2f}x) "
            f"test={r['test_geomean_us']:>7.2f}us ({r['test_vs_scalar']:>5.2f}x)"
        )


if __name__ == "__main__":
    main()
