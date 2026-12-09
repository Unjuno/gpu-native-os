"""Paired interleaved A/B benchmark suite and equal-budget 3-way search method
comparison (Random Search vs. Coordinate Ascent vs. Evolutionary Search) on
strictly disjoint Train / Held-Out Test CFG+Memory suites for v8.4.
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from experiments.v84.runtime import (
    HALT_PC,
    MODE_AUTO,
    MODE_CFG_CYCLE_DYADIC_MEM,
    MODE_CFG_PC_COMPACT_MEM,
    MODE_NAMES,
    MODE_SCALAR_CFG_MEM,
    MODE_SIMT_DIVERGENT_MEM,
    OP_LOAD_IND,
    TERM_BRANCH_BIT,
    TERM_BRANCH_LT,
    TERM_HALT,
    TERM_JUMP,
    TERM_LOOP_DEC,
    BlockSpec,
    PolicyV84,
    build_and_load_lib_v84,
    emit_cuda_v84_megakernel,
    gen_affine_slice,
    gen_mem_rmw_epilogue,
    gen_nonlin_epilogue,
    run_v84_cfg_mem,
)


@dataclass(frozen=True)
class CycleMemWorkload:
    name: str
    category: str
    blocks: List[BlockSpec]
    init_pc: List[int]
    init_loop_cnt: Optional[List[int]]
    mem_words: int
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


def make_multiblock_cycle_mem_cfg(
    name: str,
    B: int,
    cycle_len: int,
    reg_hi: int,
    blk_ins: int,
    loop_cnts: List[int],
    mem_words: int,
    max_steps: int,
    seed: int,
) -> CycleMemWorkload:
    """Multi-block affine cycle (B0 -> B1 -> ... -> B_{m-1} -> B0) -> non-linear + indirect memory RMW -> branch."""
    blocks: List[BlockSpec] = []
    for i in range(cycle_len - 1):
        blocks.append(BlockSpec(gen_affine_slice(blk_ins, 1, reg_hi, seed + i), TERM_JUMP, target_true=i + 1))
    blocks.append(
        BlockSpec(
            gen_affine_slice(blk_ins, 1, reg_hi, seed + cycle_len - 1),
            TERM_LOOP_DEC,
            cond_reg=0,
            target_true=0,
            target_false=cycle_len,
        )
    )
    ep_idx = cycle_len
    blocks.append(
        BlockSpec(
            gen_nonlin_epilogue(4, 1, reg_hi, seed + 20) + gen_mem_rmw_epilogue(1, 2, 3, 0),
            TERM_BRANCH_BIT,
            cond_reg=3,
            cond_shift=0,
            target_true=ep_idx + 1,
            target_false=ep_idx + 2,
        )
    )
    blocks.append(BlockSpec(gen_affine_slice(24, 1, reg_hi, seed + 30) + gen_mem_rmw_epilogue(4, 5, 6, 1), TERM_HALT))
    blocks.append(BlockSpec(gen_affine_slice(20, 1, reg_hi, seed + 31), TERM_HALT))
    return CycleMemWorkload(name, f"cycle_{cycle_len}blk_mem", blocks, [0] * B, loop_cnts, mem_words, max_steps, 0, seed)


def make_tx_kv_branch_cfg(name: str, B: int, blk_ins: int, mem_words: int, seed: int) -> CycleMemWorkload:
    """6-block branching OS KV/descriptor transaction CFG with dynamic indirect load/store."""
    blocks = [
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 0) + gen_mem_rmw_epilogue(1, 2, 3, 0), TERM_BRANCH_BIT, cond_reg=3, cond_shift=0, target_true=1, target_false=2),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 1) + gen_nonlin_epilogue(4, 1, 17, seed + 11), TERM_BRANCH_LT, cond_reg=2, target_true=3, target_false=4, cond_imm=(1 << 63)),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 2) + gen_mem_rmw_epilogue(4, 5, 6, 3), TERM_JUMP, target_true=5),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 3) + gen_mem_rmw_epilogue(2, 6, 7, 5), TERM_HALT),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 4), TERM_JUMP, target_true=5),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 5) + gen_nonlin_epilogue(4, 1, 17, seed + 15), TERM_HALT),
    ]
    return CycleMemWorkload(name, "tx_kv_mem", blocks, [0] * B, None, mem_words, 16, 0, seed)


def make_tiny_mem_branch_adv(B: int, seed: int = 940) -> CycleMemWorkload:
    blocks = [
        BlockSpec(gen_affine_slice(3, 1, 10, seed + 0) + [(OP_LOAD_IND, 2, 1, 0)], TERM_BRANCH_BIT, cond_reg=2, cond_shift=0, target_true=1, target_false=HALT_PC),
        BlockSpec(gen_affine_slice(4, 1, 10, seed + 1), TERM_HALT),
    ]
    return CycleMemWorkload("tiny_mem_branch_adv", "adversarial", blocks, [0] * B, None, 1024, 2, 0, seed)


def build_v84_workloads(B: int = 1024) -> List[CycleMemWorkload]:
    return [
        make_multiblock_cycle_mem_cfg("pipeline_3blk_heavy_tail", B, 3, 17, 32, _gen_heavy_tail(B, 0.05, 4, 48, 120, 401), 4096, 400, 401),
        make_multiblock_cycle_mem_cfg("pipeline_3blk_uniform", B, 3, 17, 32, _gen_uniform(B, 0, 120, 402), 4096, 400, 402),
        make_multiblock_cycle_mem_cfg("pipeline_4blk_zipf_hot16", B, 4, 17, 24, _gen_zipf(B, 100, 1.5, 403), 4096, 450, 403),
        make_multiblock_cycle_mem_cfg("selfloop_1blk_mem_occ", B, 1, 17, 64, _gen_uniform(B, 0, 180, 404), 2048, 220, 404),
        make_tx_kv_branch_cfg("tx_kv_low_contention", B, 48, 8192, 501),
        make_tx_kv_branch_cfg("tx_kv_high_contention", B, 48, 256, 502),
        make_tiny_mem_branch_adv(B, seed=941),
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


def run_v84_crossover(reps: int = 15, B: int = 1024, out_csv: Optional[Path] = None) -> List[Dict[str, object]]:
    lib = build_and_load_lib_v84()
    workloads = build_v84_workloads(B=B)
    modes = [MODE_SCALAR_CFG_MEM, MODE_SIMT_DIVERGENT_MEM, MODE_CFG_PC_COMPACT_MEM, MODE_CFG_CYCLE_DYADIC_MEM, MODE_AUTO]
    pol = PolicyV84()

    rows: List[Dict[str, object]] = []
    for wl in workloads:
        for m in modes:
            run_v84_cfg_mem(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=m, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib)

        samples: Dict[int, List[Tuple[float, float, float, float, float, int, int, int, int, int, int]]] = {m: [] for m in modes}
        digests: Dict[int, int] = {}

        for r in range(reps):
            order = modes[r % len(modes):] + modes[:r % len(modes)]
            for m in order:
                res = run_v84_cfg_mem(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=m, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib)
                digests[m] = res.state_xor_64
                samples[m].append((
                    res.total_us,
                    res.compile_us,
                    res.exec_us,
                    res.tx_commit_us,
                    res.g_eff_ops_per_sec,
                    res.mode_selected,
                    res.supersteps,
                    res.cycle_collapses,
                    res.max_cycle_len_collapsed,
                    res.tx_aborted,
                    res.tx_conflicts,
                ))

        ref_dg = digests[MODE_SCALAR_CFG_MEM]
        for m, dg in digests.items():
            if dg != ref_dg:
                raise AssertionError(f"Digest mismatch on {wl.name}: scalar=0x{ref_dg:016x} vs {MODE_NAMES[m]}=0x{dg:016x}")

        sc_med = statistics.median(s[0] for s in samples[MODE_SCALAR_CFG_MEM])
        simt_med = statistics.median(s[0] for s in samples[MODE_SIMT_DIVERGENT_MEM])
        pc_med = statistics.median(s[0] for s in samples[MODE_CFG_PC_COMPACT_MEM])

        auto_vs_sc_wins = sum(1 for a, b in zip(samples[MODE_AUTO], samples[MODE_SCALAR_CFG_MEM]) if a[0] < b[0])
        auto_vs_sc_p = exact_two_sided_sign_p(auto_vs_sc_wins, reps)
        auto_vs_pc_wins = sum(1 for a, b in zip(samples[MODE_AUTO], samples[MODE_CFG_PC_COMPACT_MEM]) if a[0] < b[0])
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
                "mem_words": wl.mem_words,
                "batch_size": B,
                "mode": MODE_NAMES[m],
                "mode_selected": MODE_NAMES[sc[0][5]],
                "supersteps": sc[0][6],
                "cycle_collapses": sc[0][7],
                "max_cycle_len": sc[0][8],
                "tx_aborted": sc[0][9],
                "tx_conflicts": sc[0][10],
                "abort_rate_pct": round(100.0 * sc[0][9] / B, 2),
                "compile_us": round(statistics.median(s[1] for s in sc), 2),
                "exec_us": round(statistics.median(s[2] for s in sc), 2),
                "tx_commit_us": round(statistics.median(s[3] for s in sc), 2),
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


def run_v84_search_comparison(reps: int = 5, B: int = 1024, budget: int = 16, out_csv: Optional[Path] = None) -> List[Dict[str, object]]:
    lib = build_and_load_lib_v84()

    train_suite = [
        make_multiblock_cycle_mem_cfg("tr_cyc3_tail", B, 3, 17, 24, _gen_heavy_tail(B, 0.05, 4, 40, 100, 1401), 4096, 350, 1401),
        make_multiblock_cycle_mem_cfg("tr_cyc2_unif", B, 2, 24, 32, _gen_uniform(B, 0, 100, 1402), 2048, 260, 1402),
        make_tx_kv_branch_cfg("tr_kv_low", B, 40, 4096, 1403),
        make_tx_kv_branch_cfg("tr_kv_high", B, 40, 256, 1404),
    ]
    test_suite = [
        make_multiblock_cycle_mem_cfg("te_cyc4_zipf", B, 4, 17, 28, _gen_zipf(B, 110, 1.5, 2401), 4096, 480, 2401),
        make_multiblock_cycle_mem_cfg("te_cyc3_unif", B, 3, 32, 36, _gen_uniform(B, 0, 120, 2402), 4096, 400, 2402),
        make_tx_kv_branch_cfg("te_kv_low", B, 56, 8192, 2403),
        make_tx_kv_branch_cfg("te_kv_high", B, 56, 256, 2404),
    ]

    def eval_suite(suite: Sequence[CycleMemWorkload], mode: int, pol: PolicyV84) -> float:
        meds = []
        for wl in suite:
            run_v84_cfg_mem(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=mode, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib)
            ts = [
                run_v84_cfg_mem(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=mode, policy=pol, tx_abort_every=wl.tx_abort_every, seed=wl.seed, lib=lib).total_us
                for _ in range(reps)
            ]
            meds.append(statistics.median(ts))
        return math.exp(sum(math.log(v) for v in meds) / len(meds))

    dens_grid = [150, 250, 350, 450, 550, 650]
    comp_grid = [350, 500, 650, 800, 950]
    fuse_grid = [4, 8, 16, 32]
    mint_grid = [2, 4, 8, 16]

    # 1. Random Search (budget = 16)
    rng_r = random.Random(20401)
    best_rand_pol, best_rand_tr = PolicyV84(), float("inf")
    for _ in range(budget):
        cand = PolicyV84(rng_r.choice(dens_grid), rng_r.choice(comp_grid), rng_r.choice(fuse_grid), rng_r.choice(mint_grid), 1)
        val = eval_suite(train_suite, MODE_AUTO, cand)
        if val < best_rand_tr:
            best_rand_tr, best_rand_pol = val, cand

    # 2. Coordinate Ascent (budget = 16)
    cur_pol = PolicyV84(350, 700, 8, 4, 1)
    best_coord_tr = eval_suite(train_suite, MODE_AUTO, cur_pol)
    evals_used = 1
    for attr, grid in [
        ("density_thresh_permille", dens_grid),
        ("compact_thresh_permille", comp_grid),
        ("min_blk_instr_for_fuse", fuse_grid),
        ("min_t_for_dyadic", mint_grid),
    ]:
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
            cand = PolicyV84(**kw)
            val = eval_suite(train_suite, MODE_AUTO, cand)
            evals_used += 1
            if val < best_coord_tr:
                best_coord_tr, cur_pol = val, cand
    best_coord_pol = cur_pol

    # 3. Evolutionary Search (4x4 = 16)
    rng_e = random.Random(20402)
    best_evo_pol = PolicyV84(350, 700, 8, 4, 1)
    best_evo_tr = float("inf")
    for _ in range(4):
        pop = []
        for _ in range(4):
            cand = PolicyV84(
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
        ("scalar_baseline", MODE_SCALAR_CFG_MEM, PolicyV84(), 0),
        ("cfg_pc_compact_only", MODE_CFG_PC_COMPACT_MEM, PolicyV84(), 0),
        ("v84_auto_default", MODE_AUTO, PolicyV84(), 0),
        ("v84_no_delta", MODE_AUTO, PolicyV84(delta_rollback=0), 0),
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
    cu = emit_cuda_v84_megakernel(here / "gno_v84_cycle_mem_megakernel.cu")
    print(f"Emitted CUDA reference megakernel: {cu}")

    print("\n=== v8.4 Cycle+Mem Tensor-ISA A/B Benchmark (B=1024, reps=15) ===")
    rows = run_v84_crossover(reps=15, B=1024, out_csv=here / "crossover-v84.csv")
    for r in rows:
        print(
            f"{r['workload']:<26} {r['mode']:<15} sel={r['mode_selected']:<14} "
            f"ss={r['supersteps']:>3} cyc={r['cycle_collapses']:>1}(m={r['max_cycle_len']}) "
            f"abt={r['abort_rate_pct']:>5.1f}% p50={r['p50_total_us']:>8.2f}us "
            f"vs_sc={r['speedup_vs_scalar']:>6.2f}x vs_simt={r['speedup_vs_simt']:>7.2f}x vs_pc={r['speedup_vs_pc_compact']:>6.2f}x"
        )

    print("\n=== v8.4 Equal-Budget Search Comparison (Train vs Held-Out Test, B=1024, reps=5, budget=16) ===")
    srows = run_v84_search_comparison(reps=5, B=1024, budget=16, out_csv=here / "search-compare-v84.csv")
    for r in srows:
        print(
            f"{r['method']:<22} bgt={r['eval_budget']:>2} "
            f"train={r['train_geomean_us']:>7.2f}us ({r['train_vs_scalar']:>5.2f}x) "
            f"test={r['test_geomean_us']:>7.2f}us ({r['test_vs_scalar']:>5.2f}x)"
        )


if __name__ == "__main__":
    main()
