"""Paired interleaved A/B benchmark suite and equal-budget 3-way search method
comparison (Random Search vs. Coordinate Ascent vs. Evolutionary Search) on
strictly disjoint Train / Held-Out Test contention suites for v8.5.
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from experiments.v85_occ_wave.runtime import (
    MODE_AUTO,
    MODE_NAMES,
    MODE_OCC_ADAPTIVE_WAVE,
    MODE_OCC_FIXED_FULL,
    MODE_SCALAR_SERIAL,
    MODE_SIMT_FIXED_WAVE,
    OP_LOAD_IND,
    TERM_BRANCH_BIT,
    TERM_BRANCH_LT,
    TERM_HALT,
    TERM_JUMP,
    TERM_LOOP_DEC,
    BlockSpec,
    PolicyV85,
    build_and_load_lib_v85,
    emit_cuda_v85_megakernel,
    gen_affine_slice,
    gen_mem_rmw_epilogue,
    gen_nonlin_epilogue,
    run_v85_occ_wave,
)


@dataclass(frozen=True)
class OccWaveWorkload:
    name: str
    category: str
    blocks: List[BlockSpec]
    init_pc: List[int]
    init_loop_cnt: Optional[List[int]]
    mem_words: int
    max_steps: int
    seed: int


def _gen_heavy_tail(B: int, tail_frac: float, short_hi: int, tail_lo: int, tail_hi: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    return [rng.randint(tail_lo, tail_hi) if rng.random() < tail_frac else rng.randint(1, short_hi) for _ in range(B)]


def _gen_uniform(B: int, lo: int, hi: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    return [rng.randint(lo, hi) for _ in range(B)]


def make_tx_kv_cfg(name: str, B: int, blk_ins: int, mem_words: int, seed: int) -> OccWaveWorkload:
    blocks = [
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 0) + gen_mem_rmw_epilogue(1, 2, 3, 0), TERM_BRANCH_BIT, cond_reg=3, cond_shift=0, target_true=1, target_false=2),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 1) + gen_nonlin_epilogue(4, 1, 17, seed + 11), TERM_BRANCH_LT, cond_reg=2, target_true=3, target_false=4, cond_imm=(1 << 63)),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 2) + gen_mem_rmw_epilogue(4, 5, 6, 3), TERM_JUMP, target_true=5),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 3) + gen_mem_rmw_epilogue(2, 6, 7, 5), TERM_HALT),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 4), TERM_JUMP, target_true=5),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 5) + gen_nonlin_epilogue(4, 1, 17, seed + 15), TERM_HALT),
    ]
    return OccWaveWorkload(name, "tx_kv_occ", blocks, [0] * B, None, mem_words, 16, seed)


def make_cycle_mem_cfg(
    name: str,
    B: int,
    cycle_len: int,
    blk_ins: int,
    loop_cnts: List[int],
    mem_words: int,
    max_steps: int,
    seed: int,
) -> OccWaveWorkload:
    blocks: List[BlockSpec] = []
    for i in range(cycle_len - 1):
        blocks.append(BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + i), TERM_JUMP, target_true=i + 1))
    blocks.append(
        BlockSpec(
            gen_affine_slice(blk_ins, 1, 17, seed + cycle_len - 1),
            TERM_LOOP_DEC,
            cond_reg=0,
            target_true=0,
            target_false=cycle_len,
        )
    )
    ep = cycle_len
    blocks.append(
        BlockSpec(
            gen_nonlin_epilogue(4, 1, 17, seed + 20) + gen_mem_rmw_epilogue(1, 2, 3, 0),
            TERM_BRANCH_BIT,
            cond_reg=3,
            cond_shift=0,
            target_true=ep + 1,
            target_false=ep + 2,
        )
    )
    blocks.append(BlockSpec(gen_affine_slice(24, 1, 17, seed + 30) + gen_mem_rmw_epilogue(4, 5, 6, 1), TERM_HALT))
    blocks.append(BlockSpec(gen_affine_slice(20, 1, 17, seed + 31), TERM_HALT))
    return OccWaveWorkload(name, f"cycle{cycle_len}_occ", blocks, [0] * B, loop_cnts, mem_words, max_steps, seed)


def make_readonly_branch_cfg(name: str, B: int, blk_ins: int, mem_words: int, seed: int) -> OccWaveWorkload:
    blocks = [
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 0) + [(OP_LOAD_IND, 3, 1, 0)], TERM_BRANCH_BIT, cond_reg=3, cond_shift=0, target_true=1, target_false=2),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 1) + [(OP_LOAD_IND, 4, 2, 1)], TERM_HALT),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 2) + [(OP_LOAD_IND, 5, 3, 2)], TERM_HALT),
    ]
    return OccWaveWorkload(name, "readonly_mem", blocks, [0] * B, None, mem_words, 8, seed)


def build_v85_workloads(B: int = 1024) -> List[OccWaveWorkload]:
    return [
        make_tx_kv_cfg("kv_extreme_hot64", B, 48, 64, 511),
        make_tx_kv_cfg("kv_high_hot256", B, 48, 256, 512),
        make_tx_kv_cfg("kv_med_1024", B, 48, 1024, 513),
        make_tx_kv_cfg("kv_low_8192", B, 48, 8192, 514),
        make_cycle_mem_cfg("cycle3_mem_hot256", B, 3, 28, _gen_uniform(B, 0, 80, 515), 256, 260, 515),
        make_cycle_mem_cfg("cycle3_mem_low4096", B, 3, 28, _gen_heavy_tail(B, 0.05, 4, 48, 120, 516), 4096, 400, 516),
        make_readonly_branch_cfg("readonly_branch_zero_wr", B, 48, 1024, 517),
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


def run_v85_crossover(reps: int = 15, B: int = 1024, out_csv: Optional[Path] = None) -> List[Dict[str, object]]:
    lib = build_and_load_lib_v85()
    workloads = build_v85_workloads(B=B)
    modes = [MODE_SCALAR_SERIAL, MODE_SIMT_FIXED_WAVE, MODE_OCC_FIXED_FULL, MODE_OCC_ADAPTIVE_WAVE, MODE_AUTO]
    pol = PolicyV85()

    rows: List[Dict[str, object]] = []
    for wl in workloads:
        for m in modes:
            run_v85_occ_wave(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=m, policy=pol, seed=wl.seed, lib=lib)

        samples: Dict[int, List[Tuple[float, float, float, float, float, float, float, int, int, int, int, float, float]]] = {m: [] for m in modes}
        digests: Dict[int, int] = {}

        for r in range(reps):
            order = modes[r % len(modes):] + modes[:r % len(modes)]
            for m in order:
                res = run_v85_occ_wave(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=m, policy=pol, seed=wl.seed, lib=lib)
                digests[m] = res.state_xor_64
                samples[m].append((
                    res.total_us,
                    res.compile_us,
                    res.phase0_us,
                    res.exec_us,
                    res.commit_us,
                    res.m_committed_tx_per_sec,
                    res.g_eff_ops_per_sec,
                    res.mode_selected,
                    res.waves,
                    res.supersteps,
                    res.serial_fallback_tx,
                    res.recompute_ratio,
                    res.avg_window_size,
                ))

        ref_dg = digests[MODE_SCALAR_SERIAL]
        for m, dg in digests.items():
            if dg != ref_dg:
                raise AssertionError(f"Digest mismatch on {wl.name}: scalar=0x{ref_dg:016x} vs {MODE_NAMES[m]}=0x{dg:016x}")

        sc_med = statistics.median(s[0] for s in samples[MODE_SCALAR_SERIAL])
        simt_med = statistics.median(s[0] for s in samples[MODE_SIMT_FIXED_WAVE])
        fix_med = statistics.median(s[0] for s in samples[MODE_OCC_FIXED_FULL])

        auto_vs_sc_wins = sum(1 for a, b in zip(samples[MODE_AUTO], samples[MODE_SCALAR_SERIAL]) if a[0] < b[0])
        auto_vs_sc_p = exact_two_sided_sign_p(auto_vs_sc_wins, reps)
        auto_vs_fix_wins = sum(1 for a, b in zip(samples[MODE_AUTO], samples[MODE_OCC_FIXED_FULL]) if a[0] < b[0])
        auto_vs_fix_p = exact_two_sided_sign_p(auto_vs_fix_wins, reps)

        for m in modes:
            sc = samples[m]
            tots = [s[0] for s in sc]
            tot_p50 = statistics.median(tots)
            tot_p95 = percentile(tots, 0.95)
            tot_p99 = percentile(tots, 0.99)
            rows.append({
                "workload": wl.name,
                "category": wl.category,
                "mem_words": wl.mem_words,
                "batch_size": B,
                "mode": MODE_NAMES[m],
                "mode_selected": MODE_NAMES[sc[0][7]],
                "waves": sc[0][8],
                "supersteps": sc[0][9],
                "serial_fb_tx": sc[0][10],
                "recompute_ratio": round(sc[0][11], 3),
                "avg_window": round(sc[0][12], 2),
                "compile_us": round(statistics.median(s[1] for s in sc), 2),
                "phase0_us": round(statistics.median(s[2] for s in sc), 2),
                "exec_us": round(statistics.median(s[3] for s in sc), 2),
                "commit_us": round(statistics.median(s[4] for s in sc), 2),
                "p50_total_us": round(tot_p50, 2),
                "p95_total_us": round(tot_p95, 2),
                "p99_total_us": round(tot_p99, 2),
                "m_tx_per_sec": round(statistics.median(s[5] for s in sc), 3),
                "g_eff_ops_per_sec": round(statistics.median(s[6] for s in sc), 3),
                "speedup_vs_scalar": round(sc_med / tot_p50, 3),
                "speedup_vs_simt_fixed": round(simt_med / tot_p50, 3),
                "speedup_vs_occ_fixed": round(fix_med / tot_p50, 3),
                "auto_vs_sc_wins": auto_vs_sc_wins if m == MODE_AUTO else "",
                "auto_vs_sc_p": round(auto_vs_sc_p, 6) if m == MODE_AUTO else "",
                "auto_vs_fix_wins": auto_vs_fix_wins if m == MODE_AUTO else "",
                "auto_vs_fix_p": round(auto_vs_fix_p, 6) if m == MODE_AUTO else "",
                "state_xor_64": f"0x{ref_dg:016x}",
            })

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows


def run_v85_search_comparison(reps: int = 5, B: int = 1024, budget: int = 16, out_csv: Optional[Path] = None) -> List[Dict[str, object]]:
    lib = build_and_load_lib_v85()

    train_suite = [
        make_tx_kv_cfg("tr_kv_hot128", B, 40, 128, 1501),
        make_tx_kv_cfg("tr_kv_med1024", B, 40, 1024, 1502),
        make_cycle_mem_cfg("tr_cyc3_hot256", B, 3, 24, _gen_uniform(B, 0, 60, 1503), 256, 200, 1503),
        make_cycle_mem_cfg("tr_cyc2_low4096", B, 2, 28, _gen_heavy_tail(B, 0.05, 4, 40, 100, 1504), 4096, 250, 1504),
    ]
    test_suite = [
        make_tx_kv_cfg("te_kv_hot64", B, 52, 64, 2501),
        make_tx_kv_cfg("te_kv_hot512", B, 52, 512, 2502),
        make_cycle_mem_cfg("te_cyc3_hot128", B, 3, 32, _gen_uniform(B, 0, 80, 2503), 128, 260, 2503),
        make_cycle_mem_cfg("te_cyc3_low8192", B, 3, 32, _gen_heavy_tail(B, 0.05, 4, 48, 120, 2504), 8192, 400, 2504),
    ]

    def eval_suite(suite: Sequence[OccWaveWorkload], mode: int, pol: PolicyV85) -> float:
        meds = []
        for wl in suite:
            run_v85_occ_wave(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=mode, policy=pol, seed=wl.seed, lib=lib)
            ts = [
                run_v85_occ_wave(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=mode, policy=pol, seed=wl.seed, lib=lib).total_us
                for _ in range(reps)
            ]
            meds.append(statistics.median(ts))
        return math.exp(sum(math.log(v) for v in meds) / len(meds))

    init_w_grid = [32, 64, 128, 256]
    min_w_grid = [8, 16, 24, 32]
    headroom_grid = [1100, 1250, 1500, 1750]
    fb_grid = [0, 8, 12, 20, 32]

    # 1. Random Search (budget = 16)
    rng_r = random.Random(20501)
    best_rand_pol, best_rand_tr = PolicyV85(), float("inf")
    for _ in range(budget):
        cand = PolicyV85(
            init_window=rng_r.choice(init_w_grid),
            min_window=rng_r.choice(min_w_grid),
            headroom_permille=rng_r.choice(headroom_grid),
            serial_fallback_thresh=rng_r.choice(fb_grid),
            enable_prefix_hoist=1,
        )
        val = eval_suite(train_suite, MODE_AUTO, cand)
        if val < best_rand_tr:
            best_rand_tr, best_rand_pol = val, cand

    # 2. Coordinate Ascent (budget = 16)
    cur_pol = PolicyV85()
    best_coord_tr = eval_suite(train_suite, MODE_AUTO, cur_pol)
    evals_used = 1
    for attr, grid in [
        ("serial_fallback_thresh", fb_grid),
        ("init_window", init_w_grid),
        ("min_window", min_w_grid),
        ("headroom_permille", headroom_grid),
    ]:
        for v in grid:
            if evals_used >= budget:
                break
            if getattr(cur_pol, attr) == v:
                continue
            kw = {
                "init_window": cur_pol.init_window,
                "min_window": cur_pol.min_window,
                "headroom_permille": cur_pol.headroom_permille,
                "serial_fallback_thresh": cur_pol.serial_fallback_thresh,
                "enable_prefix_hoist": 1,
            }
            kw[attr] = v
            cand = PolicyV85(**kw)
            val = eval_suite(train_suite, MODE_AUTO, cand)
            evals_used += 1
            if val < best_coord_tr:
                best_coord_tr, cur_pol = val, cand
    best_coord_pol = cur_pol

    # 3. Evolutionary Search (4x4 = 16)
    rng_e = random.Random(20502)
    best_evo_pol = PolicyV85()
    best_evo_tr = float("inf")
    for _ in range(4):
        pop = []
        for _ in range(4):
            cand = PolicyV85(
                init_window=rng_e.choice(init_w_grid),
                min_window=rng_e.choice(min_w_grid),
                headroom_permille=max(1100, min(1750, best_evo_pol.headroom_permille + rng_e.choice([-250, 0, 250]))),
                serial_fallback_thresh=rng_e.choice(fb_grid),
                enable_prefix_hoist=1,
            )
            pop.append((eval_suite(train_suite, MODE_AUTO, cand), cand))
        pop.sort(key=lambda x: x[0])
        if pop[0][0] < best_evo_tr:
            best_evo_tr, best_evo_pol = pop[0]

    candidates = [
        ("scalar_serial", MODE_SCALAR_SERIAL, PolicyV85(), 0),
        ("occ_fixed_full", MODE_OCC_FIXED_FULL, PolicyV85(), 0),
        ("v85_no_hoist", MODE_AUTO, PolicyV85(enable_prefix_hoist=0), 0),
        ("v85_no_serial_fb", MODE_AUTO, PolicyV85(serial_fallback_thresh=0), 0),
        ("v85_auto_default", MODE_AUTO, PolicyV85(), 0),
        ("random_search_b16", MODE_AUTO, best_rand_pol, budget),
        ("coord_ascent_b16", MODE_AUTO, best_coord_pol, evals_used),
        ("evo_search_b16", MODE_AUTO, best_evo_pol, budget),
    ]

    rows: List[Dict[str, object]] = []
    tr_base, te_base = None, None
    for name, mode, pol, ev in candidates:
        tr_gm = eval_suite(train_suite, mode, pol)
        te_gm = eval_suite(test_suite, mode, pol)
        if name == "scalar_serial":
            tr_base, te_base = tr_gm, te_gm
        rows.append({
            "method": name,
            "eval_budget": ev,
            "init_window": pol.init_window,
            "min_window": pol.min_window,
            "headroom_permille": pol.headroom_permille,
            "serial_fallback_thresh": pol.serial_fallback_thresh,
            "enable_prefix_hoist": pol.enable_prefix_hoist,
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
    cu = emit_cuda_v85_megakernel(here / "gno_v85_occ_wave_megakernel.cu")
    print(f"Emitted CUDA reference megakernel: {cu}")

    print("\n=== v8.5 OCC-Wave Tensor-ISA A/B Benchmark (B=1024, reps=15) ===")
    rows = run_v85_crossover(reps=15, B=1024, out_csv=here / "crossover-v85.csv")
    for r in rows:
        print(
            f"{r['workload']:<24} {r['mode']:<15} waves={r['waves']:>4} fb={r['serial_fb_tx']:>4} "
            f"recomp={r['recompute_ratio']:>6.2f}x p0={r['phase0_us']:>6.1f}us "
            f"p50={r['p50_total_us']:>9.2f}us vs_sc={r['speedup_vs_scalar']:>6.2f}x "
            f"vs_fix={r['speedup_vs_occ_fixed']:>6.2f}x tx/s={r['m_tx_per_sec']:>6.3f}M"
        )

    print("\n=== v8.5 Equal-Budget Search Comparison (Train vs Held-Out Test, B=1024, reps=5, budget=16) ===")
    srows = run_v85_search_comparison(reps=5, B=1024, budget=16, out_csv=here / "search-compare-v85.csv")
    for r in srows:
        print(
            f"{r['method']:<20} bgt={r['eval_budget']:>2} "
            f"pol=({r['init_window']},{r['min_window']},{r['headroom_permille']},{r['serial_fallback_thresh']},{r['enable_prefix_hoist']}) "
            f"train={r['train_geomean_us']:>8.2f}us ({r['train_vs_scalar']:>5.2f}x) "
            f"test={r['test_geomean_us']:>8.2f}us ({r['test_vs_scalar']:>5.2f}x)"
        )


if __name__ == "__main__":
    main()
