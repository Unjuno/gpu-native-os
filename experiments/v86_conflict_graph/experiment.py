"""Paired interleaved A/B benchmark suite and equal-budget 3-way search method
comparison (Random Search vs. Coordinate Ascent vs. Evolutionary Search) on
strictly disjoint Train / Held-Out Test suites for v8.6.
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from experiments.v86_conflict_graph.runtime import (
    MODE_AUTO,
    MODE_NAMES,
    MODE_OCC_FIXED_FULL,
    MODE_OCC_INDEP_SET,
    MODE_OCC_PREFIX_V85,
    MODE_SCALAR_SERIAL,
    OP_ADDI,
    OP_ATOMIC_ADD_IND,
    OP_ATOMIC_XOR_IND,
    OP_LOAD_IND,
    OP_STORE_IND,
    OP_XOR,
    TERM_BRANCH_BIT,
    TERM_BRANCH_LT,
    TERM_HALT,
    TERM_JUMP,
    TERM_LOOP_DEC,
    BlockSpec,
    PolicyV86,
    build_and_load_lib_v86,
    emit_cuda_v86_megakernel,
    gen_affine_slice,
    gen_nonlin_epilogue,
    run_v86_conflict_graph,
)


@dataclass(frozen=True)
class ConflictGraphWorkload:
    name: str
    category: str
    blocks: List[BlockSpec]
    init_pc: List[int]
    init_loop_cnt: Optional[List[int]]
    mem_words: int
    max_steps: int
    seed: int


def _gen_uniform(B: int, lo: int, hi: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    return [rng.randint(lo, hi) for _ in range(B)]


def _gen_heavy_tail(B: int, tail_frac: float, short_hi: int, tail_lo: int, tail_hi: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    return [rng.randint(tail_lo, tail_hi) if rng.random() < tail_frac else rng.randint(1, short_hi) for _ in range(B)]


def make_untainted_kv_cfg(name: str, B: int, blk_ins: int, mem_words: int, seed: int) -> ConflictGraphWorkload:
    """Untainted KV RMW CFG: key regs (r1..r16) are never overwritten by LOAD_IND (which writes r20..r23)."""
    blocks = [
        BlockSpec(
            gen_affine_slice(blk_ins, 1, 17, seed + 0)
            + [
                (OP_LOAD_IND, 20, 1, 0),
                (OP_XOR, 20, 2, 0),
                (OP_ADDI, 20, 0, 0x9E3779B97F4A7C15),
                (OP_STORE_IND, 1, 20, 0),
            ],
            TERM_BRANCH_BIT,
            cond_reg=3,
            cond_shift=0,
            target_true=1,
            target_false=2,
        ),
        BlockSpec(
            gen_affine_slice(blk_ins, 1, 17, seed + 1)
            + gen_nonlin_epilogue(4, 1, 17, seed + 11)
            + [(OP_ATOMIC_ADD_IND, 4, 20, 1)],
            TERM_BRANCH_LT,
            cond_reg=5,
            cond_imm=(1 << 63),
            target_true=3,
            target_false=4,
        ),
        BlockSpec(
            gen_affine_slice(blk_ins, 1, 17, seed + 2)
            + [
                (OP_LOAD_IND, 21, 6, 2),
                (OP_XOR, 21, 7, 0),
                (OP_STORE_IND, 6, 21, 2),
            ],
            TERM_JUMP,
            target_true=5,
        ),
        BlockSpec(
            gen_affine_slice(blk_ins, 1, 17, seed + 3)
            + [
                (OP_LOAD_IND, 22, 8, 3),
                (OP_ADDI, 22, 0, 0xBF58476D1CE4E5B9),
                (OP_STORE_IND, 8, 22, 3),
            ],
            TERM_HALT,
        ),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 4), TERM_JUMP, target_true=5),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 5) + [(OP_ATOMIC_XOR_IND, 9, 20, 4)], TERM_HALT),
    ]
    return ConflictGraphWorkload(name, "kv_untainted", blocks, [0] * B, None, mem_words, 16, seed)


def make_tainted_kv_cfg(name: str, B: int, blk_ins: int, mem_words: int, seed: int) -> ConflictGraphWorkload:
    """Adversarial load-tainted CFG: branches on loaded value r3 (addr_load_tainted = 1)."""
    blocks = [
        BlockSpec(
            gen_affine_slice(blk_ins, 1, 17, seed + 0)
            + [
                (OP_LOAD_IND, 3, 1, 0),
                (OP_XOR, 2, 3, 0),
                (OP_ADDI, 2, 0, 0x9E3779B97F4A7C15),
                (OP_STORE_IND, 1, 2, 0),
            ],
            TERM_BRANCH_BIT,
            cond_reg=3,
            cond_shift=0,
            target_true=1,
            target_false=2,
        ),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 1) + [(OP_LOAD_IND, 6, 4, 1), (OP_STORE_IND, 4, 6, 1)], TERM_HALT),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 2), TERM_HALT),
    ]
    return ConflictGraphWorkload(name, "kv_tainted", blocks, [0] * B, None, mem_words, 16, seed)


def make_atomic_hotkey_cfg(name: str, B: int, blk_ins: int, mem_words: int, seed: int) -> ConflictGraphWorkload:
    """Pure commutative atomic hot-key telemetry / refcount CFG (0 LOAD_IND -> single-wave blind fast path)."""
    blocks = [
        BlockSpec(
            gen_affine_slice(blk_ins, 1, 17, seed + 0)
            + [
                (OP_ATOMIC_ADD_IND, 1, 2, 0),
                (OP_ATOMIC_XOR_IND, 3, 4, 1),
            ],
            TERM_BRANCH_BIT,
            cond_reg=5,
            cond_shift=0,
            target_true=1,
            target_false=2,
        ),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 1) + [(OP_ATOMIC_ADD_IND, 6, 7, 0)], TERM_HALT),
        BlockSpec(gen_affine_slice(blk_ins, 1, 17, seed + 2) + [(OP_ATOMIC_XOR_IND, 8, 9, 2)], TERM_HALT),
    ]
    return ConflictGraphWorkload(name, "atomic_hotkey", blocks, [0] * B, None, mem_words, 8, seed)


def make_cycle_untainted_cfg(
    name: str, B: int, cycle_len: int, blk_ins: int, loop_cnts: List[int], mem_words: int, max_steps: int, seed: int
) -> ConflictGraphWorkload:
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
            gen_nonlin_epilogue(4, 1, 17, seed + 20)
            + [
                (OP_LOAD_IND, 20, 1, 0),
                (OP_XOR, 20, 2, 0),
                (OP_ADDI, 20, 0, 0x9E3779B97F4A7C15),
                (OP_STORE_IND, 1, 20, 0),
            ],
            TERM_BRANCH_BIT,
            cond_reg=3,
            cond_shift=0,
            target_true=ep + 1,
            target_false=ep + 2,
        )
    )
    blocks.append(BlockSpec(gen_affine_slice(24, 1, 17, seed + 30) + [(OP_ATOMIC_ADD_IND, 4, 20, 1)], TERM_HALT))
    blocks.append(BlockSpec(gen_affine_slice(20, 1, 17, seed + 31), TERM_HALT))
    return ConflictGraphWorkload(name, f"cycle{cycle_len}_indep", blocks, [0] * B, loop_cnts, mem_words, max_steps, seed)


def build_v86_workloads(B: int = 1024) -> List[ConflictGraphWorkload]:
    return [
        make_untainted_kv_cfg("kv_untainted_hot64", B, 48, 64, 611),
        make_untainted_kv_cfg("kv_untainted_hot256", B, 48, 256, 612),
        make_untainted_kv_cfg("kv_untainted_med1024", B, 48, 1024, 613),
        make_untainted_kv_cfg("kv_untainted_low8192", B, 48, 8192, 614),
        make_atomic_hotkey_cfg("atomic_hotkey_16", B, 48, 16, 615),
        make_cycle_untainted_cfg("cycle3_untainted_hot256", B, 3, 28, _gen_uniform(B, 0, 80, 616), 256, 260, 616),
        make_tainted_kv_cfg("kv_tainted_br_hot256", B, 48, 256, 617),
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


def run_v86_crossover(reps: int = 15, B: int = 1024, out_csv: Optional[Path] = None) -> List[Dict[str, object]]:
    lib = build_and_load_lib_v86()
    workloads = build_v86_workloads(B=B)
    modes = [MODE_SCALAR_SERIAL, MODE_OCC_FIXED_FULL, MODE_OCC_PREFIX_V85, MODE_OCC_INDEP_SET, MODE_AUTO]
    pol = PolicyV86()

    rows: List[Dict[str, object]] = []
    for wl in workloads:
        for m in modes:
            run_v86_conflict_graph(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=m, policy=pol, seed=wl.seed, lib=lib)

        samples: Dict[int, List[Tuple[float, float, float, float, float, float, int, int, int, int, int, int, int, float]]] = {m: [] for m in modes}
        digests: Dict[int, int] = {}

        for r in range(reps):
            order = modes[r % len(modes):] + modes[:r % len(modes)]
            for m in order:
                res = run_v86_conflict_graph(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=m, policy=pol, seed=wl.seed, lib=lib)
                digests[m] = res.state_xor_64
                samples[m].append((
                    res.total_us,
                    res.compile_us,
                    res.phase0_us,
                    res.exec_us,
                    res.commit_us,
                    res.m_committed_tx_per_sec,
                    res.mode_selected,
                    res.addr_load_tainted,
                    res.used_indep_set,
                    res.used_blind_fastpath,
                    res.waves,
                    res.ooo_commits,
                    res.serial_fallback_tx,
                    res.recompute_ratio,
                ))

        ref_dg = digests[MODE_SCALAR_SERIAL]
        for m, dg in digests.items():
            if dg != ref_dg:
                raise AssertionError(f"Digest mismatch on {wl.name}: scalar=0x{ref_dg:016x} vs {MODE_NAMES[m]}=0x{dg:016x}")

        sc_med = statistics.median(s[0] for s in samples[MODE_SCALAR_SERIAL])
        v85_med = statistics.median(s[0] for s in samples[MODE_OCC_PREFIX_V85])
        fix_med = statistics.median(s[0] for s in samples[MODE_OCC_FIXED_FULL])

        auto_vs_sc_wins = sum(1 for a, b in zip(samples[MODE_AUTO], samples[MODE_SCALAR_SERIAL]) if a[0] < b[0])
        auto_vs_sc_p = exact_two_sided_sign_p(auto_vs_sc_wins, reps)
        auto_vs_v85_wins = sum(1 for a, b in zip(samples[MODE_AUTO], samples[MODE_OCC_PREFIX_V85]) if a[0] < b[0])
        auto_vs_v85_p = exact_two_sided_sign_p(auto_vs_v85_wins, reps)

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
                "mode_selected": MODE_NAMES[sc[0][6]],
                "tainted": sc[0][7],
                "used_indep": sc[0][8],
                "used_blind": sc[0][9],
                "waves": sc[0][10],
                "ooo_commits": sc[0][11],
                "serial_fb_tx": sc[0][12],
                "recompute_ratio": round(sc[0][13], 3),
                "compile_us": round(statistics.median(s[1] for s in sc), 2),
                "phase0_us": round(statistics.median(s[2] for s in sc), 2),
                "exec_us": round(statistics.median(s[3] for s in sc), 2),
                "commit_us": round(statistics.median(s[4] for s in sc), 2),
                "p50_total_us": round(tot_p50, 2),
                "p95_total_us": round(tot_p95, 2),
                "p99_total_us": round(tot_p99, 2),
                "m_tx_per_sec": round(statistics.median(s[5] for s in sc), 3),
                "speedup_vs_scalar": round(sc_med / tot_p50, 3),
                "speedup_vs_v85": round(v85_med / tot_p50, 3),
                "speedup_vs_occ_fixed": round(fix_med / tot_p50, 3),
                "auto_vs_sc_wins": auto_vs_sc_wins if m == MODE_AUTO else "",
                "auto_vs_sc_p": round(auto_vs_sc_p, 6) if m == MODE_AUTO else "",
                "auto_vs_v85_wins": auto_vs_v85_wins if m == MODE_AUTO else "",
                "auto_vs_v85_p": round(auto_vs_v85_p, 6) if m == MODE_AUTO else "",
                "state_xor_64": f"0x{ref_dg:016x}",
            })

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows


def run_v86_search_comparison(reps: int = 5, B: int = 1024, budget: int = 16, out_csv: Optional[Path] = None) -> List[Dict[str, object]]:
    lib = build_and_load_lib_v86()

    train_suite = [
        make_untainted_kv_cfg("tr_kv_hot128", B, 40, 128, 1601),
        make_untainted_kv_cfg("tr_kv_med1024", B, 40, 1024, 1602),
        make_atomic_hotkey_cfg("tr_atomic_32", B, 40, 32, 1603),
        make_cycle_untainted_cfg("tr_cyc3_hot256", B, 3, 24, _gen_uniform(B, 0, 60, 1604), 256, 200, 1604),
    ]
    test_suite = [
        make_untainted_kv_cfg("te_kv_hot64", B, 52, 64, 2601),
        make_untainted_kv_cfg("te_kv_hot512", B, 52, 512, 2602),
        make_atomic_hotkey_cfg("te_atomic_16", B, 52, 16, 2603),
        make_cycle_untainted_cfg("te_cyc3_low4096", B, 3, 32, _gen_heavy_tail(B, 0.05, 4, 48, 120, 2604), 4096, 400, 2604),
    ]

    def eval_suite(suite: Sequence[ConflictGraphWorkload], mode: int, pol: PolicyV86) -> float:
        meds = []
        for wl in suite:
            run_v86_conflict_graph(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=mode, policy=pol, seed=wl.seed, lib=lib)
            ts = [
                run_v86_conflict_graph(wl.blocks, wl.init_pc, wl.mem_words, wl.max_steps, wl.init_loop_cnt, mode=mode, policy=pol, seed=wl.seed, lib=lib).total_us
                for _ in range(reps)
            ]
            meds.append(statistics.median(ts))
        return math.exp(sum(math.log(v) for v in meds) / len(meds))

    indep_w_grid = [128, 256, 512, 1024]
    shrink_grid = [250, 400, 550, 700]
    headroom_grid = [1200, 1500, 1800]
    fb_grid = [0, 12, 24, 48]

    # 1. Random Search (budget = 16)
    rng_r = random.Random(20601)
    best_rand_pol, best_rand_tr = PolicyV86(), float("inf")
    for _ in range(budget):
        cand = PolicyV86(
            indep_init_window=rng_r.choice(indep_w_grid),
            indep_shrink_permille=rng_r.choice(shrink_grid),
            headroom_permille=rng_r.choice(headroom_grid),
            serial_fallback_thresh=rng_r.choice(fb_grid),
        )
        val = eval_suite(train_suite, MODE_AUTO, cand)
        if val < best_rand_tr:
            best_rand_tr, best_rand_pol = val, cand

    # 2. Coordinate Ascent (budget = 16)
    cur_pol = PolicyV86()
    best_coord_tr = eval_suite(train_suite, MODE_AUTO, cur_pol)
    evals_used = 1
    for attr, grid in [
        ("indep_init_window", indep_w_grid),
        ("indep_shrink_permille", shrink_grid),
        ("serial_fallback_thresh", fb_grid),
        ("headroom_permille", headroom_grid),
    ]:
        for v in grid:
            if evals_used >= budget:
                break
            if getattr(cur_pol, attr) == v:
                continue
            kw = {
                "indep_init_window": cur_pol.indep_init_window,
                "indep_shrink_permille": cur_pol.indep_shrink_permille,
                "headroom_permille": cur_pol.headroom_permille,
                "serial_fallback_thresh": cur_pol.serial_fallback_thresh,
            }
            kw[attr] = v
            cand = PolicyV86(**kw)
            val = eval_suite(train_suite, MODE_AUTO, cand)
            evals_used += 1
            if val < best_coord_tr:
                best_coord_tr, cur_pol = val, cand
    best_coord_pol = cur_pol

    # 3. Evolutionary Search (4x4 = 16)
    rng_e = random.Random(20602)
    best_evo_pol = PolicyV86()
    best_evo_tr = float("inf")
    for _ in range(4):
        pop = []
        for _ in range(4):
            cand = PolicyV86(
                indep_init_window=rng_e.choice(indep_w_grid),
                indep_shrink_permille=max(250, min(700, best_evo_pol.indep_shrink_permille + rng_e.choice([-150, 0, 150]))),
                headroom_permille=rng_e.choice(headroom_grid),
                serial_fallback_thresh=rng_e.choice(fb_grid),
            )
            pop.append((eval_suite(train_suite, MODE_AUTO, cand), cand))
        pop.sort(key=lambda x: x[0])
        if pop[0][0] < best_evo_tr:
            best_evo_tr, best_evo_pol = pop[0]

    candidates = [
        ("scalar_serial", MODE_SCALAR_SERIAL, PolicyV86(), 0),
        ("occ_fixed_full", MODE_OCC_FIXED_FULL, PolicyV86(), 0),
        ("occ_prefix_v85", MODE_OCC_PREFIX_V85, PolicyV86(), 0),
        ("v86_no_blind_fp", MODE_AUTO, PolicyV86(enable_blind_fastpath=0), 0),
        ("v86_auto_default", MODE_AUTO, PolicyV86(), 0),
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
            "indep_init_window": pol.indep_init_window,
            "indep_shrink_permille": pol.indep_shrink_permille,
            "headroom_permille": pol.headroom_permille,
            "serial_fallback_thresh": pol.serial_fallback_thresh,
            "enable_blind_fastpath": pol.enable_blind_fastpath,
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
    cu = emit_cuda_v86_megakernel(here / "gno_v86_conflict_graph_megakernel.cu")
    print(f"Emitted CUDA reference megakernel: {cu}")

    print("\n=== v8.6 Conflict-Graph Tensor-ISA A/B Benchmark (B=1024, reps=15) ===")
    rows = run_v86_crossover(reps=15, B=1024, out_csv=here / "crossover-v86.csv")
    for r in rows:
        print(
            f"{r['workload']:<24} {r['mode']:<15} w={r['waves']:>4} ooo={r['ooo_commits']:>4} "
            f"fb={r['serial_fb_tx']:>4} rec={r['recompute_ratio']:>6.2f}x "
            f"p50={r['p50_total_us']:>8.2f}us vs_sc={r['speedup_vs_scalar']:>6.2f}x "
            f"vs_v85={r['speedup_vs_v85']:>6.2f}x tx/s={r['m_tx_per_sec']:>6.3f}M"
        )

    print("\n=== v8.6 Equal-Budget Search Comparison (Train vs Held-Out Test, B=1024, reps=5, budget=16) ===")
    srows = run_v86_search_comparison(reps=5, B=1024, budget=16, out_csv=here / "search-compare-v86.csv")
    for r in srows:
        print(
            f"{r['method']:<20} bgt={r['eval_budget']:>2} "
            f"pol=({r['indep_init_window']},{r['indep_shrink_permille']},{r['headroom_permille']},{r['serial_fallback_thresh']},{r['enable_blind_fastpath']}) "
            f"train={r['train_geomean_us']:>8.2f}us ({r['train_vs_scalar']:>5.2f}x) "
            f"test={r['test_geomean_us']:>8.2f}us ({r['test_vs_scalar']:>5.2f}x)"
        )


if __name__ == "__main__":
    main()
