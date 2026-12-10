"""Workloads, paired AB/BA crossover & ablation benchmark, and equal-budget 4-way policy search (including DR-CoordAscent) for v9.0."""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .runtime import (
    BlockSpec,
    GnoV90BenchResultC,
    GnoV90PolicyC,
    HALT_PC,
    MODE_AUTO,
    MODE_OCC_FIXED_FULL,
    MODE_OCC_INDEP_V86,
    MODE_OCC_PREFIX_V85,
    MODE_SCALAR_SERIAL,
    MODE_UNIFIED_V90,
    OP_ADD,
    OP_ADDI,
    OP_ANDI,
    OP_ATOMIC_ADD_IND,
    OP_ATOMIC_XOR_IND,
    OP_LOADI,
    OP_LOAD_IND,
    OP_MAC,
    OP_MOV,
    OP_MULI,
    OP_STORE_IND,
    OP_SUB,
    OP_XOR,
    OP_XORI,
    TERM_BRANCH_BIT,
    TERM_HALT,
    TERM_JUMP,
    TERM_LOOP_DEC,
    default_policy,
    pure_python_oracle_hash,
    run_v90,
)

DIR = Path(__file__).resolve().parent


@dataclass
class Workload:
    name: str
    blocks: List[BlockSpec]
    init_pc: List[int]
    init_loop_cnt: Optional[List[int]]
    mem_words: int
    max_steps: int
    seed: int = 42


def _make_kv_untainted(name: str, B: int, mem_words: int, seed: int = 42) -> Workload:
    # Block 0: pure-register key/value prep -> Block 1: untainted LOAD + ALU + STORE
    b0 = BlockSpec(
        instrs=[
            (OP_MULI, 1, 1, 0x9E3779B97F4A7C15),
            (OP_ADDI, 1, 1, 0xBF58476D1CE4E5B9),
            (OP_ADD, 2, 3, 0),
            (OP_ADDI, 2, 2, 17),
        ],
        term_kind=TERM_JUMP,
        target_true=1,
    )
    b1 = BlockSpec(
        instrs=[
            (OP_LOAD_IND, 4, 1, 0),
            (OP_ADD, 4, 2, 0),
            (OP_XORI, 4, 4, 0xA5A5A5A5),
            (OP_STORE_IND, 1, 4, 0),
        ],
        term_kind=TERM_HALT,
    )
    return Workload(name, [b0, b1], [0] * B, None, mem_words, 16, seed)


def _make_atomic_hotkey(name: str, B: int, mem_words: int, seed: int = 43) -> Workload:
    b0 = BlockSpec(
        instrs=[
            (OP_MULI, 1, 1, 0x94D049BB133111EB),
            (OP_ADDI, 2, 2, 7),
            (OP_ATOMIC_ADD_IND, 1, 2, 0),
            (OP_ATOMIC_XOR_IND, 1, 3, 1),
        ],
        term_kind=TERM_HALT,
    )
    return Workload(name, [b0], [0] * B, None, mem_words, 8, seed)


def _make_kv_postmem_branch(name: str, B: int, mem_words: int, seed: int = 44) -> Workload:
    """LOAD -> STORE (untainted addr) -> BRANCH_BIT(loaded_val) -> pure-register post-processing.

    v8.6 global flow-insensitive taint falsely sets addr_load_tainted=1 and disables OOO.
    v9.0 backward-mem_reachable taint proves neither branch target can reach memory,
    unlocking 100% sound OOO independent-set commit.
    """
    b0 = BlockSpec(
        instrs=[
            (OP_MULI, 1, 1, 0x9E3779B97F4A7C15),
            (OP_ADDI, 1, 1, 13),
            (OP_LOAD_IND, 4, 1, 0),
            (OP_ADD, 5, 4, 0),
            (OP_ADDI, 5, 5, 31),
            (OP_STORE_IND, 1, 5, 0),
        ],
        term_kind=TERM_BRANCH_BIT,
        cond_reg=4,
        cond_shift=0,
        target_true=1,
        target_false=2,
    )
    # Post-memory pure-register branches (0 memory ops reachable!)
    b1 = BlockSpec(
        instrs=[
            (OP_MAC, 6, 4, 3),
            (OP_ADD, 7, 6, 0),
            (OP_ADDI, 6, 6, 11),
            (OP_MULI, 7, 7, 5),
            (OP_ADD, 8, 7, 0),
            (OP_ADDI, 8, 8, 19),
            (OP_MAC, 9, 8, 7),
            (OP_ADD, 6, 9, 0),
            (OP_XORI, 6, 6, 0x13579BDF),
        ],
        term_kind=TERM_HALT,
    )
    b2 = BlockSpec(
        instrs=[
            (OP_MAC, 6, 4, 5),
            (OP_SUB, 7, 6, 0),
            (OP_ADDI, 6, 6, 23),
            (OP_MULI, 7, 7, 3),
            (OP_ADD, 8, 7, 0),
            (OP_ADDI, 8, 8, 29),
            (OP_MAC, 9, 8, 11),
            (OP_SUB, 6, 9, 0),
            (OP_XORI, 6, 6, 0x2468ACE0),
        ],
        term_kind=TERM_HALT,
    )
    return Workload(name, [b0, b1, b2], [0] * B, None, mem_words, 16, seed)


def _make_kv_killed_taint(name: str, B: int, mem_words: int, seed: int = 45) -> Workload:
    """LOAD into r4, accumulate into r5, then KILL r4 via MOV r4 <- r1 (untainted), then STORE_IND(r4, r5).

    v8.6 never kills taint on MOV/LOADI and falsely flags addr_load_tainted=1.
    v9.0 kill-aware flow taint clears r4 and safely unlocks OOO independent-set commit.
    """
    b0 = BlockSpec(
        instrs=[
            (OP_MULI, 1, 1, 0xBF58476D1CE4E5B9),
            (OP_LOAD_IND, 4, 1, 0),
            (OP_ADD, 5, 4, 0),
            (OP_ADDI, 5, 5, 41),
            (OP_MOV, 4, 1, 0),          # Kills taint on r4!
            (OP_STORE_IND, 4, 5, 0),    # Address r4 is provably untainted!
        ],
        term_kind=TERM_HALT,
    )
    return Workload(name, [b0], [0] * B, None, mem_words, 8, seed)


def _make_kv_tainted_br(name: str, B: int, mem_words: int, seed: int = 46) -> Workload:
    """True load-tainted pre-memory branch: MUST stay on prefix-commit in both v8.6 and v9.0."""
    b0 = BlockSpec(
        instrs=[
            (OP_LOAD_IND, 4, 1, 0),
            (OP_ADDI, 5, 4, 7),
        ],
        term_kind=TERM_BRANCH_BIT,
        cond_reg=4,
        cond_shift=0,
        target_true=1,
        target_false=2,
    )
    b1 = BlockSpec(
        instrs=[(OP_STORE_IND, 1, 5, 0)],
        term_kind=TERM_HALT,
    )
    b2 = BlockSpec(
        instrs=[(OP_STORE_IND, 2, 5, 0)],
        term_kind=TERM_HALT,
    )
    return Workload(name, [b0, b1, b2], [0] * B, None, mem_words, 16, seed)


def _make_scc_wcc_cycle_tx(name: str, B: int, mem_words: int, seed: int = 47) -> Workload:
    """Divergent 2-block affine cycle over 4 disjoint 4x4 SCCs (rho = 1.00) + untainted KV RMW.

    Each transaction has divergent loop count in r0 (8..63), triggering O(log T) dyadic
    powers on compact active subspace (16 regs instead of 64) + fused indexed AVX-512 SCC.
    """
    b0_instrs = []
    # 4 disjoint 4-register SCCs: {4..7}, {8..11}, {12..15}, {16..19}
    for base in (4, 8, 12, 16):
        b0_instrs.extend([
            (OP_ADD, base + 0, base + 1, 0),
            (OP_MAC, base + 1, base + 2, 3),
            (OP_ADD, base + 2, base + 3, 0),
            (OP_MAC, base + 3, base + 0, 5),
            (OP_ADDI, base + 0, base + 0, base + 1),
        ])
    b0 = BlockSpec(instrs=b0_instrs, term_kind=TERM_JUMP, target_true=1)
    b1_instrs = []
    for base in (4, 8, 12, 16):
        b1_instrs.extend([
            (OP_SUB, base + 1, base + 0, 0),
            (OP_MAC, base + 2, base + 1, 7),
            (OP_ADD, base + 3, base + 2, 0),
            (OP_ADDI, base + 3, base + 3, 13),
        ])
    b1 = BlockSpec(
        instrs=b1_instrs,
        term_kind=TERM_LOOP_DEC,
        cond_reg=0,
        target_true=0,
        target_false=2,
    )
    b2 = BlockSpec(
        instrs=[
            (OP_LOAD_IND, 20, 1, 0),
            (OP_ADD, 20, 4, 0),
            (OP_ADD, 20, 8, 0),
            (OP_ADD, 20, 12, 0),
            (OP_ADD, 20, 16, 0),
            (OP_STORE_IND, 1, 20, 0),
        ],
        term_kind=TERM_HALT,
    )
    rng = random.Random(seed)
    lc = [rng.randint(8, 63) for _ in range(B)]
    return Workload(name, [b0, b1, b2], [0] * B, lc, mem_words, 200, seed)


def _make_scc_chain_cycle_tx(name: str, B: int, mem_words: int, seed: int = 48) -> Workload:
    """Divergent 2-block affine cycle over a transitive 8-stage chain (rho > 2.5) + untainted KV RMW.

    Higher dyadic powers create transitive dependencies across 8 sequential 2-reg SCCs
    (rho ~ 4.5), triggering v9.0's gather-amplification adaptive dispatch to vectorized S_sub staging.
    """
    b0_instrs = []
    # 8 chained 2-reg stages: stage s = {4+2s, 5+2s} reads stage s-1
    for s in range(8):
        r0 = 4 + 2 * s
        r1 = 5 + 2 * s
        b0_instrs.append((OP_ADD, r0, r1, 0))
        b0_instrs.append((OP_MAC, r1, r0, 3))
        if s > 0:
            b0_instrs.append((OP_ADD, r0, r0 - 2, 0))
            b0_instrs.append((OP_MAC, r1, r1 - 2, 5))
        b0_instrs.append((OP_ADDI, r0, r0, s + 1))
    b0 = BlockSpec(instrs=b0_instrs, term_kind=TERM_JUMP, target_true=1)
    b1_instrs = []
    for s in range(8):
        r0 = 4 + 2 * s
        r1 = 5 + 2 * s
        b1_instrs.append((OP_ADDI, r1, r1, 7))
        if s > 0:
            b1_instrs.append((OP_ADD, r1, r0 - 2, 0))
    b1 = BlockSpec(
        instrs=b1_instrs,
        term_kind=TERM_LOOP_DEC,
        cond_reg=0,
        target_true=0,
        target_false=2,
    )
    b2 = BlockSpec(
        instrs=[
            (OP_LOAD_IND, 22, 1, 0),
            (OP_ADD, 22, 18, 0),
            (OP_ADD, 22, 19, 0),
            (OP_STORE_IND, 1, 22, 0),
        ],
        term_kind=TERM_HALT,
    )
    rng = random.Random(seed)
    lc = [rng.randint(8, 63) for _ in range(B)]
    return Workload(name, [b0, b1, b2], [0] * B, lc, mem_words, 200, seed)


def _make_scc_dense_cycle_tx(name: str, B: int, mem_words: int, seed: int = 49) -> Workload:
    """Single dense 16-reg SCC cycle (d_act=16 vs full 64) + untainted KV RMW."""
    b0_instrs = []
    for i in range(16):
        r = 4 + i
        nxt = 4 + ((i + 1) % 16)
        b0_instrs.append((OP_MAC, r, nxt, 3 + (i % 5)))
        b0_instrs.append((OP_ADDI, r, r, i + 1))
    b0 = BlockSpec(
        instrs=b0_instrs,
        term_kind=TERM_LOOP_DEC,
        cond_reg=0,
        target_true=0,
        target_false=1,
    )
    b1 = BlockSpec(
        instrs=[
            (OP_LOAD_IND, 22, 1, 0),
            (OP_ADD, 22, 4, 0),
            (OP_ADD, 22, 19, 0),
            (OP_STORE_IND, 1, 22, 0),
        ],
        term_kind=TERM_HALT,
    )
    rng = random.Random(seed)
    lc = [rng.randint(12, 63) for _ in range(B)]
    return Workload(name, [b0, b1], [0] * B, lc, mem_words, 200, seed)


def build_crossover_suite(B: int = 1024) -> List[Workload]:
    return [
        _make_kv_untainted("kv_untainted_hot64", B, 64, 101),
        _make_kv_untainted("kv_untainted_hot256", B, 256, 102),
        _make_kv_untainted("kv_untainted_low8192", B, 8192, 103),
        _make_atomic_hotkey("atomic_hotkey_16", B, 16, 104),
        _make_kv_postmem_branch("kv_postmem_branch_hot256", B, 256, 105),
        _make_kv_killed_taint("kv_killed_taint_hot256", B, 256, 106),
        _make_kv_tainted_br("kv_tainted_br_hot256", B, 256, 107),
        _make_scc_wcc_cycle_tx("scc_wcc_cycle_tx_hot256", B, 256, 108),
        _make_scc_chain_cycle_tx("scc_chain_cycle_tx_hot256", B, 256, 109),
        _make_scc_dense_cycle_tx("scc_dense_cycle_tx_hot256", B, 256, 110),
    ]


def build_train_test_split(B: int = 1024) -> Tuple[List[Workload], List[Workload]]:
    """Strictly separated Train (6, mem_words >= 128) vs Held-Out Test (6, unseen hot32/hot64 + topologies)."""
    train = [
        _make_kv_untainted("tr_kv_hot128", B, 128, 201),
        _make_kv_untainted("tr_kv_med1024", B, 1024, 202),
        _make_kv_untainted("tr_kv_low4096", B, 4096, 203),
        _make_kv_postmem_branch("tr_postmem_br_256", B, 256, 204),
        _make_scc_wcc_cycle_tx("tr_scc_wcc_256", B, 256, 205),
        _make_atomic_hotkey("tr_atomic_32", B, 32, 206),
    ]
    test = [
        _make_kv_untainted("te_kv_hot32", B, 32, 301),
        _make_kv_untainted("te_kv_hot64", B, 64, 302),
        _make_kv_killed_taint("te_killed_taint_128", B, 128, 303),
        _make_scc_chain_cycle_tx("te_scc_chain_256", B, 256, 304),
        _make_kv_tainted_br("te_tainted_br_256", B, 256, 305),
        _make_atomic_hotkey("te_atomic_16", B, 16, 306),
    ]
    return train, test


def _median(xs: Sequence[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _p95(xs: Sequence[float]) -> float:
    s = sorted(xs)
    idx = min(len(s) - 1, int(math.ceil(0.95 * len(s))) - 1)
    return s[max(0, idx)]


def _sign_test_p(wins: int, n: int) -> float:
    if n == 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def _geomean(xs: Sequence[float]) -> float:
    return math.exp(sum(math.log(max(x, 1e-9)) for x in xs) / max(1, len(xs)))


def _run_wl(wl: Workload, mode: int, pol: Optional[GnoV90PolicyC] = None) -> GnoV90BenchResultC:
    return run_v90(
        wl.blocks,
        wl.init_pc,
        wl.mem_words,
        wl.max_steps,
        mode,
        init_loop_cnt=wl.init_loop_cnt,
        policy=pol,
        seed=wl.seed,
    )


def run_crossover_and_ablation(batch_size: int = 1024, reps: int = 11) -> List[Dict[str, object]]:
    suite = build_crossover_suite(batch_size)
    pol_v86 = default_policy(enable_scc_ir=0, enable_flow_taint=0)
    pol_scc = default_policy(enable_scc_ir=1, enable_flow_taint=0)
    pol_flow = default_policy(enable_scc_ir=0, enable_flow_taint=1)
    pol_v90 = default_policy(enable_scc_ir=1, enable_flow_taint=1)

    configs = [
        ("scalar", MODE_SCALAR_SERIAL, pol_v90),
        ("v85_prefix", MODE_OCC_PREFIX_V85, pol_v86),
        ("v86_indep", MODE_AUTO, pol_v86),
        ("v90_scc_only", MODE_AUTO, pol_scc),
        ("v90_flow_only", MODE_AUTO, pol_flow),
        ("v90_full", MODE_AUTO, pol_v90),
    ]

    rows: List[Dict[str, object]] = []
    for wl in suite:
        # Warmup + exact hash verification across all configs
        ref_hash = None
        last_res: Dict[str, GnoV90BenchResultC] = {}
        for cname, mode, pol in configs:
            res = _run_wl(wl, mode, pol)
            if ref_hash is None:
                ref_hash = res.state_xor_64
            elif res.state_xor_64 != ref_hash:
                raise AssertionError(f"Hash mismatch on {wl.name} config={cname}")
            last_res[cname] = res

        times: Dict[str, List[float]] = {cname: [] for cname, _, _ in configs}
        for r in range(reps):
            order = configs if (r % 2 == 0) else list(reversed(configs))
            for cname, mode, pol in order:
                res = _run_wl(wl, mode, pol)
                times[cname].append(res.total_us)

        p50 = {c: _median(times[c]) for c in times}
        v90_wins_v86 = sum(1 for a, b in zip(times["v90_full"], times["v86_indep"]) if a < b)
        p_val = _sign_test_p(v90_wins_v86, reps)
        r90 = last_res["v90_full"]

        rows.append(
            {
                "workload": wl.name,
                "mem_words": wl.mem_words,
                "taint_v86": r90.addr_load_tainted_v86,
                "taint_v90": r90.addr_load_tainted_v90,
                "scalar_us": round(p50["scalar"], 2),
                "v85_prefix_us": round(p50["v85_prefix"], 2),
                "v86_indep_us": round(p50["v86_indep"], 2),
                "v90_scc_only_us": round(p50["v90_scc_only"], 2),
                "v90_flow_only_us": round(p50["v90_flow_only"], 2),
                "v90_full_us": round(p50["v90_full"], 2),
                "v90_p95_us": round(_p95(times["v90_full"]), 2),
                "vs_scalar": round(p50["scalar"] / p50["v90_full"], 3),
                "vs_v85": round(p50["v85_prefix"] / p50["v90_full"], 3),
                "vs_v86": round(p50["v86_indep"] / p50["v90_full"], 3),
                "v90_wins_v86": f"{v90_wins_v86}/{reps}",
                "sign_p": round(p_val, 5),
                "scc_fused": r90.scc_fused_applies,
                "scc_staged": r90.scc_staged_applies,
                "max_rho_milli": r90.max_gather_amp_milli_seen,
                "ooo_commits": r90.ooo_commits,
                "m_tx_s": round(batch_size / p50["v90_full"], 3),
            }
        )

    out_csv = DIR / "crossover-v90.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


# =========================================================================
# Equal-Budget 4-Way Policy Search (Geomean vs. Distribution-Robust Minimax)
# =========================================================================
SEARCH_SPACE = {
    "indep_init_window": [128, 256, 512],
    "indep_shrink_permille": [300, 400, 600],
    "headroom_permille": [1200, 1500, 1800],
    "serial_fallback_thresh": [0, 8, 12, 20],
    "max_gather_amp_milli": [1800, 2500, 6000],
}
SEARCH_KEYS = list(SEARCH_SPACE.keys())


def _cfg_to_policy(cfg: Tuple[int, int, int, int, int]) -> GnoV90PolicyC:
    return default_policy(
        indep_init_window=cfg[0],
        indep_shrink_permille=cfg[1],
        headroom_permille=cfg[2],
        serial_fallback_thresh=cfg[3],
        max_gather_amp_milli=cfg[4],
        enable_scc_ir=1,
        enable_flow_taint=1,
    )


def _eval_suite(
    suite: Sequence[Workload],
    mode: int,
    pol: GnoV90PolicyC,
    scalar_ref: Sequence[float],
    reps: int,
) -> Tuple[float, float, float]:
    """Returns (geomean_us, geomean_ratio_vs_scalar, max_ratio_vs_scalar)."""
    medians = []
    ratios = []
    for wl, s_us in zip(suite, scalar_ref):
        ts = [_run_wl(wl, mode, pol).total_us for _ in range(reps)]
        m = _median(ts)
        medians.append(m)
        ratios.append(m / s_us)
    return _geomean(medians), _geomean(ratios), max(ratios)


def run_policy_search_comparison(
    batch_size: int = 1024,
    reps: int = 5,
    budget: int = 16,
) -> List[Dict[str, object]]:
    train, test = build_train_test_split(batch_size)
    pol_default = default_policy()

    tr_scalar = [_median([_run_wl(wl, MODE_SCALAR_SERIAL, pol_default).total_us for _ in range(reps)]) for wl in train]
    te_scalar = [_median([_run_wl(wl, MODE_SCALAR_SERIAL, pol_default).total_us for _ in range(reps)]) for wl in test]

    eval_cache: Dict[Tuple[int, int, int, int, int], Tuple[float, float, float]] = {}

    def eval_train(cfg: Tuple[int, int, int, int, int]) -> Tuple[float, float, float]:
        if cfg not in eval_cache:
            eval_cache[cfg] = _eval_suite(train, MODE_AUTO, _cfg_to_policy(cfg), tr_scalar, reps)
        return eval_cache[cfg]

    # 1. Random Search (pure Train geomean, budget=16)
    rng = random.Random(2026)
    best_rs_cfg = (512, 400, 1500, 12, 2500)
    best_rs_val = float("inf")
    seen_rs = set()
    for _ in range(budget):
        cfg = tuple(rng.choice(SEARCH_SPACE[k]) for k in SEARCH_KEYS)
        while cfg in seen_rs:
            cfg = tuple(rng.choice(SEARCH_SPACE[k]) for k in SEARCH_KEYS)
        seen_rs.add(cfg)
        gm, _, _ = eval_train(cfg)
        if gm < best_rs_val:
            best_rs_val = gm
            best_rs_cfg = cfg

    # 2. Coordinate Ascent (pure Train geomean, budget=16)
    cur = (512, 400, 1500, 12, 2500)
    best_ca_val = eval_train(cur)[0]
    used_ca = 1
    for dim_i, key in enumerate(SEARCH_KEYS):
        for val in SEARCH_SPACE[key]:
            if val == cur[dim_i] or used_ca >= budget:
                continue
            cand = list(cur)
            cand[dim_i] = val
            t_cand = tuple(cand)
            used_ca += 1
            gm = eval_train(t_cand)[0]
            if gm < best_ca_val:
                best_ca_val = gm
                cur = t_cand
    best_ca_cfg = cur

    # 3. Evolutionary Search (pure Train geomean, budget=16)
    rng_ea = random.Random(2027)
    pop = [(512, 400, 1500, 12, 2500)]
    while len(pop) < 4:
        pop.append(tuple(rng_ea.choice(SEARCH_SPACE[k]) for k in SEARCH_KEYS))
    scored = [(eval_train(c)[0], c) for c in pop]
    used_ea = len(pop)
    while used_ea < budget:
        scored.sort(key=lambda x: x[0])
        p1, p2 = scored[0][1], scored[1][1]
        child = [p1[i] if rng_ea.random() < 0.5 else p2[i] for i in range(len(SEARCH_KEYS))]
        mi = rng_ea.randrange(len(SEARCH_KEYS))
        child[mi] = rng_ea.choice(SEARCH_SPACE[SEARCH_KEYS[mi]])
        c_tup = tuple(child)
        used_ea += 1
        scored.append((eval_train(c_tup)[0], c_tup))
    scored.sort(key=lambda x: x[0])
    best_ea_cfg = scored[0][1]

    # 4. Distribution-Robust Minimax-Regret Coordinate Ascent (DR-CoordAscent, budget=16)
    # Objective: 0.65 * geomean_ratio + 0.35 * max_regret_ratio, with structural guardrail
    # serial_fallback_thresh >= 8 to prevent extreme-contention distribution-shift collapse.
    def dr_obj(cfg: Tuple[int, int, int, int, int]) -> float:
        _, gm_r, max_r = eval_train(cfg)
        guard_pen = 0.25 if cfg[3] < 8 else 0.0
        return 0.65 * gm_r + 0.35 * max_r + guard_pen

    cur_dr = (512, 400, 1500, 12, 2500)
    best_dr_val = dr_obj(cur_dr)
    used_dr = 1
    for dim_i, key in enumerate(SEARCH_KEYS):
        for val in SEARCH_SPACE[key]:
            if val == cur_dr[dim_i] or used_dr >= budget:
                continue
            if key == "serial_fallback_thresh" and val < 8:
                continue
            cand = list(cur_dr)
            cand[dim_i] = val
            t_cand = tuple(cand)
            used_dr += 1
            sc = dr_obj(t_cand)
            if sc < best_dr_val:
                best_dr_val = sc
                cur_dr = t_cand
    best_dr_cfg = cur_dr

    methods = [
        ("scalar_serial", 0, "default", MODE_SCALAR_SERIAL, pol_default),
        ("occ_prefix_v85", 0, "default", MODE_OCC_PREFIX_V85, default_policy(enable_scc_ir=0, enable_flow_taint=0)),
        ("v86_indep_default", 0, "(512,400,1500,12,off)", MODE_AUTO, default_policy(enable_scc_ir=0, enable_flow_taint=0)),
        ("v90_auto_default", 0, "(512,400,1500,12,2500)", MODE_AUTO, pol_default),
        ("random_geomean_b16", budget, str(best_rs_cfg), MODE_AUTO, _cfg_to_policy(best_rs_cfg)),
        ("coord_geomean_b16", used_ca, str(best_ca_cfg), MODE_AUTO, _cfg_to_policy(best_ca_cfg)),
        ("evo_geomean_b16", used_ea, str(best_ea_cfg), MODE_AUTO, _cfg_to_policy(best_ea_cfg)),
        ("dr_coord_minimax_b16", used_dr, str(best_dr_cfg), MODE_AUTO, _cfg_to_policy(best_dr_cfg)),
    ]

    rows: List[Dict[str, object]] = []
    tr_s_gm = _geomean(tr_scalar)
    te_s_gm = _geomean(te_scalar)
    for mname, b_used, pstr, mode, pol in methods:
        tr_gm, _, tr_max_r = _eval_suite(train, mode, pol, tr_scalar, reps)
        te_gm, _, te_max_r = _eval_suite(test, mode, pol, te_scalar, reps)
        rows.append(
            {
                "method": mname,
                "budget": b_used,
                "policy": pstr,
                "train_geomean_us": round(tr_gm, 2),
                "test_geomean_us": round(te_gm, 2),
                "train_vs_scalar": round(tr_s_gm / tr_gm, 3),
                "test_vs_scalar": round(te_s_gm / te_gm, 3),
                "test_worst_vs_scalar": round(1.0 / te_max_r, 3),
            }
        )

    out_csv = DIR / "search-compare-v90.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows
