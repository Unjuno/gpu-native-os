"""v8.7 GNO-SCC-CACHED-CFG-IR experiment, independent Pure-Python oracle, and 3-way search harness."""

from __future__ import annotations

import csv
import math
import random
import statistics
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .runtime import (
    CostPolicyV87,
    MODE_AUTO4_CACHED,
    MODE_AUTO4_UNCACHED,
    MODE_DIRECT_DIV,
    MODE_MONO_DYADIC,
    MODE_SCC_BUCKET_CACHED,
    MODE_SCC_DYADIC_CACHED,
    MODE_SIMT_PRED,
    NO_PRED,
    OP_ADD,
    OP_ADDI,
    OP_ANDI,
    OP_CMOV_NZ,
    OP_LOADI,
    OP_MAC,
    OP_MOV,
    OP_MULI,
    OP_SHR,
    OP_SUB,
    OP_SWAP,
    OP_XOR,
    SEG_LINEAR_DYN_REG,
    SEG_LINEAR_STATIC_T,
    SEG_NONLINEAR_BARRIER,
    SegmentSpecV87,
    run_multi_epoch,
)

MASK64 = (1 << 64) - 1
CONST_LANE = 63
DIM = 64


# ---------------------------------------------------------------------------
# Independent Pure-Python Exact mod 2^64 Multi-Epoch Dynamic-CFG Oracle
# ---------------------------------------------------------------------------

def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64, state


def _init_state_py(batch_size: int, seed: int) -> List[List[int]]:
    rng = ((seed * 0x9E3779B97F4A7C15) + 1) & MASK64
    S: List[List[int]] = [[0] * batch_size for _ in range(DIM)]
    for r in range(CONST_LANE):
        row = S[r]
        for b in range(batch_size):
            val, rng = _splitmix64(rng)
            row[b] = val
    S[CONST_LANE] = [1] * batch_size
    return S


def _hash_state_py(S: List[List[int]], batch_size: int) -> int:
    x = 0
    for r in range(DIM):
        row = S[r]
        for b in range(batch_size):
            x = (x ^ ((row[b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
    return x


def python_multi_epoch_oracle(
    segments: Sequence[SegmentSpecV87],
    batch_size: int,
    n_epochs: int,
    tx_abort_every: int = 10,
    seed: int = 42,
) -> int:
    """Bit-exact Pure-Python scalar oracle for multi-epoch mixed + dynamic-CFG programs."""
    S = _init_state_py(batch_size, seed)
    for ep in range(n_epochs):
        S_snap = [row[:] for row in S] if tx_abort_every > 0 else None
        dirty_regs = set()
        for seg in segments:
            if seg.kind == SEG_NONLINEAR_BARRIER:
                for op, dst, src, imm in seg.instrs:
                    if dst >= CONST_LANE:
                        continue
                    dirty_regs.add(dst)
                    imm64 = imm & MASK64
                    rd = S[dst]
                    rs = S[src] if src < DIM else None
                    if op == OP_XOR and rs is not None:
                        for b in range(batch_size):
                            rd[b] ^= rs[b]
                    elif op == OP_SHR:
                        sh = imm64 & 63
                        for b in range(batch_size):
                            rd[b] >>= sh
                    elif op == OP_ANDI:
                        for b in range(batch_size):
                            rd[b] &= imm64
                    elif op == OP_CMOV_NZ and rs is not None:
                        for b in range(batch_size):
                            if rs[b] != 0:
                                rd[b] = imm64
                    elif op == OP_ADD and rs is not None:
                        for b in range(batch_size):
                            rd[b] = (rd[b] + rs[b]) & MASK64
                    elif op == OP_ADDI:
                        for b in range(batch_size):
                            rd[b] = (rd[b] + imm64) & MASK64
                    elif op == OP_MOV and rs is not None:
                        for b in range(batch_size):
                            rd[b] = rs[b]
                    elif op == OP_LOADI:
                        for b in range(batch_size):
                            rd[b] = imm64
            else:
                if seg.kind == SEG_LINEAR_DYN_REG:
                    treg = seg.trip_reg if seg.trip_reg < DIM else 0
                    prow = S[seg.pred_reg] if seg.pred_reg < CONST_LANE else None
                    sh = seg.trip_shift & 63
                    trips = []
                    for b in range(batch_size):
                        if prow is not None and prow[b] == 0:
                            trips.append(0)
                        else:
                            v = ((S[treg][b] >> sh) & seg.trip_mask) + seg.trip_bias
                            trips.append(65535 if v > 65535 else v)
                else:
                    assert seg.trip_counts is not None
                    trips = list(seg.trip_counts)

                for op, dst, src, _ in seg.instrs:
                    if dst < CONST_LANE:
                        dirty_regs.add(dst)
                    if op == OP_SWAP and src < CONST_LANE:
                        dirty_regs.add(src)

                for b in range(batch_size):
                    tb = trips[b]
                    if tb == 0:
                        continue
                    reg = [S[r][b] for r in range(DIM)]
                    for _ in range(tb):
                        for op, dst, src, imm in seg.instrs:
                            if dst >= CONST_LANE:
                                continue
                            imm64 = imm & MASK64
                            if op == OP_MOV and src < DIM:
                                reg[dst] = reg[src]
                            elif op == OP_ADD and src < DIM:
                                reg[dst] = (reg[dst] + reg[src]) & MASK64
                            elif op == OP_SUB and src < DIM:
                                reg[dst] = (reg[dst] - reg[src]) & MASK64
                            elif op == OP_ADDI:
                                reg[dst] = (reg[dst] + imm64) & MASK64
                            elif op == OP_MULI:
                                reg[dst] = (reg[dst] * imm64) & MASK64
                            elif op == OP_MAC and src < DIM:
                                reg[dst] = (reg[dst] + imm64 * reg[src]) & MASK64
                            elif op == OP_SWAP and src < CONST_LANE:
                                reg[dst], reg[src] = reg[src], reg[dst]
                            elif op == OP_LOADI:
                                reg[dst] = imm64
                    for r in range(CONST_LANE):
                        S[r][b] = reg[r]

        if tx_abort_every > 0 and S_snap is not None and dirty_regs:
            phase = ep % tx_abort_every
            for b in range(phase, batch_size, tx_abort_every):
                for r in dirty_regs:
                    S[r][b] = S_snap[r][b]

    return _hash_state_py(S, batch_size)


# ---------------------------------------------------------------------------
# Topology & Dynamic-CFG OS Program Generators
# ---------------------------------------------------------------------------

def _block_mix(regs: Sequence[int], seed: int) -> List[Tuple[int, int, int, int]]:
    rng = random.Random(seed)
    ops: List[Tuple[int, int, int, int]] = []
    n = len(regs)
    for i in range(n):
        d = regs[i]
        s = regs[(i + 1) % n]
        c = (rng.randrange(3, 99) | 1)
        ops.append((OP_MAC, d, s, c))
        ops.append((OP_ADDI, d, 0, rng.randrange(1, 31)))
    if n >= 2:
        ops.append((OP_SWAP, regs[0], regs[n - 1], 0))
    return ops


def build_topology_body(topology: str, seed: int = 101) -> Tuple[Tuple[int, int, int, int], ...]:
    rng = random.Random(seed)
    ops: List[Tuple[int, int, int, int]] = []
    if topology == "wcc_8x8_d63":
        groups = [list(range(i * 8, min((i + 1) * 8, 63))) for i in range(8)]
        for idx, g in enumerate(groups):
            ops.extend(_block_mix(g, seed + idx * 17))
    elif topology == "pipelines_4x_8to8_d63":
        groups = [list(range(i * 8, min((i + 1) * 8, 63))) for i in range(8)]
        for idx, g in enumerate(groups):
            ops.extend(_block_mix(g, seed + idx * 19))
        for p in range(4):
            src_g, dst_g = groups[2 * p], groups[2 * p + 1]
            for j in range(min(len(src_g), len(dst_g))):
                ops.append((OP_MAC, dst_g[j], src_g[j], (rng.randrange(3, 55) | 1)))
    elif topology == "fanout_1x8_to_7x8_d63":
        groups = [list(range(i * 8, min((i + 1) * 8, 63))) for i in range(8)]
        for idx, g in enumerate(groups):
            ops.extend(_block_mix(g, seed + idx * 23))
        root = groups[0]
        for g in groups[1:]:
            for j in range(min(len(root), len(g))):
                ops.append((OP_MAC, g[j], root[j], (rng.randrange(3, 55) | 1)))
    elif topology == "tree_2_2_4_d63":
        groups = [list(range(i * 8, min((i + 1) * 8, 63))) for i in range(8)]
        for idx, g in enumerate(groups):
            ops.extend(_block_mix(g, seed + idx * 29))
        edges = [(0, 2), (1, 2), (0, 3), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)]
        for u, v in edges:
            for j in range(min(len(groups[u]), len(groups[v]))):
                ops.append((OP_MAC, groups[v][j], groups[u][j], (rng.randrange(3, 41) | 1)))
    elif topology == "chain_8x8_d63":
        groups = [list(range(i * 8, min((i + 1) * 8, 63))) for i in range(8)]
        for idx, g in enumerate(groups):
            ops.extend(_block_mix(g, seed + idx * 31))
        for i in range(7):
            for j in range(min(len(groups[i]), len(groups[i + 1]))):
                ops.append((OP_MAC, groups[i + 1][j], groups[i][j], (rng.randrange(3, 41) | 1)))
    elif topology == "mono_1x63_d63":
        regs = list(range(63))
        ops.extend(_block_mix(regs, seed + 41))
        for i in range(0, 62, 3):
            ops.append((OP_MAC, regs[(i + 7) % 63], regs[i], (rng.randrange(3, 71) | 1)))
    elif topology == "dag_4x12_d48":
        groups = [list(range(i * 12, (i + 1) * 12)) for i in range(4)]
        for idx, g in enumerate(groups):
            ops.extend(_block_mix(g, seed + idx * 37))
        for u, v in [(0, 1), (0, 2), (1, 3), (2, 3)]:
            for j in range(6):
                ops.append((OP_MAC, groups[v][j], groups[u][j], (rng.randrange(3, 37) | 1)))
    elif topology == "wcc_16x4_d63":
        groups = [list(range(i * 4, min((i + 1) * 4, 63))) for i in range(16)]
        for idx, g in enumerate(groups):
            ops.extend(_block_mix(g, seed + idx * 13))
    else:
        raise ValueError(f"Unknown topology: {topology}")
    return tuple(ops)


def build_nonlinear_barrier(n_ops: int = 24, seed: int = 777) -> Tuple[Tuple[int, int, int, int], ...]:
    rng = random.Random(seed)
    ops: List[Tuple[int, int, int, int]] = []
    for i in range(n_ops):
        d = (i * 5 + 4) % 58 + 4  # keep control regs r0..r3 clean unless explicitly set
        s = (i * 7 + 11) % 58 + 4
        kind = i % 4
        if kind == 0:
            ops.append((OP_XOR, d, s, 0))
        elif kind == 1:
            ops.append((OP_SHR, d, 0, rng.randrange(1, 5)))
        elif kind == 2:
            ops.append((OP_ANDI, d, 0, 0x00FFFFFFFFFFFFFF))
        else:
            ops.append((OP_CMOV_NZ, d, s, rng.randrange(1, 1024)))
    return tuple(ops)


def build_priority_dispatch_barrier(seed: int = 888) -> Tuple[Tuple[int, int, int, int], ...]:
    """Non-linear barrier that computes discrete priority buckets in r3 and branch predicate in r2."""
    ops = list(build_nonlinear_barrier(16, seed=seed))
    ops.append((OP_MOV, 2, 4, 0))
    ops.append((OP_XOR, 2, 5, 0))
    ops.append((OP_ANDI, 2, 0, 1))
    ops.append((OP_MOV, 0, 6, 0))
    ops.append((OP_XOR, 0, 7, 0))
    ops.append((OP_LOADI, 3, 0, 63))
    ops.append((OP_MOV, 1, 0, 0))
    ops.append((OP_ANDI, 1, 0, 1))
    ops.append((OP_CMOV_NZ, 3, 1, 255))
    ops.append((OP_MOV, 1, 0, 0))
    ops.append((OP_ANDI, 1, 0, 2))
    ops.append((OP_CMOV_NZ, 3, 1, 511))
    ops.append((OP_MOV, 1, 0, 0))
    ops.append((OP_ANDI, 1, 0, 3))
    ops.append((OP_CMOV_NZ, 3, 1, 1023))
    ops.append((OP_XOR, 1, 8, 0))
    return tuple(ops)


def build_dyncfg_os_program(
    topology: str,
    with_branch_skip: bool = False,
    seed: int = 101,
) -> Tuple[SegmentSpecV87, ...]:
    """5-segment GPU-autonomous dynamic-CFG OS program (tiny -> prio4 bucket -> uniform dyadic)."""
    body_a = build_topology_body(topology, seed=seed)
    body_b = build_topology_body(topology, seed=seed + 1000)
    body_c = build_topology_body(topology, seed=seed + 2000)
    bar1 = build_priority_dispatch_barrier(seed=seed + 50)
    bar2 = build_priority_dispatch_barrier(seed=seed + 60)

    pred = 2 if with_branch_skip else NO_PRED
    return (
        SegmentSpecV87(kind=SEG_NONLINEAR_BARRIER, instrs=bar1),
        SegmentSpecV87(
            kind=SEG_LINEAR_DYN_REG,
            instrs=body_a,
            trip_reg=0,
            trip_shift=2,
            pred_reg=pred,
            trip_mask=3,
            trip_bias=0,
        ),
        SegmentSpecV87(kind=SEG_NONLINEAR_BARRIER, instrs=bar2),
        SegmentSpecV87(
            kind=SEG_LINEAR_DYN_REG,
            instrs=body_b,
            trip_reg=3,
            trip_shift=0,
            pred_reg=pred,
            trip_mask=1023,
            trip_bias=0,
        ),
        SegmentSpecV87(
            kind=SEG_LINEAR_DYN_REG,
            instrs=body_c,
            trip_reg=1,
            trip_shift=4,
            pred_reg=pred,
            trip_mask=1023,
            trip_bias=1,
        ),
    )


def build_short_barrier_heavy_program(batch_size: int, seed: int = 303) -> Tuple[SegmentSpecV87, ...]:
    """v8.6 honest boundary case: 2 tiny loops + 2 heavy 64-op non-linear barriers."""
    rng = random.Random(seed)
    t1 = tuple(rng.randrange(0, 4) for _ in range(batch_size))
    t2 = tuple(rng.randrange(0, 4) for _ in range(batch_size))
    body1 = build_topology_body("mono_1x63_d63", seed=seed)
    body2 = build_topology_body("mono_1x63_d63", seed=seed + 1)
    bar1 = build_nonlinear_barrier(64, seed=seed + 10)
    bar2 = build_nonlinear_barrier(64, seed=seed + 20)
    return (
        SegmentSpecV87(kind=SEG_LINEAR_STATIC_T, instrs=body1, trip_counts=t1),
        SegmentSpecV87(kind=SEG_NONLINEAR_BARRIER, instrs=bar1),
        SegmentSpecV87(kind=SEG_LINEAR_STATIC_T, instrs=body2, trip_counts=t2),
        SegmentSpecV87(kind=SEG_NONLINEAR_BARRIER, instrs=bar2),
    )


# ---------------------------------------------------------------------------
# Paired AB/BA Measurement Helper
# ---------------------------------------------------------------------------

def measure_modes_paired(
    segments: Sequence[SegmentSpecV87],
    batch_size: int,
    n_epochs: int,
    modes: Sequence[int],
    reps: int = 11,
    tx_abort_every: int = 10,
    seed: int = 42,
    policy: CostPolicyV87 | None = None,
) -> Dict[int, Dict[str, object]]:
    timings: Dict[int, List[float]] = {m: [] for m in modes}
    compile_ts: Dict[int, List[float]] = {m: [] for m in modes}
    exec_ts: Dict[int, List[float]] = {m: [] for m in modes}
    last_res: Dict[int, Dict[str, object]] = {}

    for m in modes:
        last_res[m] = run_multi_epoch(segments, batch_size, n_epochs, m, tx_abort_every, seed, policy)

    for rep in range(reps):
        order = list(modes) if (rep % 2 == 0) else list(reversed(modes))
        for m in order:
            r = run_multi_epoch(segments, batch_size, n_epochs, m, tx_abort_every, seed, policy)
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


# ---------------------------------------------------------------------------
# Equal-Budget 3-Way Automated Policy Search (Train -> Independent Held-Out Test)
# ---------------------------------------------------------------------------

def _build_calibration_cases(batch_size: int) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Construct disjoint Train (16 cases) and Held-Out Test (14 unseen cases) multi-epoch workloads."""
    train_specs = [
        ("tr_wcc_tiny_e8", "wcc_8x8_d63", 8, 3, 0, False),
        ("tr_wcc_med_e8", "wcc_8x8_d63", 8, 31, 1, False),
        ("tr_wcc_hi_e8", "wcc_8x8_d63", 8, 511, 1, False),
        ("tr_wcc_prio_e8", "wcc_8x8_d63", 8, -1, 0, False),
        ("tr_pipe_tiny_e8", "pipelines_4x_8to8_d63", 8, 3, 0, False),
        ("tr_pipe_med_e8", "pipelines_4x_8to8_d63", 8, 63, 1, False),
        ("tr_pipe_hi_e8", "pipelines_4x_8to8_d63", 8, 1023, 1, False),
        ("tr_pipe_prio_e8", "pipelines_4x_8to8_d63", 8, -1, 0, False),
        ("tr_fan_tiny_e8", "fanout_1x8_to_7x8_d63", 8, 3, 0, False),
        ("tr_fan_med_e8", "fanout_1x8_to_7x8_d63", 8, 63, 1, False),
        ("tr_fan_hi_e8", "fanout_1x8_to_7x8_d63", 8, 1023, 1, False),
        ("tr_fan_prio_e8", "fanout_1x8_to_7x8_d63", 8, -1, 0, False),
        ("tr_mono_tiny_e8", "mono_1x63_d63", 8, 3, 0, False),
        ("tr_mono_med_e8", "mono_1x63_d63", 8, 63, 1, False),
        ("tr_mono_hi_e8", "mono_1x63_d63", 8, 1023, 1, False),
        ("tr_mono_prio_e8", "mono_1x63_d63", 8, -1, 0, False),
    ]
    test_specs = [
        ("te_chain_tiny_e12", "chain_8x8_d63", 12, 3, 0, False),
        ("te_chain_med_e12", "chain_8x8_d63", 12, 63, 1, False),
        ("te_chain_hi_e12", "chain_8x8_d63", 12, 1023, 1, False),
        ("te_chain_prio_e12", "chain_8x8_d63", 12, -1, 0, False),
        ("te_tree_tiny_e12", "tree_2_2_4_d63", 12, 3, 0, False),
        ("te_tree_med_e12", "tree_2_2_4_d63", 12, 63, 1, False),
        ("te_tree_hi_e12", "tree_2_2_4_d63", 12, 1023, 1, False),
        ("te_tree_prio_e12", "tree_2_2_4_d63", 12, -1, 0, False),
        ("te_dag48_med_e12", "dag_4x12_d48", 12, 31, 1, True),
        ("te_dag48_hi_e12", "dag_4x12_d48", 12, 511, 1, True),
        ("te_wcc16_tiny_e12", "wcc_16x4_d63", 12, 3, 0, True),
        ("te_wcc16_hi_e12", "wcc_16x4_d63", 12, 1023, 1, True),
        ("te_wcc16_prio_e12", "wcc_16x4_d63", 12, -1, 0, False),
        ("te_dag48_tiny_e12", "dag_4x12_d48", 12, 3, 0, False),
    ]

    def materialize(specs: List[Tuple[str, str, int, int, int, bool]], base_seed: int) -> List[Dict[str, object]]:
        cases = []
        for idx, (name, topo, n_ep, mask, bias, use_pred) in enumerate(specs):
            body = build_topology_body(topo, seed=base_seed + idx * 13)
            bar = build_priority_dispatch_barrier(seed=base_seed + idx * 29)
            pred = 2 if use_pred else NO_PRED
            if mask == -1:
                seg_lin = SegmentSpecV87(
                    kind=SEG_LINEAR_DYN_REG, instrs=body,
                    trip_reg=3, trip_shift=0, pred_reg=pred, trip_mask=1023, trip_bias=0,
                )
            else:
                seg_lin = SegmentSpecV87(
                    kind=SEG_LINEAR_DYN_REG, instrs=body,
                    trip_reg=1, trip_shift=4, pred_reg=pred, trip_mask=mask, trip_bias=bias,
                )
            segs = (SegmentSpecV87(kind=SEG_NONLINEAR_BARRIER, instrs=bar), seg_lin)
            cases.append({"name": name, "topology": topo, "n_epochs": n_ep, "segments": segs})
        return cases

    return materialize(train_specs, 500), materialize(test_specs, 1500)


def _eval_policy_on_split(
    cases: Sequence[Dict[str, object]],
    oracle_table: Dict[str, Dict[int, float]],
    batch_size: int,
    reps: int,
    mode: int,
    policy: CostPolicyV87,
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
            r = run_multi_epoch(segs, batch_size, n_ep, mode, 10, 42, policy)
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


def run_search_comparison(
    batch_size: int = 1024,
    cal_reps: int = 5,
    budget: int = 24,
    seed: int = 2026,
) -> List[Dict[str, object]]:
    train_cases, test_cases = _build_calibration_cases(batch_size)
    tier_modes = [MODE_DIRECT_DIV, MODE_SIMT_PRED, MODE_SCC_DYADIC_CACHED, MODE_SCC_BUCKET_CACHED]
    default_pol = CostPolicyV87()

    train_oracle: Dict[str, Dict[int, float]] = {}
    for c in train_cases:
        res = measure_modes_paired(c["segments"], batch_size, int(c["n_epochs"]), tier_modes, reps=cal_reps)
        train_oracle[str(c["name"])] = {m: float(res[m]["total_us"]) for m in tier_modes}

    test_oracle: Dict[str, Dict[int, float]] = {}
    for c in test_cases:
        res = measure_modes_paired(c["segments"], batch_size, int(c["n_epochs"]), tier_modes, reps=cal_reps)
        test_oracle[str(c["name"])] = {m: float(res[m]["total_us"]) for m in tier_modes}

    grid_simt = [60, 100, 125, 160, 220]
    grid_sq = [300, 450, 600, 800, 1000]
    grid_app = [120, 160, 200, 260, 340]
    grid_gath = [150, 200, 250, 320, 420]
    grid_u = [8, 16, 32, 48]

    eval_cache: Dict[Tuple[int, int, int, int, int], Dict[str, float]] = {}

    def eval_train(pol: CostPolicyV87) -> Dict[str, float]:
        k = pol.as_tuple()
        if k not in eval_cache:
            eval_cache[k] = _eval_policy_on_split(train_cases, train_oracle, batch_size, cal_reps, MODE_AUTO4_CACHED, pol)
        return eval_cache[k]

    rng = random.Random(seed)
    rand_best = default_pol
    rand_best_m = eval_train(rand_best)
    for _ in range(budget - 1):
        cand = CostPolicyV87(
            rng.choice(grid_simt), rng.choice(grid_sq), rng.choice(grid_app),
            rng.choice(grid_gath), rng.choice(grid_u),
        )
        m = eval_train(cand)
        if m["score"] > rand_best_m["score"] + 1e-4:
            rand_best, rand_best_m = cand, m

    ca_best = default_pol
    ca_best_m = eval_train(ca_best)
    ca_evals = 1
    dims = [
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
            )
            if d[field] == v:
                continue
            d[field] = v
            cand = CostPolicyV87(**d)
            ca_evals += 1
            m = eval_train(cand)
            if m["score"] > ca_best_m["score"] + 1e-4:
                ca_best, ca_best_m = cand, m

    rng_ea = random.Random(seed + 99)
    pop: List[Tuple[float, CostPolicyV87]] = [(eval_train(default_pol)["score"], default_pol)]
    ea_evals = 1
    while ea_evals < min(6, budget):
        cand = CostPolicyV87(
            rng_ea.choice(grid_simt), rng_ea.choice(grid_sq), rng_ea.choice(grid_app),
            rng_ea.choice(grid_gath), rng_ea.choice(grid_u),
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
        )
        mut_field, mut_grid = rng_ea.choice(dims)
        d[mut_field] = rng_ea.choice(mut_grid)
        cand = CostPolicyV87(**d)
        pop.append((eval_train(cand)["score"], cand))
        ea_evals += 1
    pop.sort(key=lambda x: x[0], reverse=True)
    ea_best = pop[0][1]

    rows: List[Dict[str, object]] = []
    entries = [
        ("v86_auto4_uncached", 0, MODE_AUTO4_UNCACHED, default_pol),
        ("v87_auto4_default", 1, MODE_AUTO4_CACHED, default_pol),
        ("random_search_b24", budget, MODE_AUTO4_CACHED, rand_best),
        ("coord_ascent_b24", budget, MODE_AUTO4_CACHED, ca_best),
        ("evo_search_b24", budget, MODE_AUTO4_CACHED, ea_best),
    ]
    for label, b_used, mode, pol in entries:
        tr = _eval_policy_on_split(train_cases, train_oracle, batch_size, cal_reps, mode, pol)
        te = _eval_policy_on_split(test_cases, test_oracle, batch_size, cal_reps, mode, pol)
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


# ---------------------------------------------------------------------------
# Main Multi-Epoch Dynamic-CFG & Boundary Benchmarks
# ---------------------------------------------------------------------------

def run_cached_cfg_benchmarks(
    batch_size: int = 1024,
    reps: int = 13,
    policy: CostPolicyV87 | None = None,
) -> List[Dict[str, object]]:
    pol = policy or CostPolicyV87()
    modes = [MODE_DIRECT_DIV, MODE_SIMT_PRED, MODE_MONO_DYADIC, MODE_AUTO4_UNCACHED, MODE_AUTO4_CACHED]
    scenarios = [
        ("mono_short_barrier_heavy_e16", build_short_barrier_heavy_program(batch_size, seed=303), 16),
        ("mono_short_barrier_heavy_e1_cold", build_short_barrier_heavy_program(batch_size, seed=303), 1),
        ("pipelines_dyncfg_e16", build_dyncfg_os_program("pipelines_4x_8to8_d63", False, 101), 16),
        ("wcc_dyncfg_e16", build_dyncfg_os_program("wcc_8x8_d63", False, 102), 16),
        ("fanout_dyncfg_e16", build_dyncfg_os_program("fanout_1x8_to_7x8_d63", False, 103), 16),
        ("chain_dyncfg_e16", build_dyncfg_os_program("chain_8x8_d63", False, 104), 16),
        ("mono_dyncfg_e16", build_dyncfg_os_program("mono_1x63_d63", False, 105), 16),
        ("branch_skip_dyncfg_e16", build_dyncfg_os_program("pipelines_4x_8to8_d63", True, 106), 16),
        ("pipelines_dyncfg_e1_cold", build_dyncfg_os_program("pipelines_4x_8to8_d63", False, 101), 1),
    ]

    rows: List[Dict[str, object]] = []
    for name, segs, n_ep in scenarios:
        res = measure_modes_paired(segs, batch_size, n_ep, modes, reps=reps, tx_abort_every=10, seed=42, policy=pol)
        t_dir = float(res[MODE_DIRECT_DIV]["total_us"])
        t_simt = float(res[MODE_SIMT_PRED]["total_us"])
        t_mono = float(res[MODE_MONO_DYADIC]["total_us"])
        t_unc = float(res[MODE_AUTO4_UNCACHED]["total_us"])
        t_cac = float(res[MODE_AUTO4_CACHED]["total_us"])
        rc = res[MODE_AUTO4_CACHED]
        ru = res[MODE_AUTO4_UNCACHED]
        tiers = f"{rc['n_tier_direct']}/{rc['n_tier_simt']}/{rc['n_tier_dyadic']}/{rc['n_tier_bucket']}"
        rows.append({
            "program": name,
            "epochs": n_ep,
            "direct_us": round(t_dir, 2),
            "simt_us": round(t_simt, 2),
            "mono_us": round(t_mono, 2),
            "auto4_uncached_us": round(t_unc, 2),
            "auto4_cached_us": round(t_cac, 2),
            "cached_vs_uncached": round(t_unc / t_cac, 3),
            "cached_vs_direct": round(t_dir / t_cac, 2),
            "cached_vs_simt": round(t_simt / t_cac, 3),
            "cached_vs_mono": round(t_mono / t_cac, 2),
            "tiers_DSYB": tiers,
            "plan_hits": int(rc["plan_cache_hits"]),
            "basis_hits": int(rc["basis_cache_hits"]),
            "muls_uncached": int(ru["basis_muls_executed"]),
            "muls_cached": int(rc["basis_muls_executed"]),
            "cached_gops": round(float(rc["g_eff_ops_per_sec"]), 2),
        })
    return rows


def run_epoch_scaling(
    batch_size: int = 1024,
    reps: int = 11,
    policy: CostPolicyV87 | None = None,
) -> List[Dict[str, object]]:
    pol = policy or CostPolicyV87()
    modes = [MODE_SIMT_PRED, MODE_AUTO4_UNCACHED, MODE_AUTO4_CACHED]
    programs = [
        ("mono_short_barrier_heavy", build_short_barrier_heavy_program(batch_size, seed=303)),
        ("pipelines_dyncfg", build_dyncfg_os_program("pipelines_4x_8to8_d63", False, 101)),
        ("mono_dyncfg", build_dyncfg_os_program("mono_1x63_d63", False, 105)),
    ]
    rows: List[Dict[str, object]] = []
    for pname, segs in programs:
        for n_ep in (1, 4, 16, 64):
            res = measure_modes_paired(segs, batch_size, n_ep, modes, reps=reps, tx_abort_every=10, seed=42, policy=pol)
            t_simt = float(res[MODE_SIMT_PRED]["total_us"])
            t_unc = float(res[MODE_AUTO4_UNCACHED]["total_us"])
            t_cac = float(res[MODE_AUTO4_CACHED]["total_us"])
            rc = res[MODE_AUTO4_CACHED]
            ru = res[MODE_AUTO4_UNCACHED]
            rows.append({
                "program": pname,
                "epochs": n_ep,
                "simt_us": round(t_simt, 2),
                "auto4_uncached_us": round(t_unc, 2),
                "auto4_cached_us": round(t_cac, 2),
                "cached_vs_uncached": round(t_unc / t_cac, 3),
                "cached_vs_simt": round(t_simt / t_cac, 3),
                "plan_hits": int(rc["plan_cache_hits"]),
                "basis_hits": int(rc["basis_cache_hits"]),
                "muls_uncached": int(ru["basis_muls_executed"]),
                "muls_cached": int(rc["basis_muls_executed"]),
                "compile_uncached_us": round(float(ru["compile_us"]), 2),
                "compile_cached_us": round(float(rc["compile_us"]), 2),
            })
    return rows


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
