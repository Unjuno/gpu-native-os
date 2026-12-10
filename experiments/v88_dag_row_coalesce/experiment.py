"""Benchmark harness, Train-only policy search, oracle verification, and 5-mutant kill suite for v8.8."""

from __future__ import annotations

import csv
import hashlib
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .runtime import (
    GnoV88Policy,
    GnoV88Task,
    LANES,
    MASK64,
    MODE_M0_REF_DENSE,
    MODE_M1_V86_WARP_GREEDY,
    MODE_M2_ROW_INORDER,
    MODE_M3_DAG_LOOKAHEAD,
    MODE_M4_DAG_FUSED,
    MODE_M5_ADAPTIVE_CVAR,
    MODE_NAMES,
    MUTANT_IGNORE_RAW_HAZARD,
    MUTANT_IGNORE_WAR_HAZARD,
    MUTANT_IGNORE_WAW_HAZARD,
    MUTANT_LEAK_ROW_FAULT,
    MUTANT_NAMES,
    MUTANT_NONE,
    MUTANT_SKIP_TRANSITIVE_DEP,
    NROWS,
    V88Runtime,
    compute_row_masks_py,
    default_policy_for_mode,
    oracle_run_batch,
    oracle_state_hash,
    verify_sympy_dag_row_theorem,
)

_DIR = Path(__file__).resolve().parent

DEFAULT_SEED = 88202612
DEFAULT_SAMPLES = 15
DEFAULT_SEARCH_BUDGET = 16


@dataclass
class ScheduleSpec:
    name: str
    split: str  # "train" or "test"
    working_set: int
    tasks: List[GnoV88Task]


def make_subrow_gl32_matrix(
    rng: random.Random,
    row_subset: Sequence[int],
    dirty_count: int = 3,
) -> List[List[int]]:
    """Generate an invertible sparse matrix in GL_32(Z_{2^64}) confined to row_subset."""
    mat = [[1 if r == c else 0 for c in range(NROWS)] for r in range(NROWS)]
    k = min(dirty_count, len(row_subset))
    dirty_rows = sorted(rng.sample(list(row_subset), k))
    for r in dirty_rows:
        # Odd diagonal ensures invertibility in Z_{2^64}
        mat[r][r] = (rng.randrange(1, 1 << 20) * 2 + 1) & MASK64
        others = [c for c in dirty_rows if c != r]
        for c in rng.sample(others, min(2, len(others))):
            mat[r][c] = (rng.randrange(1, 1 << 18) * 2) & MASK64
    return mat


def make_dense_allrow_gl32_matrix(rng: random.Random) -> List[List[int]]:
    """Generate an invertible dense all-row matrix (write_row_mask = 0xFFFFFFFF)."""
    mat = [[0] * NROWS for _ in range(NROWS)]
    for r in range(NROWS):
        mat[r][r] = (rng.randrange(1, 1 << 20) * 2 + 1) & MASK64
        # Touch next 3 cyclic columns so all 32 rows are dirty and read across all rows
        for offset in (1, 7, 15):
            c = (r + offset) % NROWS
            mat[r][c] = (rng.randrange(1, 1 << 18) * 2) & MASK64
    return mat


def flatten_mats(mats: Sequence[List[List[int]]]) -> List[int]:
    flat: List[int] = []
    for m in mats:
        for row in m:
            flat.extend(row)
    return flat


def make_init_state(seed: int) -> List[int]:
    rng = random.Random(seed ^ 0x5A5A8888)
    return [rng.getrandbits(64) for _ in range(NROWS * LANES)]


def _make_task(
    prog_id: int,
    prog_version: int,
    steps: int,
    prog_index: int,
    masks: Sequence[Tuple[int, int]],
    warp_mask: int,
    fault_flag: int = 0,
) -> GnoV88Task:
    rmask, wmask = masks[prog_index]
    return GnoV88Task(
        prog_id,
        prog_version,
        steps,
        prog_index,
        rmask,
        wmask,
        warp_mask,
        fault_flag,
        0,
        0,
    )


def build_workloads(
    seed: int = DEFAULT_SEED,
) -> Tuple[List[int], List[List[List[int]]], List[int], List[ScheduleSpec]]:
    """Construct 6 OS workloads strictly partitioned into 3 Train and 3 Held-Out Test."""
    rng = random.Random(seed)
    init_state = make_init_state(seed)

    # 4 disjoint 8-row OS subsystems: [0..7], [8..15], [16..23], [24..31]
    subsystems = [list(range(s * 8, (s + 1) * 8)) for s in range(4)]

    # Program catalog layout:
    #   0..31  : Train catalog (8 programs per subsystem, 2-3 dirty rows each)
    #   32..63 : Unseen Holdout 32-program catalog (8 programs per subsystem, 2-3 dirty rows)
    #   64..67 : Bumped-version matrices for holdout version invalidations
    #   68..83 : Unseen Holdout W=16 catalog for L1-thrash DAG test (4 programs per subsystem)
    #   84..91 : Dense all-row matrices (write_row_mask = 0xFFFFFFFF) for serial boundary test
    prog_mats: List[List[List[int]]] = []

    # 0..31: Train catalog
    for i in range(32):
        sub = subsystems[i % 4]
        dc = 2 if (i % 2 == 0) else 3
        prog_mats.append(make_subrow_gl32_matrix(rng, sub, dirty_count=dc))

    # 32..63: Holdout 32-program catalog
    for i in range(32):
        sub = subsystems[i % 4]
        dc = 2 if (i % 3 == 0) else 3
        prog_mats.append(make_subrow_gl32_matrix(rng, sub, dirty_count=dc))

    # 64..67: Bumped-version matrices (one per subsystem)
    for s in range(4):
        prog_mats.append(make_subrow_gl32_matrix(rng, subsystems[s], dirty_count=3))

    # 68..83: Unseen Holdout W=16 catalog
    for i in range(16):
        sub = subsystems[i % 4]
        prog_mats.append(make_subrow_gl32_matrix(rng, sub, dirty_count=2))

    # 84..91: Dense all-row matrices
    for _ in range(8):
        prog_mats.append(make_dense_allrow_gl32_matrix(rng))

    masks = [compute_row_masks_py(m) for m in prog_mats]
    prog_mats_flat = flatten_mats(prog_mats)

    schedules: List[ScheduleSpec] = []

    # ------------------------------------------------------------------
    # TRAIN 1: train_same_warp_disjoint_rows (128 tasks, 15% faults)
    # 4 disjoint 8-row OS subsystems contending on the SAME warp.
    # ------------------------------------------------------------------
    t1: List[GnoV88Task] = []
    for blk in range(32):
        # Alternate which single warp all 4 disjoint-row subsystems contend on
        w_mask = 1 << (blk % 4)
        for sub_idx in range(4):
            pid = ((blk % 4) * 4) + sub_idx  # 0..15, sub_idx == pid % 4
            steps = 4 + ((blk + sub_idx * 3) % 9)
            # ~15% fault rate (19/128 = 14.84%)
            idx = blk * 4 + sub_idx
            fault = 1 if (idx % 20 in (3, 10, 17)) else 0
            t1.append(_make_task(pid, 1, steps, pid, masks, w_mask, fault))
    schedules.append(ScheduleSpec("train_same_warp_disjoint_rows", "train", 16, t1))

    # ------------------------------------------------------------------
    # TRAIN 2: train_hol_blocked_mixed_warps (128 tasks)
    # Heavy warp-0 serial dependency chain interleaved with independent
    # warps 1..3 and disjoint-row tasks on warp 0, exposing HoL blocking.
    # ------------------------------------------------------------------
    t2: List[GnoV88Task] = []
    for blk in range(16):
        # 8 tasks per block = 128 tasks
        # Slot 0 & Slot 1: back-to-back warp-0 subsystem-0 tasks (WAW/RAW HoL blocker!)
        p0 = (blk % 2) * 4 + 0  # subsystem 0
        p1 = ((blk + 1) % 2) * 4 + 0  # subsystem 0
        # Force identical dirty rows on p0/p1 by reusing pid 0 for both chain links
        chain_pid = 0
        steps_c0 = 5 + (blk % 7)
        steps_c1 = 6 + ((blk + 2) % 7)
        f_c0 = 1 if (blk % 5 == 4) else 0
        t2.append(_make_task(chain_pid, 1, steps_c0, chain_pid, masks, 0x01, f_c0))
        t2.append(_make_task(chain_pid, 1, steps_c1, chain_pid, masks, 0x01, 0))
        # Slots 2..4: independent warps 1..3
        for w in (1, 2, 3):
            pid = 4 + (blk % 3) * 4 + w
            steps = 4 + ((blk + w * 2) % 9)
            fault = 1 if (blk % 4 == 2 and w == 2) else 0
            t2.append(_make_task(pid, 1, steps, pid, masks, 1 << w, fault))
        # Slots 5..7: disjoint-row subsystems 1..3 on warp 0 (can hoist into wave 1!)
        for sub_idx in (1, 2, 3):
            pid = 16 + (blk % 2) * 4 + sub_idx
            steps = 3 + ((blk + sub_idx) % 8)
            fault = 1 if (blk % 6 == 3 and sub_idx == 3) else 0
            t2.append(_make_task(pid, 1, steps, pid, masks, 0x01, fault))
    schedules.append(ScheduleSpec("train_hol_blocked_mixed_warps", "train", 24, t2))

    # ------------------------------------------------------------------
    # TRAIN 3: train_homog_fault_burst (128 tasks, 25% fault bursts)
    # Homogeneous syscall bursts across 4 warps + 25% fault rate.
    # ------------------------------------------------------------------
    t3: List[GnoV88Task] = []
    for blk in range(32):
        pid = blk % 12  # W=12 homogeneous bursts
        steps = 6 + (blk % 9)
        for w in range(4):
            # 25% fault burst (32/128 = 25.0%)
            fault = 1 if (w == (blk % 4)) else 0
            t3.append(_make_task(pid, 1, steps, pid, masks, 1 << w, fault))
    schedules.append(ScheduleSpec("train_homog_fault_burst", "train", 12, t3))

    # ------------------------------------------------------------------
    # HOLDOUT TEST 1: holdout_32prog_dag_subwarp_faults (160 tasks)
    # Unseen 32-program catalog (32..63) + 20% fault bursts + version bumps.
    # ------------------------------------------------------------------
    t4: List[GnoV88Task] = []
    for blk in range(20):
        # 8 tasks per block = 160 tasks
        # Pair of same-warp same-subsystem HoL tasks on warp (blk % 4)
        hw = blk % 4
        hw_mask = 1 << hw
        base_pid = 32 + ((blk % 4) * 4)  # subsystem 0 within 32..63
        ver0 = 2 if (blk >= 14 and (base_pid - 32) == 0) else 1
        pidx0 = 64 if ver0 == 2 else base_pid
        t4.append(_make_task(base_pid, ver0, 5 + (blk % 7), pidx0, masks, hw_mask, 1 if blk % 5 == 0 else 0))
        t4.append(_make_task(base_pid, ver0, 6 + (blk % 7), pidx0, masks, hw_mask, 0))
        # 3 same-warp disjoint-row tasks (subsystems 1..3 on hw)
        for sub_idx in (1, 2, 3):
            pid = 32 + ((blk % 8) * 4) + sub_idx
            ver = 2 if (blk >= 15 and pid == 32 + sub_idx) else 1
            pidx = (64 + sub_idx) if ver == 2 else pid
            fault = 1 if (blk % 5 in (1, 3) and sub_idx == 2) else 0
            t4.append(_make_task(pid, ver, 4 + ((blk + sub_idx) % 9), pidx, masks, hw_mask, fault))
        # 3 other-warp tasks (mixed subsystems)
        other_warps = [w for w in range(4) if w != hw]
        for idx_ow, ow in enumerate(other_warps):
            pid = 32 + (((blk + idx_ow + 1) % 8) * 4) + ((idx_ow + 1) % 4)
            fault = 1 if ((blk * 3 + idx_ow) % 5 == 0) else 0
            t4.append(_make_task(pid, 1, 5 + ((blk + ow) % 8), pid, masks, 1 << ow, fault))
    schedules.append(ScheduleSpec("holdout_32prog_dag_subwarp_faults", "test", 32, t4))

    # ------------------------------------------------------------------
    # HOLDOUT TEST 2: holdout_homog_l1_thrash_dag (160 tasks)
    # Unseen W=16 working set (68..83) exceeding L1(8) capacity unless
    # DAG lookahead hoists & fuses interleaved same-program tasks across warps.
    # ------------------------------------------------------------------
    t5: List[GnoV88Task] = []
    # 10 macro-rounds x 16 tasks = 160 tasks
    # In each macro-round, 4 distinct programs (from W=16) are interleaved across
    # all 4 warps in round-robin order [P0@W0, P1@W1, P2@W2, P3@W3, P0@W1, P1@W2, ...]
    # plus a HoL dependency so lookahead groups same-(prog, steps) across warps.
    for mr in range(10):
        base_g = (mr * 4) % 16  # rotates across all 16 programs (68..83)
        progs4 = [68 + ((base_g + k) % 16) for k in range(4)]
        steps4 = [5 + ((mr + k) % 7) for k in range(4)]
        for pass_idx in range(4):
            for k in range(4):
                w = (pass_idx + k) % 4
                pid = progs4[k]
                fault = 1 if (mr % 4 == 3 and pass_idx == 2 and k == 1) else 0
                t5.append(_make_task(pid, 1, steps4[k], pid, masks, 1 << w, fault))
    schedules.append(ScheduleSpec("holdout_homog_l1_thrash_dag", "test", 16, t5))

    # ------------------------------------------------------------------
    # HOLDOUT TEST 3: holdout_dense_allrow_serial_chain (64 tasks)
    # Honest boundary workload: 100% dense all-row WAW chain on warp 0
    # (write_row_mask = 0xFFFFFFFF). avg_wave_width MUST remain 1.00.
    # ------------------------------------------------------------------
    t6: List[GnoV88Task] = []
    for i in range(64):
        pidx = 84 + (i % 8)
        steps = 3 + (i % 7)
        fault = 1 if (i % 16 == 15) else 0
        t6.append(_make_task(pidx, 1, steps, pidx, masks, 0x01, fault))
    schedules.append(ScheduleSpec("holdout_dense_allrow_serial_chain", "test", 8, t6))

    return init_state, prog_mats, prog_mats_flat, schedules


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int((pct / 100.0) * len(sorted_vals))))
    return sorted_vals[idx]


def _geomean(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    return math.exp(sum(math.log(max(v, 1e-9)) for v in vals) / len(vals))


def _policy_to_tuple(pol: GnoV88Policy) -> Tuple[int, int, int, int, int, int, int]:
    return (
        int(pol.max_wave_size),
        int(pol.lookahead_window),
        int(pol.enable_row_coalesce),
        int(pol.enable_homog_fusion),
        int(pol.enable_sparse_rollback),
        int(pol.scan_miss_thresh),
        int(pol.l2_promote_thresh),
    )


def _measure_policy_on_schedules(
    rt: V88Runtime,
    init_buf,
    state_buf,
    mats_buf,
    num_progs: int,
    prepared_schedules: Sequence[Tuple[ScheduleSpec, object]],
    pol_tuple: Tuple[int, int, int, int, int, int, int],
    mode: int = MODE_M5_ADAPTIVE_CVAR,
    reps: int = 5,
) -> Dict[str, float]:
    pol = GnoV88Policy(*pol_tuple)
    p50_by_sched: Dict[str, float] = {}
    for sch, task_arr in prepared_schedules:
        # 1 warmup
        rt.run_batch_prepared(
            init_buf, state_buf, mats_buf, num_progs, task_arr, len(sch.tasks), mode, pol
        )
        times: List[float] = []
        for _ in range(reps):
            dt_us, _, _ = rt.time_batch_prepared(
                init_buf, state_buf, mats_buf, num_progs, task_arr, len(sch.tasks), mode, pol
            )
            times.append(dt_us)
        times.sort()
        p50_by_sched[sch.name] = _percentile(times, 50.0)
    return p50_by_sched


def run_policy_search(
    rt: V88Runtime,
    init_state: Sequence[int],
    prog_mats_flat: Sequence[int],
    num_progs: int,
    train_schedules: Sequence[ScheduleSpec],
    test_schedules: Sequence[ScheduleSpec],
    seed: int = DEFAULT_SEED,
    budget: int = DEFAULT_SEARCH_BUDGET,
    reps: int = 5,
) -> Dict[str, object]:
    """Compare 3 policy search methods on Train split ONLY with equal budget = 16."""
    wave_choices = [2, 4, 8, 12, 16]
    win_choices = [1, 4, 8, 12, 16]
    row_choices = [0, 1]
    homog_choices = [0, 1]
    sparse_rb_choices = [0, 1]
    scan_choices = [2, 4, 6, 8]
    prom_choices = [2, 4, 8]
    all_choices = [
        wave_choices,
        win_choices,
        row_choices,
        homog_choices,
        sparse_rb_choices,
        scan_choices,
        prom_choices,
    ]

    init_buf, state_buf, mats_buf = rt.prepare_buffers(init_state, prog_mats_flat)
    train_prepared = [(s, rt.prepare_tasks(s.tasks)) for s in train_schedules]
    test_prepared = [(s, rt.prepare_tasks(s.tasks)) for s in test_schedules]

    # Measure M1_v86_warp_greedy baseline on Train & Test for speedup calculations
    m1_pol_tuple = _policy_to_tuple(default_policy_for_mode(MODE_M1_V86_WARP_GREEDY))
    m1_train_p50 = _measure_policy_on_schedules(
        rt, init_buf, state_buf, mats_buf, num_progs, train_prepared, m1_pol_tuple, MODE_M1_V86_WARP_GREEDY, reps=reps
    )
    m1_test_p50 = _measure_policy_on_schedules(
        rt, init_buf, state_buf, mats_buf, num_progs, test_prepared, m1_pol_tuple, MODE_M1_V86_WARP_GREEDY, reps=reps
    )

    def _eval_train_metrics(pol_tuple: Tuple[int, int, int, int, int, int, int]) -> Tuple[float, float, float, float]:
        p50_map = _measure_policy_on_schedules(
            rt, init_buf, state_buf, mats_buf, num_progs, train_prepared, pol_tuple, MODE_M5_ADAPTIVE_CVAR, reps=reps
        )
        lats = [p50_map[s.name] for s in train_schedules]
        spds = [m1_train_p50[s.name] / max(p50_map[s.name], 1e-6) for s in train_schedules]
        gm_lat = _geomean(lats)
        gm_spd = _geomean(spds)
        worst_spd = min(spds)
        cvar_obj = 0.6 * gm_spd + 0.4 * worst_spd
        return gm_lat, gm_spd, worst_spd, cvar_obj

    def _eval_test_metrics(pol_tuple: Tuple[int, int, int, int, int, int, int]) -> Tuple[float, float, float, float]:
        p50_map = _measure_policy_on_schedules(
            rt, init_buf, state_buf, mats_buf, num_progs, test_prepared, pol_tuple, MODE_M5_ADAPTIVE_CVAR, reps=reps
        )
        lats = [p50_map[s.name] for s in test_schedules]
        spds = [m1_test_p50[s.name] / max(p50_map[s.name], 1e-6) for s in test_schedules]
        gm_lat = _geomean(lats)
        gm_spd = _geomean(spds)
        worst_spd = min(spds)
        cvar_obj = 0.6 * gm_spd + 0.4 * worst_spd
        return gm_lat, gm_spd, worst_spd, cvar_obj

    # 1. random_search (minimizing Train geomean latency, budget evaluations)
    rng_r = random.Random(seed + 101)
    best_r_pol = (4, 1, 0, 0, 0, 6, 4)
    best_r_metrics = (1e18, 0.0, 0.0, 0.0)
    for _ in range(budget):
        cand = tuple(rng_r.choice(c) for c in all_choices)
        m = _eval_train_metrics(cand)  # type: ignore[arg-type]
        if m[0] < best_r_metrics[0]:
            best_r_metrics = m
            best_r_pol = cand  # type: ignore[assignment]

    # 2. evo_1plus1_es (minimizing Train geomean latency, budget evaluations)
    rng_e = random.Random(seed + 202)
    cur_e_pol = (4, 4, 1, 0, 1, 6, 4)
    cur_e_metrics = _eval_train_metrics(cur_e_pol)
    for _ in range(max(0, budget - 1)):
        cand_list = list(cur_e_pol)
        dim = rng_e.randrange(len(all_choices))
        cand_list[dim] = rng_e.choice(all_choices[dim])
        cand = tuple(cand_list)
        m = _eval_train_metrics(cand)  # type: ignore[arg-type]
        if m[0] <= cur_e_metrics[0]:
            cur_e_metrics = m
            cur_e_pol = cand  # type: ignore[assignment]

    # 3. evo_cvar_minimax (4-individual diverse-seeded population CVaR evolution, budget evaluations)
    rng_c = random.Random(seed + 303)
    pop_c: List[Tuple[Tuple[float, float, float, float], Tuple[int, int, int, int, int, int, int]]] = []
    seed_pol_c = (8, 8, 1, 1, 1, 6, 4)
    pop_c.append((_eval_train_metrics(seed_pol_c), seed_pol_c))
    evals_c = 1
    while len(pop_c) < 4 and evals_c < budget:
        cand = tuple(rng_c.choice(c) for c in all_choices)
        pop_c.append((_eval_train_metrics(cand), cand))  # type: ignore[arg-type]
        evals_c += 1
    while evals_c < budget:
        pop_c.sort(key=lambda x: x[0][3], reverse=True)
        parent = pop_c[0][1] if rng_c.random() < 0.7 else pop_c[1][1]
        cand_list = list(parent)
        n_mut = 1 if rng_c.random() < 0.65 else 2
        for dim in rng_c.sample(range(len(all_choices)), n_mut):
            cand_list[dim] = rng_c.choice(all_choices[dim])
        cand = tuple(cand_list)
        pop_c.append((_eval_train_metrics(cand), cand))  # type: ignore[arg-type]
        evals_c += 1
    pop_c.sort(key=lambda x: x[0][3], reverse=True)
    cur_c_metrics, cur_c_pol = pop_c[0]

    # Evaluate all 3 winners on Held-Out Test (strictly after Train search finishes)
    r_test = _eval_test_metrics(best_r_pol)
    e_test = _eval_test_metrics(cur_e_pol)
    c_test = _eval_test_metrics(cur_c_pol)

    compare_rows = [
        {
            "search_method": "random_search",
            "budget": budget,
            "policy": str(list(best_r_pol)),
            "train_geomean_us": round(best_r_metrics[0], 3),
            "train_geomean_speedup_vs_v86": round(best_r_metrics[1], 3),
            "train_worst_speedup_vs_v86": round(best_r_metrics[2], 3),
            "train_cvar_obj": round(best_r_metrics[3], 3),
            "test_geomean_us": round(r_test[0], 3),
            "test_geomean_speedup_vs_v86": round(r_test[1], 3),
            "test_worst_speedup_vs_v86": round(r_test[2], 3),
            "test_cvar_obj": round(r_test[3], 3),
        },
        {
            "search_method": "evo_1plus1_es",
            "budget": budget,
            "policy": str(list(cur_e_pol)),
            "train_geomean_us": round(cur_e_metrics[0], 3),
            "train_geomean_speedup_vs_v86": round(cur_e_metrics[1], 3),
            "train_worst_speedup_vs_v86": round(cur_e_metrics[2], 3),
            "train_cvar_obj": round(cur_e_metrics[3], 3),
            "test_geomean_us": round(e_test[0], 3),
            "test_geomean_speedup_vs_v86": round(e_test[1], 3),
            "test_worst_speedup_vs_v86": round(e_test[2], 3),
            "test_cvar_obj": round(e_test[3], 3),
        },
        {
            "search_method": "evo_cvar_minimax",
            "budget": budget,
            "policy": str(list(cur_c_pol)),
            "train_geomean_us": round(cur_c_metrics[0], 3),
            "train_geomean_speedup_vs_v86": round(cur_c_metrics[1], 3),
            "train_worst_speedup_vs_v86": round(cur_c_metrics[2], 3),
            "train_cvar_obj": round(cur_c_metrics[3], 3),
            "test_geomean_us": round(c_test[0], 3),
            "test_geomean_speedup_vs_v86": round(c_test[1], 3),
            "test_worst_speedup_vs_v86": round(c_test[2], 3),
            "test_cvar_obj": round(c_test[3], 3),
        },
    ]

    return {
        "budget": budget,
        "m5_cvar_winner_policy": list(cur_c_pol),
        "random_search_policy": list(best_r_pol),
        "evo_1plus1_es_policy": list(cur_e_pol),
        "compare_rows": compare_rows,
    }


def _identity_mat() -> List[List[int]]:
    return [[1 if r == c else 0 for c in range(NROWS)] for r in range(NROWS)]


def run_mutant_kill_suite(
    rt: V88Runtime,
    init_state: Sequence[int],
) -> Dict[str, bool]:
    """Run targeted adversarial schedules to verify all 5 v8.8 mutants are killed by oracle parity."""
    pol_dag = GnoV88Policy(8, 8, 1, 1, 1, 6, 4)
    results: Dict[str, bool] = {}

    # 1. MUTANT_IGNORE_RAW_HAZARD:
    # T0 writes row 0 -> wave 0. T1 writes row 0 -> WAW-blocked to wave 1.
    # T2 reads row 0, writes row 1 -> ONLY RAW-blocked by T0 & T1.
    # Ignoring RAW hoists T2 into wave 0 before T1 runs in wave 1!
    m_w0_a = _identity_mat()
    m_w0_a[0][0] = 3
    m_w0_b = _identity_mat()
    m_w0_b[0][0] = 5
    m_r0_w1 = _identity_mat()
    m_r0_w1[1][0] = 4
    m_r0_w1[1][1] = 7
    mats1 = [m_w0_a, m_w0_b, m_r0_w1]
    masks1 = [compute_row_masks_py(m) for m in mats1]
    t_raw = [
        _make_task(100, 1, 2, 0, masks1, 0x01, 0),
        _make_task(101, 1, 2, 1, masks1, 0x01, 0),
        _make_task(102, 1, 2, 2, masks1, 0x01, 0),
    ]
    ref_h = oracle_state_hash(oracle_run_batch(init_state, mats1, t_raw))
    mut_h, _ = rt.run_batch(
        init_state, flatten_mats(mats1), len(mats1), t_raw, MODE_M3_DAG_LOOKAHEAD, pol_dag, MUTANT_IGNORE_RAW_HAZARD
    )
    results[MUTANT_NAMES[MUTANT_IGNORE_RAW_HAZARD]] = (mut_h != ref_h)

    # 2. MUTANT_IGNORE_WAR_HAZARD:
    # T0 writes row 2 -> wave 0. T1 reads row 0 & writes row 2 -> WAW-blocked to wave 1.
    # T2 writes row 0 -> disjoint from T0, PURE WAR hazard with T1.
    # Ignoring WAR hoists T2 into wave 0, overwriting row 0 before T1 reads it!
    m_w2 = _identity_mat()
    m_w2[2][2] = 3
    m_r0_w2 = _identity_mat()
    m_r0_w2[2][0] = 4
    m_r0_w2[2][2] = 5
    m_w0 = _identity_mat()
    m_w0[0][0] = 7
    mats2 = [m_w2, m_r0_w2, m_w0]
    masks2 = [compute_row_masks_py(m) for m in mats2]
    t_war = [
        _make_task(110, 1, 2, 0, masks2, 0x01, 0),
        _make_task(111, 1, 2, 1, masks2, 0x01, 0),
        _make_task(112, 1, 2, 2, masks2, 0x01, 0),
    ]
    ref_h = oracle_state_hash(oracle_run_batch(init_state, mats2, t_war))
    mut_h, _ = rt.run_batch(
        init_state, flatten_mats(mats2), len(mats2), t_war, MODE_M3_DAG_LOOKAHEAD, pol_dag, MUTANT_IGNORE_WAR_HAZARD
    )
    results[MUTANT_NAMES[MUTANT_IGNORE_WAR_HAZARD]] = (mut_h != ref_h)

    # 3. MUTANT_IGNORE_WAW_HAZARD:
    # T0 writes row 1 -> wave 0.
    # T1 overwrites row 0 from row 2 and updates row 1 (W={0,1}, R={1,2}) -> WAW-blocked to wave 1.
    # T2 overwrites row 0 from row 3 (W={0}, R={3}) -> disjoint from T0, PURE WAW hazard with T1!
    # Ignoring WAW hoists T2 into wave 0 before T1, so T1 clobbers T2's write to row 0!
    m_w1 = _identity_mat()
    m_w1[1][1] = 3
    m_ow0_r2_w1 = _identity_mat()
    m_ow0_r2_w1[0][0] = 0
    m_ow0_r2_w1[0][2] = 5
    m_ow0_r2_w1[1][1] = 7
    m_ow0_r3 = _identity_mat()
    m_ow0_r3[0][0] = 0
    m_ow0_r3[0][3] = 11
    mats3 = [m_w1, m_ow0_r2_w1, m_ow0_r3]
    masks3 = [compute_row_masks_py(m) for m in mats3]
    t_waw = [
        _make_task(120, 1, 1, 0, masks3, 0x01, 0),
        _make_task(121, 1, 1, 1, masks3, 0x01, 0),
        _make_task(122, 1, 1, 2, masks3, 0x01, 0),
    ]
    ref_h = oracle_state_hash(oracle_run_batch(init_state, mats3, t_waw))
    mut_h, _ = rt.run_batch(
        init_state, flatten_mats(mats3), len(mats3), t_waw, MODE_M3_DAG_LOOKAHEAD, pol_dag, MUTANT_IGNORE_WAW_HAZARD
    )
    results[MUTANT_NAMES[MUTANT_IGNORE_WAW_HAZARD]] = (mut_h != ref_h)

    # 4. MUTANT_LEAK_ROW_FAULT:
    # Same warp, disjoint rows: T0 faults on row 0 while T1 succeeds on row 1.
    m_f0 = _identity_mat()
    m_f0[0][0] = 3
    m_f1 = _identity_mat()
    m_f1[1][1] = 5
    mats4 = [m_f0, m_f1]
    masks4 = [compute_row_masks_py(m) for m in mats4]
    t_fault = [
        _make_task(130, 1, 3, 0, masks4, 0x01, 1),
        _make_task(131, 1, 3, 1, masks4, 0x01, 0),
    ]
    ref_h = oracle_state_hash(oracle_run_batch(init_state, mats4, t_fault))
    mut_h, _ = rt.run_batch(
        init_state, flatten_mats(mats4), len(mats4), t_fault, MODE_M2_ROW_INORDER, pol_dag, MUTANT_LEAK_ROW_FAULT
    )
    results[MUTANT_NAMES[MUTANT_LEAK_ROW_FAULT]] = (mut_h != ref_h)

    # 5. MUTANT_SKIP_TRANSITIVE_DEP:
    # Chain T0 (W={0}, R={0}) -> T1 (W={1}, R={0,1}) -> T2 (W={2}, R={1,2}).
    # T0 enters wave 0; T1 waits for wave 1; T2 has ZERO direct conflict with T0
    # and ONLY a transitive conflict via skipped T1!
    m_c0 = _identity_mat()
    m_c0[0][0] = 3
    m_c1 = _identity_mat()
    m_c1[1][0] = 4
    m_c1[1][1] = 5
    m_c2 = _identity_mat()
    m_c2[2][1] = 6
    m_c2[2][2] = 7
    mats5 = [m_c0, m_c1, m_c2]
    masks5 = [compute_row_masks_py(m) for m in mats5]
    t_trans = [
        _make_task(140, 1, 2, 0, masks5, 0x01, 0),
        _make_task(141, 1, 2, 1, masks5, 0x01, 0),
        _make_task(142, 1, 2, 2, masks5, 0x01, 0),
    ]
    ref_h = oracle_state_hash(oracle_run_batch(init_state, mats5, t_trans))
    mut_h, _ = rt.run_batch(
        init_state, flatten_mats(mats5), len(mats5), t_trans, MODE_M3_DAG_LOOKAHEAD, pol_dag, MUTANT_SKIP_TRANSITIVE_DEP
    )
    results[MUTANT_NAMES[MUTANT_SKIP_TRANSITIVE_DEP]] = (mut_h != ref_h)

    return results


def run_full_experiment(
    seed: int = DEFAULT_SEED,
    samples: int = DEFAULT_SAMPLES,
    search_budget: int = DEFAULT_SEARCH_BUDGET,
    write_csv: bool = True,
) -> Dict[str, object]:
    """Run formal proof, 5-mutant kill suite, Train-only policy search, and 6x6 full benchmark."""
    with V88Runtime() as rt:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(seed)
        num_progs = len(prog_mats)

        sympy_res = verify_sympy_dag_row_theorem()
        mutants = run_mutant_kill_suite(rt, init_state)

        train_schedules = [s for s in schedules if s.split == "train"]
        test_schedules = [s for s in schedules if s.split == "test"]
        search_res = run_policy_search(
            rt,
            init_state,
            prog_mats_flat,
            num_progs,
            train_schedules,
            test_schedules,
            seed=seed,
            budget=search_budget,
            reps=max(3, min(5, samples)),
        )
        m5_pol_list = search_res["m5_cvar_winner_policy"]
        m5_pol = GnoV88Policy(*[int(x) for x in m5_pol_list])  # type: ignore[arg-type]

        modes = [
            MODE_M0_REF_DENSE,
            MODE_M1_V86_WARP_GREEDY,
            MODE_M2_ROW_INORDER,
            MODE_M3_DAG_LOOKAHEAD,
            MODE_M4_DAG_FUSED,
            MODE_M5_ADAPTIVE_CVAR,
        ]

        rows: List[Dict[str, object]] = []
        oracle_matches = 0
        total_checks = 0

        init_buf, state_buf, mats_buf = rt.prepare_buffers(init_state, prog_mats_flat)
        for sch in schedules:
            oracle_hash = oracle_state_hash(oracle_run_batch(init_state, prog_mats, sch.tasks))
            task_arr = rt.prepare_tasks(sch.tasks)
            m0_p50: float | None = None
            m1_p50: float | None = None

            mode_pols = {
                m: (m5_pol if m == MODE_M5_ADAPTIVE_CVAR else default_policy_for_mode(m))
                for m in modes
            }
            mode_lats: Dict[int, List[float]] = {m: [] for m in modes}
            mode_stats: Dict[int, GnoV88Stats] = {}
            mode_hashes: Dict[int, int] = {}
            mode_match: Dict[int, bool] = {}

            # Warmup + parity check across all modes
            for mode in modes:
                h, st = rt.run_batch_prepared(
                    init_buf, state_buf, mats_buf, num_progs, task_arr, len(sch.tasks), mode, mode_pols[mode]
                )
                match = (h == oracle_hash)
                total_checks += 1
                if match:
                    oracle_matches += 1
                mode_hashes[mode] = h
                mode_stats[mode] = st
                mode_match[mode] = match

            # Paired round-robin timing across all 6 modes (symmetric CFS jitter cancellation)
            for _ in range(samples):
                for mode in modes:
                    dt_us, h_s, st_s = rt.time_batch_prepared(
                        init_buf, state_buf, mats_buf, num_progs, task_arr, len(sch.tasks), mode, mode_pols[mode]
                    )
                    assert h_s == oracle_hash, f"Oracle mismatch on {sch.name} mode={MODE_NAMES[mode]}"
                    mode_lats[mode].append(dt_us)
                    mode_stats[mode] = st_s

            for mode in modes:
                h = mode_hashes[mode]
                st = mode_stats[mode]
                match = mode_match[mode]
                lat_us = sorted(mode_lats[mode])
                p50 = _percentile(lat_us, 50.0)
                p95 = _percentile(lat_us, 95.0)
                p99 = _percentile(lat_us, 99.0)
                if mode == MODE_M0_REF_DENSE:
                    m0_p50 = p50
                if mode == MODE_M1_V86_WARP_GREEDY:
                    m1_p50 = p50

                avg_wave = float(st.tasks_executed) / max(1.0, float(st.waves_executed))
                cache_kb = 0.0 if mode == MODE_M0_REF_DENSE else round(rt.cache_bytes() / 1024.0, 2)

                rows.append(
                    {
                        "schedule": sch.name,
                        "split": sch.split,
                        "working_set": sch.working_set,
                        "tasks": len(sch.tasks),
                        "mode": MODE_NAMES[mode],
                        "cache_kb": cache_kb,
                        "p50_us": round(p50, 3),
                        "p95_us": round(p95, 3),
                        "p99_us": round(p99, 3),
                        "speedup_vs_m0": round((m0_p50 or p50) / max(p50, 1e-6), 3),
                        "speedup_vs_m1_v86": round((m1_p50 or p50) / max(p50, 1e-6), 3),
                        "waves_executed": int(st.waves_executed),
                        "avg_wave_width": round(avg_wave, 2),
                        "ooo_hoisted_tasks": int(st.ooo_hoisted_tasks),
                        "same_warp_row_coalesces": int(st.same_warp_row_coalesces),
                        "homog_fusions": int(st.homog_fusions),
                        "l1_hits": int(st.l1_hits),
                        "l2_hits": int(st.l2_hits),
                        "full_misses": int(st.full_misses),
                        "l2_promotions": int(st.l2_promotions),
                        "l2_dense_bypasses": int(st.l2_dense_bypasses),
                        "version_invalidations": int(st.version_invalidations),
                        "fault_rollbacks": int(st.fault_rollbacks),
                        "rollback_rows_copied": int(st.rollback_rows_copied),
                        "recomputed_tasks": int(st.recomputed_tasks),
                        "state_hash_hex": f"{h:016x}",
                        "oracle_match": match,
                    }
                )

        meas_sha256_prefix = ""
        search_sha256_prefix = ""
        if write_csv:
            meas_path = _DIR / "measurements_summary-v88.csv"
            with meas_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            meas_sha256_prefix = hashlib.sha256(meas_path.read_bytes()).hexdigest()[:12]

            search_rows = search_res["compare_rows"]
            search_path = _DIR / "search_compare-v88.csv"
            with search_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))  # type: ignore[index]
                writer.writeheader()
                writer.writerows(search_rows)  # type: ignore[arg-type]
            search_sha256_prefix = hashlib.sha256(search_path.read_bytes()).hexdigest()[:12]

        return {
            "experiment": "GNO-OS-V88-DAG-ROW-COALESCE",
            "seed": seed,
            "samples": samples,
            "used_avx512": rt.has_avx512(),
            "physical_gpu_ready": False,
            "cache_kb": round(rt.cache_bytes() / 1024.0, 2),
            "sympy_proof": sympy_res,
            "oracle_matches": f"{oracle_matches}/{total_checks}",
            "mutants_killed": mutants,
            "policy_search": search_res,
            "measurements_csv_sha256_prefix": meas_sha256_prefix,
            "search_compare_csv_sha256_prefix": search_sha256_prefix,
            "rows": rows,
        }
