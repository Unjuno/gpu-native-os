"""Benchmark harness, Train-only policy search, oracle parity, and 5-mutant kill suite for v9.5."""

from __future__ import annotations

import csv
import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .runtime import (
    GnoV95Policy,
    GnoV95Stats,
    GnoV95Task,
    LANES,
    MASK64,
    MODE_M0_REF_DENSE,
    MODE_M1_V88_DAG_ROW,
    MODE_M2_L0_STEP_CSR,
    MODE_M3_TEMPORAL_CHAIN_STATIC,
    MODE_M4_TEMPORAL_CHAIN_EWMA,
    MODE_M5_ADAPTIVE_CVAR,
    MODE_NAMES,
    MUTANT_DROP_STEP_BIT,
    MUTANT_IGNORE_DAG_RAW,
    MUTANT_L0_STALE_VERSION,
    MUTANT_NAMES,
    MUTANT_REVERSE_CHAIN_ORDER,
    MUTANT_SKIP_ABORT_ROLLBACK,
    NROWS,
    V95Runtime,
    compute_row_masks_py,
    default_policy_for_mode,
    oracle_run_batch,
    oracle_state_hash,
    verify_sympy_temporal_chain_theorem,
)

_DIR = Path(__file__).resolve().parent

DEFAULT_SEED = 95202612
DEFAULT_SAMPLES = 15
DEFAULT_SEARCH_BUDGET = 16


@dataclass
class ScheduleSpec:
    name: str
    split: str  # "train" or "test"
    working_set: int
    tasks: List[GnoV95Task]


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
    rng = random.Random(seed ^ 0x5A5A9595)
    return [rng.getrandbits(64) for _ in range(NROWS * LANES)]


def _make_task(
    prog_id: int,
    prog_version: int,
    steps: int,
    prog_index: int,
    masks: Sequence[Tuple[int, int]],
    warp_mask: int,
    fault_flag: int = 0,
) -> GnoV95Task:
    rmask, wmask = masks[prog_index]
    return GnoV95Task(
        prog_id, prog_version, steps, prog_index, rmask, wmask, warp_mask, fault_flag, 0
    )


def build_workloads(
    seed: int = DEFAULT_SEED,
) -> Tuple[List[int], List[List[List[int]]], List[int], List[ScheduleSpec]]:
    """Construct 6 OS workloads strictly partitioned into 3 Train and 3 Held-Out Test."""
    rng = random.Random(seed)
    init_state = make_init_state(seed)

    # 4 disjoint 4-row hot subsystems ([0..3], [8..11], [16..19], [24..27]) so
    # 4-deep serial chains within a subsystem stay <= 4..6 union dirty rows.
    subsystems = [list(range(s * 8, s * 8 + 4)) for s in range(4)]

    # Program catalog layout:
    #   0..31  : Train catalog (8 programs per subsystem, 2-3 dirty rows)
    #   32..63 : Unseen Holdout 32-program catalog (8 programs per subsystem)
    #   64..67 : Bumped-version matrices for holdout version invalidations
    #   68..83 : Unseen Holdout W=16 catalog for non-stationary phase-shift test
    #   84..91 : Dense all-row matrices (write_row_mask = 0xFFFFFFFF) for boundary test
    prog_mats: List[List[List[int]]] = []
    for i in range(32):
        prog_mats.append(make_subrow_gl32_matrix(rng, subsystems[i % 4], dirty_count=2 if i % 2 == 0 else 3))
    for i in range(32):
        prog_mats.append(make_subrow_gl32_matrix(rng, subsystems[i % 4], dirty_count=2 if i % 3 == 0 else 3))
    for s in range(4):
        prog_mats.append(make_subrow_gl32_matrix(rng, subsystems[s], dirty_count=3))
    for i in range(16):
        prog_mats.append(make_subrow_gl32_matrix(rng, subsystems[i % 4], dirty_count=3))
    for _ in range(8):
        prog_mats.append(make_dense_allrow_gl32_matrix(rng))

    masks = [compute_row_masks_py(m) for m in prog_mats]
    prog_mats_flat = flatten_mats(prog_mats)

    schedules: List[ScheduleSpec] = []

    # ------------------------------------------------------------------
    # TRAIN 1: train_serial_dep_chain_healthy (128 tasks, 0% faults)
    # Deep 4-link dependent serial chains on same warp with multi-bit steps
    # (7, 11, 13, 15). Breaks v8.8's wave_width=1.00 serial wall!
    # ------------------------------------------------------------------
    t1: List[GnoV95Task] = []
    step_pool = (7, 11, 13, 15)
    for blk in range(32):
        w_mask = 1 << (blk % 4)
        sub = blk % 4
        for link in range(4):
            pid = ((link % 4) * 4) + sub  # All 4 links contend on the SAME subsystem & warp!
            steps = step_pool[(blk + link) % 4]
            t1.append(_make_task(pid, 1, steps, pid, masks, w_mask, 0))
    schedules.append(ScheduleSpec("train_serial_dep_chain_healthy", "train", 16, t1))

    # ------------------------------------------------------------------
    # TRAIN 2: train_mixed_dag_and_chains (128 tasks, ~4% faults)
    # 2D disjoint-row DAG tasks interleaved with 4-deep serial chains.
    # ------------------------------------------------------------------
    t2: List[GnoV95Task] = []
    for blk in range(16):
        # 4-deep serial chain on warp 0 subsystem 0
        for link in range(4):
            pid = (link % 4) * 4 + 0
            steps = step_pool[(blk + link) % 4]
            fault = 1 if (blk == 7 and link == 2) else 0
            t2.append(_make_task(pid, 1, steps, pid, masks, 0x01, fault))
        # 4 independent tasks across warps 1..3 and disjoint subsystem on warp 0
        for j in range(4):
            w_mask = 1 << (j if j > 0 else 0)
            sub = (j + 1) % 4 if j == 0 else j
            pid = 16 + ((blk % 2) * 4) + sub
            steps = step_pool[(blk + j) % 4]
            fault = 1 if (blk % 5 == 4 and j == 2) else 0
            t2.append(_make_task(pid, 1, steps, pid, masks, w_mask, fault))
    schedules.append(ScheduleSpec("train_mixed_dag_and_chains", "train", 24, t2))

    # ------------------------------------------------------------------
    # TRAIN 3: train_fault_storm_serial (128 tasks, 25% faults)
    # Adversarial fault storm on serial chains: punishes static speculation
    # (M3) with aborts/replays, testing M4's EWMA adaptive chain gate.
    # ------------------------------------------------------------------
    t3: List[GnoV95Task] = []
    for blk in range(32):
        w_mask = 1 << (blk % 4)
        sub = blk % 4
        for link in range(4):
            pid = ((link % 3) * 4) + sub  # W=12
            steps = step_pool[(blk + link) % 4]
            fault = 1 if (link == (blk % 4)) else 0  # 25% fault rate (1 per 4-link chain!)
            t3.append(_make_task(pid, 1, steps, pid, masks, w_mask, fault))
    schedules.append(ScheduleSpec("train_fault_storm_serial", "train", 12, t3))

    # ------------------------------------------------------------------
    # HOLDOUT TEST 1: holdout_unseen_deep_chains_32p (160 tasks, ~2.5% faults + ver bumps)
    # Unseen 32-program catalog (32..63) with 4-deep serial chains + version bumps.
    # ------------------------------------------------------------------
    t4: List[GnoV95Task] = []
    for blk in range(40):
        w_mask = 1 << (blk % 4)
        sub = blk % 4
        for link in range(4):
            base_pid = 32 + (((blk + link) % 8) * 4) + sub
            ver = 2 if (blk >= 30 and (base_pid - 32) < 4) else 1
            pidx = (64 + sub) if ver == 2 else base_pid
            steps = step_pool[(blk + link) % 4]
            fault = 1 if (blk % 10 == 9 and link == 1) else 0
            t4.append(_make_task(base_pid, ver, steps, pidx, masks, w_mask, fault))
    schedules.append(ScheduleSpec("holdout_unseen_deep_chains_32p", "test", 32, t4))

    # ------------------------------------------------------------------
    # HOLDOUT TEST 2: holdout_phase_shift_fault_burst (160 tasks)
    # Non-stationary phase shift on unseen W=16 catalog (68..83):
    #   Blocks 0..19  (80 tasks): 0% faults (healthy deep chains)
    #   Blocks 20..29 (40 tasks): 35% fault storm (14/40 faults -> EWMA must throttle!)
    #   Blocks 30..39 (40 tasks): 0% faults (EWMA must recover & re-enable fusion!)
    # ------------------------------------------------------------------
    t5: List[GnoV95Task] = []
    for blk in range(40):
        w_mask = 1 << (blk % 4)
        sub = blk % 4
        for link in range(4):
            pid = 68 + (((blk + link) % 4) * 4) + sub
            steps = step_pool[(blk + link) % 4]
            if 20 <= blk < 30:
                fault = 1 if ((blk * 4 + link) % 3 == 0) else 0  # ~33% fault storm
            else:
                fault = 0
            t5.append(_make_task(pid, 1, steps, pid, masks, w_mask, fault))
    schedules.append(ScheduleSpec("holdout_phase_shift_fault_burst", "test", 16, t5))

    # ------------------------------------------------------------------
    # HOLDOUT TEST 3: holdout_dense_allrow_serial (64 tasks, 6.25% faults)
    # Honest boundary workload: dense all-row matrices (dirty=32 > max_chain_dirty).
    # Temporal fusion MUST cleanly decline (chains_fused=0) and use CSR AVX-512 bypass.
    # ------------------------------------------------------------------
    t6: List[GnoV95Task] = []
    for i in range(64):
        pidx = 84 + (i % 8)
        steps = 3 + (i % 7)
        fault = 1 if (i % 16 == 15) else 0
        t6.append(_make_task(pidx, 1, steps, pidx, masks, 0x01, fault))
    schedules.append(ScheduleSpec("holdout_dense_allrow_serial", "test", 8, t6))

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


def _policy_to_tuple(pol: GnoV95Policy) -> Tuple[int, int, int, int, int, int, int]:
    return (
        int(pol.max_wave_size),
        int(pol.lookahead_window),
        int(pol.max_chain_len),
        int(pol.max_chain_union_dirty),
        int(pol.ewma_fault_thresh_pct),
        int(pol.enable_homog_fusion),
        int(pol.enable_l0_cache),
    )


def _measure_policy_on_schedules(
    rt: V95Runtime,
    init_buf,
    state_buf,
    mats_buf,
    num_progs: int,
    prepared_schedules: Sequence[Tuple[ScheduleSpec, object]],
    pol_tuple: Tuple[int, int, int, int, int, int, int],
    mode: int = MODE_M5_ADAPTIVE_CVAR,
    reps: int = 5,
) -> Dict[str, float]:
    pol = GnoV95Policy(*pol_tuple)
    p50_by_sched: Dict[str, float] = {}
    for sch, task_arr in prepared_schedules:
        rt.run_batch_prepared(init_buf, state_buf, mats_buf, num_progs, task_arr, len(sch.tasks), mode, pol)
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
    rt: V95Runtime,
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
    wave_choices = [4, 8, 12]
    win_choices = [4, 8, 12, 16]
    chain_choices = [1, 2, 4, 6, 8]
    dirty_choices = [4, 6, 8, 12]
    ewma_choices = [0, 4, 8, 12, 18]
    homog_choices = [0, 1]
    l0_choices = [1]  # L0 enabled for M5 search space
    all_choices = [
        wave_choices,
        win_choices,
        chain_choices,
        dirty_choices,
        ewma_choices,
        homog_choices,
        l0_choices,
    ]

    init_buf, state_buf, mats_buf = rt.prepare_buffers(init_state, prog_mats_flat)
    train_prepared = [(s, rt.prepare_tasks(s.tasks)) for s in train_schedules]
    test_prepared = [(s, rt.prepare_tasks(s.tasks)) for s in test_schedules]

    m1_pol_tuple = _policy_to_tuple(default_policy_for_mode(MODE_M1_V88_DAG_ROW))
    m1_train_p50 = _measure_policy_on_schedules(
        rt, init_buf, state_buf, mats_buf, num_progs, train_prepared, m1_pol_tuple, MODE_M1_V88_DAG_ROW, reps=reps
    )
    m1_test_p50 = _measure_policy_on_schedules(
        rt, init_buf, state_buf, mats_buf, num_progs, test_prepared, m1_pol_tuple, MODE_M1_V88_DAG_ROW, reps=reps
    )

    def _eval_split(
        pol_tuple: Tuple[int, int, int, int, int, int, int],
        scheds: Sequence[ScheduleSpec],
        prep: Sequence[Tuple[ScheduleSpec, object]],
        m1_map: Dict[str, float],
    ) -> Tuple[float, float, float, float]:
        p50_map = _measure_policy_on_schedules(
            rt, init_buf, state_buf, mats_buf, num_progs, prep, pol_tuple, MODE_M5_ADAPTIVE_CVAR, reps=reps
        )
        lats = [p50_map[s.name] for s in scheds]
        spds = [m1_map[s.name] / max(p50_map[s.name], 1e-6) for s in scheds]
        gm_lat = _geomean(lats)
        gm_spd = _geomean(spds)
        worst_spd = min(spds)
        cvar_obj = 0.6 * gm_spd + 0.4 * worst_spd
        return gm_lat, gm_spd, worst_spd, cvar_obj

    # 1. random_search (minimizing Train geomean latency)
    rng_r = random.Random(seed + 101)
    best_r_pol = (8, 12, 1, 8, 8, 1, 1)
    best_r_m = (1e18, 0.0, 0.0, 0.0)
    for _ in range(budget):
        cand = tuple(rng_r.choice(c) for c in all_choices)
        m = _eval_split(cand, train_schedules, train_prepared, m1_train_p50)  # type: ignore[arg-type]
        if m[0] < best_r_m[0]:
            best_r_m = m
            best_r_pol = cand  # type: ignore[assignment]

    # 2. evo_1plus1_es (minimizing Train geomean latency)
    rng_e = random.Random(seed + 202)
    cur_e_pol = (8, 8, 2, 8, 8, 1, 1)
    cur_e_m = _eval_split(cur_e_pol, train_schedules, train_prepared, m1_train_p50)
    for _ in range(max(0, budget - 1)):
        cand_list = list(cur_e_pol)
        dim = rng_e.randrange(len(all_choices) - 1)
        cand_list[dim] = rng_e.choice(all_choices[dim])
        cand = tuple(cand_list)
        m = _eval_split(cand, train_schedules, train_prepared, m1_train_p50)  # type: ignore[arg-type]
        if m[0] <= cur_e_m[0]:
            cur_e_m = m
            cur_e_pol = cand  # type: ignore[assignment]

    # 3. evo_cvar_minimax (4-individual diverse-seeded population CVaR evolution)
    rng_c = random.Random(seed + 303)
    pop_c: List[Tuple[Tuple[float, float, float, float], Tuple[int, int, int, int, int, int, int]]] = []
    seed_pol_c = (8, 12, 4, 8, 8, 1, 1)
    pop_c.append((_eval_split(seed_pol_c, train_schedules, train_prepared, m1_train_p50), seed_pol_c))
    evals_c = 1
    while len(pop_c) < 4 and evals_c < budget:
        cand = tuple(rng_c.choice(c) for c in all_choices)
        pop_c.append((_eval_split(cand, train_schedules, train_prepared, m1_train_p50), cand))  # type: ignore[arg-type]
        evals_c += 1
    while evals_c < budget:
        pop_c.sort(key=lambda x: x[0][3], reverse=True)
        parent = pop_c[0][1] if rng_c.random() < 0.7 else pop_c[1][1]
        cand_list = list(parent)
        n_mut = 1 if rng_c.random() < 0.65 else 2
        for dim in rng_c.sample(range(len(all_choices) - 1), n_mut):
            cand_list[dim] = rng_c.choice(all_choices[dim])
        cand = tuple(cand_list)
        pop_c.append((_eval_split(cand, train_schedules, train_prepared, m1_train_p50), cand))  # type: ignore[arg-type]
        evals_c += 1
    pop_c.sort(key=lambda x: x[0][3], reverse=True)
    cur_c_m, cur_c_pol = pop_c[0]

    # Strictly evaluate winners on Held-Out Test AFTER Train search completes
    r_test = _eval_split(best_r_pol, test_schedules, test_prepared, m1_test_p50)
    e_test = _eval_split(cur_e_pol, test_schedules, test_prepared, m1_test_p50)
    c_test = _eval_split(cur_c_pol, test_schedules, test_prepared, m1_test_p50)

    compare_rows = [
        {
            "search_method": "random_search",
            "budget": budget,
            "policy": str(list(best_r_pol)),
            "train_geomean_us": round(best_r_m[0], 3),
            "train_geomean_speedup_vs_v88": round(best_r_m[1], 3),
            "train_worst_speedup_vs_v88": round(best_r_m[2], 3),
            "train_cvar_obj": round(best_r_m[3], 3),
            "test_geomean_us": round(r_test[0], 3),
            "test_geomean_speedup_vs_v88": round(r_test[1], 3),
            "test_worst_speedup_vs_v88": round(r_test[2], 3),
            "test_cvar_obj": round(r_test[3], 3),
        },
        {
            "search_method": "evo_1plus1_es",
            "budget": budget,
            "policy": str(list(cur_e_pol)),
            "train_geomean_us": round(cur_e_m[0], 3),
            "train_geomean_speedup_vs_v88": round(cur_e_m[1], 3),
            "train_worst_speedup_vs_v88": round(cur_e_m[2], 3),
            "train_cvar_obj": round(cur_e_m[3], 3),
            "test_geomean_us": round(e_test[0], 3),
            "test_geomean_speedup_vs_v88": round(e_test[1], 3),
            "test_worst_speedup_vs_v88": round(e_test[2], 3),
            "test_cvar_obj": round(e_test[3], 3),
        },
        {
            "search_method": "evo_cvar_minimax",
            "budget": budget,
            "policy": str(list(cur_c_pol)),
            "train_geomean_us": round(cur_c_m[0], 3),
            "train_geomean_speedup_vs_v88": round(cur_c_m[1], 3),
            "train_worst_speedup_vs_v88": round(cur_c_m[2], 3),
            "train_cvar_obj": round(cur_c_m[3], 3),
            "test_geomean_us": round(c_test[0], 3),
            "test_geomean_speedup_vs_v88": round(c_test[1], 3),
            "test_worst_speedup_vs_v88": round(c_test[2], 3),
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


def run_mutant_kill_suite(rt: V95Runtime, init_state: Sequence[int]) -> Dict[str, bool]:
    """Verify all 5 v9.5 mutants are decisively killed by the Pure-Python Z_{2^64} oracle."""
    pol_chain = GnoV95Policy(8, 12, 4, 8, 0, 1, 1)
    results: Dict[str, bool] = {}

    # 1. MUTANT_REVERSE_CHAIN_ORDER: Non-commuting M1 (row0 += 3*row1) then M2 (row1 += 5*row0)
    m1 = _identity_mat()
    m1[0][1] = 3
    m1[0][0] = 5
    m2 = _identity_mat()
    m2[1][0] = 7
    m2[1][1] = 9
    mats1 = [m1, m2]
    masks1 = [compute_row_masks_py(m) for m in mats1]
    t1 = [
        _make_task(200, 1, 3, 0, masks1, 0x01, 0),
        _make_task(201, 1, 3, 1, masks1, 0x01, 0),
    ]
    ref_h = oracle_state_hash(oracle_run_batch(init_state, mats1, t1))
    mut_h, _ = rt.run_batch(
        init_state, flatten_mats(mats1), len(mats1), t1,
        MODE_M3_TEMPORAL_CHAIN_STATIC, pol_chain, MUTANT_REVERSE_CHAIN_ORDER,
    )
    results[MUTANT_NAMES[MUTANT_REVERSE_CHAIN_ORDER]] = (mut_h != ref_h)

    # 2. MUTANT_SKIP_ABORT_ROLLBACK: 2-task chain where T1 faults; skipping rollback corrupts replay!
    t2 = [
        _make_task(200, 1, 3, 0, masks1, 0x01, 0),
        _make_task(201, 1, 3, 1, masks1, 0x01, 1),
    ]
    ref_h = oracle_state_hash(oracle_run_batch(init_state, mats1, t2))
    mut_h, _ = rt.run_batch(
        init_state, flatten_mats(mats1), len(mats1), t2,
        MODE_M3_TEMPORAL_CHAIN_STATIC, pol_chain, MUTANT_SKIP_ABORT_ROLLBACK,
    )
    results[MUTANT_NAMES[MUTANT_SKIP_ABORT_ROLLBACK]] = (mut_h != ref_h)

    # 3. MUTANT_L0_STALE_VERSION: Same prog_id=210, version 1 then version 2 with different matrix
    t3 = [
        _make_task(210, 1, 5, 0, masks1, 0x01, 0),
        _make_task(210, 2, 5, 1, masks1, 0x01, 0),
    ]
    ref_h = oracle_state_hash(oracle_run_batch(init_state, mats1, t3))
    mut_h, _ = rt.run_batch(
        init_state, flatten_mats(mats1), len(mats1), t3,
        MODE_M2_L0_STEP_CSR, default_policy_for_mode(MODE_M2_L0_STEP_CSR), MUTANT_L0_STALE_VERSION,
    )
    results[MUTANT_NAMES[MUTANT_L0_STALE_VERSION]] = (mut_h != ref_h)

    # 4. MUTANT_DROP_STEP_BIT: steps=7 (odd); dropping bit 0 executes M^6 instead of M^7
    t4 = [_make_task(220, 1, 7, 0, masks1, 0x01, 0)]
    ref_h = oracle_state_hash(oracle_run_batch(init_state, mats1, t4))
    mut_h, _ = rt.run_batch(
        init_state, flatten_mats(mats1), len(mats1), t4,
        MODE_M2_L0_STEP_CSR, default_policy_for_mode(MODE_M2_L0_STEP_CSR), MUTANT_DROP_STEP_BIT,
    )
    results[MUTANT_NAMES[MUTANT_DROP_STEP_BIT]] = (mut_h != ref_h)

    # 5. MUTANT_IGNORE_DAG_RAW: T0 writes row 0, T1 writes row 0, T2 reads row 0 & writes row 1
    m_w0_a = _identity_mat(); m_w0_a[0][0] = 3
    m_w0_b = _identity_mat(); m_w0_b[0][0] = 5
    m_r0_w1 = _identity_mat(); m_r0_w1[1][0] = 4; m_r0_w1[1][1] = 7
    mats5 = [m_w0_a, m_w0_b, m_r0_w1]
    masks5 = [compute_row_masks_py(m) for m in mats5]
    t5 = [
        _make_task(230, 1, 2, 0, masks5, 0x01, 0),
        _make_task(231, 1, 2, 1, masks5, 0x01, 0),
        _make_task(232, 1, 2, 2, masks5, 0x01, 0),
    ]
    ref_h = oracle_state_hash(oracle_run_batch(init_state, mats5, t5))
    mut_h, _ = rt.run_batch(
        init_state, flatten_mats(mats5), len(mats5), t5,
        MODE_M2_L0_STEP_CSR, default_policy_for_mode(MODE_M2_L0_STEP_CSR), MUTANT_IGNORE_DAG_RAW,
    )
    results[MUTANT_NAMES[MUTANT_IGNORE_DAG_RAW]] = (mut_h != ref_h)

    return results


def run_full_experiment(
    seed: int = DEFAULT_SEED,
    samples: int = DEFAULT_SAMPLES,
    search_budget: int = DEFAULT_SEARCH_BUDGET,
    write_csv: bool = True,
) -> Dict[str, object]:
    """Run SymPy proof, 5-mutant kill suite, Train-only policy search, and 6x6 full benchmark."""
    with V95Runtime() as rt:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(seed)
        num_progs = len(prog_mats)

        sympy_res = verify_sympy_temporal_chain_theorem()
        mutants = run_mutant_kill_suite(rt, init_state)

        train_schedules = [s for s in schedules if s.split == "train"]
        test_schedules = [s for s in schedules if s.split == "test"]
        search_res = run_policy_search(
            rt, init_state, prog_mats_flat, num_progs,
            train_schedules, test_schedules,
            seed=seed, budget=search_budget, reps=max(3, min(5, samples)),
        )
        m5_pol_list = search_res["m5_cvar_winner_policy"]
        m5_pol = GnoV95Policy(*[int(x) for x in m5_pol_list])  # type: ignore[arg-type]

        modes = [
            MODE_M0_REF_DENSE,
            MODE_M1_V88_DAG_ROW,
            MODE_M2_L0_STEP_CSR,
            MODE_M3_TEMPORAL_CHAIN_STATIC,
            MODE_M4_TEMPORAL_CHAIN_EWMA,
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
            mode_stats: Dict[int, GnoV95Stats] = {}
            mode_hashes: Dict[int, int] = {}
            mode_match: Dict[int, bool] = {}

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
                if mode == MODE_M1_V88_DAG_ROW:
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
                        "speedup_vs_m1_v88": round((m1_p50 or p50) / max(p50, 1e-6), 3),
                        "waves_executed": int(st.waves_executed),
                        "avg_wave_width": round(avg_wave, 2),
                        "chains_fused": int(st.chains_fused),
                        "tasks_temporally_fused": int(st.tasks_temporally_fused),
                        "chain_aborts": int(st.chain_aborts),
                        "ewma_throttles": int(st.ewma_throttles),
                        "l0_hits": int(st.l0_hits),
                        "l0_misses": int(st.l0_misses),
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
            meas_path = _DIR / "measurements_summary-v95.csv"
            with meas_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            meas_sha256_prefix = hashlib.sha256(meas_path.read_bytes()).hexdigest()[:12]

            search_rows = search_res["compare_rows"]
            search_path = _DIR / "search_compare-v95.csv"
            with search_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))  # type: ignore[index]
                writer.writeheader()
                writer.writerows(search_rows)  # type: ignore[arg-type]
            search_sha256_prefix = hashlib.sha256(search_path.read_bytes()).hexdigest()[:12]

        return {
            "experiment": "GNO-OS-V95-TEMPORAL-CHAIN-ARENA",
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
