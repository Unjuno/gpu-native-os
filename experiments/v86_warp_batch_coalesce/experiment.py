"""Benchmark, policy search, oracle verification, and 4-mutant kill suite for v8.6."""

from __future__ import annotations

import csv
import hashlib
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .runtime import (
    GnoV86Policy,
    GnoV86Runtime,
    GnoV86Task,
    LANES,
    MASK64,
    MODE_M0_REF_DENSE,
    MODE_M1_SERIAL_L1L2,
    MODE_M2_COARSE_BATCH_ABORT,
    MODE_M3_WARP_ISOLATED,
    MODE_M4_ADAPTIVE_FUSED,
    MODE_NAMES,
    MUTANT_COARSE_SKIP_REPLAY,
    MUTANT_HOMOG_IGNORE_VERSION,
    MUTANT_IGNORE_WARP_CONFLICT,
    MUTANT_LEAK_FAULT_NEIGHBOR,
    MUTANT_NAMES,
    MUTANT_NONE,
    NROWS,
    python_ring_oracle,
    run_sympy_equivalence_proof,
)

_DIR = Path(__file__).resolve().parent


@dataclass
class ScheduleSpec:
    name: str
    split: str
    working_set: int
    tasks: List[GnoV86Task]


def make_gl32_sparse_matrix(rng: random.Random, dirty_count: int = 4) -> List[List[int]]:
    """Generate an invertible sparse matrix in GL_32(Z_{2^64}) (odd diag, even off-diag)."""
    mat = [[1 if r == c else 0 for c in range(NROWS)] for r in range(NROWS)]
    dirty_rows = sorted(rng.sample(range(NROWS), dirty_count))
    for r in dirty_rows:
        # Odd diagonal in Z_{2^64}
        mat[r][r] = (rng.randrange(1, 1 << 20) * 2 + 1) & MASK64
        # 2 even non-zero off-diagonals within dirty_rows (preserves sparsity across dyadic powers)
        others = [c for c in dirty_rows if c != r]
        for c in rng.sample(others, min(2, len(others))):
            mat[r][c] = (rng.randrange(1, 1 << 18) * 2) & MASK64
    return mat


def flatten_mats(mats: Sequence[List[List[int]]]) -> List[int]:
    flat: List[int] = []
    for m in mats:
        for row in m:
            flat.extend(row)
    return flat


def make_init_state(seed: int) -> List[int]:
    rng = random.Random(seed ^ 0x5A5A5A5A)
    return [rng.getrandbits(64) for _ in range(NROWS * LANES)]


def build_workloads(seed: int) -> Tuple[List[int], List[List[List[int]]], List[int], List[ScheduleSpec]]:
    rng = random.Random(seed)
    init_state = make_init_state(seed)

    # 36 sparse programs (0..31 base + 32..35 bumped versions)
    num_progs = 36
    prog_mats = [make_gl32_sparse_matrix(rng, dirty_count=4) for _ in range(num_progs)]
    prog_mats_flat = flatten_mats(prog_mats)

    schedules: List[ScheduleSpec] = []

    # 1. train_4warp_homog_syscall (train, W=12, 96 tasks = 24 waves x 4 warps, 4 faults)
    t1: List[GnoV86Task] = []
    for rnd in range(2):
        for p in range(12):
            steps = 5 + ((p + rnd) % 11)
            for w in range(4):
                fault = 1 if (rnd == 1 and p in (2, 5, 8, 11) and w == (p % 4)) else 0
                t1.append(GnoV86Task(p, 1, steps, p, 1 << w, fault, 0, 0))
    schedules.append(ScheduleSpec("train_4warp_homog_syscall", "train", 12, t1))

    # 2. train_4warp_heterog_mix (train, W=24, 96 tasks = 24 waves x 4 warps, 8 faults, 2 version bumps)
    t2: List[GnoV86Task] = []
    for wave in range(24):
        for w in range(4):
            pid = (wave * 4 + w) % 24
            ver = 2 if (wave >= 16 and pid in (0, 1)) else 1
            pidx = (32 + pid) if ver == 2 else pid
            steps = 3 + ((wave + w * 3) % 13)
            fault = 1 if (wave % 3 == 2 and w == (wave % 4)) else 0
            t2.append(GnoV86Task(pid, ver, steps, pidx, 1 << w, fault, 0, 0))
    schedules.append(ScheduleSpec("train_4warp_heterog_mix", "train", 24, t2))

    # 3. holdout_32prog_warp_burst_faults (unseen holdout, W=32, 128 tasks = 32 waves x 4 warps, 12 faults, 2 version bumps)
    t3: List[GnoV86Task] = []
    for wave in range(32):
        is_homog = (wave % 2 == 0)
        for w in range(4):
            if is_homog:
                pid = (wave // 2) % 16
                steps = 7 + (wave % 9)
            else:
                pid = 16 + ((wave * 3 + w) % 16)
                steps = 4 + ((wave + w) % 11)
            ver = 2 if (wave >= 24 and pid in (2, 3)) else 1
            pidx = (32 + pid) if ver == 2 else pid
            fault = 1 if (wave in (3, 6, 9, 12, 15, 18, 21, 24, 27, 29, 30, 31) and w == (wave % 4)) else 0
            t3.append(GnoV86Task(pid, ver, steps, pidx, 1 << w, fault, 0, 0))
    schedules.append(ScheduleSpec("holdout_32prog_warp_burst_faults", "holdout", 32, t3))

    # 4. holdout_serial_warp0_conflict (unseen holdout, honest contention boundary: W=16, 64 tasks all on warp 0)
    t4: List[GnoV86Task] = []
    for rnd in range(4):
        for p in range(16):
            steps = 5 + ((p + rnd) % 9)
            fault = 1 if (rnd == 2 and p in (1, 5, 9, 13)) else 0
            t4.append(GnoV86Task(p, 1, steps, p, 0x01, fault, 0, 0))
    schedules.append(ScheduleSpec("holdout_serial_warp0_conflict", "holdout", 16, t4))

    return init_state, prog_mats, prog_mats_flat, schedules


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int((pct / 100.0) * len(sorted_vals))))
    return sorted_vals[idx]


def evaluate_policy_on_train(
    rt: GnoV86Runtime,
    init_buf,
    state_buf,
    mats_buf,
    num_progs: int,
    train_prepared: Sequence[Tuple[ScheduleSpec, object]],
    pol_tuple: Tuple[int, int, int, int],
    reps: int = 5,
) -> Tuple[int, float]:
    pol = GnoV86Policy(*pol_tuple)
    total_recomp = 0
    total_us = 0.0
    for sch, task_arr in train_prepared:
        times = []
        last_st = None
        for _ in range(reps):
            t0 = time.perf_counter_ns()
            _, st = rt.run_schedule_prepared(
                init_buf, state_buf, mats_buf, num_progs, sch.tasks, task_arr, MODE_M4_ADAPTIVE_FUSED, pol
            )
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            times.append(dt_us)
            last_st = st
        times.sort()
        total_us += _percentile(times, 50.0)
        assert last_st is not None
        total_recomp += int(last_st.recomputed_tasks)
    return total_recomp, round(total_us, 3)


def run_policy_search(
    rt: GnoV86Runtime,
    init_state: Sequence[int],
    prog_mats_flat: Sequence[int],
    num_progs: int,
    train_schedules: Sequence[ScheduleSpec],
    seed: int,
    budget: int = 16,
) -> Dict[str, object]:
    wave_choices = [1, 2, 4, 8]
    homog_choices = [0, 1]
    scan_choices = [2, 4, 6, 8]
    prom_choices = [2, 4, 8]

    init_buf, state_buf, mats_buf = rt.prepare_buffers(init_state, prog_mats_flat)
    train_prepared = [(s, rt.prepare_tasks(s.tasks)) for s in train_schedules]

    # 1. random_search (budget evaluations)
    rng_r = random.Random(seed + 101)
    best_r_pol = (1, 0, 6, 4)
    best_r_score = (10**9, 1e18)
    for _ in range(budget):
        cand = (
            rng_r.choice(wave_choices),
            rng_r.choice(homog_choices),
            rng_r.choice(scan_choices),
            rng_r.choice(prom_choices),
        )
        sc = evaluate_policy_on_train(rt, init_buf, state_buf, mats_buf, num_progs, train_prepared, cand)
        if sc < best_r_score:
            best_r_score = sc
            best_r_pol = cand

    # 2. evo_1plus1_es (budget evaluations)
    rng_e = random.Random(seed + 202)
    cur_pol = (1, 0, 4, 4)
    cur_score = evaluate_policy_on_train(rt, init_buf, state_buf, mats_buf, num_progs, train_prepared, cur_pol)
    for _ in range(budget - 1):
        cand_list = list(cur_pol)
        dim = rng_e.randrange(4)
        if dim == 0:
            cand_list[0] = rng_e.choice(wave_choices)
        elif dim == 1:
            cand_list[1] = 1 - cand_list[1]
        elif dim == 2:
            cand_list[2] = rng_e.choice(scan_choices)
        else:
            cand_list[3] = rng_e.choice(prom_choices)
        cand = (cand_list[0], cand_list[1], cand_list[2], cand_list[3])
        sc = evaluate_policy_on_train(rt, init_buf, state_buf, mats_buf, num_progs, train_prepared, cand)
        if sc <= cur_score:
            cur_score = sc
            cur_pol = cand

    winner_name = "evo_1plus1_es" if cur_score <= best_r_score else "random_search"
    winner_pol = cur_pol if cur_score <= best_r_score else best_r_pol
    return {
        "budget": budget,
        "random_search": {
            "policy": list(best_r_pol),
            "recomputed_tasks": best_r_score[0],
            "train_p50_us": best_r_score[1],
        },
        "evo_1plus1_es": {
            "policy": list(cur_pol),
            "recomputed_tasks": cur_score[0],
            "train_p50_us": cur_score[1],
        },
        "winner": winner_name,
        "winner_policy": list(winner_pol),
    }


def run_mutant_kill_suite(
    rt: GnoV86Runtime,
    init_state: Sequence[int],
    prog_mats: Sequence[List[List[int]]],
    prog_mats_flat: Sequence[int],
) -> Dict[str, bool]:
    num_progs = len(prog_mats)
    pol = GnoV86Policy(4, 1, 6, 4)
    results: Dict[str, bool] = {}

    # 1. MUTANT_IGNORE_WARP_CONFLICT: two guaranteed non-commuting GL_32(Z_{2^64}) matrices on shared rows [0, 1]
    ma = [[1 if r == c else 0 for c in range(NROWS)] for r in range(NROWS)]
    mb = [[1 if r == c else 0 for c in range(NROWS)] for r in range(NROWS)]
    ma[0][0], ma[0][1], ma[1][1] = 3, 2, 5
    mb[0][0], mb[1][0], mb[1][1] = 7, 4, 9
    nc_mats = [ma, mb]
    nc_flat = flatten_mats(nc_mats)
    t_conflict = [
        GnoV86Task(100, 1, 3, 0, 0x01, 0, 0, 0),
        GnoV86Task(101, 1, 5, 1, 0x01, 0, 0, 0),
    ]
    ref_h = python_ring_oracle(init_state, nc_mats, t_conflict)
    mut_h, _ = rt.run_schedule(
        init_state, nc_flat, 2, t_conflict, MODE_M3_WARP_ISOLATED, pol, MUTANT_IGNORE_WARP_CONFLICT
    )
    results[MUTANT_NAMES[MUTANT_IGNORE_WARP_CONFLICT]] = (mut_h != ref_h)

    # 2. MUTANT_LEAK_FAULT_NEIGHBOR: warp 0 faults while warp 1 is healthy
    t_fault = [
        GnoV86Task(0, 1, 3, 0, 0x01, 1, 0, 0),
        GnoV86Task(1, 1, 5, 1, 0x02, 0, 0, 0),
    ]
    ref_h = python_ring_oracle(init_state, prog_mats, t_fault)
    mut_h, _ = rt.run_schedule(
        init_state, prog_mats_flat, num_progs, t_fault, MODE_M3_WARP_ISOLATED, pol, MUTANT_LEAK_FAULT_NEIGHBOR
    )
    results[MUTANT_NAMES[MUTANT_LEAK_FAULT_NEIGHBOR]] = (mut_h != ref_h)

    # 3. MUTANT_HOMOG_IGNORE_VERSION: same prog_id & steps, different prog_version
    t_ver = [
        GnoV86Task(0, 1, 5, 0, 0x01, 0, 0, 0),
        GnoV86Task(0, 2, 5, 32, 0x02, 0, 0, 0),
    ]
    ref_h = python_ring_oracle(init_state, prog_mats, t_ver)
    mut_h, _ = rt.run_schedule(
        init_state, prog_mats_flat, num_progs, t_ver, MODE_M4_ADAPTIVE_FUSED, pol, MUTANT_HOMOG_IGNORE_VERSION
    )
    results[MUTANT_NAMES[MUTANT_HOMOG_IGNORE_VERSION]] = (mut_h != ref_h)

    # 4. MUTANT_COARSE_SKIP_REPLAY: coarse wave abort skips replay of healthy warp
    t_coarse = [
        GnoV86Task(0, 1, 3, 0, 0x01, 0, 0, 0),
        GnoV86Task(1, 1, 5, 1, 0x02, 1, 0, 0),
    ]
    ref_h = python_ring_oracle(init_state, prog_mats, t_coarse)
    mut_h, _ = rt.run_schedule(
        init_state, prog_mats_flat, num_progs, t_coarse, MODE_M2_COARSE_BATCH_ABORT, pol, MUTANT_COARSE_SKIP_REPLAY
    )
    results[MUTANT_NAMES[MUTANT_COARSE_SKIP_REPLAY]] = (mut_h != ref_h)

    return results


def run_full_experiment(
    seed: int = 86202612,
    samples: int = 12,
    search_budget: int = 16,
    write_csv: bool = True,
) -> Dict[str, object]:
    rt = GnoV86Runtime()
    try:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(seed)
        num_progs = len(prog_mats)
        sympy_status = run_sympy_equivalence_proof()
        mutants = run_mutant_kill_suite(rt, init_state, prog_mats, prog_mats_flat)

        train_schedules = [s for s in schedules if s.split == "train"]
        search_res = run_policy_search(
            rt, init_state, prog_mats_flat, num_progs, train_schedules, seed=seed, budget=search_budget
        )
        wpol = search_res["winner_policy"]
        tuned_pol = GnoV86Policy(int(wpol[0]), int(wpol[1]), int(wpol[2]), int(wpol[3]))
        default_pol = GnoV86Policy(4, 0, 6, 4)

        modes = [
            MODE_M0_REF_DENSE,
            MODE_M1_SERIAL_L1L2,
            MODE_M2_COARSE_BATCH_ABORT,
            MODE_M3_WARP_ISOLATED,
            MODE_M4_ADAPTIVE_FUSED,
        ]

        rows: List[Dict[str, object]] = []
        oracle_matches = 0
        total_checks = 0

        init_buf, state_buf, mats_buf = rt.prepare_buffers(init_state, prog_mats_flat)
        for sch in schedules:
            oracle_hash = python_ring_oracle(init_state, prog_mats, sch.tasks)
            task_arr = rt.prepare_tasks(sch.tasks)
            m0_p50 = None
            m1_p50 = None

            for mode in modes:
                pol = tuned_pol if mode == MODE_M4_ADAPTIVE_FUSED else default_pol
                # Warmup
                h, st = rt.run_schedule_prepared(
                    init_buf, state_buf, mats_buf, num_progs, sch.tasks, task_arr, mode, pol
                )
                match = (h == oracle_hash)
                total_checks += 1
                if match:
                    oracle_matches += 1

                lat_us: List[float] = []
                for _ in range(samples):
                    t0 = time.perf_counter_ns()
                    h_s, st = rt.run_schedule_prepared(
                        init_buf, state_buf, mats_buf, num_progs, sch.tasks, task_arr, mode, pol
                    )
                    lat_us.append((time.perf_counter_ns() - t0) / 1000.0)
                    assert h_s == oracle_hash

                lat_us.sort()
                p50 = _percentile(lat_us, 50.0)
                p95 = _percentile(lat_us, 95.0)
                p99 = _percentile(lat_us, 99.0)
                if mode == MODE_M0_REF_DENSE:
                    m0_p50 = p50
                if mode == MODE_M1_SERIAL_L1L2:
                    m1_p50 = p50

                avg_wave = float(st.tasks_executed) / max(1.0, float(st.waves_executed))
                recomp_rate = float(st.recomputed_tasks) / max(1.0, float(st.tasks_executed))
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
                        "speedup_vs_m1_serial": round((m1_p50 or p50) / max(p50, 1e-6), 3),
                        "waves": int(st.waves_executed),
                        "avg_wave_width": round(avg_wave, 2),
                        "homog_fusions": int(st.homog_fusions),
                        "l1_hits": int(st.l1_hits),
                        "l2_hits": int(st.l2_hits),
                        "full_misses": int(st.full_misses),
                        "coarse_wave_aborts": int(st.coarse_wave_aborts),
                        "recomputed_tasks": int(st.recomputed_tasks),
                        "recompute_rate": round(recomp_rate, 4),
                        "fault_rollbacks": int(st.fault_rollbacks),
                        "version_invalidations": int(st.version_invalidations),
                        "state_hash_hex": f"{h:016x}",
                        "oracle_match": match,
                    }
                )

        csv_sha256_prefix = ""
        if write_csv:
            csv_path = _DIR / "measurements_summary-v86.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            csv_sha256_prefix = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:12]

        return {
            "experiment": "GNO-OS-V86-WARP-BATCH-COALESCE",
            "seed": seed,
            "samples": samples,
            "used_avx512": rt.has_avx512(),
            "physical_gpu_ready": False,
            "cache_kb": round(rt.cache_bytes() / 1024.0, 2),
            "sympy_proof": sympy_status,
            "oracle_matches": f"{oracle_matches}/{total_checks}",
            "mutants_killed": mutants,
            "policy_search": search_res,
            "csv_sha256_prefix": csv_sha256_prefix,
            "rows": rows,
        }
    finally:
        rt.close()
