"""GPU-Native OS v9.4 (`GNO-V94-SPECULATIVE-TX-CONFLICT-OS`):
1. Part A (6 Transactional Contention Regimes — `serial_tx_barrier_baseline` vs
   `static_spec_batch8` vs `v94_speculative_adaptive` & `v94_speculative_adaptive_b16`):
   - disjoint_tx_200_x1 (0% cross-TX overlap — ideal speculative parallelism)
   - low_contention_tx_200_x1 (~5% cross-TX overlap)
   - medium_contention_tx_200_x1 (~25% cross-TX overlap)
   - high_contention_hot16_negctrl_x1 (honest negative control: 95% overlap on 16 hot keys)
   - mixed_abort_and_crash_tx_x1 (explicit OP_TX_ABORT + OP_SNAPSHOT + OP_CRASH_RECOVER)
   - large_tx_batch_500_x1 (500 TXs, ~64k KV ops, P50/P95/P99 latency & throughput)
2. Part B: 80 adversarial TX/abort/crash holdout checks against Pure-Python
   `eval_v76_flat_vm_oracle` (0/N mismatches) + rollback-isolation zero-leak check +
   ASan/UBSan (`-Wall -Wextra -Werror`).
3. Part C: 4-Algorithm OOD Meta-Search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`, 5 seeds,
   disjoint Train vs OOD) over `(spec_batch_size, conflict_abort_thresh, simd_mode)`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from experiments.v73.dag_compiler import FlatInst
from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v86.experiment import _gp_ei_select, _oracle_matches
from experiments.v92.runtime import (
    SIMD_MODE_NAMES,
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)
from experiments.v94.runtime import (
    V94_ENGINE_ADAPTIVE_SPEC,
    V94_ENGINE_SERIAL_BARRIER,
    V94_ENGINE_STATIC_SPEC,
    run_v94_asan_ubsan_check,
    run_v94_spec_tx_bench,
    test_v94_rollback_isolation,
)


def _sha256_prefix(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:12]


def gen_tx_contention_stream(
    n_tx: int = 200,
    ops_per_tx: int = 128,
    overlap_prob: float = 0.0,
    hot_pool_size: int = 16,
    explicit_abort_prob: float = 0.0,
    n_crash_cycles: int = 0,
    seed: int = 9401,
) -> List[FlatInst]:
    """Generates a deterministic transactional FlatInst stream with controlled
    cross-TX key contention, optional explicit OP_TX_ABORTs, and optional
    interleaved OP_SNAPSHOT / OP_CRASH_RECOVER cycles."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    # Disjoint per-TX key space starts well above hot_pool_size
    disjoint_base_stride = max(256, ops_per_tx * 2)
    hot_keys = [1 + i for i in range(hot_pool_size)]

    # Pre-seed hot keys in a brief prologue so ADD/CAS/GET operate on live entries
    for k in hot_keys:
        insts.append((0, 0, 0, 0, k, k * 37, 0))
    if n_crash_cycles > 0:
        insts.append((9, 0, 0, 0, 0, 0, 0))  # initial SNAPSHOT

    crash_interval = max(1, n_tx // max(1, n_crash_cycles)) if n_crash_cycles > 0 else 0

    for tx in range(n_tx):
        insts.append((6, 0, 0, 0, 0, 0, 0))  # OP_TX_BEGIN
        tx_is_hot = (overlap_prob > 0.0) and (rng.random() < overlap_prob)
        tx_base = 100000 + tx * disjoint_base_stride

        for j in range(ops_per_tx):
            if tx_is_hot and (overlap_prob >= 0.90 or j < 4):
                k = hot_keys[rng.randrange(hot_pool_size)]
            else:
                k = tx_base + (j % ops_per_tx)
            r = (tx + j) & 7
            if r < 4:
                insts.append((0, 0, 0, 0, k, rng.randint(1, 1_000_000), 0))  # PUT
            elif r < 6:
                insts.append((2, 0, 0, 0, k, rng.randint(1, 256), 0))        # ADD
            elif r == 6:
                insts.append((1, 0, 0, 0, k, 0, 0))                          # GET
            else:
                insts.append((4, 0, 0, 0, k, 0, 0))                          # DEL

        if explicit_abort_prob > 0.0 and rng.random() < explicit_abort_prob:
            insts.append((8, 0, 0, 0, 0, 0, 0))  # OP_TX_ABORT
        else:
            insts.append((7, 0, 0, 0, 0, 0, 0))  # OP_TX_COMMIT

        if n_crash_cycles > 0 and (tx + 1) % crash_interval == 0:
            if ((tx + 1) // crash_interval) % 2 == 1:
                insts.append((10, 0, 0, 0, 0, 0, 0))  # OP_CRASH_RECOVER
            else:
                insts.append((9, 0, 0, 0, 0, 0, 0))   # OP_SNAPSHOT

    return insts


def run_part_a_tx_contention_regimes() -> Tuple[Dict[str, Any], int, int]:
    regimes = [
        (
            "disjoint_tx_200_x1",
            gen_tx_contention_stream(n_tx=200, ops_per_tx=128, overlap_prob=0.0, seed=9411),
            8192, 131072,
        ),
        (
            "low_contention_tx_200_x1",
            gen_tx_contention_stream(n_tx=200, ops_per_tx=128, overlap_prob=0.05, hot_pool_size=16, seed=9412),
            8192, 131072,
        ),
        (
            "medium_contention_tx_200_x1",
            gen_tx_contention_stream(n_tx=200, ops_per_tx=128, overlap_prob=0.25, hot_pool_size=16, seed=9413),
            8192, 131072,
        ),
        (
            "high_contention_hot16_negctrl_x1",
            gen_tx_contention_stream(n_tx=200, ops_per_tx=128, overlap_prob=0.95, hot_pool_size=16, seed=9414),
            4096, 65536,
        ),
        (
            "mixed_abort_and_crash_tx_x1",
            gen_tx_contention_stream(
                n_tx=160, ops_per_tx=128, overlap_prob=0.10, hot_pool_size=16,
                explicit_abort_prob=0.15, n_crash_cycles=4, seed=9415,
            ),
            8192, 131072,
        ),
        (
            "large_tx_batch_500_x1",
            gen_tx_contention_stream(n_tx=500, ops_per_tx=128, overlap_prob=0.03, hot_pool_size=32, seed=9416),
            16384, 262144,
        ),
    ]

    variants = [
        ("serial_tx_barrier_baseline", V94_ENGINE_SERIAL_BARRIER, 1, 100, SIMD_MODE_SSE2_128),
        ("static_spec_batch8", V94_ENGINE_STATIC_SPEC, 8, 100, SIMD_MODE_SSE2_128),
        ("v94_speculative_adaptive", V94_ENGINE_ADAPTIVE_SPEC, 8, 35, SIMD_MODE_SSE2_128),
        ("v94_speculative_adaptive_b16", V94_ENGINE_ADAPTIVE_SPEC, 16, 35, SIMD_MODE_SSE2_128),
    ]

    out: Dict[str, Any] = {}
    exec_totals = {vname: 0.0 for vname, _, _, _, _ in variants}
    checks = 0
    mismatches = 0

    for rname, insts, icap, mcap in regimes:
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim=16)
        rres: Dict[str, Any] = {
            "n_insts": len(insts),
            "init_total_cap": icap,
            "max_total_cap": mcap,
            "variants": {},
        }
        e_trials = 11 if len(insts) > 40000 else 19
        for vname, eng, bsz, thresh, sm in variants:
            r = run_v94_spec_tx_bench(
                insts,
                reg_dim=16,
                n_shards=4,
                init_total_cap=icap,
                max_total_cap=mcap,
                engine_mode=eng,
                spec_batch_size=bsz,
                conflict_abort_thresh=thresh,
                simd_mode=sm,
                min_par_ops=4096,
                n_exec_trials=e_trials,
            )
            exact = _oracle_matches(r, oracle)
            checks += 1
            if not exact:
                mismatches += 1
            exec_totals[vname] += r["exec_p50_us"]
            rres["variants"][vname] = {
                "simd_backend_name": r["simd_backend_name"],
                "total_txs": r["total_txs"],
                "tx_commits": r["tx_commits"],
                "tx_aborts": r["tx_aborts"],
                "spec_batches_committed": r["spec_batches_committed"],
                "spec_txs_committed_parallel": r["spec_txs_committed_parallel"],
                "spec_txs_rolled_back": r["spec_txs_rolled_back"],
                "conflict_abort_count": r["conflict_abort_count"],
                "bloom_false_positives": r["bloom_false_positives"],
                "adaptive_throttles": r["adaptive_throttles"],
                "final_batch_size": r["final_batch_size"],
                "recomputation_rate": r["recomputation_rate"],
                "conflict_rate": r["conflict_rate"],
                "exec_p50_us": round(r["exec_p50_us"], 2),
                "exec_p95_us": round(r["exec_p95_us"], 2),
                "exec_p99_us": round(r["exec_p99_us"], 2),
                "oracle_exact": exact,
            }

        base_p50 = rres["variants"]["serial_tx_barrier_baseline"]["exec_p50_us"]
        rres["speculative_batch_speedup_vs_serial"] = {
            vname: round(base_p50 / max(1e-6, rres["variants"][vname]["exec_p50_us"]), 3)
            for vname, _, _, _, _ in variants
        }
        out[rname] = rres

    base_tot = exec_totals["serial_tx_barrier_baseline"]
    suite_summary = {
        "total_exec_p50_us": {k: round(v, 2) for k, v in exec_totals.items()},
        "speculative_batch_speedup_vs_serial": {
            k: round(base_tot / max(1e-6, v), 3) for k, v in exec_totals.items()
        },
    }
    return {"regimes": out, "suite_summary": suite_summary}, checks, mismatches


def run_part_b_verification() -> Tuple[Dict[str, Any], int, int]:
    checks = 0
    mismatches = 0
    for idx in range(10):
        prog, rdim = generate_v76_tx_holdout(seed=94000 + idx)
        oracle = eval_v76_flat_vm_oracle(prog, reg_dim=rdim)
        for s in (1, 4):
            for eng, bsz, thresh, sm in (
                (V94_ENGINE_SERIAL_BARRIER, 1, 100, SIMD_MODE_SCALAR),
                (V94_ENGINE_STATIC_SPEC, 8, 100, SIMD_MODE_SWAR64),
                (V94_ENGINE_ADAPTIVE_SPEC, 8, 35, SIMD_MODE_SSE2_128),
                (V94_ENGINE_ADAPTIVE_SPEC, 16, 35, SIMD_MODE_SSE2_128),
            ):
                r = run_v94_spec_tx_bench(
                    prog,
                    reg_dim=rdim,
                    n_shards=s,
                    init_total_cap=1024,
                    max_total_cap=16384,
                    engine_mode=eng,
                    spec_batch_size=bsz,
                    conflict_abort_thresh=thresh,
                    simd_mode=sm,
                    min_par_ops=128,
                    n_exec_trials=1,
                )
                checks += 1
                if not _oracle_matches(r, oracle):
                    mismatches += 1

    iso_prog = gen_tx_contention_stream(n_tx=24, ops_per_tx=64, overlap_prob=0.5, seed=94888)
    rollback_zero_leak = test_v94_rollback_isolation(iso_prog, reg_dim=16, n_shards=4)

    tx_prog, tx_rdim = generate_v76_tx_holdout(seed=94999)
    asan = run_v94_asan_ubsan_check(tx_prog, reg_dim=tx_rdim, n_shards=4)
    return {
        "tx_holdout_checks": checks,
        "tx_holdout_mismatches": mismatches,
        "rollback_isolation_zero_leak": rollback_zero_leak,
        "asan_ubsan_pass": bool(asan["pass"]),
        "asan_stdout": asan.get("stdout", ""),
    }, checks, mismatches


def run_part_c_ood_meta_search() -> Tuple[Dict[str, Any], int, int]:
    # 30 policies: (spec_batch_size, conflict_abort_thresh, simd_mode)
    bsz_choices = [1, 2, 4, 8, 16]
    thresh_choices = [20, 50]
    simd_choices = [SIMD_MODE_SCALAR, SIMD_MODE_SWAR64, SIMD_MODE_SSE2_128]
    policies: List[Tuple[int, int, int]] = []
    for bsz in bsz_choices:
        for th in thresh_choices:
            for sm in simd_choices:
                policies.append((bsz, th, sm))

    features = [(bsz / 16.0, th / 50.0, sm / 2.0) for (bsz, th, sm) in policies]

    train_suite = [
        ("train_disjoint", gen_tx_contention_stream(n_tx=120, ops_per_tx=96, overlap_prob=0.0, seed=94301), 4096, 65536),
        ("train_low_cont", gen_tx_contention_stream(n_tx=120, ops_per_tx=96, overlap_prob=0.06, hot_pool_size=16, seed=94302), 4096, 65536),
        ("train_med_cont", gen_tx_contention_stream(n_tx=120, ops_per_tx=96, overlap_prob=0.25, hot_pool_size=16, seed=94303), 4096, 65536),
        ("train_hot_neg", gen_tx_contention_stream(n_tx=120, ops_per_tx=96, overlap_prob=0.95, hot_pool_size=16, seed=94304), 4096, 32768),
    ]
    ood_suite = [
        ("ood_disjoint", gen_tx_contention_stream(n_tx=160, ops_per_tx=128, overlap_prob=0.0, seed=94401), 8192, 131072),
        ("ood_low_cont", gen_tx_contention_stream(n_tx=160, ops_per_tx=128, overlap_prob=0.04, hot_pool_size=24, seed=94402), 8192, 131072),
        ("ood_med_cont", gen_tx_contention_stream(n_tx=160, ops_per_tx=128, overlap_prob=0.20, hot_pool_size=16, seed=94403), 8192, 131072),
        ("ood_hot_neg", gen_tx_contention_stream(n_tx=160, ops_per_tx=128, overlap_prob=0.95, hot_pool_size=16, seed=94404), 4096, 65536),
        ("ood_mixed_crash", gen_tx_contention_stream(n_tx=120, ops_per_tx=128, overlap_prob=0.10, explicit_abort_prob=0.15, n_crash_cycles=4, seed=94405), 8192, 131072),
    ]

    checks = 0
    mismatches = 0

    def eval_suite(suite: List[Tuple[str, List[FlatInst], int, int]]) -> List[Tuple[float, float]]:
        nonlocal checks, mismatches
        oracles = {name: eval_v76_flat_vm_oracle(insts, reg_dim=16) for name, insts, _, _ in suite}
        totals: List[Tuple[float, float]] = []
        for (bsz, th, sm) in policies:
            eng = V94_ENGINE_SERIAL_BARRIER if bsz == 1 else V94_ENGINE_ADAPTIVE_SPEC
            tot_p50 = 0.0
            tot_p99 = 0.0
            for name, insts, icap, mcap in suite:
                r = run_v94_spec_tx_bench(
                    insts,
                    reg_dim=16,
                    n_shards=4,
                    init_total_cap=icap,
                    max_total_cap=mcap,
                    engine_mode=eng,
                    spec_batch_size=bsz,
                    conflict_abort_thresh=th,
                    simd_mode=sm,
                    min_par_ops=4096,
                    n_exec_trials=9,
                )
                checks += 1
                if not _oracle_matches(r, oracles[name]):
                    mismatches += 1
                tot_p50 += r["exec_p50_us"]
                tot_p99 += r["exec_p99_us"]
            totals.append((tot_p50, tot_p99))
        return totals

    train_tot = eval_suite(train_suite)
    ood_tot = eval_suite(ood_suite)

    best_ood_idx = min(range(len(policies)), key=lambda i: ood_tot[i][0])
    ood_oracle_p50 = ood_tot[best_ood_idx][0]
    serial_base_idx = policies.index((1, 50, SIMD_MODE_SSE2_128))
    serial_ood_p50 = ood_tot[serial_base_idx][0]

    budget = 16
    seeds = [101, 202, 303, 404, 505]
    algos = ["random_search", "evolutionary_es", "bayesian_gp_ei", "ucb1_bandit"]
    algo_results: Dict[str, Any] = {}

    for algo in algos:
        seed_p50s = []
        seed_p99s = []
        for sd in seeds:
            rng = random.Random(sd)
            if algo == "random_search":
                picks = rng.sample(range(len(policies)), min(budget, len(policies)))
                best_i = min(picks, key=lambda i: train_tot[i][0])
            elif algo == "evolutionary_es":
                pop = rng.sample(range(len(policies)), 4)
                evaluated = list(pop)
                for _ in range(3):
                    pop.sort(key=lambda i: train_tot[i][0])
                    elites = pop[:2]
                    new_pop = list(elites)
                    while len(new_pop) < 4:
                        p = rng.choice(elites)
                        bsz, th, sm = policies[p]
                        mut = rng.randrange(3)
                        if mut == 0:
                            bsz = rng.choice(bsz_choices)
                        elif mut == 1:
                            th = 50 if th == 20 else 20
                        else:
                            sm = rng.choice(simd_choices)
                        cand = policies.index((bsz, th, sm))
                        new_pop.append(cand)
                        evaluated.append(cand)
                    pop = new_pop
                best_i = min(evaluated, key=lambda i: train_tot[i][0])
            elif algo == "bayesian_gp_ei":
                init_idxs = rng.sample(range(len(policies)), 3)
                ev = [(i, train_tot[i][0]) for i in init_idxs]
                for _ in range(budget - len(ev)):
                    nxt = _gp_ei_select(ev, features, rng)
                    ev.append((nxt, train_tot[nxt][0]))
                best_i = min(ev, key=lambda t: t[1])[0]
            else:
                counts = [0] * len(policies)
                sums = [0.0] * len(policies)
                order = list(range(len(policies)))
                rng.shuffle(order)
                init_k = min(12, len(policies))
                for step in range(budget):
                    if step < init_k:
                        arm = order[step]
                    else:
                        seen = [i for i in range(len(policies)) if counts[i] > 0]
                        scale = max(1.0, min(sums[i] / counts[i] for i in seen))
                        arm = max(
                            seen,
                            key=lambda i: -(sums[i] / counts[i]) / scale + 0.35 * math.sqrt(math.log(step + 1) / counts[i]),
                        )
                    counts[arm] += 1
                    sums[arm] += train_tot[arm][0]
                seen = [i for i in range(len(policies)) if counts[i] > 0]
                best_i = min(seen, key=lambda i: sums[i] / counts[i])
            seed_p50s.append(ood_tot[best_i][0])
            seed_p99s.append(ood_tot[best_i][1])

        med_p50 = statistics.median(seed_p50s)
        med_p99 = statistics.median(seed_p99s)
        regret_pct = 100.0 * (med_p50 - ood_oracle_p50) / max(1e-6, ood_oracle_p50)
        algo_results[algo] = {
            "ood_exec_p50_us": round(med_p50, 2),
            "ood_exec_p99_us": round(med_p99, 2),
            "ood_regret_pct": round(regret_pct, 2),
            "speedup_vs_serial_sse2": round(serial_ood_p50 / max(1e-6, med_p50), 3),
            "per_seed_ood_exec_p50_us": [round(x, 2) for x in seed_p50s],
        }

    bbsz, bth, bsm = policies[best_ood_idx]
    return {
        "n_policies": len(policies),
        "budget": budget,
        "seeds": seeds,
        "serial_b1_sse2_ood_exec_p50_us": round(serial_ood_p50, 2),
        "ood_best_policy": {
            "spec_batch_size": bbsz,
            "conflict_abort_thresh": bth,
            "simd_mode": SIMD_MODE_NAMES[bsm],
            "ood_exec_p50_us": round(ood_oracle_p50, 2),
            "speedup_vs_serial_sse2": round(serial_ood_p50 / max(1e-6, ood_oracle_p50), 3),
        },
        "algorithms": algo_results,
    }, checks, mismatches


def main() -> None:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    gxx_ver = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]

    part_a, c1, m1 = run_part_a_tx_contention_regimes()
    part_b, c2, m2 = run_part_b_verification()
    part_c, c3, m3 = run_part_c_ood_meta_search()

    total_checks = c1 + c2 + c3
    total_mismatches = m1 + m2 + m3

    summary = {
        "experiment_id": "GNO-V94-SPECULATIVE-TX-CONFLICT-OS",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "platform": platform.platform(),
            "compiler": gxx_ver,
            "python": sys.version.split()[0],
            "cpu_cores": os.cpu_count(),
            "execution_domain": "cpu_emulated_x86_64",
            "physical_gpu_ready": False,
            "notes": "NO_NVCC, NO_Z3; 2-vCPU x86_64 container with SSE2; physical SM80/SM90 speculative batch kernel measurements require NVIDIA GPU via `make sm80` / `make sm90`.",
        },
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
            **part_b,
        },
        "part_a_tx_contention_regimes": part_a,
        "part_c_ood_meta_search": part_c,
        "htdcu": {
            "H": "Batching consecutive transactions into Speculative TX Batches (B in {1,2,4,8,16}) with a zero-malloc 16-lane SIMD + 64-bit Bloom read/write-set conflict filter, exact key-level verification, isolated per-TX undo rollback, and AIMD conflict throttling amortizes per-TX shard barriers and enables multi-shard parallel execution on disjoint/low/medium-contention streams while preserving 0/N bit-exact serializability and throttling cleanly under high-contention hot-key regimes.",
            "T": "Compared serial_tx_barrier_baseline vs static_spec_batch8 vs v94_speculative_adaptive (B=8 & B=16) across 6 transactional contention regimes (disjoint, 5% low, 25% medium, 95% hot-16 negative control, mixed explicit abort + snapshot + crash recovery, and 500-TX ~64k-op batch); verified 80 adversarial TX/abort/crash holdouts + rollback-isolation zero-leak + ASan/UBSan (-Wall -Wextra -Werror); ran 4-algorithm OOD meta-search (RS, ES, BO-GP-EI, UCB1) over 30 (spec_batch_size, conflict_abort_thresh, simd_mode) policies across 5 seeds.",
            "D": "PASS if 0/N Pure-Python eval_v76_flat_vm_oracle mismatches, rollback_isolation_zero_leak == true, ASan/UBSan PASS, speculative batching accelerates disjoint/low/large TX regimes with 0% or low recomputation_rate, and high_contention_hot16_negctrl_x1 honestly demonstrates adaptive throttling vs static rollback tax.",
            "C": "Reported empirically from measured Part A/B/C runs in this summary.",
            "U": "Measured on 2 vCPUs (`execution_domain=cpu_emulated_x86_64`, `physical_gpu_ready=false`, `NO_NVCC`, `NO_Z3`); physical CUDA SM80/SM90 speculative warp-ballot throughput requires NVIDIA GPU hardware (`make sm80` / `make sm90`).",
        },
        "artifact_sha256_prefix12": {
            "experiments/v94/gno_v94_speculative_tx_os.cuh": _sha256_prefix(os.path.join(exp_dir, "gno_v94_speculative_tx_os.cuh")),
            "experiments/v94/gno_v94_bridge.cpp": _sha256_prefix(os.path.join(exp_dir, "gno_v94_bridge.cpp")),
            "experiments/v94/runtime.py": _sha256_prefix(os.path.join(exp_dir, "runtime.py")),
            "experiments/v94/experiment.py": _sha256_prefix(os.path.join(exp_dir, "experiment.py")),
            "experiments/v94/Makefile": _sha256_prefix(os.path.join(exp_dir, "Makefile")),
        },
    }

    out_path = os.path.join(exp_dir, "summary-v94.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    summary["artifact_sha256_prefix12"]["experiments/v94/summary-v94.json"] = _sha256_prefix(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "verification": summary["verification"],
        "part_a_suite_summary": part_a["suite_summary"],
        "part_a_regimes": {
            k: {
                "exec_p50_us": {vn: vv["exec_p50_us"] for vn, vv in v["variants"].items()},
                "recomputation_rate": {vn: vv["recomputation_rate"] for vn, vv in v["variants"].items()},
                "speedup_vs_serial": v["speculative_batch_speedup_vs_serial"],
            }
            for k, v in part_a["regimes"].items()
        },
        "part_c": {
            "serial_b1_sse2_ood_exec_p50_us": part_c["serial_b1_sse2_ood_exec_p50_us"],
            "ood_best_policy": part_c["ood_best_policy"],
            "algorithms": part_c["algorithms"],
        },
    }, indent=2))

    if total_mismatches != 0 or not part_b["asan_ubsan_pass"] or not part_b["rollback_isolation_zero_leak"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
