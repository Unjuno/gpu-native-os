"""GPU-Native OS v9.2 (`GNO-V92-SIMD-WARP-BALLOT-SWISSTABLE-OS`):
1. Part A (6 Regimes — Scalar v9.0 vs SWAR64 vs SSE2_128 + Prefetch Ablation {0, 4, 8, 16}):
   - large_uniform_262k_x1
   - high_load_collision_131k_x1 (~75% occupancy near rehash threshold)
   - tombstone_churn_131k_x1 (heavy PUT/DEL churn + empty_or_deleted bitmask + shrink)
   - skewed_shard0_65k_x1 (90% skew + LPT64 remap)
   - mixed_tx_and_bulk_45k_x1 (TX + bulk with SIMD direct serial)
   - tiny_l1_hot_4k_negctrl_x1 (honest negative control: 4k ops on 64 L1-resident keys)
2. Part B: 80 adversarial TX/crash holdouts against Pure-Python `eval_v76_flat_vm_oracle`
   across SCALAR, SWAR64, and SSE2_128 + ASan/UBSan (`-Wall -Wextra -Werror`).
3. Part C: 4-Algorithm OOD Meta-Search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`) over
   `(simd_mode, prefetch_dist, rehash_occ_pct)` on disjoint Train vs OOD suites (5 seeds).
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
from experiments.v87.experiment import (
    gen_adversarial_skewed_shard0_stream,
    gen_uniform_stream,
)
from experiments.v88.experiment import gen_mixed_tx_and_bulk_stream
from experiments.v90.runtime import ROUTER_AUTO
from experiments.v92.runtime import (
    SIMD_MODE_NAMES,
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
    V92_ENGINE_SCALAR_BASELINE,
    V92_ENGINE_SIMD_PREFETCH,
    run_v92_asan_ubsan_check,
    run_v92_simd_bench,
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


def gen_high_load_collision_stream(
    n_ops: int = 131072,
    n_unique: int = 12288,
    seed: int = 9212,
) -> List[FlatInst]:
    """Populates `n_unique` keys (~75% of 16,384 total cap) then hammers random PUT/ADD/CAS
    updates across the densely occupied table to stress multi-slot 16-byte group probing."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    # Phase 1: insert all n_unique keys to reach ~75% occupancy immediately
    for k in range(1, n_unique + 1):
        insts.append((0, 0, 0, 0, k, (k * 2654435761) & 0xFFFFFFFF, 0))
    # Phase 2: dense updates & lookups/adds on the high-occupancy table
    rem = max(0, n_ops - len(insts))
    for i in range(rem):
        k = rng.randint(1, n_unique)
        r = i & 7
        if r < 5:
            insts.append((2, 0, 0, 0, k, rng.randint(1, 1024), 0))  # ADD
        else:
            insts.append((0, 0, 0, 0, k, rng.randint(1, 1000000), 0))  # PUT
    return insts


def gen_tombstone_churn_stream(
    n_ops: int = 131072,
    wave_keys: int = 4096,
    seed: int = 9213,
) -> List[FlatInst]:
    """Heavy PUT/DEL waves creating high tombstone density, testing `empty_or_deleted`
    16-lane SIMD bitmask reuse, tombstone scrub, and hysteretic shrink."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    next_k = 1
    live: List[int] = []
    while len(insts) < n_ops:
        # Insert wave
        for _ in range(wave_keys):
            if len(insts) >= n_ops:
                break
            k = next_k
            next_k += 1
            insts.append((0, 0, 0, 0, k, rng.randint(1, 1000000), 0))
            live.append(k)
        # Update a subset of live keys
        for _ in range(wave_keys // 2):
            if len(insts) >= n_ops or not live:
                break
            k = live[rng.randrange(len(live))]
            insts.append((2, 0, 0, 0, k, 13, 0))
        # Delete 85% of live keys to flood tombstones & trigger shrink/scrub
        rng.shuffle(live)
        n_del = int(len(live) * 0.85)
        for k in live[:n_del]:
            if len(insts) >= n_ops:
                break
            insts.append((4, 0, 0, 0, k, 0, 0))
        live = live[n_del:]
    return insts[:n_ops]


def gen_tiny_l1_hot_negctrl(
    n_ops: int = 4096,
    n_unique: int = 64,
    seed: int = 9216,
) -> List[FlatInst]:
    """Honest negative control: 4k non-coalesceable CAS ops over 64 keys completely
    resident in L1 cache, where software prefetching adds instruction overhead without
    hiding DRAM/L3 misses."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    cur = {}
    for k in range(1, n_unique + 1):
        v = k * 7
        cur[k] = v
        insts.append((0, 0, 0, 0, k, v, 0))
    for _ in range(max(0, n_ops - n_unique)):
        k = rng.randint(1, n_unique)
        exp = cur[k]
        nxt = exp + 1
        cur[k] = nxt
        insts.append((3, 0, 0, 0, k, nxt, exp))  # OP_CAS(key=k, val=nxt, aux=exp)
    return insts


def run_part_a_simd_ablation() -> Tuple[Dict[str, Any], int, int]:
    # (name, insts, icap, mcap, rehash_occ_pct, shrink_load_pct)
    regimes = [
        ("large_uniform_262k_x1", gen_uniform_stream(n_ops=262144, n_unique=32768, seed=9211), 16384, 131072, 80, 12),
        ("high_load_collision_131k_x1", gen_high_load_collision_stream(n_ops=131072, n_unique=12288, seed=9212), 16384, 16384, 85, 0),
        ("tombstone_churn_131k_x1", gen_tombstone_churn_stream(n_ops=131072, wave_keys=4096, seed=9213), 4096, 65536, 75, 12),
        ("skewed_shard0_65k_x1", gen_adversarial_skewed_shard0_stream(n_ops=65536, n_unique=12288, skew_frac=0.90, n_shards=4, seed=9214), 4096, 65536, 80, 12),
        ("mixed_tx_and_bulk_45k_x1", gen_mixed_tx_and_bulk_stream(n_tx=100, ops_per_tx=128, bulk_ops=16384, seed=9215), 4096, 65536, 80, 12),
        ("tiny_l1_hot_4k_negctrl_x1", gen_tiny_l1_hot_negctrl(n_ops=4096, n_unique=64, seed=9216), 1024, 4096, 80, 12),
    ]
    variants = [
        ("scalar_v90_pf0", V92_ENGINE_SCALAR_BASELINE, SIMD_MODE_SCALAR, 0),
        ("swar64_pf0", V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SWAR64, 0),
        ("swar64_pf8", V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SWAR64, 8),
        ("sse2_128_pf0", V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SSE2_128, 0),
        ("sse2_128_pf4", V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SSE2_128, 4),
        ("sse2_128_pf8", V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SSE2_128, 8),
        ("sse2_128_pf16", V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SSE2_128, 16),
    ]

    out: Dict[str, Any] = {}
    exec_totals = {vname: 0.0 for vname, _, _, _ in variants}
    e2e_totals = {vname: 0.0 for vname, _, _, _ in variants}
    checks = 0
    mismatches = 0

    for rname, insts, icap, mcap, rh, sh in regimes:
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim=16)
        rres: Dict[str, Any] = {
            "n_insts": len(insts),
            "init_total_cap": icap,
            "max_total_cap": mcap,
            "rehash_occ_pct": rh,
            "variants": {},
        }
        e_trials = 11 if len(insts) > 100000 else 19
        for vname, eng, sm, pf in variants:
            r = run_v92_simd_bench(
                insts, reg_dim=16, n_shards=4,
                init_total_cap=icap, max_total_cap=mcap,
                rehash_occ_pct=rh, shrink_load_pct=sh,
                engine_mode=eng, simd_mode=sm, prefetch_dist=pf,
                router_mode=ROUTER_AUTO, expected_reuse=1,
                n_compile_trials=5, n_exec_trials=e_trials,
            )
            exact = _oracle_matches(r, oracle)
            checks += 1
            if not exact:
                mismatches += 1
            exec_totals[vname] += r["exec_p50_us"]
            e2e_totals[vname] += r["e2e_1shot_p50_us"]
            rres["variants"][vname] = {
                "simd_backend_name": r["simd_backend_name"],
                "prefetch_dist_used": r["prefetch_dist_used"],
                "chosen_exec_mode": r["chosen_exec_mode"],
                "chosen_coal_mode": r["chosen_coal_mode"],
                "avg_probe_steps": r["avg_probe_steps"],
                "max_probe_steps": r["max_probe_steps"],
                "grow_count": r["grow_count"],
                "shrink_count": r["shrink_count"],
                "scrub_count": r["scrub_count"],
                "exec_p50_us": round(r["exec_p50_us"], 2),
                "exec_p95_us": round(r["exec_p95_us"], 2),
                "exec_p99_us": round(r["exec_p99_us"], 2),
                "e2e_1shot_p50_us": round(r["e2e_1shot_p50_us"], 2),
                "e2e_1shot_p99_us": round(r["e2e_1shot_p99_us"], 2),
                "oracle_exact": exact,
            }

        base_exec = rres["variants"]["scalar_v90_pf0"]["exec_p50_us"]
        base_e2e = rres["variants"]["scalar_v90_pf0"]["e2e_1shot_p50_us"]
        rres["speedups_vs_scalar_v90"] = {
            vname: {
                "exec_speedup": round(base_exec / max(1e-6, rres["variants"][vname]["exec_p50_us"]), 3),
                "e2e_speedup": round(base_e2e / max(1e-6, rres["variants"][vname]["e2e_1shot_p50_us"]), 3),
            }
            for vname, _, _, _ in variants
        }
        out[rname] = rres

    suite_summary = {
        "total_exec_p50_us": {k: round(v, 2) for k, v in exec_totals.items()},
        "total_e2e_p50_us": {k: round(v, 2) for k, v in e2e_totals.items()},
        "exec_speedup_vs_scalar_v90": {
            k: round(exec_totals["scalar_v90_pf0"] / max(1e-6, v), 3) for k, v in exec_totals.items()
        },
        "e2e_speedup_vs_scalar_v90": {
            k: round(e2e_totals["scalar_v90_pf0"] / max(1e-6, v), 3) for k, v in e2e_totals.items()
        },
    }
    return {"regimes": out, "suite_summary": suite_summary}, checks, mismatches


def run_part_b_verification() -> Tuple[Dict[str, Any], int, int]:
    checks = 0
    mismatches = 0
    for idx in range(10):
        prog, rdim = generate_v76_tx_holdout(seed=92000 + idx)
        oracle = eval_v76_flat_vm_oracle(prog, reg_dim=rdim)
        for s in (1, 4):
            for eng, sm, pf in (
                (V92_ENGINE_SCALAR_BASELINE, SIMD_MODE_SCALAR, 0),
                (V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SWAR64, 4),
                (V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SSE2_128, 0),
                (V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SSE2_128, 8),
            ):
                r = run_v92_simd_bench(
                    prog, reg_dim=rdim, n_shards=s,
                    init_total_cap=1024, max_total_cap=16384,
                    rehash_occ_pct=80, shrink_load_pct=12,
                    engine_mode=eng, simd_mode=sm, prefetch_dist=pf,
                    router_mode=ROUTER_AUTO, expected_reuse=1,
                    n_compile_trials=1, n_exec_trials=1,
                )
                checks += 1
                if not _oracle_matches(r, oracle):
                    mismatches += 1

    tx_prog, tx_rdim = generate_v76_tx_holdout(seed=92999)
    asan = run_v92_asan_ubsan_check(tx_prog, reg_dim=tx_rdim, n_shards=4)
    return {
        "tx_holdout_checks": checks,
        "tx_holdout_mismatches": mismatches,
        "asan_ubsan_pass": bool(asan["pass"]),
        "asan_stdout": asan.get("stdout", ""),
    }, checks, mismatches


def run_part_c_ood_meta_search() -> Tuple[Dict[str, Any], int, int]:
    # 24 configurations: (simd_mode, prefetch_dist, rehash_occ_pct)
    simd_choices = [SIMD_MODE_SCALAR, SIMD_MODE_SWAR64, SIMD_MODE_SSE2_128]
    pf_choices = [0, 4, 8, 16]
    rh_choices = [65, 80]
    policies: List[Tuple[int, int, int]] = []
    for sm in simd_choices:
        for pf in pf_choices:
            for rh in rh_choices:
                policies.append((sm, pf, rh))

    features = [(sm / 2.0, pf / 16.0, (rh - 65) / 15.0) for (sm, pf, rh) in policies]

    train_suite = [
        ("train_uniform", gen_uniform_stream(n_ops=32768, n_unique=8192, seed=92301), 4096, 32768),
        ("train_highload", gen_high_load_collision_stream(n_ops=32768, n_unique=6144, seed=92302), 8192, 8192),
        ("train_tombstone", gen_tombstone_churn_stream(n_ops=32768, wave_keys=2048, seed=92303), 4096, 32768),
        ("train_skewed", gen_adversarial_skewed_shard0_stream(n_ops=32768, n_unique=6144, skew_frac=0.90, n_shards=4, seed=92304), 4096, 32768),
    ]
    ood_suite = [
        ("ood_uniform", gen_uniform_stream(n_ops=49152, n_unique=12288, seed=92401), 8192, 65536),
        ("ood_highload", gen_high_load_collision_stream(n_ops=49152, n_unique=6144, seed=92402), 8192, 8192),
        ("ood_tombstone", gen_tombstone_churn_stream(n_ops=49152, wave_keys=2048, seed=92403), 4096, 32768),
        ("ood_skewed", gen_adversarial_skewed_shard0_stream(n_ops=49152, n_unique=8192, skew_frac=0.90, n_shards=4, seed=92404), 4096, 65536),
        ("ood_mixed", gen_mixed_tx_and_bulk_stream(n_tx=60, ops_per_tx=96, bulk_ops=12288, seed=92405), 4096, 32768),
    ]

    checks = 0
    mismatches = 0

    def eval_suite(suite: List[Tuple[str, List[FlatInst], int, int]]) -> List[Tuple[float, float]]:
        nonlocal checks, mismatches
        oracles = {name: eval_v76_flat_vm_oracle(insts, reg_dim=16) for name, insts, _, _ in suite}
        totals: List[Tuple[float, float]] = []
        for (sm, pf, rh) in policies:
            tot_p50 = 0.0
            tot_p99 = 0.0
            for name, insts, icap, mcap in suite:
                r = run_v92_simd_bench(
                    insts, reg_dim=16, n_shards=4,
                    init_total_cap=icap, max_total_cap=mcap,
                    rehash_occ_pct=rh, shrink_load_pct=12,
                    engine_mode=V92_ENGINE_SIMD_PREFETCH,
                    simd_mode=sm, prefetch_dist=pf,
                    router_mode=ROUTER_AUTO, expected_reuse=1,
                    n_compile_trials=3, n_exec_trials=9,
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
    scalar_base_idx = policies.index((SIMD_MODE_SCALAR, 0, 80))
    scalar_ood_p50 = ood_tot[scalar_base_idx][0]

    budget = 16
    seeds = [101, 202, 303, 404, 505]
    algos = ["random_search", "evolutionary_es", "bayesian_gp_ei", "ucb1_bandit"]
    algo_results: Dict[str, Any] = {}

    for algo in algos:
        seed_p50s = []
        seed_p99s = []
        seed_picks = []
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
                        sm, pf, rh = policies[p]
                        mut = rng.randrange(3)
                        if mut == 0:
                            sm = rng.choice(simd_choices)
                        elif mut == 1:
                            pf = rng.choice(pf_choices)
                        else:
                            rh = 80 if rh == 65 else 65
                        cand = policies.index((sm, pf, rh))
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
                # UCB1 over 24 arms with B=16: explore 12 stratified arms then UCB1 exploit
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
            seed_picks.append(best_i)

        med_p50 = statistics.median(seed_p50s)
        med_p99 = statistics.median(seed_p99s)
        regret_pct = 100.0 * (med_p50 - ood_oracle_p50) / max(1e-6, ood_oracle_p50)
        algo_results[algo] = {
            "ood_exec_p50_us": round(med_p50, 2),
            "ood_exec_p99_us": round(med_p99, 2),
            "ood_regret_pct": round(regret_pct, 2),
            "speedup_vs_scalar_pf0": round(scalar_ood_p50 / max(1e-6, med_p50), 3),
            "per_seed_ood_exec_p50_us": [round(x, 2) for x in seed_p50s],
        }

    bsm, bpf, brh = policies[best_ood_idx]
    return {
        "n_policies": len(policies),
        "budget": budget,
        "seeds": seeds,
        "scalar_pf0_rh80_ood_exec_p50_us": round(scalar_ood_p50, 2),
        "ood_best_policy": {
            "simd_mode": SIMD_MODE_NAMES[bsm],
            "prefetch_dist": bpf,
            "rehash_occ_pct": brh,
            "ood_exec_p50_us": round(ood_oracle_p50, 2),
            "speedup_vs_scalar_pf0": round(scalar_ood_p50 / max(1e-6, ood_oracle_p50), 3),
        },
        "algorithms": algo_results,
    }, checks, mismatches


def main() -> None:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    gxx_ver = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]

    part_a, c1, m1 = run_part_a_simd_ablation()
    part_b, c2, m2 = run_part_b_verification()
    part_c, c3, m3 = run_part_c_ood_meta_search()

    total_checks = c1 + c2 + c3
    total_mismatches = m1 + m2 + m3

    summary = {
        "experiment_id": "GNO-V92-SIMD-WARP-BALLOT-SWISSTABLE-OS",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "platform": platform.platform(),
            "compiler": gxx_ver,
            "python": sys.version.split()[0],
            "cpu_cores": os.cpu_count(),
            "execution_domain": "cpu_emulated_x86_64",
            "physical_gpu_ready": False,
            "notes": "NO_NVCC, NO_Z3; 2-vCPU x86_64 container with SSE2; physical SM80/SM90 warp-ballot measurements require NVIDIA GPU via `make sm80` / `make sm90`.",
        },
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
            **part_b,
        },
        "part_a_simd_prefetch_ablation": part_a,
        "part_c_ood_meta_search": part_c,
        "htdcu": {
            "H": "Replacing 16-byte scalar SwissTable control-group scanning with 16-lane parallel hardware bitmask probing (SSE2 `_mm_cmpeq_epi8`/`_mm_movemask_epi8` + 1-op `~_mm_movemask_epi8` empty-or-deleted mask on x86_64, borrow-free SWAR64 portable fallback, and `__ballot_sync(0xFFFFu, ...)` on CUDA SM80/SM90) plus N-way software-pipelined prefetching accelerates high-load, tombstone-churn, uniform, and skewed KV regimes while preserving 0/N bit-exactness across TX/abort/crash recovery.",
            "T": "Benchmarked SCALAR_V86 vs SWAR64 vs SSE2_128 across 6 regimes (including ~75% high-load collision, heavy tombstone churn, skewed LPT64, mixed TX+bulk direct serial, and an L1-resident 4k/64-key negative control) with prefetch ablation {0, 4, 8, 16}; verified 80 adversarial TX/crash holdouts + ASan/UBSan (`-Wall -Wextra -Werror`); ran 4-algorithm OOD meta-search (RS, ES, BO-GP-EI, UCB1) over 24 (simd_mode, prefetch_dist, rehash_occ_pct) policies across 5 seeds.",
            "D": "PASS if 0/N Pure-Python oracle mismatches across all backends, ASan/UBSan PASS, SSE2_128 + prefetch delivers measurable exec speedup over scalar on high-load/uniform/tombstone regimes, and the L1-hot negative control honestly reports any prefetch overhead.",
            "C": "Reported empirically from measured Part A/B/C runs in this summary.",
            "U": "Measured on 2 vCPUs (`execution_domain=cpu_emulated_x86_64`, `physical_gpu_ready=false`); CUDA SM80/SM90 warp-cooperative `__ballot_sync(0xFFFFu, ...)` throughput, warp divergence, and HBM latency hiding require physical NVIDIA GPU hardware (`make sm80` / `make sm90`).",
        },
        "artifact_sha256_prefix12": {
            "experiments/v92/gno_v92_simd_swisstable_os.cuh": _sha256_prefix(os.path.join(exp_dir, "gno_v92_simd_swisstable_os.cuh")),
            "experiments/v92/gno_v92_bridge.cpp": _sha256_prefix(os.path.join(exp_dir, "gno_v92_bridge.cpp")),
            "experiments/v92/runtime.py": _sha256_prefix(os.path.join(exp_dir, "runtime.py")),
            "experiments/v92/experiment.py": _sha256_prefix(os.path.join(exp_dir, "experiment.py")),
            "experiments/v92/Makefile": _sha256_prefix(os.path.join(exp_dir, "Makefile")),
        },
    }

    out_path = os.path.join(exp_dir, "summary-v92.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    summary["artifact_sha256_prefix12"]["experiments/v92/summary-v92.json"] = _sha256_prefix(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "verification": summary["verification"],
        "part_a_suite_summary": part_a["suite_summary"],
        "part_a_regimes_exec_p50_us": {
            k: {
                vn: vv["exec_p50_us"]
                for vn, vv in v["variants"].items()
            }
            for k, v in part_a["regimes"].items()
        },
        "part_a_speedups": {
            k: {
                "swar64_pf0": v["speedups_vs_scalar_v90"]["swar64_pf0"]["exec_speedup"],
                "sse2_pf0": v["speedups_vs_scalar_v90"]["sse2_128_pf0"]["exec_speedup"],
                "sse2_pf4": v["speedups_vs_scalar_v90"]["sse2_128_pf4"]["exec_speedup"],
                "sse2_pf8": v["speedups_vs_scalar_v90"]["sse2_128_pf8"]["exec_speedup"],
                "sse2_pf16": v["speedups_vs_scalar_v90"]["sse2_128_pf16"]["exec_speedup"],
            }
            for k, v in part_a["regimes"].items()
        },
        "part_c": {
            "scalar_pf0_rh80_ood_exec_p50_us": part_c["scalar_pf0_rh80_ood_exec_p50_us"],
            "ood_best_policy": part_c["ood_best_policy"],
            "algorithms": part_c["algorithms"],
        },
    }, indent=2))

    if total_mismatches != 0 or not part_b["asan_ubsan_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
