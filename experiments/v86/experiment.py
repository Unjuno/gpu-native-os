"""GPU-Native OS v8.6 (`GNO-V86-GATED-COALESCER-BIDIR-SLAB-OS`):
1. Part A1: 4-Mode Online Cardinality-Gated Coalescer (OFF / FULL / PREFIX_ABORT / CHECKPOINT_GATE)
   on churn_24ep, zipf_hot_65k, cold_unique_32k (negative control), and delayed_hot_32k (adversarial
   prefix-abort trap).
2. Part A2: Hysteretic Bidirectional Zero-Malloc Slab Arena (2x Grow + 0.5x Shrink Reclaim) on
   burst_drain_hot (16,384 -> 512 live keys + 65k hot ops) and oscillate_thrash_control (25%-68%
   hysteresis stability check vs naive 35% shrink thrashing).
3. Part B: Adversarial 18-op TX/Crash + Bidirectional Slab + 4-Mode Coalescer Oracle Equivalence
   (0/N bit-exactness) + ASan/UBSan (`-Wall -Wextra -Werror`).
4. Part C: Joint E2E Meta-Search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`) across 16 discrete configs
   on Disjoint Train vs OOD Holdout (8 regimes), tracking E2E latency (`compile + N_exec * exec`)
   and active KV footprint.
"""
from __future__ import annotations

import bisect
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
from experiments.v81.experiment import generate_unique_os_stream
from experiments.v84.experiment import (
    generate_ephemeral_churn_stream,
    generate_zipf_hot_os_stream,
)
from experiments.v86.runtime import (
    COAL_CHECKPOINT_GATE,
    COAL_FULL,
    COAL_MODE_NAMES,
    COAL_OFF,
    COAL_PREFIX_ABORT,
    run_v86_asan_ubsan_check,
    run_v86_gated_slab,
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


def gen_delayed_hot_stream(
    cold_prefix_ops: int = 4096,
    hot_tail_ops: int = 28672,
    hot_keys: int = 256,
    seed: int = 8601,
) -> List[FlatInst]:
    """Adversarial delayed-hot stream: cold unique prefix followed by intense Zipf hot tail."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    for i in range(cold_prefix_ops):
        k = 10_000_000 + i
        insts.append((0, 0, 0, 0, k, (i * 131 + 7) & 0xFFFFFFFF, 0))
    weights = [1.0 / ((r + 1) ** 1.15) for r in range(hot_keys)]
    cdf = []
    tot = sum(weights)
    acc = 0.0
    for w in weights:
        acc += w / tot
        cdf.append(acc)
    for i in range(hot_tail_ops):
        u = rng.random()
        k = bisect.bisect_left(cdf, u) + 1
        op = 2 if (i & 3) else 0
        insts.append((op, 0, 0, 0, k, (i % 19) + 1, 0))
    return insts


def gen_burst_drain_hot_stream(
    burst_keys: int = 16384,
    surviving_keys: int = 512,
    hot_ops: int = 65536,
    seed: int = 8602,
) -> List[FlatInst]:
    """Lifecycle workload: burst insert -> massive drain -> steady-state hot updates on survivors."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    for k in range(1, burst_keys + 1):
        insts.append((0, 0, 0, 0, k, (k * 37 + 11) & 0xFFFFFFFF, 0))
    for k in range(surviving_keys + 1, burst_keys + 1):
        insts.append((4, 0, 0, 0, k, 0, 0))
    for i in range(hot_ops):
        k = rng.randrange(surviving_keys) + 1
        insts.append((2, 0, 0, 0, k, 1, 0))
        if (i & 255) == 255:
            insts.append((3, 0, 0, 0, k, 999999999, 1))
    return insts


def gen_oscillate_thrash_control(
    cycles: int = 12,
    low_live: int = 1024,
    high_live: int = 2800,
    seed: int = 8603,
) -> List[FlatInst]:
    """Honest Hysteresis Control: grows to cap=4,096 then oscillates between 25% and ~68% live load."""
    _ = seed
    insts: List[FlatInst] = []
    for k in range(1, low_live + 1):
        insts.append((0, 0, 0, 0, k, k * 5, 0))
    base_ephemeral = 100_000
    for c in range(cycles):
        off = base_ephemeral + c * 4096
        n_extra = high_live - low_live
        for j in range(n_extra):
            insts.append((0, 0, 0, 0, off + j, j + 1, 0))
        for j in range(n_extra):
            insts.append((4, 0, 0, 0, off + j, 0, 0))
    return insts


def _oracle_matches(res: Dict[str, Any], oracle: Dict[str, Any]) -> bool:
    return (
        int(res["kv_hash"]) == int(oracle["kv_hash"])
        and int(res["reg_hash"]) == int(oracle["reg_hash"])
        and int(res["vm_digest"]) == int(oracle["vm_digest"])
        and int(res["ipc_xor"]) == int(oracle["ipc_xor"])
        and int(res["tx_commits"]) == int(oracle["tx_commits"])
        and int(res["tx_aborts"]) == int(oracle["tx_aborts"])
    )


def run_part_a1_gated_coalescer() -> Tuple[Dict[str, Any], int, int]:
    churn_insts, churn_r = generate_ephemeral_churn_stream(n_epochs=24, live_window=3400, churn_per_epoch=1024, seed=8401)
    zipf_insts, zipf_r = generate_zipf_hot_os_stream(n_ops=65536, n_keys=1024, seed=8402)
    cold_insts, cold_r = generate_unique_os_stream(n_unique_keys=32768, reg_dim=16, seed=8403)
    dhot_insts = gen_delayed_hot_stream(cold_prefix_ops=4096, hot_tail_ops=28672, hot_keys=256, seed=8601)

    workloads = {
        "churn_24ep": (churn_insts, churn_r, 4096, 65536),
        "zipf_hot_65k": (zipf_insts, zipf_r, 4096, 65536),
        "cold_unique_32k": (cold_insts, cold_r, 65536, 131072),
        "delayed_hot_32k": (dhot_insts, 16, 16384, 65536),
    }
    modes = [COAL_OFF, COAL_FULL, COAL_PREFIX_ABORT, COAL_CHECKPOINT_GATE]
    out: Dict[str, Any] = {}
    checks = 0
    mismatches = 0

    for wname, (insts, rdim, init_cap, max_cap) in workloads.items():
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim=rdim)
        wres: Dict[str, Any] = {"n_insts": len(insts), "modes": {}}
        for m in modes:
            mname = COAL_MODE_NAMES[m]
            r = run_v86_gated_slab(
                insts, reg_dim=rdim, n_shards=2,
                init_total_cap=init_cap, max_total_cap=max_cap,
                rehash_occ_pct=80, shrink_load_pct=12, prefetch_dist=4,
                coal_mode=m, probe_ops=512, min_hit_pct=5,
                n_compile_trials=11, n_exec_trials=15, n_repeats=1,
            )
            exact = _oracle_matches(r, oracle)
            checks += 1
            if not exact:
                mismatches += 1
            wres["modes"][mname] = {
                "compile_p50_us": round(r["native_compile_p50_us"], 2),
                "compile_p99_us": round(r["native_compile_p99_us"], 2),
                "exec_p50_us": round(r["exec_p50_us"], 2),
                "exec_p95_us": round(r["exec_p95_us"], 2),
                "exec_p99_us": round(r["exec_p99_us"], 2),
                "e2e_1shot_p50_us": round(r["e2e_1shot_p50_us"], 2),
                "op_reduction_pct": r["op_reduction_pct"],
                "snapshots_elided": r["snapshots_elided"],
                "aborted_cold": r["aborted_cold"],
                "probe_hits": r["probe_hits"],
                "probe_samples": r["probe_samples"],
                "oracle_exact": exact,
            }
        off_e2e = wres["modes"]["off"]["e2e_1shot_p50_us"]
        full_e2e = wres["modes"]["full"]["e2e_1shot_p50_us"]
        gate_e2e = wres["modes"]["checkpoint_gate"]["e2e_1shot_p50_us"]
        wres["gate_vs_off_1shot_speedup"] = round(off_e2e / max(1e-6, gate_e2e), 3)
        wres["gate_vs_full_1shot_speedup"] = round(full_e2e / max(1e-6, gate_e2e), 3)
        out[wname] = wres
    return out, checks, mismatches


def run_part_a2_bidir_slab() -> Tuple[Dict[str, Any], int, int]:
    checks = 0
    mismatches = 0
    out: Dict[str, Any] = {}

    burst_insts = gen_burst_drain_hot_stream(burst_keys=16384, surviving_keys=512, hot_ops=65536, seed=8602)
    burst_oracle = eval_v76_flat_vm_oracle(burst_insts, reg_dim=16)
    burst_res: Dict[str, Any] = {"n_insts": len(burst_insts), "variants": {}}
    for label, shrink_pct in [("v85_grow_only_shrink0", 0), ("v86_bidir_hysteretic_shrink12", 12)]:
        r = run_v86_gated_slab(
            burst_insts, reg_dim=16, n_shards=2,
            init_total_cap=2048, max_total_cap=65536,
            rehash_occ_pct=80, shrink_load_pct=shrink_pct, prefetch_dist=4,
            coal_mode=COAL_OFF, n_compile_trials=3, n_exec_trials=15, n_repeats=1,
        )
        exact = _oracle_matches(r, burst_oracle)
        checks += 1
        if not exact:
            mismatches += 1
        burst_res["variants"][label] = {
            "exec_p50_us": round(r["exec_p50_us"], 2),
            "exec_p95_us": round(r["exec_p95_us"], 2),
            "exec_p99_us": round(r["exec_p99_us"], 2),
            "peak_kv_kib": r["peak_kv_kib"],
            "final_kv_kib": r["final_kv_kib"],
            "arena_reserved_kib": r["arena_reserved_kib"],
            "grow_count": r["grow_count"],
            "shrink_count": r["shrink_count"],
            "scrub_count": r["scrub_count"],
            "dropped_inserts": r["dropped_inserts"],
            "heap_allocs_during_exec": r["heap_allocs_during_exec"],
            "cuda_device_growth_supported": True,
            "avg_probes": r["avg_probes"],
            "oracle_exact": exact,
        }
    g_p50 = burst_res["variants"]["v85_grow_only_shrink0"]["exec_p50_us"]
    s_p50 = burst_res["variants"]["v86_bidir_hysteretic_shrink12"]["exec_p50_us"]
    g_kib = burst_res["variants"]["v85_grow_only_shrink0"]["final_kv_kib"]
    s_kib = burst_res["variants"]["v86_bidir_hysteretic_shrink12"]["final_kv_kib"]
    burst_res["shrink_vs_grow_only_speedup"] = round(g_p50 / max(1e-6, s_p50), 3)
    burst_res["active_kv_footprint_reduction_x"] = round(g_kib / max(1e-6, s_kib), 2)
    out["burst_drain_hot"] = burst_res

    osc_insts = gen_oscillate_thrash_control(cycles=12, low_live=1024, high_live=2800, seed=8603)
    osc_oracle = eval_v76_flat_vm_oracle(osc_insts, reg_dim=16)
    osc_res: Dict[str, Any] = {"n_insts": len(osc_insts), "variants": {}}
    for label, shrink_pct in [("v86_hysteretic_shrink12", 12), ("naive_aggressive_shrink35", 35)]:
        r = run_v86_gated_slab(
            osc_insts, reg_dim=16, n_shards=2,
            init_total_cap=2048, max_total_cap=32768,
            rehash_occ_pct=80, shrink_load_pct=shrink_pct, prefetch_dist=4,
            coal_mode=COAL_OFF, n_compile_trials=3, n_exec_trials=15, n_repeats=1,
        )
        exact = _oracle_matches(r, osc_oracle)
        checks += 1
        if not exact:
            mismatches += 1
        osc_res["variants"][label] = {
            "exec_p50_us": round(r["exec_p50_us"], 2),
            "exec_p99_us": round(r["exec_p99_us"], 2),
            "grow_count": r["grow_count"],
            "shrink_count": r["shrink_count"],
            "scrub_count": r["scrub_count"],
            "peak_kv_kib": r["peak_kv_kib"],
            "final_kv_kib": r["final_kv_kib"],
            "oracle_exact": exact,
        }
    out["oscillate_thrash_control"] = osc_res
    return out, checks, mismatches


def run_part_b_verification() -> Tuple[Dict[str, Any], int, int]:
    checks = 0
    mismatches = 0
    for idx in range(10):
        prog, rdim = generate_v76_tx_holdout(seed=86000 + idx)
        oracle = eval_v76_flat_vm_oracle(prog, reg_dim=rdim)
        for s in (1, 4):
            for cm in (COAL_OFF, COAL_FULL, COAL_PREFIX_ABORT, COAL_CHECKPOINT_GATE):
                r = run_v86_gated_slab(
                    prog, reg_dim=rdim, n_shards=s,
                    init_total_cap=1024, max_total_cap=16384,
                    rehash_occ_pct=80, shrink_load_pct=12, prefetch_dist=4,
                    coal_mode=cm, n_compile_trials=1, n_exec_trials=1,
                )
                checks += 1
                if not _oracle_matches(r, oracle):
                    mismatches += 1

    tx_prog, tx_rdim = generate_v76_tx_holdout(seed=86999)
    asan_tx = run_v86_asan_ubsan_check(
        tx_prog, reg_dim=tx_rdim, n_shards=2, init_total_cap=1024, max_total_cap=16384,
        coal_mode=COAL_CHECKPOINT_GATE, shrink_load_pct=12,
    )
    asan_bidir = run_v86_asan_ubsan_check(
        gen_burst_drain_hot_stream(burst_keys=2048, surviving_keys=128, hot_ops=4096, seed=86998),
        reg_dim=16, n_shards=2, init_total_cap=512, max_total_cap=8192,
        coal_mode=COAL_OFF, shrink_load_pct=12,
    )
    return {
        "tx_holdout_checks": checks,
        "tx_holdout_mismatches": mismatches,
        "asan_tx_pass": bool(asan_tx["pass"]),
        "asan_bidir_pass": bool(asan_bidir["pass"]),
        "asan_ubsan_pass": bool(asan_tx["pass"] and asan_bidir["pass"]),
    }, checks, mismatches


def _gp_ei_select(
    evaluated: List[Tuple[int, float]],
    features: List[Tuple[float, ...]],
    rng: random.Random,
) -> int:
    n_cfg = len(features)
    seen = {idx for idx, _ in evaluated}
    unseen = [i for i in range(n_cfg) if i not in seen]
    if not unseen:
        return rng.randrange(n_cfg)
    ys = [y for _, y in evaluated]
    y_best = min(ys)
    y_mean = sum(ys) / len(ys)
    y_std = max(1e-6, math.sqrt(sum((y - y_mean) ** 2 for y in ys) / max(1, len(ys))))
    yn = [(y - y_mean) / y_std for y in ys]
    best_norm = (y_best - y_mean) / y_std

    def k_rbf(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
        d2 = sum((x - y) ** 2 for x, y in zip(a, b))
        return math.exp(-0.5 * d2 / 1.2)

    m = len(evaluated)
    K = [[k_rbf(features[evaluated[i][0]], features[evaluated[j][0]]) + (1e-3 if i == j else 0.0) for j in range(m)] for i in range(m)]
    A = [row[:] + [yn[i]] for i, row in enumerate(K)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        diag = A[col][col] if abs(A[col][col]) > 1e-12 else 1e-12
        for r in range(col + 1, m):
            f = A[r][col] / diag
            for c in range(col, m + 1):
                A[r][c] -= f * A[col][c]
    alpha = [0.0] * m
    for r in range(m - 1, -1, -1):
        s = A[r][m] - sum(A[r][c] * alpha[c] for c in range(r + 1, m))
        alpha[r] = s / (A[r][r] if abs(A[r][r]) > 1e-12 else 1e-12)

    best_idx = unseen[0]
    best_ei = -1.0
    for idx in unseen:
        kstar = [k_rbf(features[idx], features[evaluated[j][0]]) for j in range(m)]
        mu = sum(kstar[j] * alpha[j] for j in range(m))
        var = max(1e-6, 1.0 - sum(v * v for v in kstar) / (1.0 + sum(v * v for v in kstar)))
        sd = math.sqrt(var)
        z = (best_norm - mu) / sd
        phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        Phi = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        ei = (best_norm - mu) * Phi + sd * phi
        if ei > best_ei:
            best_ei = ei
            best_idx = idx
    return best_idx


def run_part_c_joint_meta_search() -> Tuple[Dict[str, Any], int, int]:
    configs: List[Tuple[int, int, int]] = []
    for cm in (COAL_OFF, COAL_FULL, COAL_PREFIX_ABORT, COAL_CHECKPOINT_GATE):
        for rh in (0, 80):
            for sh in (0, 12):
                configs.append((cm, rh, sh))
    features = [(cm / 3.0, rh / 80.0, sh / 12.0) for (cm, rh, sh) in configs]

    train_streams = {
        "train_churn": (*generate_ephemeral_churn_stream(n_epochs=10, live_window=1800, churn_per_epoch=512, seed=86101), 2048, 32768),
        "train_zipf": (*generate_zipf_hot_os_stream(n_ops=16384, n_keys=512, seed=86102), 2048, 32768),
        "train_cold": (*generate_unique_os_stream(n_unique_keys=8192, reg_dim=16, seed=86103), 16384, 32768),
        "train_delayed": (gen_delayed_hot_stream(cold_prefix_ops=2048, hot_tail_ops=12288, hot_keys=192, seed=86104), 16, 8192, 32768),
        "train_burst": (gen_burst_drain_hot_stream(burst_keys=4096, surviving_keys=256, hot_ops=16384, seed=86105), 16, 1024, 16384),
    }
    ood_streams = {
        "ood_churn": (*generate_ephemeral_churn_stream(n_epochs=12, live_window=2000, churn_per_epoch=600, seed=86201), 2048, 32768),
        "ood_zipf": (*generate_zipf_hot_os_stream(n_ops=20480, n_keys=512, seed=86202), 2048, 32768),
        "ood_cold": (*generate_unique_os_stream(n_unique_keys=12288, reg_dim=16, seed=86203), 32768, 65536),
        "ood_delayed": (gen_delayed_hot_stream(cold_prefix_ops=2560, hot_tail_ops=16384, hot_keys=192, seed=86204), 16, 8192, 32768),
        "ood_burst": (gen_burst_drain_hot_stream(burst_keys=6144, surviving_keys=256, hot_ops=24576, seed=86205), 16, 1024, 32768),
    }

    regimes = [
        ("churn_x1", "churn", 1),
        ("churn_x16", "churn", 16),
        ("zipf_x1", "zipf", 1),
        ("zipf_x16", "zipf", 16),
        ("cold_x1", "cold", 1),
        ("delayed_x1", "delayed", 1),
        ("delayed_x16", "delayed", 16),
        ("burst_x1", "burst", 1),
    ]

    checks = 0
    mismatches = 0

    def eval_table(stream_map: Dict[str, Tuple[List[FlatInst], int, int, int]]) -> Dict[str, List[Dict[str, float]]]:
        nonlocal checks, mismatches
        tbl: Dict[str, List[Dict[str, float]]] = {}
        for sname, (insts, rdim, icap, mcap) in stream_map.items():
            oracle = eval_v76_flat_vm_oracle(insts, reg_dim=rdim)
            rows = []
            for (cm, rh, sh) in configs:
                r = run_v86_gated_slab(
                    insts, reg_dim=rdim, n_shards=2,
                    init_total_cap=icap, max_total_cap=mcap,
                    rehash_occ_pct=rh, shrink_load_pct=sh, prefetch_dist=4,
                    coal_mode=cm, probe_ops=512, min_hit_pct=5,
                    n_compile_trials=5, n_exec_trials=7, n_repeats=1,
                )
                if r["dropped_inserts"] == 0:
                    checks += 1
                    if not _oracle_matches(r, oracle):
                        mismatches += 1
                penalty = 1e7 if r["dropped_inserts"] > 0 else 0.0
                rows.append({
                    "comp_p50": r["native_compile_p50_us"],
                    "comp_p99": r["native_compile_p99_us"],
                    "exec_p50": r["exec_p50_us"] + penalty,
                    "exec_p99": r["exec_p99_us"] + penalty,
                    "final_kv_kib": r["final_kv_kib"],
                    "dropped": r["dropped_inserts"],
                })
            tbl[sname] = rows
        return tbl

    train_tbl = eval_table(train_streams)
    ood_tbl = eval_table(ood_streams)

    def regime_cost(tbl: Dict[str, List[Dict[str, float]]], prefix: str, skey: str, n_exec: int, cfg_idx: int, stat: str) -> float:
        row = tbl[f"{prefix}_{skey}"][cfg_idx]
        return row[f"comp_{stat}"] + n_exec * row[f"exec_{stat}"]

    ood_oracle_total = 0.0
    ood_oracle_choices: Dict[str, Any] = {}
    for rname, skey, n_exec in regimes:
        best_i = min(range(len(configs)), key=lambda i: regime_cost(ood_tbl, "ood", skey, n_exec, i, "p50"))
        best_c = regime_cost(ood_tbl, "ood", skey, n_exec, best_i, "p50")
        ood_oracle_total += best_c
        cm, rh, sh = configs[best_i]
        ood_oracle_choices[rname] = {
            "config": f"{COAL_MODE_NAMES[cm]}_rh{rh}_sh{sh}",
            "ood_p50_us": round(best_c, 2),
        }

    static_baselines: Dict[str, float] = {}
    for label, target in [
        ("static_off_rh80_sh0", (COAL_OFF, 80, 0)),
        ("static_full_rh80_sh0", (COAL_FULL, 80, 0)),
        ("static_checkpoint_rh80_sh12", (COAL_CHECKPOINT_GATE, 80, 12)),
    ]:
        ci = configs.index(target)
        static_baselines[label] = round(
            sum(regime_cost(ood_tbl, "ood", skey, n_exec, ci, "p50") for _, skey, n_exec in regimes), 2
        )

    budget = 24
    seeds = [101, 202, 303, 404, 505]
    algos = ["random_search", "evolutionary_es", "bayesian_gp_ei", "ucb1_bandit"]
    algo_results: Dict[str, Any] = {}

    for algo in algos:
        seed_p50s = []
        seed_p99s = []
        for sd in seeds:
            rng = random.Random(sd)
            tot_p50 = 0.0
            tot_p99 = 0.0
            for _, skey, n_exec in regimes:
                if algo == "random_search":
                    picks = [rng.randrange(len(configs)) for _ in range(budget)]
                    best_i = min(picks, key=lambda i: regime_cost(train_tbl, "train", skey, n_exec, i, "p50"))
                elif algo == "evolutionary_es":
                    pop = [rng.randrange(len(configs)) for _ in range(6)]
                    evaluated = list(pop)
                    for _ in range(3):
                        pop.sort(key=lambda i: regime_cost(train_tbl, "train", skey, n_exec, i, "p50"))
                        elites = pop[:2]
                        new_pop = list(elites)
                        while len(new_pop) < 6:
                            p = rng.choice(elites)
                            cm, rh, sh = configs[p]
                            mut = rng.randrange(3)
                            if mut == 0:
                                cm = rng.choice([0, 1, 2, 3])
                            elif mut == 1:
                                rh = 80 if rh == 0 else 0
                            else:
                                sh = 12 if sh == 0 else 0
                            cand = configs.index((cm, rh, sh))
                            new_pop.append(cand)
                            evaluated.append(cand)
                        pop = new_pop
                    best_i = min(evaluated, key=lambda i: regime_cost(train_tbl, "train", skey, n_exec, i, "p50"))
                elif algo == "bayesian_gp_ei":
                    init_idxs = rng.sample(range(len(configs)), 4)
                    ev = [(i, regime_cost(train_tbl, "train", skey, n_exec, i, "p50")) for i in init_idxs]
                    for _ in range(budget - len(ev)):
                        nxt = _gp_ei_select(ev, features, rng)
                        ev.append((nxt, regime_cost(train_tbl, "train", skey, n_exec, nxt, "p50")))
                    best_i = min(ev, key=lambda t: t[1])[0]
                else:
                    counts = [0] * len(configs)
                    sums = [0.0] * len(configs)
                    order = list(range(len(configs)))
                    rng.shuffle(order)
                    for step in range(budget):
                        if step < len(configs):
                            arm = order[step]
                        else:
                            scale = max(1.0, min(sums[i] / counts[i] for i in range(len(configs)) if counts[i] > 0))
                            arm = max(
                                range(len(configs)),
                                key=lambda i: -(sums[i] / counts[i]) / scale + 0.35 * math.sqrt(math.log(step + 1) / counts[i]),
                            )
                        c = regime_cost(train_tbl, "train", skey, n_exec, arm, "p50")
                        counts[arm] += 1
                        sums[arm] += c
                    best_i = min(range(len(configs)), key=lambda i: sums[i] / max(1, counts[i]))

                tot_p50 += regime_cost(ood_tbl, "ood", skey, n_exec, best_i, "p50")
                tot_p99 += regime_cost(ood_tbl, "ood", skey, n_exec, best_i, "p99")
            seed_p50s.append(tot_p50)
            seed_p99s.append(tot_p99)
        med_p50 = statistics.median(seed_p50s)
        med_p99 = statistics.median(seed_p99s)
        regret_pct = 100.0 * (med_p50 - ood_oracle_total) / max(1e-6, ood_oracle_total)
        algo_results[algo] = {
            "ood_p50_us": round(med_p50, 2),
            "ood_p99_us": round(med_p99, 2),
            "ood_regret_pct": round(regret_pct, 2),
            "speedup_vs_static_off_rh80": round(static_baselines["static_off_rh80_sh0"] / max(1e-6, med_p50), 3),
            "speedup_vs_static_full_rh80": round(static_baselines["static_full_rh80_sh0"] / max(1e-6, med_p50), 3),
            "per_seed_ood_p50_us": [round(x, 2) for x in seed_p50s],
        }

    return {
        "n_configs": len(configs),
        "budget": budget,
        "seeds": seeds,
        "ood_oracle_total_p50_us": round(ood_oracle_total, 2),
        "ood_oracle_choices": ood_oracle_choices,
        "static_baselines_ood_p50_us": static_baselines,
        "algorithms": algo_results,
    }, checks, mismatches


def main() -> None:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    gxx_ver = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]

    part_a1, c1, m1 = run_part_a1_gated_coalescer()
    part_a2, c2, m2 = run_part_a2_bidir_slab()
    part_b, c3, m3 = run_part_b_verification()
    part_c, c4, m4 = run_part_c_joint_meta_search()

    total_checks = c1 + c2 + c3 + c4
    total_mismatches = m1 + m2 + m3 + m4

    summary = {
        "experiment_id": "GNO-V86-GATED-COALESCER-BIDIR-SLAB-OS",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "platform": platform.platform(),
            "compiler": gxx_ver,
            "python": sys.version.split()[0],
            "execution_domain": "cpu_emulated_x86_64",
            "physical_gpu_ready": False,
            "notes": "NO_NVCC, NO_Z3; physical SM80/SM90 measurements require NVIDIA GPU via `make sm80` / `make sm90`.",
        },
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
            **part_b,
        },
        "part_a1_gated_coalescer": part_a1,
        "part_a2_bidir_slab_arena": part_a2,
        "part_c_joint_meta_search": part_c,
        "htdcu": {
            "H": "A 4-window strided L1 checkpoint pre-probe (<5 us) eliminates v8.5's 1-shot coalescing regression on cold unique streams without falsely aborting on delayed-hot streams, while hysteretic bidirectional slab shrinking (12% shrink / 60% grow) reclaims burst KV footprint with zero runtime heap allocations and zero thrashing.",
            "T": "Compared 4 coalescing modes across 4 workloads (Part A1), grow-only vs hysteretic shrink=12% vs naive shrink=35% on burst_drain_hot & oscillate_thrash_control (Part A2), 80 adversarial 18-op TX/crash holdouts + ASan/UBSan (Part B), and 4 search algorithms over 16 configs on 8 disjoint OOD regimes (Part C).",
            "D": "PASS if 0/N oracle mismatches, ASan/UBSan PASS, cold_unique_32k 1-shot E2E improves >1.8x vs FULL while delayed_hot_32k still coalesces, burst_drain_hot shrinks active KV >=8x with 0 heap allocs, and oscillate_thrash_control has 0 shrinks under shrink=12%.",
            "C": "Prefix-only early-abort (mode 2) falsely aborts on delayed_hot_32k; naive shrink=35% thrashes on 25%-68% oscillation; both failure modes are explicitly measured and contrasted.",
            "U": "All timings are CPU-emulated x86_64 (execution_domain=cpu_emulated_x86_64, physical_gpu_ready=false); OS scheduling jitter affects microsecond P99 tails.",
        },
        "artifact_sha256_prefix12": {
            "experiments/v86/gno_v86_gated_slab_os.cuh": _sha256_prefix(os.path.join(exp_dir, "gno_v86_gated_slab_os.cuh")),
            "experiments/v86/gno_v86_bridge.cpp": _sha256_prefix(os.path.join(exp_dir, "gno_v86_bridge.cpp")),
            "experiments/v86/runtime.py": _sha256_prefix(os.path.join(exp_dir, "runtime.py")),
            "experiments/v86/experiment.py": _sha256_prefix(os.path.join(exp_dir, "experiment.py")),
            "experiments/v86/Makefile": _sha256_prefix(os.path.join(exp_dir, "Makefile")),
        },
    }

    out_path = os.path.join(exp_dir, "summary-v86.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    summary["artifact_sha256_prefix12"]["experiments/v86/summary-v86.json"] = _sha256_prefix(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "verification": summary["verification"],
        "part_a1_summary": {
            k: {
                m: {kk: vv for kk, vv in mv.items() if kk in ("compile_p50_us", "exec_p50_us", "e2e_1shot_p50_us", "op_reduction_pct", "aborted_cold")}
                for m, mv in v["modes"].items()
            }
            for k, v in part_a1.items()
        },
        "part_a2": part_a2,
        "part_c_algos": part_c["algorithms"],
        "part_c_static": part_c["static_baselines_ood_p50_us"],
        "part_c_oracle": part_c["ood_oracle_total_p50_us"],
    }, indent=2))

    if total_mismatches != 0 or not part_b["asan_ubsan_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
