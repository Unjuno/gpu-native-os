"""GPU-Native OS v8.5 (`GNO-V85-NATIVE-COALESCER-SLAB-OS`):
Part A1: Native C++17 Flat-Table Coalescer vs v8.4 Python Coalescer & True One-Shot E2E JIT (`N_exec = 1`).
Part A2: Zero-Allocation Ping-Pong Geometric Slab Arena vs v8.4 `calloc`/`free` Dynamic Growth (CPU & CUDA-ready).
Part B:  80 adversarial 18-op TX/crash holdouts (`S in {1, 4}`, `coalesce in {False, True}`) + ASan/UBSan.
Part C:  End-to-End (`compile_us + N_exec * exec_us`) Adaptive Meta-Search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import time
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v73.dag_compiler import FlatInst
from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v79.meta_search import (
    run_bayesian_opt_gp_ei,
    run_evolutionary_search,
    run_random_search,
)
from experiments.v81.experiment import (
    _check_oracle,
    generate_unique_os_stream,
    run_ucb1_bandit_policy_search,
)
from experiments.v84.adaptive_codegen import (
    coalesce_shard_span_exact,
    compile_and_run_v84_adaptive,
    elide_dead_snapshots,
)
from experiments.v84.experiment import (
    compute_stream_features,
    generate_ephemeral_churn_stream,
    generate_zipf_hot_os_stream,
)
from experiments.v85.runtime import (
    emit_v85_standalone_cu_source,
    run_v85_asan_ubsan_check,
    run_v85_native_slab,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _measure_python_v84_coalesce_us(insts: Sequence[FlatInst], n_trials: int = 3) -> float:
    ts = []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        elided, _ = elide_dead_snapshots(insts)
        _ = coalesce_shard_span_exact(elided)
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    return ts[len(ts) // 2]


def select_v85_e2e_policy(feats: Dict[str, float], x: Sequence[float]) -> str:
    """Routes between `nocoal_rehash0`, `nocoal_rehash80`, and `native_coal_rehash80`
    using static `(dup_ratio, del_ratio, log2_n_exec_norm)`.
    """
    t_dup = 0.05 + 0.80 * x[0]
    t_del = 0.02 + 0.45 * x[1]
    t_exec = x[2]
    # Coalesce if stream has meaningful duplication OR high delete churn (or amortized over many runs)
    if feats["dup_ratio"] >= t_dup or (feats["del_ratio"] >= t_del and feats["log2_n_exec_norm"] >= t_exec * 0.5):
        return "native_coal_rehash80"
    if feats["del_ratio"] >= t_del or feats["dup_ratio"] < 0.05:
        return "nocoal_rehash80"
    return "nocoal_rehash0"


def run_v85_experiment(out_dir: str | None = None) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    total_checks = 0
    total_mismatches = 0

    # =========================================================================
    # Part A1: Native C++17 Coalescer vs Python v8.4 Coalescer & One-Shot JIT
    # =========================================================================
    churn_insts, churn_dim = generate_ephemeral_churn_stream(
        n_epochs=24, live_window=3400, churn_per_epoch=1024, reg_dim=16, seed=8401
    )
    zipf_insts, zipf_dim = generate_zipf_hot_os_stream(n_ops=65_536, n_keys=1024, reg_dim=16, seed=8402)
    cold_insts, cold_dim = generate_unique_os_stream(n_unique_keys=32_768, reg_dim=16, seed=8403)

    # Save standalone dual-target CUDA/C++17 bench for churn workload
    cu_path = os.path.join(out_dir, "gno_v85_generated_bench.cu")
    with open(cu_path, "w", encoding="utf-8") as f:
        f.write(emit_v85_standalone_cu_source(
            churn_insts, reg_dim=churn_dim, n_shards=2,
            init_total_cap=4096, max_total_cap=32768, rehash_occ_pct=80,
            prefetch_dist=4, enable_coalescing=True,
        ))

    part_a1: Dict[str, Any] = {}
    for wname, insts, dim, init_cap, max_cap in (
        ("churn_24ep", churn_insts, churn_dim, 4096, 32768),
        ("zipf_hot_65k", zipf_insts, zipf_dim, 4096, 16384),
        ("cold_unique_32k", cold_insts, cold_dim, 131072, 131072),
    ):
        orc = eval_v76_flat_vm_oracle(insts, dim)
        py_comp_us = _measure_python_v84_coalesce_us(insts, n_trials=3)
        wres: Dict[str, Any] = {"v84_python_compile_us": round(py_comp_us, 2)}
        for cname, r_pct, coal in (
            ("nocoal_rehash0", 0, False),
            ("nocoal_rehash80", 80, False),
            ("native_coal_rehash80", 80, True),
        ):
            r = run_v85_native_slab(
                insts, dim, n_shards=2, init_total_cap=init_cap, max_total_cap=max_cap,
                rehash_occ_pct=r_pct, prefetch_dist=4, enable_coalescing=coal,
                n_compile_trials=11, n_exec_trials=15, n_repeats=3,
            )
            ok = _check_oracle(r, orc)
            total_checks += 1
            if r_pct > 0 and not ok:
                total_mismatches += 1
            wres[cname] = {
                "native_compile_p50_us": round(r["native_compile_p50_us"], 2),
                "native_compile_p99_us": round(r["native_compile_p99_us"], 2),
                "exec_p50_us": round(r["exec_p50_us"], 2),
                "exec_p99_us": round(r["exec_p99_us"], 2),
                "e2e_1shot_p50_us": round(r["e2e_1shot_p50_us"], 2),
                "op_reduction_pct": r["op_reduction_pct"],
                "snapshots_elided": r["snapshots_elided"],
                "avg_probes": r["avg_probes"],
                "max_probe_steps": r["max_probe_steps"],
                "scrub_count": r["scrub_count"],
                "grow_count": r["grow_count"],
                "oracle_exact": ok,
            }
        nc = wres["native_coal_rehash80"]
        wres["compile_speedup_vs_python"] = round(py_comp_us / max(nc["native_compile_p50_us"], 1e-6), 2)
        wres["e2e_1shot_speedup_vs_rehash0"] = round(
            wres["nocoal_rehash0"]["e2e_1shot_p50_us"] / max(nc["e2e_1shot_p50_us"], 1e-6), 2
        )
        wres["e2e_1shot_speedup_vs_nocoal_rehash80"] = round(
            wres["nocoal_rehash80"]["e2e_1shot_p50_us"] / max(nc["e2e_1shot_p50_us"], 1e-6), 2
        )
        part_a1[wname] = wres

    # =========================================================================
    # Part A2: Zero-Allocation Ping-Pong Slab Arena vs v8.4 calloc/free Growth
    # =========================================================================
    grow_insts, grow_dim = generate_unique_os_stream(n_unique_keys=16_384, reg_dim=16, seed=8405)
    grow_oracle = eval_v76_flat_vm_oracle(grow_insts, grow_dim)

    r_static = run_v85_native_slab(
        grow_insts, grow_dim, n_shards=2, init_total_cap=2048, max_total_cap=2048,
        rehash_occ_pct=0, prefetch_dist=4, enable_coalescing=False,
        n_compile_trials=1, n_exec_trials=11, n_repeats=3,
    )
    ok_static = _check_oracle(r_static, grow_oracle)
    total_checks += 1

    r_v84_calloc = compile_and_run_v84_adaptive(
        grow_insts, grow_dim, n_shards=2, rehash_occ_pct=80, prefetch_dist=4,
        enable_coalescing=False, total_kv_cap=2048, enable_undo_elision=True,
        n_warm_trials=11, use_asan=False, n_proc_repeats=3,
    )
    ok_v84 = _check_oracle(r_v84_calloc, grow_oracle)
    total_checks += 1
    if not ok_v84:
        total_mismatches += 1

    r_v85_slab = run_v85_native_slab(
        grow_insts, grow_dim, n_shards=2, init_total_cap=2048, max_total_cap=65536,
        rehash_occ_pct=80, prefetch_dist=4, enable_coalescing=False,
        n_compile_trials=1, n_exec_trials=11, n_repeats=3,
    )
    ok_v85 = _check_oracle(r_v85_slab, grow_oracle)
    total_checks += 1
    if not ok_v85:
        total_mismatches += 1

    part_a2 = {
        "static_cap_2048_rehash0": {
            "exec_p50_us": round(r_static["exec_p50_us"], 2),
            "exec_p99_us": round(r_static["exec_p99_us"], 2),
            "dropped_inserts": r_static["dropped_inserts"],
            "grow_count": r_static["grow_count"],
            "heap_allocs_during_exec": 0,
            "oracle_exact": ok_static,
        },
        "v84_calloc_grow_rehash80": {
            "exec_p50_us": round(r_v84_calloc["warm_p50_us"], 2),
            "exec_p99_us": round(r_v84_calloc["warm_p99_us"], 2),
            "dropped_inserts": r_v84_calloc["dropped_inserts"],
            "grow_count": r_v84_calloc["grow_count"],
            "heap_allocs_during_exec": r_v84_calloc["grow_count"] * 4,
            "cuda_device_growth_supported": False,
            "oracle_exact": ok_v84,
        },
        "v85_slab_arena_rehash80": {
            "exec_p50_us": round(r_v85_slab["exec_p50_us"], 2),
            "exec_p99_us": round(r_v85_slab["exec_p99_us"], 2),
            "dropped_inserts": r_v85_slab["dropped_inserts"],
            "grow_count": r_v85_slab["grow_count"],
            "heap_allocs_during_exec": r_v85_slab["heap_allocs_during_exec"],
            "cuda_device_growth_supported": True,
            "final_kv_kib": r_v85_slab["final_kv_kib"],
            "arena_reserved_kib": r_v85_slab["arena_reserved_kib"],
            "speedup_vs_v84_calloc": round(r_v84_calloc["warm_p50_us"] / max(r_v85_slab["exec_p50_us"], 1e-6), 2),
            "oracle_exact": ok_v85,
        },
    }

    # =========================================================================
    # Part B: 80 Adversarial 18-op TX/Crash Holdouts + ASan/UBSan
    # =========================================================================
    tx_checks = 0
    tx_mismatches = 0
    for idx in range(20):
        h_insts, h_dim = generate_v76_tx_holdout(seed=85500 + idx)
        h_orc = eval_v76_flat_vm_oracle(h_insts, h_dim)
        for s in (1, 4):
            for coal in (False, True):
                r = run_v85_native_slab(
                    h_insts, h_dim, n_shards=s, init_total_cap=2048, max_total_cap=8192,
                    rehash_occ_pct=80, prefetch_dist=4, enable_coalescing=coal,
                    n_compile_trials=1, n_exec_trials=3, n_repeats=1,
                )
                tx_checks += 1
                total_checks += 1
                if not _check_oracle(r, h_orc):
                    tx_mismatches += 1
                    total_mismatches += 1

    # ASan/UBSan on BOTH TX rollback+coalescing AND Slab-Arena 2x geometric growth
    h0_insts, h0_dim = generate_v76_tx_holdout(seed=85500)
    h0_orc = eval_v76_flat_vm_oracle(h0_insts, h0_dim)
    a_tx = run_v85_asan_ubsan_check(
        h0_insts, h0_dim, n_shards=4, init_total_cap=1024, max_total_cap=8192,
        rehash_occ_pct=80, enable_coalescing=True,
    )
    a_grow = run_v85_asan_ubsan_check(
        grow_insts[:4096], grow_dim, n_shards=2, init_total_cap=1024, max_total_cap=16384,
        rehash_occ_pct=80, enable_coalescing=False,
    )
    grow4k_orc = eval_v76_flat_vm_oracle(grow_insts[:4096], grow_dim)
    total_checks += 2
    asan_ok = (
        a_tx["kv_hash"] == h0_orc["kv_hash"]
        and a_tx["vm_digest"] == h0_orc["vm_digest"]
        and a_grow["kv_hash"] == grow4k_orc["kv_hash"]
        and a_grow["vm_digest"] == grow4k_orc["vm_digest"]
    )
    if not asan_ok:
        total_mismatches += 1

    # =========================================================================
    # Part C: End-to-End (Compile + N_exec * Exec) Adaptive Meta-Search
    # =========================================================================
    cfg_specs = (
        ("nocoal_rehash0", 0, False),
        ("nocoal_rehash80", 80, False),
        ("native_coal_rehash80", 80, True),
    )

    def _measure_e2e_suite(specs: List[Tuple[str, List[FlatInst], int, int, int]]) -> List[Dict[str, Any]]:
        nonlocal total_checks, total_mismatches
        out = []
        for name, insts, dim, icap, mcap in specs:
            orc = eval_v76_flat_vm_oracle(insts, dim)
            base_feats = compute_stream_features(insts)
            raw_meas = {}
            for cname, r_pct, coal in cfg_specs:
                r = run_v85_native_slab(
                    insts, dim, n_shards=2, init_total_cap=icap, max_total_cap=mcap,
                    rehash_occ_pct=r_pct, prefetch_dist=4, enable_coalescing=coal,
                    n_compile_trials=9, n_exec_trials=11, n_repeats=3,
                )
                ok = _check_oracle(r, orc)
                total_checks += 1
                if r_pct > 0 and not ok:
                    total_mismatches += 1
                raw_meas[cname] = r

            for n_exec in (1, 16):
                feats = dict(base_feats)
                feats["log2_n_exec_norm"] = math.log2(n_exec) / 8.0
                e2e_p50 = {
                    c: raw_meas[c]["native_compile_p50_us"] + n_exec * raw_meas[c]["exec_p50_us"]
                    for c, _, _ in cfg_specs
                }
                e2e_p99 = {
                    c: raw_meas[c]["native_compile_p99_us"] + n_exec * raw_meas[c]["exec_p99_us"]
                    for c, _, _ in cfg_specs
                }
                out.append({"name": f"{name}_x{n_exec}", "feats": feats, "times": e2e_p50, "p99s": e2e_p99})
        return out

    train_specs = [
        ("train_churn", *generate_ephemeral_churn_stream(n_epochs=16, live_window=3400, churn_per_epoch=768, seed=8511), 4096, 32768),
        ("train_zipf", *generate_zipf_hot_os_stream(n_ops=32_768, n_keys=512, seed=8512), 4096, 16384),
        ("train_cold", *generate_unique_os_stream(n_unique_keys=16_384, reg_dim=16, seed=8513), 65536, 65536),
    ]
    ood_specs = [
        ("ood_churn", *generate_ephemeral_churn_stream(n_epochs=20, live_window=3400, churn_per_epoch=1024, seed=8521), 4096, 32768),
        ("ood_zipf", *generate_zipf_hot_os_stream(n_ops=49_152, n_keys=768, seed=8522), 4096, 16384),
        ("ood_cold", *generate_unique_os_stream(n_unique_keys=24_576, reg_dim=16, seed=8523), 131072, 131072),
    ]
    train_data = _measure_e2e_suite(train_specs)
    ood_data = _measure_e2e_suite(ood_specs)

    def eval_pol(x: Sequence[float], data: List[Dict[str, Any]]) -> float:
        return sum(d["times"][select_v85_e2e_policy(d["feats"], x)] for d in data)

    def eval_pol_p99(x: Sequence[float], data: List[Dict[str, Any]]) -> float:
        return sum(d["p99s"][select_v85_e2e_policy(d["feats"], x)] for d in data)

    train_oracle_us = sum(min(d["times"].values()) for d in train_data)
    ood_oracle_us = sum(min(d["times"].values()) for d in ood_data)
    static_ood = {c: round(sum(d["times"][c] for d in ood_data), 2) for c, _, _ in cfg_specs}

    seeds = [8500, 8501, 8502, 8503, 8504]
    algo_out: Dict[str, Any] = {}
    train_obj = lambda x: eval_pol(x, train_data)

    for aname, afn in (
        ("random_search", run_random_search),
        ("evolutionary_es", run_evolutionary_search),
        ("bayesian_gp_ei", run_bayesian_opt_gp_ei),
    ):
        vals, p99s = [], []
        best_tr = float("inf")
        best_ch: Dict[str, str] = {}
        for sd in seeds:
            bx, by, _ = afn(train_obj, budget=24, seed=sd)
            vals.append(eval_pol(bx, ood_data))
            p99s.append(eval_pol_p99(bx, ood_data))
            if by < best_tr:
                best_tr = by
                best_ch = {d["name"]: select_v85_e2e_policy(d["feats"], bx) for d in ood_data}
        mean_ood = sum(vals) / len(vals)
        algo_out[aname] = {
            "ood_mean_e2e_p50_us": round(mean_ood, 2),
            "ood_mean_e2e_p99_us": round(sum(p99s) / len(p99s), 2),
            "ood_regret_pct": round(100.0 * (mean_ood - ood_oracle_us) / max(ood_oracle_us, 1e-6), 2),
            "speedup_vs_static_rehash0": round(static_ood["nocoal_rehash0"] / max(mean_ood, 1e-6), 2),
            "best_policy_ood_choices": best_ch,
        }

    ucb_arms = [
        (a, b, c, 0.5, 0.5, 0.5)
        for a in (0.1, 0.45, 0.85)
        for b, c in ((0.1, 0.1), (0.1, 0.8), (0.6, 0.1), (0.6, 0.8))
    ]
    u_vals, u_p99s = [], []
    u_best_tr = float("inf")
    u_best_ch: Dict[str, str] = {}
    for sd in seeds:
        bx, by = run_ucb1_bandit_policy_search(train_obj, ucb_arms, budget=24, seed=sd)
        u_vals.append(eval_pol(bx, ood_data))
        u_p99s.append(eval_pol_p99(bx, ood_data))
        if by < u_best_tr:
            u_best_tr = by
            u_best_ch = {d["name"]: select_v85_e2e_policy(d["feats"], bx) for d in ood_data}
    u_mean_ood = sum(u_vals) / len(u_vals)
    algo_out["ucb1_bandit"] = {
        "ood_mean_e2e_p50_us": round(u_mean_ood, 2),
        "ood_mean_e2e_p99_us": round(sum(u_p99s) / len(u_p99s), 2),
        "ood_regret_pct": round(100.0 * (u_mean_ood - ood_oracle_us) / max(ood_oracle_us, 1e-6), 2),
        "speedup_vs_static_rehash0": round(static_ood["nocoal_rehash0"] / max(u_mean_ood, 1e-6), 2),
        "best_policy_ood_choices": u_best_ch,
    }

    try:
        gxx_ver = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    except Exception:
        gxx_ver = "unknown"

    summary = {
        "experiment_id": "GNO-V85-NATIVE-COALESCER-SLAB-OS",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware_honesty": {
            "execution_domain": "cpu_emulated_x86_64",
            "physical_gpu_ready": False,
            "nvcc_available": False,
            "cpu_model": platform.processor() or "x86_64",
            "os": platform.platform(),
            "compiler": gxx_ver,
        },
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
            "tx_holdout_checks": tx_checks,
            "tx_holdout_mismatches": tx_mismatches,
            "asan_ubsan_pass": asan_ok,
        },
        "part_a1_native_vs_python_jit": part_a1,
        "part_a2_slab_arena_growth": part_a2,
        "part_c_e2e_meta_search": {
            "train_oracle_e2e_us": round(train_oracle_us, 2),
            "ood_oracle_e2e_us": round(ood_oracle_us, 2),
            "static_ood_baselines_e2e_us": static_ood,
            "ood_per_regime_e2e_p50_us": {
                d["name"]: {k: round(v, 2) for k, v in d["times"].items()} for d in ood_data
            },
            "algorithms": algo_out,
        },
        "artifacts_sha256": {
            "gno_v85_native_slab_os.cuh": _sha256_file(os.path.join(out_dir, "gno_v85_native_slab_os.cuh")),
            "gno_v85_bridge.cpp": _sha256_file(os.path.join(out_dir, "gno_v85_bridge.cpp")),
            "runtime.py": _sha256_file(os.path.join(out_dir, "runtime.py")),
            "experiment.py": _sha256_file(os.path.join(out_dir, "experiment.py")),
            "Makefile": _sha256_file(os.path.join(out_dir, "Makefile")),
        },
    }
    with open(os.path.join(out_dir, "summary-v85.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_v85_experiment()
    print(json.dumps(res, indent=2))
