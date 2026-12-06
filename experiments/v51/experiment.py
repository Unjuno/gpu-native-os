"""GPU-Native OS v5.1 (`GNO-SCALE`) Experiment Runner.

Evaluates:
  - H1: Unified 16B Hot-Cold Packed Exec+Rec Arena + O(1) Pass-0 Skip + Dual-Gate Promotion
        (`v51_scale_packed` vs `v50_arena_raw` vs `posix_pipe_criu`) across 3 unseen 184,320-op holdouts.
  - H2: Scale-Invariant Multi-Fidelity Meta-Optimization (`mo_mf_scale_thompson` with dual-regime
        Stage-0 screening + `skew_mult in {4, 8, 16}`) vs raw-count multi-fidelity control
        (`mo_mf_raw_thompson`, `skew_mult = 0`) vs full-fidelity `mo_thompson` vs `random`.

Saves raw CSV artifacts (`search-v51.csv`, `measurements-v51.csv`) and SM70+ CUDA megakernel
(`gno_v51_scale_megakernel.cu`). All timings are CPU host emulation (`physical_gpu_ready = false`).
"""
import csv
import hashlib
import os
import platform
import random
import statistics
import subprocess
import time
from typing import Any, Dict, List, Tuple

from experiments.v51.runtime import (
    GnoV51NativeKernel,
    emit_v51_cuda_megakernel,
    eval_scale_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SEARCH_SPACE_SCALE = {
    "promote_thresh": [8, 16, 32, 64],
    "skew_mult": [4, 8, 16],
    "rho_thresh_pct": [125, 150, 200],
    "pre_promote_rec": [0, 1],
    "headroom_pct": [105, 120, 140],
    "hash_fn": [0, 1, 2],
    "ipc_ring_bits": [6, 8, 10],
}

SEARCH_SPACE_RAW = {
    "promote_thresh": [8, 16, 32, 64],
    "skew_mult": [0],
    "rho_thresh_pct": [125, 150, 200],
    "pre_promote_rec": [0, 1],
    "headroom_pct": [105, 120, 140],
    "hash_fn": [0, 1, 2],
    "ipc_ring_bits": [6, 8, 10],
}


def _sample_cfg(rng: random.Random, space: Dict[str, List[int]]) -> Dict[str, int]:
    return {k: rng.choice(v) for k, v in space.items()}


def _cfg_tuple(c: Dict[str, int]) -> Tuple[int, ...]:
    return (
        c["promote_thresh"], c["skew_mult"], c["rho_thresh_pct"],
        c["pre_promote_rec"], c["headroom_pct"], c["hash_fn"], c["ipc_ring_bits"],
    )


def _scalarize(elapsed_us: float, retained_b: int, written_b: int, ref_us: float, ref_b: float) -> float:
    lat_term = elapsed_us / max(ref_us, 1.0)
    mem_term = (retained_b + 0.25 * written_b) / max(ref_b, 1.0)
    return 0.72 * lat_term + 0.28 * mem_term


def _thompson_propose(
    rng: random.Random,
    space: Dict[str, List[int]],
    stats: Dict[Tuple[str, int], List[float]],
) -> Dict[str, int]:
    cfg: Dict[str, int] = {}
    for k, vals in space.items():
        best_v = vals[0]
        best_draw = float("inf")
        for v in vals:
            obs = stats[(k, v)]
            if len(obs) == 0:
                draw = rng.uniform(0.0, 0.5)
            else:
                mu = statistics.mean(obs)
                sd = statistics.stdev(obs) if len(obs) > 1 else 0.25
                draw = rng.gauss(mu, max(sd, 0.05) / (len(obs) ** 0.5))
            if draw < best_draw:
                best_draw = draw
                best_v = v
        cfg[k] = best_v
    return cfg


def _eval_dual_train(
    k: GnoV51NativeKernel,
    mode: str,
    cfg: Dict[str, int],
    n_sparse: int,
    n_hot: int,
    seed: int,
    ref_us: float,
    ref_b: float,
) -> Tuple[float, float, int, int, int]:
    r1 = k.run_scale_bench(mode=mode, workers=2, n_ops=n_sparse, regime=1, seed=seed, config=cfg)
    r2 = k.run_scale_bench(mode=mode, workers=2, n_ops=n_hot, regime=2, seed=seed + 7, config=cfg)
    tot_us = r1["elapsed_us"] + r2["elapsed_us"]
    tot_ret = r1["retained_bytes"] + r2["retained_bytes"]
    tot_wr = r1["written_bytes"] + r2["written_bytes"]
    tot_prom = r1["pages_promoted_exec"] + r1["pages_promoted_rec"] + r2["pages_promoted_exec"] + r2["pages_promoted_rec"]
    score = _scalarize(tot_us, tot_ret, tot_wr, ref_us, ref_b)
    return score, tot_us, tot_ret, tot_wr, tot_prom


def run_search_suite(k: GnoV51NativeKernel, seeds: List[int]) -> Tuple[Dict[str, Dict[int, Dict[str, int]]], List[Dict[str, Any]]]:
    best_by_method: Dict[str, Dict[int, Dict[str, int]]] = {
        "mo_mf_scale_thompson": {},
        "mo_mf_raw_thompson": {},
        "mo_thompson": {},
        "random": {},
    }
    rows: List[Dict[str, Any]] = []

    for seed in seeds:
        # Reference baseline on full train pair (23,040 sparse + 61,440 hot = 84,480 ops)
        ref_cfg = {"promote_thresh": 16, "skew_mult": 8, "rho_thresh_pct": 150,
                   "pre_promote_rec": 1, "headroom_pct": 120, "hash_fn": 0, "ipc_ring_bits": 8}
        r_ref1 = k.run_scale_bench("v51_scale_packed", 2, 23_040, 1, seed, ref_cfg)
        r_ref2 = k.run_scale_bench("v51_scale_packed", 2, 61_440, 2, seed + 7, ref_cfg)
        ref_full_us = r_ref1["elapsed_us"] + r_ref2["elapsed_us"]
        ref_full_b = float(r_ref1["retained_bytes"] + r_ref2["retained_bytes"] +
                           0.25 * (r_ref1["written_bytes"] + r_ref2["written_bytes"]))

        # 1. mo_mf_scale_thompson (3-stage successive halving with dual-regime Stage 0 + scale-invariant space)
        # Budget: Stage 0: 20*(7,680+7,680)=307k; Stage 1: 6*(15,360+15,360)=184k; Stage 2: 3*3*(23,040+61,440)=760k -> 1.25M ops
        rng = random.Random(seed * 101 + 1)
        stats: Dict[Tuple[str, int], List[float]] = {(key, v): [] for key, vals in SEARCH_SPACE_SCALE.items() for v in vals}
        stage0: List[Tuple[float, Dict[str, int]]] = []
        ev = 0
        for _ in range(20):
            cfg = _sample_cfg(rng, SEARCH_SPACE_SCALE) if ev < 8 else _thompson_propose(rng, SEARCH_SPACE_SCALE, stats)
            sc, us, ret, wr, prom = _eval_dual_train(k, "v51_scale_packed", cfg, 7_680, 7_680, seed, ref_full_us * 0.25, ref_full_b * 0.25)
            for key, val in cfg.items():
                stats[(key, val)].append(sc)
            stage0.append((sc, cfg))
            rows.append({"seed": seed, "method": "mo_mf_scale_thompson", "eval": ev, "stage": "s0_dual_15k",
                         **cfg, "elapsed_us": round(us, 3), "retained_bytes": ret, "written_bytes": wr,
                         "score": round(sc, 4), "pages_promoted": prom})
            ev += 1
        stage0.sort(key=lambda x: x[0])
        stage1: List[Tuple[float, Dict[str, int]]] = []
        for _, cfg in stage0[:6]:
            sc, us, ret, wr, prom = _eval_dual_train(k, "v51_scale_packed", cfg, 15_360, 15_360, seed, ref_full_us * 0.45, ref_full_b * 0.45)
            stage1.append((sc, cfg))
            rows.append({"seed": seed, "method": "mo_mf_scale_thompson", "eval": ev, "stage": "s1_dual_30k",
                         **cfg, "elapsed_us": round(us, 3), "retained_bytes": ret, "written_bytes": wr,
                         "score": round(sc, 4), "pages_promoted": prom})
            ev += 1
        stage1.sort(key=lambda x: x[0])
        best_sc, best_cfg = float("inf"), stage1[0][1]
        for _, cfg in stage1[:3]:
            scs = []
            for rep in range(3):
                sc, us, ret, wr, prom = _eval_dual_train(k, "v51_scale_packed", cfg, 23_040, 61_440, seed, ref_full_us, ref_full_b)
                scs.append(sc)
                rows.append({"seed": seed, "method": "mo_mf_scale_thompson", "eval": ev, "stage": f"s2_full_rep{rep}",
                             **cfg, "elapsed_us": round(us, 3), "retained_bytes": ret, "written_bytes": wr,
                             "score": round(sc, 4), "pages_promoted": prom})
                ev += 1
            med_sc = statistics.median(scs)
            if med_sc < best_sc:
                best_sc, best_cfg = med_sc, cfg
        best_by_method["mo_mf_scale_thompson"][seed] = best_cfg

        # 2. mo_mf_raw_thompson (v5.0-style raw-count control: skew_mult=0, single mixed regime at Stage 0)
        rng = random.Random(seed * 101 + 2)
        stats_raw: Dict[Tuple[str, int], List[float]] = {(key, v): [] for key, vals in SEARCH_SPACE_RAW.items() for v in vals}
        s0_raw: List[Tuple[float, Dict[str, int]]] = []
        ev = 0
        for _ in range(20):
            cfg = _sample_cfg(rng, SEARCH_SPACE_RAW) if ev < 8 else _thompson_propose(rng, SEARCH_SPACE_RAW, stats_raw)
            r = k.run_scale_bench("v51_scale_packed", 2, 15_360, 0, seed, cfg)
            sc = _scalarize(r["elapsed_us"], r["retained_bytes"], r["written_bytes"], ref_full_us * 0.25, ref_full_b * 0.25)
            for key, val in cfg.items():
                stats_raw[(key, val)].append(sc)
            s0_raw.append((sc, cfg))
            rows.append({"seed": seed, "method": "mo_mf_raw_thompson", "eval": ev, "stage": "s0_mixed_15k",
                         **cfg, "elapsed_us": round(r["elapsed_us"], 3), "retained_bytes": r["retained_bytes"],
                         "written_bytes": r["written_bytes"], "score": round(sc, 4),
                         "pages_promoted": r["pages_promoted_exec"] + r["pages_promoted_rec"]})
            ev += 1
        s0_raw.sort(key=lambda x: x[0])
        s1_raw: List[Tuple[float, Dict[str, int]]] = []
        for _, cfg in s0_raw[:6]:
            r = k.run_scale_bench("v51_scale_packed", 2, 30_720, 0, seed, cfg)
            sc = _scalarize(r["elapsed_us"], r["retained_bytes"], r["written_bytes"], ref_full_us * 0.45, ref_full_b * 0.45)
            s1_raw.append((sc, cfg))
            rows.append({"seed": seed, "method": "mo_mf_raw_thompson", "eval": ev, "stage": "s1_mixed_30k",
                         **cfg, "elapsed_us": round(r["elapsed_us"], 3), "retained_bytes": r["retained_bytes"],
                         "written_bytes": r["written_bytes"], "score": round(sc, 4),
                         "pages_promoted": r["pages_promoted_exec"] + r["pages_promoted_rec"]})
            ev += 1
        s1_raw.sort(key=lambda x: x[0])
        best_sc, best_cfg = float("inf"), s1_raw[0][1]
        for _, cfg in s1_raw[:3]:
            scs = []
            for rep in range(3):
                sc, us, ret, wr, prom = _eval_dual_train(k, "v51_scale_packed", cfg, 23_040, 61_440, seed, ref_full_us, ref_full_b)
                scs.append(sc)
                rows.append({"seed": seed, "method": "mo_mf_raw_thompson", "eval": ev, "stage": f"s2_full_rep{rep}",
                             **cfg, "elapsed_us": round(us, 3), "retained_bytes": ret, "written_bytes": wr,
                             "score": round(sc, 4), "pages_promoted": prom})
                ev += 1
            med_sc = statistics.median(scs)
            if med_sc < best_sc:
                best_sc, best_cfg = med_sc, cfg
        best_by_method["mo_mf_raw_thompson"][seed] = best_cfg

        # 3. mo_thompson (full-fidelity 16 evals * 84,480 = 1.35M ops)
        rng = random.Random(seed * 101 + 3)
        stats_th: Dict[Tuple[str, int], List[float]] = {(key, v): [] for key, vals in SEARCH_SPACE_SCALE.items() for v in vals}
        best_sc, best_cfg = float("inf"), ref_cfg
        for ev in range(16):
            cfg = _sample_cfg(rng, SEARCH_SPACE_SCALE) if ev < 6 else _thompson_propose(rng, SEARCH_SPACE_SCALE, stats_th)
            sc, us, ret, wr, prom = _eval_dual_train(k, "v51_scale_packed", cfg, 23_040, 61_440, seed, ref_full_us, ref_full_b)
            for key, val in cfg.items():
                stats_th[(key, val)].append(sc)
            if sc < best_sc:
                best_sc, best_cfg = sc, cfg
            rows.append({"seed": seed, "method": "mo_thompson", "eval": ev, "stage": "full",
                         **cfg, "elapsed_us": round(us, 3), "retained_bytes": ret, "written_bytes": wr,
                         "score": round(sc, 4), "pages_promoted": prom})
        best_by_method["mo_thompson"][seed] = best_cfg

        # 4. random (full-fidelity 16 evals * 84,480 = 1.35M ops)
        rng = random.Random(seed * 101 + 4)
        best_sc, best_cfg = float("inf"), ref_cfg
        for ev in range(16):
            cfg = _sample_cfg(rng, SEARCH_SPACE_SCALE)
            sc, us, ret, wr, prom = _eval_dual_train(k, "v51_scale_packed", cfg, 23_040, 61_440, seed, ref_full_us, ref_full_b)
            if sc < best_sc:
                best_sc, best_cfg = sc, cfg
            rows.append({"seed": seed, "method": "random", "eval": ev, "stage": "full",
                         **cfg, "elapsed_us": round(us, 3), "retained_bytes": ret, "written_bytes": wr,
                         "score": round(sc, 4), "pages_promoted": prom})
        best_by_method["random"][seed] = best_cfg

    return best_by_method, rows


def run_v51_experiment() -> None:
    t_start = time.time()
    cuda_path = os.path.join(OUT_DIR, "gno_v51_scale_megakernel.cu")
    cuda_sha = emit_v51_cuda_megakernel(cuda_path)

    k = GnoV51NativeKernel()
    seeds = [2101, 2102]
    best_by_method, search_rows = run_search_suite(k, seeds)

    search_csv = os.path.join(OUT_DIR, "search-v51.csv")
    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    holdouts = [
        ("massive_sparse_ipc_8ckpt", 1, 184_320),
        ("hot_overwrite_ipc_8ckpt", 2, 184_320),
        ("mixed_skew_ipc_8ckpt", 0, 184_320),
    ]
    repeats = 7  # 2 seeds * 7 repeats = 14 samples/candidate per holdout

    meas_rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0

    for hname, reg, n_ops in holdouts:
        for seed in seeds:
            oracle = eval_scale_python_oracle(n_ops=n_ops, regime=reg, seed=seed)
            cands = [
                ("posix_pipe_criu", "posix_pipe_criu", 1, {"promote_thresh": 32, "skew_mult": 0}),
                ("v50_arena_raw", "v50_arena_raw", 2, {"promote_thresh": 32, "skew_mult": 0, "rho_thresh_pct": 150, "pre_promote_rec": 1}),
                ("v51_scale_p16_sk8", "v51_scale_packed", 2, {"promote_thresh": 16, "skew_mult": 8, "rho_thresh_pct": 150, "pre_promote_rec": 1}),
                ("search_mo_mf_scale_thompson", "v51_scale_packed", 2, best_by_method["mo_mf_scale_thompson"][seed]),
                ("search_mo_mf_raw_thompson", "v51_scale_packed", 2, best_by_method["mo_mf_raw_thompson"][seed]),
                ("search_mo_thompson", "v51_scale_packed", 2, best_by_method["mo_thompson"][seed]),
                ("search_random", "v51_scale_packed", 2, best_by_method["random"][seed]),
            ]
            # Warmup once per candidate
            for _, mode, workers, cfg in cands:
                k.run_scale_bench(mode=mode, workers=workers, n_ops=n_ops, regime=reg, seed=seed, config=cfg)

            for rep in range(repeats):
                # Interleave candidates to cancel CPU clock drift across candidates
                for cname, mode, workers, cfg in cands:
                    r = k.run_scale_bench(mode=mode, workers=workers, n_ops=n_ops, regime=reg, seed=seed, config=cfg)
                    if (
                        r["read_xor_64"] != oracle["read_xor_64"]
                        or r["ipc_xor_64"] != oracle["ipc_xor_64"]
                        or r["recovered_xor_64"] != oracle["recovered_xor_64"]
                    ):
                        oracle_mismatches += 1
                    meas_rows.append({
                        "seed": seed,
                        "regime": hname,
                        "repeat": rep,
                        "candidate": cname,
                        "workers": r["workers_used"],
                        "n_ops": r["n_ops"],
                        "elapsed_us": round(r["elapsed_us"], 3),
                        "ipc_us": round(r["ipc_us"], 3),
                        "ckpt_us": round(r["ckpt_us"], 3),
                        "recover_us": round(r["recover_us"], 3),
                        "m_ops_per_sec": round(r["m_ops_per_sec"], 3),
                        "retained_bytes": r["retained_bytes"],
                        "written_bytes": r["written_bytes"],
                        "pages_promoted_exec": r["pages_promoted_exec"],
                        "pages_promoted_rec": r["pages_promoted_rec"],
                        "exec_p1_alloc_calls": r["exec_p1_alloc_calls"],
                        "recovery_alloc_calls": r["recovery_alloc_calls"],
                        "rec_pass0_skips": r["rec_pass0_skips"],
                        "compactions": r["compactions"],
                        "exec_rehashes": r["exec_rehashes"],
                        "recovery_rehashes": r["recovery_rehashes"],
                        "read_xor_hex": hex(r["read_xor_64"]),
                        "ipc_xor_hex": hex(r["ipc_xor_64"]),
                        "recovered_xor_hex": hex(r["recovered_xor_64"]),
                    })

    k.close()

    meas_csv = os.path.join(OUT_DIR, "measurements-v51.csv")
    with open(meas_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    def _sha12(path: str) -> str:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:12]

    print(f"=== GNO-SCALE v5.1 Experiment Complete ({time.time() - t_start:.1f}s) ===")
    print(f"Host: {platform.processor() or platform.machine()} | physical_gpu_ready=false")
    print(f"Oracle mismatches: {oracle_mismatches} / {len(meas_rows)}")
    print(f"SHA-256: measurements-v51.csv={_sha12(meas_csv)} ({len(meas_rows)} rows), "
          f"search-v51.csv={_sha12(search_csv)} ({len(search_rows)} rows), "
          f"gno_v51_scale_megakernel.cu={cuda_sha}")
    print("\nSelected configs per search method:")
    for m, by_s in best_by_method.items():
        print(f"  {m:22s}: " + " | ".join(f"s{s}={by_s[s]}" for s in seeds))

    for hname, _, _ in holdouts:
        print(f"\n--- Holdout: {hname} (14 samples/cand) ---")
        sub = [r for r in meas_rows if r["regime"] == hname]
        posix_p50 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
        for cname in [
            "posix_pipe_criu", "v50_arena_raw", "v51_scale_p16_sk8",
            "search_mo_mf_scale_thompson", "search_mo_mf_raw_thompson",
            "search_mo_thompson", "search_random",
        ]:
            cr = [r for r in sub if r["candidate"] == cname]
            els = sorted(r["elapsed_us"] for r in cr)
            p50 = statistics.median(els)
            p95 = els[int(0.95 * (len(els) - 1))]
            p99 = els[-1]
            rec = statistics.median(r["recover_us"] for r in cr)
            ipc = statistics.median(r["ipc_us"] for r in cr)
            ret = int(statistics.median(r["retained_bytes"] for r in cr))
            prom_ex = int(statistics.median(r["pages_promoted_exec"] for r in cr))
            prom_rc = int(statistics.median(r["pages_promoted_rec"] for r in cr))
            p1_al = int(statistics.median(r["exec_p1_alloc_calls"] for r in cr))
            rc_al = int(statistics.median(r["recovery_alloc_calls"] for r in cr))
            skips = int(statistics.median(r["rec_pass0_skips"] for r in cr))
            print(f"  {cname:28s} P50={p50:9.2f}us ({posix_p50/p50:5.2f}x) P95={p95:8.1f} P99={p99:8.1f} "
                  f"ipc={ipc:6.1f} rec={rec:6.1f} ret={ret:8d}B prom={prom_ex:3d}/{prom_rc:3d} "
                  f"p1al={p1_al:3d} rcal={rc_al:2d} skip={skips:2d}")


if __name__ == "__main__":
    run_v51_experiment()
