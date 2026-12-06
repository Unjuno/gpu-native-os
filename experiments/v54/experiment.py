"""GPU-Native OS v5.4 (`GNO-SECTOR`) Experiment Runner.

Evaluates:
  - H1 (Execution-Phase & Reset Optimization): Inline-epoch PackedKV + O(1) slot-direct undo +
        `dense_cnt == 0` L1D guard + adaptive sparse-list reset (`v54_line128_inline`) vs unmodified
        v5.3 (`v53_cline_baseline`) across 3 unseen 184,320-op holdouts.
  - H2 (64B L2-Sector Dirty Bitmap): 64B (8-word) sector bitmap (`v54_sector64_lf55`, `filter_gran = 2`)
        vs 128B line bitmap (`v54_line128_inline`, `filter_gran = 1`) and unmodified v5.3 across sparse,
        hot-overwrite, and mixed-skew regimes.
  - H3 (Expanded Structural Search Space): Tests whether adding high-variance structural knobs
        (`filter_gran` in {0, 1, 2} x `load_factor_pct` in {40, 55, 70}) allows 2-stage multi-fidelity
        UCB successive halving (`mo_mf_ucb_halving`) to outperform single-fidelity `mo_thompson` and
        `random` under matched wall-clock search budget.

Saves raw CSV artifacts (`search-v54.csv`, `measurements-v54.csv`) and SM70+ CUDA kernel
(`gno_v54_sector_megakernel.cu`). All timings are CPU host emulation (`physical_gpu_ready = false`).
"""
import csv
import hashlib
import math
import os
import platform
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

from experiments.v53.runtime import GnoV53NativeKernel
from experiments.v54.runtime import (
    GnoV54NativeKernel,
    emit_v54_cuda_megakernel,
    eval_sector_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SEARCH_SPACE_STRUCTURAL = {
    "filter_gran": [0, 1, 2],          # 0=4KiB page, 1=128B line, 2=64B sector
    "load_factor_pct": [40, 55, 70],   # hash table load factor %
    "promote_thresh": [8, 16, 32, 64],
    "skew_mult": [8, 12, 16, 24],
    "rho_thresh_pct": [125, 150, 200],
    "pre_promote_rec": [0, 1],
    "headroom_pct": [105, 120, 140],
    "hash_fn": [0, 1, 2],
    "ipc_ring_bits": [6, 8, 10],
}


def _sample_cfg(rng: random.Random, space: Dict[str, List[int]]) -> Dict[str, int]:
    return {k: rng.choice(v) for k, v in space.items()}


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


def _ucb_propose(
    rng: random.Random,
    space: Dict[str, List[int]],
    stats: Dict[Tuple[str, int], List[float]],
    total_trials: int,
) -> Dict[str, int]:
    cfg: Dict[str, int] = {}
    log_t = math.log(max(total_trials, 2))
    for k, vals in space.items():
        best_v = vals[0]
        best_lcb = float("inf")
        for v in vals:
            obs = stats[(k, v)]
            if len(obs) == 0:
                lcb = rng.uniform(-1.0, -0.5)
            else:
                mu = statistics.mean(obs)
                bonus = 0.15 * math.sqrt(log_t / len(obs))
                lcb = mu - bonus + rng.uniform(0.0, 0.005)
            if lcb < best_lcb:
                best_lcb = lcb
                best_v = v
        cfg[k] = best_v
    return cfg


def _eval_triad(
    k: GnoV54NativeKernel,
    cfg: Dict[str, int],
    n_sp: int,
    n_hot: int,
    n_mix: int,
    seed: int,
    refs: Tuple[float, float, float, float],
) -> Tuple[float, float, int, int, int]:
    ref_sp, ref_hot, ref_mix, ref_b = refs
    r1 = k.run_sector_bench("v54_sector_fast", 2, n_sp, 1, seed, cfg)
    r2 = k.run_sector_bench("v54_sector_fast", 2, n_hot, 2, seed + 7, cfg)
    r3 = k.run_sector_bench("v54_sector_fast", 2, n_mix, 0, seed + 13, cfg)
    norm_sp = r1["elapsed_us"] / max(ref_sp, 1.0)
    norm_hot = r2["elapsed_us"] / max(ref_hot, 1.0)
    norm_mix = r3["elapsed_us"] / max(ref_mix, 1.0)
    avg_lat = (norm_sp + norm_hot + norm_mix) / 3.0
    worst_lat = max(norm_sp, norm_hot, norm_mix)
    tot_ret = r1["retained_bytes"] + r2["retained_bytes"] + r3["retained_bytes"]
    tot_wr = r1["written_bytes"] + r2["written_bytes"] + r3["written_bytes"]
    mem_term = (tot_ret + 0.25 * tot_wr) / max(ref_b, 1.0)
    score = 0.45 * avg_lat + 0.30 * worst_lat + 0.25 * mem_term
    tot_us = r1["elapsed_us"] + r2["elapsed_us"] + r3["elapsed_us"]
    tot_prom = (
        r1["pages_promoted_exec"] + r1["pages_promoted_rec"]
        + r2["pages_promoted_exec"] + r2["pages_promoted_rec"]
        + r3["pages_promoted_exec"] + r3["pages_promoted_rec"]
    )
    return score, tot_us, tot_ret, tot_wr, tot_prom


def run_search_suite(k: GnoV54NativeKernel, seeds: List[int]) -> Tuple[Dict[str, Dict[int, Dict[str, int]]], List[Dict[str, Any]]]:
    best_by_method: Dict[str, Dict[int, Dict[str, int]]] = {
        "mo_mf_ucb_halving": {},
        "mo_thompson": {},
        "random": {},
    }
    rows: List[Dict[str, Any]] = []

    for seed in seeds:
        ref_cfg = {
            "filter_gran": 2, "load_factor_pct": 55, "promote_thresh": 16,
            "skew_mult": 12, "rho_thresh_pct": 150, "pre_promote_rec": 1,
            "headroom_pct": 120, "hash_fn": 0, "ipc_ring_bits": 8,
        }

        def _get_refs(n_sp: int, n_hot: int, n_mix: int) -> Tuple[float, float, float, float]:
            a = k.run_sector_bench("v54_sector_fast", 2, n_sp, 1, seed, ref_cfg)
            b = k.run_sector_bench("v54_sector_fast", 2, n_hot, 2, seed + 7, ref_cfg)
            c = k.run_sector_bench("v54_sector_fast", 2, n_mix, 0, seed + 13, ref_cfg)
            rb = float(a["retained_bytes"] + b["retained_bytes"] + c["retained_bytes"]
                       + 0.25 * (a["written_bytes"] + b["written_bytes"] + c["written_bytes"]))
            return a["elapsed_us"], b["elapsed_us"], c["elapsed_us"], rb

        refs_s0 = _get_refs(7_680, 7_680, 7_680)          # 23,040 ops (higher fidelity Stage-0 than v5.3's 11.5k)
        refs_full = _get_refs(19_200, 23_040, 19_200)     # 61,440 ops

        # 1. mo_mf_ucb_halving: 18 * 23k + 4 * 2 * 61.4k = 906k ops (matched to 16 * 61.4k = 983k ops)
        rng = random.Random(seed * 113 + 1)
        stats: Dict[Tuple[str, int], List[float]] = {(key, v): [] for key, vals in SEARCH_SPACE_STRUCTURAL.items() for v in vals}
        stage0: List[Tuple[float, Dict[str, int]]] = []
        ev = 0
        for _ in range(18):
            cfg = _sample_cfg(rng, SEARCH_SPACE_STRUCTURAL) if ev < 6 else _ucb_propose(rng, SEARCH_SPACE_STRUCTURAL, stats, ev + 1)
            sc, us, ret, wr, prom = _eval_triad(k, cfg, 7_680, 7_680, 7_680, seed, refs_s0)
            for key, val in cfg.items():
                stats[(key, val)].append(sc)
            stage0.append((sc, cfg))
            rows.append({"seed": seed, "method": "mo_mf_ucb_halving", "eval": ev, "stage": "s0_tri_23k",
                         **cfg, "elapsed_us": round(us, 3), "retained_bytes": ret, "written_bytes": wr,
                         "score": round(sc, 4), "pages_promoted": prom})
            ev += 1
        stage0.sort(key=lambda x: x[0])
        best_sc, best_cfg = float("inf"), stage0[0][1]
        for _, cfg in stage0[:4]:
            scs = []
            for rep in range(2):
                sc, us, ret, wr, prom = _eval_triad(k, cfg, 19_200, 23_040, 19_200, seed, refs_full)
                scs.append(sc)
                rows.append({"seed": seed, "method": "mo_mf_ucb_halving", "eval": ev, "stage": f"s1_full_rep{rep}",
                             **cfg, "elapsed_us": round(us, 3), "retained_bytes": ret, "written_bytes": wr,
                             "score": round(sc, 4), "pages_promoted": prom})
                ev += 1
            med_sc = statistics.median(scs)
            if med_sc < best_sc:
                best_sc, best_cfg = med_sc, cfg
        best_by_method["mo_mf_ucb_halving"][seed] = best_cfg

        # 2. mo_thompson (single-fidelity 16 * 61.4k = 983k ops)
        rng = random.Random(seed * 113 + 2)
        stats_th: Dict[Tuple[str, int], List[float]] = {(key, v): [] for key, vals in SEARCH_SPACE_STRUCTURAL.items() for v in vals}
        best_sc, best_cfg = float("inf"), ref_cfg
        for ev in range(16):
            cfg = _sample_cfg(rng, SEARCH_SPACE_STRUCTURAL) if ev < 6 else _thompson_propose(rng, SEARCH_SPACE_STRUCTURAL, stats_th)
            sc, us, ret, wr, prom = _eval_triad(k, cfg, 19_200, 23_040, 19_200, seed, refs_full)
            for key, val in cfg.items():
                stats_th[(key, val)].append(sc)
            if sc < best_sc:
                best_sc, best_cfg = sc, cfg
            rows.append({"seed": seed, "method": "mo_thompson", "eval": ev, "stage": "full",
                         **cfg, "elapsed_us": round(us, 3), "retained_bytes": ret, "written_bytes": wr,
                         "score": round(sc, 4), "pages_promoted": prom})
        best_by_method["mo_thompson"][seed] = best_cfg

        # 3. random (single-fidelity 16 * 61.4k = 983k ops)
        rng = random.Random(seed * 113 + 3)
        best_sc, best_cfg = float("inf"), ref_cfg
        for ev in range(16):
            cfg = _sample_cfg(rng, SEARCH_SPACE_STRUCTURAL)
            sc, us, ret, wr, prom = _eval_triad(k, cfg, 19_200, 23_040, 19_200, seed, refs_full)
            if sc < best_sc:
                best_sc, best_cfg = sc, cfg
            rows.append({"seed": seed, "method": "random", "eval": ev, "stage": "full",
                         **cfg, "elapsed_us": round(us, 3), "retained_bytes": ret, "written_bytes": wr,
                         "score": round(sc, 4), "pages_promoted": prom})
        best_by_method["random"][seed] = best_cfg

    return best_by_method, rows


def run_v54_experiment() -> None:
    t_start = time.time()
    cuda_path = os.path.join(OUT_DIR, "gno_v54_sector_megakernel.cu")
    cuda_sha = emit_v54_cuda_megakernel(cuda_path)

    k54 = GnoV54NativeKernel()
    k53 = GnoV53NativeKernel()
    seeds = [2401, 2402]
    best_by_method, search_rows = run_search_suite(k54, seeds)

    search_csv = os.path.join(OUT_DIR, "search-v54.csv")
    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    holdouts = [
        ("massive_sparse_ipc_8ckpt", 1, 184_320),
        ("hot_overwrite_ipc_8ckpt", 2, 184_320),
        ("mixed_skew_ipc_8ckpt", 0, 184_320),
    ]
    repeats = 7  # 2 seeds * 7 interleaved repeats = 14 samples/cand = 294 holdout runs

    meas_rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0

    for hname, reg, n_ops in holdouts:
        for seed in seeds:
            oracle = eval_sector_python_oracle(n_ops=n_ops, regime=reg, seed=seed)
            cands = [
                ("posix_pipe_criu", "v54", "posix_pipe_criu", 1, {"promote_thresh": 32, "skew_mult": 0}),
                ("v53_cline_baseline", "v53", "v53_cline_fast", 2, {"promote_thresh": 16, "skew_mult": 12, "rho_thresh_pct": 150, "pre_promote_rec": 1}),
                ("v54_line128_inline", "v54", "v54_line128_ablation", 2, {"filter_gran": 1, "load_factor_pct": 55, "promote_thresh": 16, "skew_mult": 12, "rho_thresh_pct": 150, "pre_promote_rec": 1}),
                ("v54_sector64_lf55", "v54", "v54_sector_fast", 2, {"filter_gran": 2, "load_factor_pct": 55, "promote_thresh": 16, "skew_mult": 12, "rho_thresh_pct": 150, "pre_promote_rec": 1}),
                ("search_mo_mf_ucb_halving", "v54", "v54_sector_fast", 2, best_by_method["mo_mf_ucb_halving"][seed]),
                ("search_mo_thompson", "v54", "v54_sector_fast", 2, best_by_method["mo_thompson"][seed]),
                ("search_random", "v54", "v54_sector_fast", 2, best_by_method["random"][seed]),
            ]
            # Warmup each candidate once
            for _, engine, mode, workers, cfg in cands:
                if engine == "v53":
                    k53.run_cline_bench(mode=mode, workers=workers, n_ops=n_ops, regime=reg, seed=seed, config=cfg)
                else:
                    k54.run_sector_bench(mode=mode, workers=workers, n_ops=n_ops, regime=reg, seed=seed, config=cfg)

            for rep in range(repeats):
                for cname, engine, mode, workers, cfg in cands:
                    if engine == "v53":
                        r = k53.run_cline_bench(mode=mode, workers=workers, n_ops=n_ops, regime=reg, seed=seed, config=cfg)
                        exec_us = max(0.0, r["elapsed_us"] - r["recover_us"] - r["ipc_us"] - r["ckpt_us"])
                        ipc_skips = r["cline_ipc_chunks_skipped"]
                        rec_skips = r["cline_rec_probes_skipped"]
                        slot_undos = 0
                        sparse_resets = 0
                    else:
                        r = k54.run_sector_bench(mode=mode, workers=workers, n_ops=n_ops, regime=reg, seed=seed, config=cfg)
                        exec_us = r["exec_us"]
                        ipc_skips = r["filter_ipc_chunks_skipped"]
                        rec_skips = r["filter_rec_probes_skipped"]
                        slot_undos = r["slot_direct_undos"]
                        sparse_resets = r["sparse_resets"]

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
                        "exec_us": round(exec_us, 3),
                        "ipc_us": round(r["ipc_us"], 3),
                        "ckpt_us": round(r["ckpt_us"], 3),
                        "recover_us": round(r["recover_us"], 3),
                        "m_ops_per_sec": round(r["m_ops_per_sec"], 3),
                        "retained_bytes": r["retained_bytes"],
                        "written_bytes": r["written_bytes"],
                        "pages_promoted_exec": r["pages_promoted_exec"],
                        "pages_promoted_rec": r["pages_promoted_rec"],
                        "filter_ipc_chunks_skipped": ipc_skips,
                        "filter_rec_probes_skipped": rec_skips,
                        "slot_direct_undos": slot_undos,
                        "sparse_resets": sparse_resets,
                        "rec_pass0_skips": r["rec_pass0_skips"],
                        "compactions": r["compactions"],
                        "read_xor_hex": hex(r["read_xor_64"]),
                        "ipc_xor_hex": hex(r["ipc_xor_64"]),
                        "recovered_xor_hex": hex(r["recovered_xor_64"]),
                    })

    k53.close()
    k54.close()

    meas_csv = os.path.join(OUT_DIR, "measurements-v54.csv")
    with open(meas_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    def _sha12(path: str) -> str:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:12]

    print(f"=== GNO-SECTOR v5.4 Experiment Complete ({time.time() - t_start:.1f}s) ===")
    print(f"Host: {platform.processor() or platform.machine()} | physical_gpu_ready=false")
    print(f"Oracle mismatches: {oracle_mismatches} / {len(meas_rows)}")
    print(f"SHA-256: measurements-v54.csv={_sha12(meas_csv)} ({len(meas_rows)} rows), "
          f"search-v54.csv={_sha12(search_csv)} ({len(search_rows)} rows), "
          f"gno_v54_sector_megakernel.cu={cuda_sha}")

    by_m: Dict[str, float] = {}
    cnt_m: Dict[str, int] = {}
    for sr in search_rows:
        by_m[sr["method"]] = by_m.get(sr["method"], 0.0) + sr["elapsed_us"] / 1000.0
        cnt_m[sr["method"]] = cnt_m.get(sr["method"], 0) + 1
    print("\nCumulative search eval time (2 seeds):")
    for m in sorted(by_m):
        print(f"  {m:24s}: {cnt_m[m]:2d} evals, {by_m[m]:6.1f} ms | best(2401)={best_by_method[m][2401]} | best(2402)={best_by_method[m][2402]}")

    for hname, _, _ in holdouts:
        print(f"\n--- Holdout: {hname} (14 samples/cand) ---")
        sub = [r for r in meas_rows if r["regime"] == hname]
        posix_p50 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
        v53_p50 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v53_cline_baseline")
        for cname in [
            "posix_pipe_criu", "v53_cline_baseline", "v54_line128_inline",
            "v54_sector64_lf55", "search_mo_mf_ucb_halving",
            "search_mo_thompson", "search_random",
        ]:
            cr = [r for r in sub if r["candidate"] == cname]
            els = sorted(r["elapsed_us"] for r in cr)
            p50 = statistics.median(els)
            ex = statistics.median(r["exec_us"] for r in cr)
            ipc = statistics.median(r["ipc_us"] for r in cr)
            ckpt = statistics.median(r["ckpt_us"] for r in cr)
            rec = statistics.median(r["recover_us"] for r in cr)
            isk = int(statistics.median(r["filter_ipc_chunks_skipped"] for r in cr))
            rsk = int(statistics.median(r["filter_rec_probes_skipped"] for r in cr))
            sres = int(statistics.median(r["sparse_resets"] for r in cr))
            print(f"  {cname:26s} P50={p50:9.2f}us ({posix_p50/p50:5.2f}x POSIX, {v53_p50/p50:4.2f}x v53) "
                  f"exec={ex:6.1f} ipc={ipc:6.1f} ckpt={ckpt:5.1f} rec={rec:6.1f} isk={isk:5d} rsk={rsk:6d} sres={sres:2d}")


if __name__ == "__main__":
    run_v54_experiment()
