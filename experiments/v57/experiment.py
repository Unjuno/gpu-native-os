"""GPU-Native OS v5.7 (`GNO-FUSE`) Full Experiment & Ablation Suite.

Compares POSIX baseline, unmodified v5.4 (`GNO-SECTOR`), unmodified v5.5 (`v55_unified_pf0`),
unmodified v5.6 (`v56_simd4_lf70`), and v5.7 (`v57_fuse_lin_lf70`, `v57_fuse_quad_lf70`,
`v57_fuse_quad_lf80`) plus equal-budget 18-run policy search (`mo_thompson_1x`,
`mo_thompson_2stage`, `random_1x`) across 3 unseen large-scale holdout regimes
(`N = 184,320`, `E = 8` checkpoints, 14 interleaved samples per candidate).
"""
import csv
import hashlib
import os
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

from experiments.v54.runtime import GnoV54NativeKernel
from experiments.v55.runtime import GnoV55NativeKernel
from experiments.v56.runtime import GnoV56NativeKernel
from experiments.v57.runtime import (
    GnoV57NativeKernel,
    emit_v57_cuda_megakernel,
    eval_fuse_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SEARCH_SPACE: Dict[str, List[int]] = {
    "load_factor_pct": [55, 70, 80],
    "probe_step_mode": [0, 1],
    "filter_gran": [1, 2],
    "promote_thresh": [8, 16, 32, 64],
    "skew_mult": [8, 12, 16, 24],
    "rho_thresh_pct": [125, 150, 200],
    "pre_promote_rec": [0, 1],
    "headroom_pct": [105, 120, 140],
    "hash_fn": [0, 1, 2],
    "ipc_ring_bits": [6, 8, 10],
}

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    return {k: rng.choice(v) for k, v in SEARCH_SPACE.items()}


def _thompson_cfg(rng: random.Random, param_scores: Dict[str, Dict[int, List[float]]]) -> Dict[str, int]:
    cfg: Dict[str, int] = {}
    for p, vals in SEARCH_SPACE.items():
        best_v = vals[0]
        best_draw = float("inf")
        for v in vals:
            obs = param_scores[p][v]
            if not obs:
                draw = rng.gauss(0.95, 0.25)
            else:
                mu = sum(obs) / len(obs)
                sd = 0.12 / (len(obs) ** 0.5)
                draw = rng.gauss(mu, sd)
            if draw < best_draw:
                best_draw = draw
                best_v = v
        cfg[p] = best_v
    return cfg


def _score_cfg(
    k: GnoV57NativeKernel, cfg: Dict[str, int], seed: int, repeats: int = 1
) -> Tuple[float, Dict[str, Any]]:
    # Train on mixed_skew at N=46,080 (separate from holdout N=184,320 and separate seed offset)
    train_seed = seed + 100
    runs = [
        k.run_fuse_bench(
            mode="v57_fuse_simd4", workers=2, n_ops=46_080, regime=0, seed=train_seed, config=cfg
        )
        for _ in range(repeats)
    ]
    med_el = statistics.median(r["elapsed_us"] for r in runs)
    rep = min(runs, key=lambda r: abs(r["elapsed_us"] - med_el))
    # Multi-objective scalarization: latency (70%) + write volume (30%)
    score = 0.70 * (med_el / 4000.0) + 0.30 * (rep["written_bytes"] / 400_000.0)
    rep_out = dict(rep)
    rep_out["elapsed_us"] = med_el
    return score, rep_out


def _make_search_row(
    seed: int, method: str, ev: int, stage: str, reps: int, cfg: Dict[str, int], rep: Dict[str, Any], sc: float
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "method": method,
        "eval": ev,
        "stage": stage,
        "repeats": reps,
        "load_factor_pct": cfg["load_factor_pct"],
        "probe_step_mode": cfg["probe_step_mode"],
        "filter_gran": cfg["filter_gran"],
        "promote_thresh": cfg["promote_thresh"],
        "skew_mult": cfg["skew_mult"],
        "rho_thresh_pct": cfg["rho_thresh_pct"],
        "pre_promote_rec": cfg["pre_promote_rec"],
        "headroom_pct": cfg["headroom_pct"],
        "hash_fn": cfg["hash_fn"],
        "ipc_ring_bits": cfg["ipc_ring_bits"],
        "elapsed_us": round(rep["elapsed_us"], 3),
        "retained_bytes": rep["retained_bytes"],
        "written_bytes": rep["written_bytes"],
        "bucket_overflows": rep["bucket_overflows"],
        "score": round(sc, 4),
    }


def run_policy_search(
    k: GnoV57NativeKernel, seeds: List[int], budget_runs: int = 18
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float]]:
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    wall_ms: Dict[str, float] = {
        "mo_thompson_1x": 0.0,
        "mo_thompson_2stage": 0.0,
        "random_1x": 0.0,
    }

    for seed in seeds:
        for method in ("mo_thompson_1x", "mo_thompson_2stage", "random_1x"):
            rng = random.Random(seed * 101 + sum(ord(c) for c in method))
            t0 = time.perf_counter()
            param_scores: Dict[str, Dict[int, List[float]]] = {
                p: {v: [] for v in vals} for p, vals in SEARCH_SPACE.items()
            }

            if method in ("mo_thompson_1x", "random_1x"):
                best_score = float("inf")
                best_cfg = _sample_random_cfg(rng)
                for ev in range(budget_runs):
                    if method == "random_1x" or ev < 3:
                        cfg = _sample_random_cfg(rng)
                    else:
                        cfg = _thompson_cfg(rng, param_scores)
                    sc, rep = _score_cfg(k, cfg, seed=seed, repeats=1)
                    for p, v in cfg.items():
                        param_scores[p][v].append(sc)
                    if sc < best_score:
                        best_score = sc
                        best_cfg = dict(cfg)
                    rows.append(_make_search_row(seed, method, ev, "explore", 1, cfg, rep, sc))
            else:
                # Two-stage bandit: 12 unique 1x explorations + top-3 verified with 2 extra repeats (total = 18 runs)
                stage1_evals = budget_runs - 6
                candidates: List[Tuple[float, Dict[str, int], float, Dict[str, Any]]] = []
                for ev in range(stage1_evals):
                    cfg = _sample_random_cfg(rng) if ev < 3 else _thompson_cfg(rng, param_scores)
                    sc, rep = _score_cfg(k, cfg, seed=seed, repeats=1)
                    for p, v in cfg.items():
                        param_scores[p][v].append(sc)
                    candidates.append((sc, dict(cfg), rep["elapsed_us"], rep))
                    rows.append(_make_search_row(seed, method, ev, "stage1_1x", 1, cfg, rep, sc))

                candidates.sort(key=lambda x: x[0])
                top3 = candidates[:3]
                best_score = float("inf")
                best_cfg = top3[0][1]
                for idx, (sc1, cfg, el1, rep1) in enumerate(top3):
                    # 2 additional repeats -> combine with stage1 run for median-of-3
                    sc2, rep2 = _score_cfg(k, cfg, seed=seed, repeats=2)
                    med_el = statistics.median([el1, rep2["elapsed_us"], rep2["elapsed_us"]])
                    comb_sc = 0.70 * (med_el / 4000.0) + 0.30 * (rep2["written_bytes"] / 400_000.0)
                    rep_comb = dict(rep2)
                    rep_comb["elapsed_us"] = med_el
                    if comb_sc < best_score:
                        best_score = comb_sc
                        best_cfg = dict(cfg)
                    rows.append(
                        _make_search_row(
                            seed, method, stage1_evals + idx, "stage2_verify2x", 2, cfg, rep_comb, comb_sc
                        )
                    )

            wall_ms[method] += (time.perf_counter() - t0) * 1000.0
            winners[(seed, method)] = best_cfg

    return winners, rows, wall_ms


def run_experiment() -> None:
    t_start = time.perf_counter()
    k54 = GnoV54NativeKernel()
    k55 = GnoV55NativeKernel()
    k56 = GnoV56NativeKernel()
    k57 = GnoV57NativeKernel()
    try:
        seeds = [2701, 2702]
        repeats = 7
        n_ops = 184_320

        # Warm up persistent thread pools across all 4 engines
        k54.run_sector_bench(mode="v54_sector_fast", workers=2, n_ops=9_600, regime=1, seed=2701)
        k55.run_batch_bench(mode="v55_unified_batch", workers=2, n_ops=9_600, regime=1, seed=2701, config={"pf_dist": 0})
        k56.run_simd4_bench(mode="v56_simd4_bucket", workers=2, n_ops=9_600, regime=1, seed=2701)
        k57.run_fuse_bench(mode="v57_fuse_simd4", workers=2, n_ops=9_600, regime=1, seed=2701)

        winners, search_rows, wall_ms = run_policy_search(k57, seeds=seeds, budget_runs=18)

        search_csv = os.path.join(OUT_DIR, "search-v57.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        base_cfg_v54 = {
            "rho_thresh_pct": 150, "promote_thresh": 16, "skew_mult": 12,
            "pre_promote_rec": 1, "headroom_pct": 120, "hash_fn": 0,
            "ipc_ring_bits": 8, "filter_gran": 2, "load_factor_pct": 55,
        }
        base_cfg_v55_pf0 = dict(base_cfg_v54, pf_dist=0)
        base_cfg_v56_lf70 = dict(base_cfg_v54, load_factor_pct=70)
        base_cfg_v57_lin_lf70 = dict(base_cfg_v56_lf70, probe_step_mode=0)
        base_cfg_v57_quad_lf70 = dict(base_cfg_v56_lf70, probe_step_mode=1)
        base_cfg_v57_quad_lf80 = dict(base_cfg_v56_lf70, load_factor_pct=80, probe_step_mode=1)

        meas_rows: List[Dict[str, Any]] = []
        mismatches = 0
        total_checked = 0

        for regime, rname in HOLDOUT_REGIMES:
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", base_cfg_v57_quad_lf70),
                    ("v54_sector_fast", "v54", base_cfg_v54),
                    ("v55_unified_pf0", "v55", base_cfg_v55_pf0),
                    ("v56_simd4_lf70", "v56", base_cfg_v56_lf70),
                    ("v57_fuse_lin_lf70", "v57", base_cfg_v57_lin_lf70),
                    ("v57_fuse_quad_lf70", "v57", base_cfg_v57_quad_lf70),
                    ("v57_fuse_quad_lf80", "v57", base_cfg_v57_quad_lf80),
                    ("search_mo_thompson_1x", "v57", winners[(seed, "mo_thompson_1x")]),
                    ("search_mo_thompson_2stage", "v57", winners[(seed, "mo_thompson_2stage")]),
                    ("search_random_1x", "v57", winners[(seed, "random_1x")]),
                ]
                for rep in range(repeats):
                    for cname, eng, cfg in cands:
                        if eng == "posix":
                            r = k57.run_fuse_bench(
                                mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg
                            )
                        elif eng == "v54":
                            r = k54.run_sector_bench(
                                mode="v54_sector_fast", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
                            )
                        elif eng == "v55":
                            r = k55.run_batch_bench(
                                mode="v55_unified_batch", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
                            )
                        elif eng == "v56":
                            r = k56.run_simd4_bench(
                                mode="v56_simd4_bucket", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
                            )
                        else:
                            r = k57.run_fuse_bench(
                                mode="v57_fuse_simd4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
                            )

                        if ref_read is None:
                            ref_read = r["read_xor_64"]
                            ref_ipc = r["ipc_xor_64"]
                            ref_rec = r["recovered_xor_64"]
                        else:
                            if (
                                r["read_xor_64"] != ref_read
                                or r["ipc_xor_64"] != ref_ipc
                                or r["recovered_xor_64"] != ref_rec
                            ):
                                mismatches += 1
                        total_checked += 1

                        meas_rows.append({
                            "seed": seed,
                            "regime": rname,
                            "repeat": rep,
                            "candidate": cname,
                            "workers": r["workers_used"],
                            "n_ops": r["n_ops"],
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "exec_us": round(r["exec_us"], 3),
                            "ipc_us": round(r["ipc_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3),
                            "recover_us": round(r["recover_us"], 3),
                            "m_ops_per_sec": round(r["m_ops_per_sec"], 3),
                            "retained_bytes": r["retained_bytes"],
                            "written_bytes": r["written_bytes"],
                            "bucket_overflows": r.get("bucket_overflows", 0),
                            "pages_promoted_exec": r["pages_promoted_exec"],
                            "pages_promoted_rec": r["pages_promoted_rec"],
                            "filter_ipc_chunks_skipped": r["filter_ipc_chunks_skipped"],
                            "filter_rec_probes_skipped": r["filter_rec_probes_skipped"],
                            "slot_direct_undos": r["slot_direct_undos"],
                            "sparse_resets": r["sparse_resets"],
                            "compactions": r["compactions"],
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })

        # Independent pure-Python scalar oracle check on both seeds across all 3 regimes at N=9,600
        oracle_mismatches = 0
        for regime, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_fuse_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                r = k57.run_fuse_bench(
                    mode="v57_fuse_simd4", workers=2, n_ops=9_600, regime=regime, seed=seed, config=base_cfg_v57_quad_lf70
                )
                if (
                    r["read_xor_64"] != o["read_xor_64"]
                    or r["ipc_xor_64"] != o["ipc_xor_64"]
                    or r["recovered_xor_64"] != o["recovered_xor_64"]
                ):
                    oracle_mismatches += 1

        meas_csv = os.path.join(OUT_DIR, "measurements-v57.csv")
        with open(meas_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
            writer.writeheader()
            writer.writerows(meas_rows)

        cu_path = os.path.join(OUT_DIR, "gno_v57_fuse_megakernel.cu")
        cu_sha = emit_v57_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-FUSE v5.7 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/6"
        )
        print(
            f"SHA256: measurements-v57.csv={_sha(meas_csv)} ({len(meas_rows)} rows), "
            f"search-v57.csv={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print("Search wall_ms:", {m: round(v, 1) for m, v in wall_ms.items()})
        for seed in seeds:
            for m in ("mo_thompson_1x", "mo_thompson_2stage", "random_1x"):
                w_cfg = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m}: lf={w_cfg['load_factor_pct']} pstep={w_cfg['probe_step_mode']} "
                    f"gran={w_cfg['filter_gran']} pt={w_cfg['promote_thresh']} sk={w_cfg['skew_mult']} hfn={w_cfg['hash_fn']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v54_sector_fast",
            "v55_unified_pf0",
            "v56_simd4_lf70",
            "v57_fuse_lin_lf70",
            "v57_fuse_quad_lf70",
            "v57_fuse_quad_lf80",
            "search_mo_thompson_1x",
            "search_mo_thompson_2stage",
            "search_random_1x",
        )
        for _, rname in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = [row for row in meas_rows if row["regime"] == rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v54 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v54_sector_fast")
            p50_v55 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v55_unified_pf0")
            p50_v56 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v56_simd4_lf70")
            for cname in cand_order:
                crows = [r for r in sub if r["candidate"] == cname]
                els = sorted(r["elapsed_us"] for r in crows)
                p50 = statistics.median(els)
                iqr = els[10] - els[3]
                ex = statistics.median(r["exec_us"] for r in crows)
                ip = statistics.median(r["ipc_us"] for r in crows)
                ck = statistics.median(r["ckpt_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                ov = int(statistics.median(r["bucket_overflows"] for r in crows))
                print(
                    f"  {cname:25s} P50={p50:9.2f}us (IQR={iqr:6.1f}) "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v54/p50:4.2f}x v54, {p50_v55/p50:4.2f}x v55, {p50_v56/p50:4.2f}x v56) "
                    f"exec={ex:7.1f} ipc={ip:6.1f} ckpt={ck:5.1f} rec={rc:6.1f} ovf={ov}"
                )
    finally:
        k57.close()
        k56.close()
        k55.close()
        k54.close()


if __name__ == "__main__":
    run_experiment()
