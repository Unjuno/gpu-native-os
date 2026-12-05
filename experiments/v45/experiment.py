"""GPU-Native OS v4.5 Experiment Harness (`GNO-ADAPT`):
  - H1: O(K_dirty) compact dirty-slot list checkpointing + header-guided exact zero-rehash recovery
        (`gno_adapt_mp`) beats v4.4 (`v44_scan_mp`) on both checkpoint latency (fewer slots scanned)
        and crash-recovery latency (`recovery_rehashes == 0` at every scale), while achieving
        >= 30x end-to-end speedup vs `posix_criu_4k` on large-scale unseen holdouts (`N = 184,320`).
  - H2: 100% bit-exactness vs independent pure-Python scalar oracle (`eval_adapt_python_oracle`)
        across all search evaluations and holdout repeats, with `recovery_rehashes == 0` for v4.5.
  - H3: Multi-scale search (`multi_scale_ucb`, `multi_scale_thompson` across N in {15360, 61440})
        vs `single_scale_ucb` (N=30720) and `random` on unseen 3x-larger holdouts (N=184,320).
  - Saves `measurements-v45.csv`, `search-v45.csv`, and `gno_v45_adapt_megakernel.cu`.
"""
import csv
import hashlib
import math
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v45.runtime import (
    DEFAULT_ADAPT_CONFIG,
    GnoV45NativeKernel,
    emit_v45_adapt_cuda_source,
    eval_adapt_python_oracle,
)


SEARCH_SPACE = {
    "table_bits": [10, 11, 12, 13, 14, 15],
    "hash_fn": [0, 1, 2],
    "tlb_bits": [4, 5, 6],
    "tile_size": [1, 2, 4],
    "prefetch_dist": [0, 4, 8, 16],
}
PARAM_KEYS = tuple(SEARCH_SPACE.keys())


def _percentile(vals: list[float], p: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    idx = (len(s) - 1) * (p / 100.0)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    return float(s[lo]) if lo == hi else float(s[lo] + (s[hi] - s[lo]) * (idx - lo))


def _cfg_tuple(cfg: dict) -> tuple:
    return tuple(cfg[k] for k in PARAM_KEYS)


def _rand_cfg(rng: random.Random) -> dict:
    return {k: rng.choice(SEARCH_SPACE[k]) for k in PARAM_KEYS}


def run_multiscale_search_comparison(
    k: GnoV45NativeKernel,
    seed: int = 1501,
    budget: int = 18,
    eval_repeats: int = 2,
) -> tuple[dict[str, dict], list[dict]]:
    """Compare single_scale_ucb vs multi_scale_ucb vs multi_scale_thompson vs random."""
    oracle_s = eval_adapt_python_oracle(n_ops=15_360, regime=0, seed=seed)
    oracle_m = eval_adapt_python_oracle(n_ops=30_720, regime=0, seed=seed)
    oracle_l = eval_adapt_python_oracle(n_ops=61_440, regime=0, seed=seed)
    trace: list[dict] = []

    def eval_single(strategy: str, step: int, cfg: dict) -> float:
        times = []
        last = None
        for _ in range(eval_repeats):
            r = k.run_adapt_bench("gno_adapt_mp", n_ops=30_720, regime=0, seed=seed, config=cfg)
            assert r["read_xor_64"] == oracle_m["read_xor_64"]
            assert r["recovered_xor_64"] == oracle_m["recovered_xor_64"]
            assert r["recovery_rehashes"] == 0
            times.append(r["elapsed_us"])
            last = r
        p50 = _percentile(times, 50.0)
        trace.append({
            "seed": seed, "strategy": strategy, "step": step, "scales": "30720",
            **cfg, "score_us": f"{p50:.3f}", "exec_rehashes": last["exec_rehashes"],
            "recovery_rehashes": last["recovery_rehashes"],
        })
        return p50

    def eval_multi(strategy: str, step: int, cfg: dict) -> float:
        ts_s, ts_l = [], []
        last_l = None
        for _ in range(eval_repeats):
            rs = k.run_adapt_bench("gno_adapt_mp", n_ops=15_360, regime=0, seed=seed, config=cfg)
            rl = k.run_adapt_bench("gno_adapt_mp", n_ops=61_440, regime=0, seed=seed, config=cfg)
            assert rs["read_xor_64"] == oracle_s["read_xor_64"]
            assert rs["recovered_xor_64"] == oracle_s["recovered_xor_64"]
            assert rl["read_xor_64"] == oracle_l["read_xor_64"]
            assert rl["recovered_xor_64"] == oracle_l["recovered_xor_64"]
            assert rs["recovery_rehashes"] == 0 and rl["recovery_rehashes"] == 0
            ts_s.append(rs["elapsed_us"])
            ts_l.append(rl["elapsed_us"])
            last_l = rl
        # Geometric mean of normalized per-op latency across small & large scales
        p50_s = _percentile(ts_s, 50.0)
        p50_l = _percentile(ts_l, 50.0)
        gmean_us = math.sqrt((p50_s * 2.0) * (p50_l * 0.5))
        trace.append({
            "seed": seed, "strategy": strategy, "step": step, "scales": "15360+61440",
            **cfg, "score_us": f"{gmean_us:.3f}", "exec_rehashes": last_l["exec_rehashes"],
            "recovery_rehashes": last_l["recovery_rehashes"],
        })
        return gmean_us

    winners: dict[str, dict] = {}
    warmup = min(6, budget)

    # 1. Random (single-scale)
    rng = random.Random(seed * 151 + 1)
    seen = set()
    best_cfg, best_sc = None, float("inf")
    for step in range(budget):
        cfg = _rand_cfg(rng)
        while _cfg_tuple(cfg) in seen:
            cfg = _rand_cfg(rng)
        seen.add(_cfg_tuple(cfg))
        sc = eval_single("random", step, cfg)
        if sc < best_sc:
            best_sc, best_cfg = sc, dict(cfg)
    winners["random"] = {"config": best_cfg, "train_score_us": best_sc}

    # 2. Single-Scale UCB1 (v4.4 style)
    rng = random.Random(seed * 151 + 2)
    seen, v_sum, v_cnt = set(), {}, {}
    best_cfg, best_sc = None, float("inf")
    for step in range(budget):
        if step < warmup:
            cfg = _rand_cfg(rng)
            while _cfg_tuple(cfg) in seen:
                cfg = _rand_cfg(rng)
        else:
            best_u, cfg = -1e18, _rand_cfg(rng)
            for _ in range(64):
                c = _rand_cfg(rng)
                if _cfg_tuple(c) in seen:
                    continue
                u = sum(
                    5.0 if v_cnt.get((pk, c[pk]), 0) == 0 else (v_sum[(pk, c[pk])] / v_cnt[(pk, c[pk])] + 0.5 * math.sqrt(math.log(step + 1.0) / v_cnt[(pk, c[pk])]))
                    for pk in PARAM_KEYS
                )
                if u > best_u:
                    best_u, cfg = u, c
        seen.add(_cfg_tuple(cfg))
        sc = eval_single("single_scale_ucb", step, cfg)
        rew = 1000.0 / max(sc, 1.0)
        for pk in PARAM_KEYS:
            key = (pk, cfg[pk])
            v_sum[key] = v_sum.get(key, 0.0) + rew
            v_cnt[key] = v_cnt.get(key, 0) + 1
        if sc < best_sc:
            best_sc, best_cfg = sc, dict(cfg)
    winners["single_scale_ucb"] = {"config": best_cfg, "train_score_us": best_sc}

    # 3. Multi-Scale UCB1 (v4.5 improved)
    rng = random.Random(seed * 151 + 3)
    seen, v_sum, v_cnt = set(), {}, {}
    best_cfg, best_sc = None, float("inf")
    for step in range(budget):
        if step < warmup:
            cfg = _rand_cfg(rng)
            while _cfg_tuple(cfg) in seen:
                cfg = _rand_cfg(rng)
        else:
            best_u, cfg = -1e18, _rand_cfg(rng)
            for _ in range(64):
                c = _rand_cfg(rng)
                if _cfg_tuple(c) in seen:
                    continue
                u = sum(
                    5.0 if v_cnt.get((pk, c[pk]), 0) == 0 else (v_sum[(pk, c[pk])] / v_cnt[(pk, c[pk])] + 0.5 * math.sqrt(math.log(step + 1.0) / v_cnt[(pk, c[pk])]))
                    for pk in PARAM_KEYS
                )
                if u > best_u:
                    best_u, cfg = u, c
        seen.add(_cfg_tuple(cfg))
        sc = eval_multi("multi_scale_ucb", step, cfg)
        rew = 1000.0 / max(sc, 1.0)
        for pk in PARAM_KEYS:
            key = (pk, cfg[pk])
            v_sum[key] = v_sum.get(key, 0.0) + rew
            v_cnt[key] = v_cnt.get(key, 0) + 1
        if sc < best_sc:
            best_sc, best_cfg = sc, dict(cfg)
    winners["multi_scale_ucb"] = {"config": best_cfg, "train_score_us": best_sc}

    # 4. Multi-Scale Thompson Sampling (v4.5 improved)
    rng = random.Random(seed * 151 + 4)
    seen, t_sum, t_sq, t_cnt = set(), {}, {}, {}
    best_cfg, best_sc = None, float("inf")
    for step in range(budget):
        if step < warmup:
            cfg = _rand_cfg(rng)
            while _cfg_tuple(cfg) in seen:
                cfg = _rand_cfg(rng)
        else:
            best_s, cfg = -1e18, _rand_cfg(rng)
            for _ in range(80):
                c = _rand_cfg(rng)
                if _cfg_tuple(c) in seen:
                    continue
                s = 0.0
                for pk in PARAM_KEYS:
                    cnt = t_cnt.get((pk, c[pk]), 0)
                    if cnt == 0:
                        s += rng.gauss(2.0, 1.0)
                    else:
                        mean = t_sum[(pk, c[pk])] / cnt
                        var = max(1e-4, (t_sq[(pk, c[pk])] / cnt) - mean * mean)
                        s += rng.gauss(mean, math.sqrt(var / cnt) + 0.15 / math.sqrt(cnt))
                if s > best_s:
                    best_s, cfg = s, c
        seen.add(_cfg_tuple(cfg))
        sc = eval_multi("multi_scale_thompson", step, cfg)
        rew = 1000.0 / max(sc, 1.0)
        for pk in PARAM_KEYS:
            key = (pk, cfg[pk])
            t_sum[key] = t_sum.get(key, 0.0) + rew
            t_sq[key] = t_sq.get(key, 0.0) + rew * rew
            t_cnt[key] = t_cnt.get(key, 0) + 1
        if sc < best_sc:
            best_sc, best_cfg = sc, dict(cfg)
    winners["multi_scale_thompson"] = {"config": best_cfg, "train_score_us": best_sc}

    return winners, trace


def run_v45_experiment(
    holdout_n_ops: int = 184_320,
    repeats: int = 9,
    seeds: tuple[int, ...] = (1501, 1502),
    search_budget: int = 18,
    save_artifacts: bool = True,
) -> dict:
    v45_dir = Path(__file__).resolve().parent
    k = GnoV45NativeKernel(mode="opt")
    try:
        all_search_rows: list[dict] = []
        all_holdout_rows: list[dict] = []
        search_winners: dict[int, dict] = {}
        regime_names = {1: "massive_sparse_snap", 2: "hot_mprotect_burst"}

        for seed in seeds:
            winners, s_trace = run_multiscale_search_comparison(k, seed=seed, budget=search_budget, eval_repeats=2)
            search_winners[seed] = winners
            all_search_rows.extend(s_trace)

            # Direct controlled ablation: v4.4 vs v4.5 at table_bits=11 (under-sized) AND table_bits=14 (large)
            # plus all 4 search winners on v4.5!
            eval_specs = [
                ("posix_criu_4k", "posix_criu_4k", DEFAULT_ADAPT_CONFIG),
                ("v44_scan_b11", "v44_scan_mp", {**DEFAULT_ADAPT_CONFIG, "table_bits": 11}),
                ("v45_adapt_b11", "gno_adapt_mp", {**DEFAULT_ADAPT_CONFIG, "table_bits": 11}),
                ("v44_scan_b14", "v44_scan_mp", {**DEFAULT_ADAPT_CONFIG, "table_bits": 14}),
                ("v45_adapt_b14", "gno_adapt_mp", {**DEFAULT_ADAPT_CONFIG, "table_bits": 14}),
                ("search_random", "gno_adapt_mp", winners["random"]["config"]),
                ("search_single_ucb", "gno_adapt_mp", winners["single_scale_ucb"]["config"]),
                ("search_multi_ucb", "gno_adapt_mp", winners["multi_scale_ucb"]["config"]),
                ("search_multi_thomp", "gno_adapt_mp", winners["multi_scale_thompson"]["config"]),
            ]

            for regime in (1, 2):
                oracle = eval_adapt_python_oracle(n_ops=holdout_n_ops, regime=regime, seed=seed)
                for lbl, backend, cfg in eval_specs:
                    w = k.run_adapt_bench(backend, n_ops=holdout_n_ops, regime=regime, seed=seed, config=cfg)
                    assert w["read_xor_64"] == oracle["read_xor_64"], f"{lbl} rxor mismatch"
                    assert w["recovered_xor_64"] == oracle["recovered_xor_64"], f"{lbl} rec mismatch"
                    assert w["fault_cnt"] == oracle["fault_cnt"]
                    if backend == "gno_adapt_mp":
                        assert w["recovery_rehashes"] == 0, f"{lbl} had recovery rehash!"

                for rep in range(repeats):
                    order = eval_specs if (rep % 2 == 0) else list(reversed(eval_specs))
                    for lbl, backend, cfg in order:
                        r = k.run_adapt_bench(backend, n_ops=holdout_n_ops, regime=regime, seed=seed, config=cfg)
                        assert r["read_xor_64"] == oracle["read_xor_64"]
                        assert r["recovered_xor_64"] == oracle["recovered_xor_64"]
                        all_holdout_rows.append({
                            "seed": seed, "regime": regime_names[regime], "repeat": rep, "candidate": lbl,
                            "workers": r["workers"], "n_ops": r["n_ops"],
                            "elapsed_us": f"{r['elapsed_us']:.3f}",
                            "ckpt_us": f"{r['ckpt_us']:.3f}",
                            "recover_us": f"{r['recover_us']:.3f}",
                            "m_ops_per_sec": f"{r['m_ops_per_sec']:.3f}",
                            "snapshot_bytes": r["snapshot_bytes"],
                            "ckpt_slots_scanned": r["ckpt_slots_scanned"],
                            "exec_rehashes": r["exec_rehashes"],
                            "recovery_rehashes": r["recovery_rehashes"],
                            "read_xor_hex": f"0x{r['read_xor_64']:016x}",
                            "recovered_xor_hex": f"0x{r['recovered_xor_64']:016x}",
                        })

        labels = [e[0] for e in eval_specs]
        agg: dict[str, dict[str, dict]] = {}
        for rname in regime_names.values():
            agg[rname] = {}
            for lbl in labels:
                sub = [r for r in all_holdout_rows if r["regime"] == rname and r["candidate"] == lbl]
                elaps = [float(r["elapsed_us"]) for r in sub]
                ckpts = [float(r["ckpt_us"]) for r in sub]
                recs = [float(r["recover_us"]) for r in sub]
                agg[rname][lbl] = {
                    "workers": int(sub[0]["workers"]),
                    "p50_us": _percentile(elaps, 50.0),
                    "p95_us": _percentile(elaps, 95.0),
                    "p99_us": _percentile(elaps, 99.0),
                    "ckpt_p50_us": _percentile(ckpts, 50.0),
                    "rec_p50_us": _percentile(recs, 50.0),
                    "snapshot_bytes": int(statistics.median([int(r["snapshot_bytes"]) for r in sub])),
                    "ckpt_slots_scanned": int(statistics.median([int(r["ckpt_slots_scanned"]) for r in sub])),
                    "exec_rehashes": int(statistics.median([int(r["exec_rehashes"]) for r in sub])),
                    "recovery_rehashes": int(statistics.median([int(r["recovery_rehashes"]) for r in sub])),
                }

        csv_sha = search_sha = cu_sha = ""
        if save_artifacts:
            csv_path = v45_dir / "measurements-v45.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_holdout_rows[0].keys()))
                w.writeheader()
                w.writerows(all_holdout_rows)

            search_path = v45_dir / "search-v45.csv"
            with search_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_search_rows[0].keys()))
                w.writeheader()
                w.writerows(all_search_rows)

            cu_path = v45_dir / "gno_v45_adapt_megakernel.cu"
            cu_path.write_text(emit_v45_adapt_cuda_source(), encoding="utf-8")

            csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:12]
            search_sha = hashlib.sha256(search_path.read_bytes()).hexdigest()[:12]
            cu_sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]

        return {
            "physical_gpu_ready": False,
            "holdout_n_ops": holdout_n_ops,
            "repeats": repeats,
            "seeds": list(seeds),
            "search_budget": search_budget,
            "search_winners": search_winners,
            "holdout_summary": agg,
            "csv_sha256": csv_sha,
            "search_sha256": search_sha,
            "cu_sha256": cu_sha,
        }
    finally:
        k.close()


if __name__ == "__main__":
    res = run_v45_experiment(save_artifacts=True)
    print("=== GPU-Native OS v4.5 (GNO-ADAPT O(K_dirty) Checkpoint + Zero-Rehash Recovery + Multi-Scale Search) ===")
    print(f"physical_gpu_ready={res['physical_gpu_ready']} | seeds={res['seeds']} | holdout_n_ops={res['holdout_n_ops']} | repeats={res['repeats']}")
    for seed, wins in res["search_winners"].items():
        print(f"  [Seed {seed} Train Winners (B={res['search_budget']})]:")
        for st, info in wins.items():
            print(f"    {st:22s}: score={info['train_score_us']:7.2f}us | cfg={info['config']}")
    for rname, cands in res["holdout_summary"].items():
        print(f"\n--- Unseen Holdout: {rname} (N={res['holdout_n_ops']}) ---")
        base_us = cands["posix_criu_4k"]["p50_us"]
        for lbl, m in cands.items():
            spd = base_us / max(m["p50_us"], 1e-6)
            print(
                f"  {lbl:20s} ({m['workers']}T): P50={m['p50_us']:8.2f}us P95={m['p95_us']:8.2f}us P99={m['p99_us']:8.2f}us "
                f"| ckpt={m['ckpt_p50_us']:6.2f}us rec={m['rec_p50_us']:6.2f}us | {spd:5.2f}x "
                f"| scan={m['ckpt_slots_scanned']:6d} | rec_rh={m['recovery_rehashes']}"
            )
    print(f"\nArtifacts SHA-256: csv={res['csv_sha256']} search={res['search_sha256']} cu={res['cu_sha256']}")
