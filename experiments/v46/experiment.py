"""GPU-Native OS v4.6 Experiment Harness (`GNO-FLOW`):
  - H1: Online cross-ASID predictive table sizing + O(K_epoch_dirty) incremental 3-epoch checkpointing
        (`gno_flow_mp`) starting from small `table_bits=11`:
          1. Cuts `exec_rehashes` by >= 80% vs `v45_full_ckpt_b11` while keeping `recovery_rehashes == 0`,
          2. Cuts cumulative snapshot bytes and checkpoint slots scanned by >= 1.5x vs `v45_full_ckpt_mp`,
          3. Beats `v45_full_ckpt_b11` and matches/beats `v45_full_ckpt_b14` on end-to-end P50 latency.
  - H2: 100% bit-exactness vs independent pure-Python scalar oracle (`eval_flow_python_oracle`)
        across all search evaluations and 324 holdout runs, with `recovery_rehashes == 0` for v4.6.
  - H3: Scale-invariant policy search (`random`, `multi_scale_ucb`, `multi_scale_thompson`,
        `evolutionary_elitist` over headroom_pct, damping_exp, hash_fn, tlb_bits, tile_size, prefetch_dist)
        generalizes to 3x-larger unseen holdouts (`N = 184,320`) without the v4.5 `exec_rehashes` cliff.
  - Saves `measurements-v46.csv`, `search-v46.csv`, and `gno_v46_flow_megakernel.cu`.
"""
import csv
import hashlib
import math
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v46.runtime import (
    DEFAULT_FLOW_CONFIG,
    GnoV46NativeKernel,
    emit_v46_flow_cuda_source,
    eval_flow_python_oracle,
)


# Strictly scale-invariant policy search space (initial table_bits fixed to small 11!)
SEARCH_SPACE = {
    "headroom_pct": [105, 120, 140],
    "damping_exp": [75, 85, 100],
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
    c = {k: rng.choice(SEARCH_SPACE[k]) for k in PARAM_KEYS}
    c["table_bits"] = 11  # Intentionally small initial bits to test online predictive sizing!
    return c


def run_scale_invariant_search_comparison(
    k: GnoV46NativeKernel,
    seed: int = 1601,
    budget: int = 18,
    eval_repeats: int = 2,
) -> tuple[dict[str, dict], list[dict]]:
    """Compare random vs multi_scale_ucb vs multi_scale_thompson vs evolutionary_elitist."""
    oracle_s = eval_flow_python_oracle(n_ops=15_360, regime=0, seed=seed)
    oracle_l = eval_flow_python_oracle(n_ops=61_440, regime=0, seed=seed)
    trace: list[dict] = []

    def eval_multi(strategy: str, step: int, cfg: dict) -> float:
        ts_s, ts_l = [], []
        last_l = None
        for _ in range(eval_repeats):
            rs = k.run_flow_bench("gno_flow_mp", n_ops=15_360, regime=0, seed=seed, config=cfg)
            rl = k.run_flow_bench("gno_flow_mp", n_ops=61_440, regime=0, seed=seed, config=cfg)
            assert rs["read_xor_64"] == oracle_s["read_xor_64"]
            assert rs["recovered_xor_64"] == oracle_s["recovered_xor_64"]
            assert rl["read_xor_64"] == oracle_l["read_xor_64"]
            assert rl["recovered_xor_64"] == oracle_l["recovered_xor_64"]
            assert rs["recovery_rehashes"] == 0 and rl["recovery_rehashes"] == 0
            ts_s.append(rs["elapsed_us"])
            ts_l.append(rl["elapsed_us"])
            last_l = rl
        p50_s = _percentile(ts_s, 50.0)
        p50_l = _percentile(ts_l, 50.0)
        gmean_us = math.sqrt((p50_s * 2.0) * (p50_l * 0.5))
        trace.append({
            "seed": seed, "strategy": strategy, "step": step, "scales": "15360+61440",
            **{pk: cfg[pk] for pk in PARAM_KEYS}, "score_us": f"{gmean_us:.3f}",
            "exec_rehashes": last_l["exec_rehashes"], "recovery_rehashes": last_l["recovery_rehashes"],
        })
        return gmean_us

    winners: dict[str, dict] = {}
    warmup = min(6, budget)

    # 1. Random
    rng = random.Random(seed * 161 + 1)
    seen = set()
    best_cfg, best_sc = None, float("inf")
    for step in range(budget):
        cfg = _rand_cfg(rng)
        while _cfg_tuple(cfg) in seen:
            cfg = _rand_cfg(rng)
        seen.add(_cfg_tuple(cfg))
        sc = eval_multi("random", step, cfg)
        if sc < best_sc:
            best_sc, best_cfg = sc, dict(cfg)
    winners["random"] = {"config": best_cfg, "train_score_us": best_sc}

    # 2. Multi-Scale UCB1
    rng = random.Random(seed * 161 + 2)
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

    # 3. Multi-Scale Thompson Sampling
    rng = random.Random(seed * 161 + 3)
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

    # 4. Evolutionary Elitist (crossover + 1-gene mutation from top-3 elites)
    rng = random.Random(seed * 161 + 4)
    seen = set()
    pop: list[tuple[float, dict]] = []
    best_cfg, best_sc = None, float("inf")
    for step in range(budget):
        if step < warmup or len(pop) < 2:
            cfg = _rand_cfg(rng)
            while _cfg_tuple(cfg) in seen:
                cfg = _rand_cfg(rng)
        else:
            elites = [c for _, c in sorted(pop, key=lambda x: x[0])[:3]]
            cfg = None
            for _ in range(40):
                p1, p2 = rng.choice(elites), rng.choice(elites)
                cand = {pk: (p1[pk] if rng.random() < 0.5 else p2[pk]) for pk in PARAM_KEYS}
                mut_k = rng.choice(PARAM_KEYS)
                cand[mut_k] = rng.choice(SEARCH_SPACE[mut_k])
                cand["table_bits"] = 11
                if _cfg_tuple(cand) not in seen:
                    cfg = cand
                    break
            if cfg is None:
                cfg = _rand_cfg(rng)
                while _cfg_tuple(cfg) in seen:
                    cfg = _rand_cfg(rng)
        seen.add(_cfg_tuple(cfg))
        sc = eval_multi("evolutionary_elitist", step, cfg)
        pop.append((sc, dict(cfg)))
        if sc < best_sc:
            best_sc, best_cfg = sc, dict(cfg)
    winners["evolutionary_elitist"] = {"config": best_cfg, "train_score_us": best_sc}

    return winners, trace


def run_v46_experiment(
    holdout_n_ops: int = 184_320,
    repeats: int = 9,
    seeds: tuple[int, ...] = (1601, 1602),
    search_budget: int = 18,
    save_artifacts: bool = True,
) -> dict:
    v46_dir = Path(__file__).resolve().parent
    k = GnoV46NativeKernel(mode="opt")
    try:
        all_search_rows: list[dict] = []
        all_holdout_rows: list[dict] = []
        search_winners: dict[int, dict] = {}
        regime_names = {1: "massive_sparse_multi_ckpt", 2: "hot_mprotect_multi_ckpt"}

        for seed in seeds:
            winners, s_trace = run_scale_invariant_search_comparison(k, seed=seed, budget=search_budget, eval_repeats=2)
            search_winners[seed] = winners
            all_search_rows.extend(s_trace)

            eval_specs = [
                ("posix_criu_4k", "posix_criu_4k", DEFAULT_FLOW_CONFIG),
                ("v45_full_b11", "v45_full_ckpt_mp", {**DEFAULT_FLOW_CONFIG, "table_bits": 11}),
                ("v45_full_b14", "v45_full_ckpt_mp", {**DEFAULT_FLOW_CONFIG, "table_bits": 14}),
                ("v46_flow_default", "gno_flow_mp", {**DEFAULT_FLOW_CONFIG, "table_bits": 11}),
                ("search_random", "gno_flow_mp", winners["random"]["config"]),
                ("search_multi_ucb", "gno_flow_mp", winners["multi_scale_ucb"]["config"]),
                ("search_multi_thomp", "gno_flow_mp", winners["multi_scale_thompson"]["config"]),
                ("search_evo_elitist", "gno_flow_mp", winners["evolutionary_elitist"]["config"]),
            ]

            for regime in (1, 2):
                oracle = eval_flow_python_oracle(n_ops=holdout_n_ops, regime=regime, seed=seed)
                for lbl, backend, cfg in eval_specs:
                    w = k.run_flow_bench(backend, n_ops=holdout_n_ops, regime=regime, seed=seed, config=cfg)
                    assert w["read_xor_64"] == oracle["read_xor_64"], f"{lbl} rxor mismatch"
                    assert w["recovered_xor_64"] == oracle["recovered_xor_64"], f"{lbl} rec mismatch"
                    assert w["fault_cnt"] == oracle["fault_cnt"]
                    if backend == "gno_flow_mp":
                        assert w["recovery_rehashes"] == 0, f"{lbl} had recovery rehash!"

                for rep in range(repeats):
                    order = eval_specs if (rep % 2 == 0) else list(reversed(eval_specs))
                    for lbl, backend, cfg in order:
                        r = k.run_flow_bench(backend, n_ops=holdout_n_ops, regime=regime, seed=seed, config=cfg)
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
                            "avg_init_bits": f"{r['avg_init_bits']:.2f}",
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
                    "avg_init_bits": float(statistics.median([float(r["avg_init_bits"]) for r in sub])),
                }

        csv_sha = search_sha = cu_sha = ""
        if save_artifacts:
            csv_path = v46_dir / "measurements-v46.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_holdout_rows[0].keys()))
                w.writeheader()
                w.writerows(all_holdout_rows)

            search_path = v46_dir / "search-v46.csv"
            with search_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_search_rows[0].keys()))
                w.writeheader()
                w.writerows(all_search_rows)

            cu_path = v46_dir / "gno_v46_flow_megakernel.cu"
            cu_path.write_text(emit_v46_flow_cuda_source(), encoding="utf-8")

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
    res = run_v46_experiment(save_artifacts=True)
    print("=== GPU-Native OS v4.6 (GNO-FLOW Predictive Sizing + Incremental Epoch-Delta Checkpointing) ===")
    print(f"physical_gpu_ready={res['physical_gpu_ready']} | seeds={res['seeds']} | holdout_n_ops={res['holdout_n_ops']} | repeats={res['repeats']}")
    for seed, wins in res["search_winners"].items():
        print(f"  [Seed {seed} Scale-Invariant Train Winners (B={res['search_budget']})]:")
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
                f"| bytes={m['snapshot_bytes']:8d} | exec_rh={m['exec_rehashes']:2d} rec_rh={m['recovery_rehashes']} | init_b={m['avg_init_bits']:.2f}"
            )
    print(f"\nArtifacts SHA-256: csv={res['csv_sha256']} search={res['search_sha256']} cu={res['cu_sha256']}")
