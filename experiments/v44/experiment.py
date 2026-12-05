"""GPU-Native OS v4.4 Experiment Harness (`GNO-SNAP`):
  - H1: Unified Shootdown-Free VM + Hierarchical 3-Gen CoW + Sparse Delta Checkpointing (`GNO-SNAP`)
        achieves >= 20x end-to-end P50 speedup and >= 50x smaller checkpoint footprint vs
        POSIX 4 KiB CRIU-style checkpoint/recovery (`posix_criu_4k`) on unseen holdouts.
  - H2: Deterministic Mid-Flight Crash Recovery & 0-IPI mprotect Enforcement: wiping all volatile
        L0/L1 RAM and recovering strictly from persisted 16B sparse snapshot records + root image
        matches `eval_snap_python_oracle` 100% bit-for-bit on `read_xor_64`, `recovered_xor_64`,
        `fault_cnt`, `committed_writes`, and `aborted_writes`.
  - H3: Equal-Budget 4-Way Search Comparison (`random` vs `evolution` vs `ucb_surrogate` vs
        NEW `thompson_surrogate`, B=20, 2 seeds): evaluates whether probe-aware Bayesian Thompson
        sampling discovers faster and more generalizable holdout configs than v4.3's searchers.
  - Saves `measurements-v44.csv`, `search-v44.csv`, and `gno_v44_snap_megakernel.cu`.
"""
import csv
import hashlib
import math
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v44.runtime import (
    DEFAULT_SNAP_CONFIG,
    GnoV44NativeKernel,
    emit_v44_snap_cuda_source,
    eval_snap_python_oracle,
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
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (idx - lo))


def _cfg_tuple(cfg: dict) -> tuple:
    return tuple(cfg[k] for k in PARAM_KEYS)


def _rand_cfg(rng: random.Random) -> dict:
    return {k: rng.choice(SEARCH_SPACE[k]) for k in PARAM_KEYS}


def _mutate_cfg(cfg: dict, rng: random.Random) -> dict:
    out = dict(cfg)
    k = rng.choice(PARAM_KEYS)
    choices = [v for v in SEARCH_SPACE[k] if v != out[k]]
    out[k] = rng.choice(choices)
    return out


def _crossover_cfg(a: dict, b: dict, rng: random.Random) -> dict:
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in PARAM_KEYS}


def run_four_way_search(
    k: GnoV44NativeKernel,
    train_n_ops: int = 46_080,
    seed: int = 1401,
    budget: int = 20,
    eval_repeats: int = 3,
) -> tuple[dict[str, dict], list[dict]]:
    """Equal-budget 4-way search (random vs evolution vs ucb_surrogate vs thompson_surrogate)."""
    train_oracle = eval_snap_python_oracle(n_ops=train_n_ops, regime=0, seed=seed)
    trace: list[dict] = []

    def evaluate(strategy: str, step: int, cfg: dict) -> tuple[float, int]:
        times = []
        last = None
        for _ in range(eval_repeats):
            r = k.run_snap_bench(
                mode="gno_snap_unified_mp",
                n_ops=train_n_ops,
                regime=0,
                seed=seed,
                config=cfg,
            )
            assert r["read_xor_64"] == train_oracle["read_xor_64"], f"Search rxor drift: {cfg}"
            assert r["recovered_xor_64"] == train_oracle["recovered_xor_64"], f"Search rec drift: {cfg}"
            assert r["fault_cnt"] == train_oracle["fault_cnt"], f"Search fault drift: {cfg}"
            times.append(r["elapsed_us"])
            last = r
        p50 = _percentile(times, 50.0)
        trace.append({
            "seed": seed,
            "strategy": strategy,
            "step": step,
            "table_bits": cfg["table_bits"],
            "hash_fn": cfg["hash_fn"],
            "tlb_bits": cfg["tlb_bits"],
            "tile_size": cfg["tile_size"],
            "prefetch_dist": cfg["prefetch_dist"],
            "train_p50_us": f"{p50:.3f}",
            "ckpt_us": f"{last['ckpt_us']:.3f}",
            "recover_us": f"{last['recover_us']:.3f}",
            "tlb_hits": last["tlb_hits"],
            "probe_steps": last["probe_steps"],
        })
        return p50, last["probe_steps"]

    best_by_strategy: dict[str, dict] = {}

    # 1. Random Search
    rng = random.Random(seed * 131 + 1)
    seen = set()
    best_cfg, best_us = None, float("inf")
    for step in range(budget):
        cfg = _rand_cfg(rng)
        while _cfg_tuple(cfg) in seen:
            cfg = _rand_cfg(rng)
        seen.add(_cfg_tuple(cfg))
        us, _ = evaluate("random", step, cfg)
        if us < best_us:
            best_us, best_cfg = us, dict(cfg)
    best_by_strategy["random"] = {"config": best_cfg, "train_p50_us": best_us}

    # 2. Evolutionary Search (pop=6, elitist crossover + mutation)
    rng = random.Random(seed * 131 + 2)
    seen = set()
    pop: list[tuple[float, dict]] = []
    init_n = min(6, budget)
    for step in range(init_n):
        cfg = _rand_cfg(rng)
        while _cfg_tuple(cfg) in seen:
            cfg = _rand_cfg(rng)
        seen.add(_cfg_tuple(cfg))
        us, _ = evaluate("evolution", step, cfg)
        pop.append((us, dict(cfg)))
    for step in range(init_n, budget):
        pop.sort(key=lambda it: it[0])
        elites = pop[:3]
        cand = _mutate_cfg(_crossover_cfg(rng.choice(elites)[1], rng.choice(elites)[1], rng), rng)
        tries = 0
        while _cfg_tuple(cand) in seen and tries < 20:
            cand = _mutate_cfg(cand, rng)
            tries += 1
        seen.add(_cfg_tuple(cand))
        us, _ = evaluate("evolution", step, cand)
        pop.append((us, dict(cand)))
    pop.sort(key=lambda it: it[0])
    best_by_strategy["evolution"] = {"config": pop[0][1], "train_p50_us": pop[0][0]}

    # 3. Additive UCB1 Surrogate (v4.3 baseline search)
    rng = random.Random(seed * 131 + 3)
    seen = set()
    val_sum: dict[tuple[str, int], float] = {}
    val_cnt: dict[tuple[str, int], int] = {}
    best_cfg, best_us = None, float("inf")
    warmup = min(6, budget)
    for step in range(budget):
        if step < warmup:
            cfg = _rand_cfg(rng)
            while _cfg_tuple(cfg) in seen:
                cfg = _rand_cfg(rng)
        else:
            best_score = -1e18
            cfg = _rand_cfg(rng)
            for _ in range(64):
                c = _rand_cfg(rng)
                if _cfg_tuple(c) in seen:
                    continue
                score = 0.0
                for pk in PARAM_KEYS:
                    cnt = val_cnt.get((pk, c[pk]), 0)
                    if cnt == 0:
                        score += 5.0
                    else:
                        score += (val_sum[(pk, c[pk])] / cnt) + 0.5 * math.sqrt(math.log(step + 1.0) / cnt)
                if score > best_score:
                    best_score = score
                    cfg = c
        seen.add(_cfg_tuple(cfg))
        us, _ = evaluate("ucb_surrogate", step, cfg)
        reward = 1000.0 / max(us, 1.0)
        for pk in PARAM_KEYS:
            key = (pk, cfg[pk])
            val_sum[key] = val_sum.get(key, 0.0) + reward
            val_cnt[key] = val_cnt.get(key, 0) + 1
        if us < best_us:
            best_us, best_cfg = us, dict(cfg)
    best_by_strategy["ucb_surrogate"] = {"config": best_cfg, "train_p50_us": best_us}

    # 4. NEW v4.4: Probe-Aware Bayesian Thompson Sampling Surrogate
    rng = random.Random(seed * 131 + 4)
    seen = set()
    t_sum: dict[tuple[str, int], float] = {}
    t_sq: dict[tuple[str, int], float] = {}
    t_cnt: dict[tuple[str, int], int] = {}
    best_cfg, best_us, best_obj = None, float("inf"), -1e18
    for step in range(budget):
        if step < warmup:
            cfg = _rand_cfg(rng)
            while _cfg_tuple(cfg) in seen:
                cfg = _rand_cfg(rng)
        else:
            best_sample = -1e18
            cfg = _rand_cfg(rng)
            for _ in range(80):
                c = _rand_cfg(rng)
                if _cfg_tuple(c) in seen:
                    continue
                sample = 0.0
                for pk in PARAM_KEYS:
                    cnt = t_cnt.get((pk, c[pk]), 0)
                    if cnt == 0:
                        sample += rng.gauss(2.0, 1.0)
                    else:
                        mean = t_sum[(pk, c[pk])] / cnt
                        var = max(1e-4, (t_sq[(pk, c[pk])] / cnt) - mean * mean)
                        std = math.sqrt(var / cnt) + 0.15 / math.sqrt(cnt)
                        sample += rng.gauss(mean, std)
                if sample > best_sample:
                    best_sample = sample
                    cfg = c
        seen.add(_cfg_tuple(cfg))
        us, probes = evaluate("thompson_surrogate", step, cfg)
        # Multi-objective reward: throughput + penalty for excessive hash probe steps
        probe_ratio = probes / max(train_n_ops, 1)
        obj = (1000.0 / max(us, 1.0)) - 0.15 * probe_ratio
        for pk in PARAM_KEYS:
            key = (pk, cfg[pk])
            t_sum[key] = t_sum.get(key, 0.0) + obj
            t_sq[key] = t_sq.get(key, 0.0) + obj * obj
            t_cnt[key] = t_cnt.get(key, 0) + 1
        if obj > best_obj:
            best_obj, best_us, best_cfg = obj, us, dict(cfg)
    best_by_strategy["thompson_surrogate"] = {"config": best_cfg, "train_p50_us": best_us}

    return best_by_strategy, trace


def run_v44_experiment(
    train_n_ops: int = 46_080,
    holdout_n_ops: int = 92_160,
    repeats: int = 9,
    seeds: tuple[int, ...] = (1401, 1402),
    search_budget: int = 20,
    save_artifacts: bool = True,
) -> dict:
    v44_dir = Path(__file__).resolve().parent
    k = GnoV44NativeKernel(mode="opt")
    try:
        all_search_rows: list[dict] = []
        all_holdout_rows: list[dict] = []
        search_winners: dict[int, dict] = {}
        regime_names = {1: "multi_gen_fork_snap", 2: "crash_storm_mprotect"}

        for seed in seeds:
            winners, s_trace = run_four_way_search(
                k, train_n_ops=train_n_ops, seed=seed, budget=search_budget, eval_repeats=3
            )
            search_winners[seed] = winners
            all_search_rows.extend(s_trace)

            eval_specs = [
                ("posix_criu_4k", "posix_criu_4k", DEFAULT_SNAP_CONFIG),
                ("gno_snap_scalar", "gno_snap_scalar", DEFAULT_SNAP_CONFIG),
                ("gno_snap_default_mp", "gno_snap_unified_mp", DEFAULT_SNAP_CONFIG),
                ("search_random", "gno_snap_unified_mp", winners["random"]["config"]),
                ("search_evolution", "gno_snap_unified_mp", winners["evolution"]["config"]),
                ("search_ucb", "gno_snap_unified_mp", winners["ucb_surrogate"]["config"]),
                ("search_thompson", "gno_snap_unified_mp", winners["thompson_surrogate"]["config"]),
            ]

            for regime in (1, 2):
                oracle = eval_snap_python_oracle(n_ops=holdout_n_ops, regime=regime, seed=seed)
                for _, backend, cfg in eval_specs:
                    w = k.run_snap_bench(mode=backend, n_ops=holdout_n_ops, regime=regime, seed=seed, config=cfg)
                    assert w["read_xor_64"] == oracle["read_xor_64"]
                    assert w["recovered_xor_64"] == oracle["recovered_xor_64"]
                    assert w["fault_cnt"] == oracle["fault_cnt"]
                    assert w["committed_writes"] == oracle["committed_writes"]
                    assert w["aborted_writes"] == oracle["aborted_writes"]

                for rep in range(repeats):
                    order = eval_specs if (rep % 2 == 0) else list(reversed(eval_specs))
                    for label, backend, cfg in order:
                        r = k.run_snap_bench(
                            mode=backend, n_ops=holdout_n_ops, regime=regime, seed=seed, config=cfg
                        )
                        assert r["read_xor_64"] == oracle["read_xor_64"]
                        assert r["recovered_xor_64"] == oracle["recovered_xor_64"]
                        all_holdout_rows.append({
                            "seed": seed,
                            "regime": regime_names[regime],
                            "repeat": rep,
                            "candidate": label,
                            "workers": r["workers"],
                            "n_ops": r["n_ops"],
                            "elapsed_us": f"{r['elapsed_us']:.3f}",
                            "ckpt_us": f"{r['ckpt_us']:.3f}",
                            "recover_us": f"{r['recover_us']:.3f}",
                            "m_ops_per_sec": f"{r['m_ops_per_sec']:.3f}",
                            "snapshot_bytes": r["snapshot_bytes"],
                            "fault_cnt": r["fault_cnt"],
                            "tlb_hits": r["tlb_hits"],
                            "probe_steps": r["probe_steps"],
                            "read_xor_hex": f"0x{r['read_xor_64']:016x}",
                            "recovered_xor_hex": f"0x{r['recovered_xor_64']:016x}",
                        })

        agg: dict[str, dict[str, dict]] = {}
        labels = (
            "posix_criu_4k",
            "gno_snap_scalar",
            "gno_snap_default_mp",
            "search_random",
            "search_evolution",
            "search_ucb",
            "search_thompson",
        )
        for rname in regime_names.values():
            agg[rname] = {}
            for lbl in labels:
                sub = [r for r in all_holdout_rows if r["regime"] == rname and r["candidate"] == lbl]
                elaps = [float(r["elapsed_us"]) for r in sub]
                ckpts = [float(r["ckpt_us"]) for r in sub]
                recs = [float(r["recover_us"]) for r in sub]
                mops = [float(r["m_ops_per_sec"]) for r in sub]
                agg[rname][lbl] = {
                    "workers": int(sub[0]["workers"]),
                    "p50_us": _percentile(elaps, 50.0),
                    "p95_us": _percentile(elaps, 95.0),
                    "p99_us": _percentile(elaps, 99.0),
                    "ckpt_p50_us": _percentile(ckpts, 50.0),
                    "rec_p50_us": _percentile(recs, 50.0),
                    "p50_mops": _percentile(mops, 50.0),
                    "snapshot_bytes": int(statistics.median([int(r["snapshot_bytes"]) for r in sub])),
                    "tlb_hits": int(statistics.median([int(r["tlb_hits"]) for r in sub])),
                    "fault_cnt": int(statistics.median([int(r["fault_cnt"]) for r in sub])),
                }

        csv_sha = search_sha = cu_sha = ""
        if save_artifacts:
            csv_path = v44_dir / "measurements-v44.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_holdout_rows[0].keys()))
                w.writeheader()
                w.writerows(all_holdout_rows)

            search_path = v44_dir / "search-v44.csv"
            with search_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_search_rows[0].keys()))
                w.writeheader()
                w.writerows(all_search_rows)

            cu_path = v44_dir / "gno_v44_snap_megakernel.cu"
            cu_path.write_text(emit_v44_snap_cuda_source(), encoding="utf-8")

            csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:12]
            search_sha = hashlib.sha256(search_path.read_bytes()).hexdigest()[:12]
            cu_sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]

        return {
            "physical_gpu_ready": False,
            "train_n_ops": train_n_ops,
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
    res = run_v44_experiment(save_artifacts=True)
    print("=== GPU-Native OS v4.4 (GNO-SNAP Unified VM + Hierarchical CoW + Zero-Freeze Checkpointing) ===")
    print(f"physical_gpu_ready={res['physical_gpu_ready']} | seeds={res['seeds']} | holdout_n_ops={res['holdout_n_ops']} | repeats={res['repeats']}")
    for seed, wins in res["search_winners"].items():
        print(f"  [Seed {seed} Train Winners (N={res['train_n_ops']}, B={res['search_budget']})]:")
        for st, info in wins.items():
            print(f"    {st:18s}: train_p50={info['train_p50_us']:7.2f}us | cfg={info['config']}")
    for rname, cands in res["holdout_summary"].items():
        print(f"\n--- Unseen Holdout: {rname} (N={res['holdout_n_ops']}) ---")
        base_us = cands["posix_criu_4k"]["p50_us"]
        base_bytes = cands["posix_criu_4k"]["snapshot_bytes"]
        for lbl, m in cands.items():
            spd = base_us / max(m["p50_us"], 1e-6)
            b_red = base_bytes / max(m["snapshot_bytes"], 1)
            print(
                f"  {lbl:20s} ({m['workers']}T): P50={m['p50_us']:8.2f}us P95={m['p95_us']:8.2f}us P99={m['p99_us']:8.2f}us "
                f"| ckpt={m['ckpt_p50_us']:7.2f}us rec={m['rec_p50_us']:7.2f}us | {spd:6.2f}x "
                f"| snap={m['snapshot_bytes']:9d}B ({b_red:5.1f}x smaller)"
            )
    print(f"\nArtifacts SHA-256: csv={res['csv_sha256']} search={res['search_sha256']} cu={res['cu_sha256']}")
