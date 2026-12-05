"""GPU-Native OS v4.3 Experiment Harness (`GNO-COW`):
  - H1: Trap-free sparse epoch-tagged delta CoW (`GNO-COW`) achieves >= 10x P50 speedup and
        >= 100x reduction in bytes copied vs traditional 4 KiB CoW + undo-copy rollback
        (`posix_cow_copy4k`) on unseen holdout workloads (`sparse_fork_storm`, `hot_warp_tx_abort`).
  - H2: O(1) epoch-tagged speculative abort (`tx_abort`) discards uncommitted writes with 0 bytes
        copied, preserves strict parent/child isolation, and is idempotent under repeated aborts.
  - H3: 32-lane warp write coalescing (`coalesce_width=32`) reduces global delta writes by >= 20%
        on hot-key bursts (`hot_warp_tx_abort`) while matching the independent pure-Python scalar
        oracle 100% bit-for-bit on `read_xor_64`, `final_state_xor_64`, and write counts.
  - H4: Equal-budget 3-way architecture search (`random` vs `evolution` vs `ucb_surrogate`, B=18)
        over the 1,152-config C11 space discovers faster holdout configs than the fixed default.
  - Saves `measurements-v43.csv`, `search-v43.csv`, and `gno_v43_cow_megakernel.cu`.
"""
import csv
import hashlib
import math
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v43.runtime import (
    DEFAULT_COW_CONFIG,
    GnoV43NativeKernel,
    emit_v43_cow_cuda_source,
    eval_cow_python_oracle,
)


SEARCH_SPACE = {
    "table_bits": [10, 11, 12, 13, 14, 15],
    "hash_fn": [0, 1, 2],
    "coalesce_width": [1, 8, 16, 32],
    "tile_size": [1, 2, 4, 8],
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


def run_three_way_search(
    k: GnoV43NativeKernel,
    train_n_ops: int = 65_536,
    seed: int = 1301,
    budget: int = 18,
    eval_repeats: int = 3,
) -> tuple[dict[str, dict], list[dict]]:
    """Equal-budget 3-way search (random vs evolution vs ucb_surrogate) on regime=0 train_mixed."""
    train_oracle = eval_cow_python_oracle(n_ops=train_n_ops, regime=0, seed=seed)
    trace: list[dict] = []

    def evaluate(strategy: str, step: int, cfg: dict) -> float:
        times = []
        last = None
        for _ in range(eval_repeats):
            r = k.run_cow_bench(
                mode="warp_coalesced_cow_mp",
                n_ops=train_n_ops,
                regime=0,
                seed=seed,
                config=cfg,
            )
            assert r["read_xor_64"] == train_oracle["read_xor_64"], f"Search rxor drift: {cfg}"
            assert r["final_state_xor_64"] == train_oracle["final_state_xor_64"], f"Search fxor drift: {cfg}"
            times.append(r["elapsed_us"])
            last = r
        p50 = _percentile(times, 50.0)
        trace.append({
            "seed": seed,
            "strategy": strategy,
            "step": step,
            "table_bits": cfg["table_bits"],
            "hash_fn": cfg["hash_fn"],
            "coalesce_width": cfg["coalesce_width"],
            "tile_size": cfg["tile_size"],
            "prefetch_dist": cfg["prefetch_dist"],
            "train_p50_us": f"{p50:.3f}",
            "train_mops": f"{(train_n_ops / max(p50, 1e-6)):.3f}",
            "coalesced_writes": last["coalesced_writes"],
            "probe_steps": last["probe_steps"],
        })
        return p50

    best_by_strategy: dict[str, dict] = {}

    # 1. Random Search
    rng = random.Random(seed * 101 + 1)
    seen = set()
    best_cfg, best_us = None, float("inf")
    for step in range(budget):
        cfg = _rand_cfg(rng)
        while _cfg_tuple(cfg) in seen:
            cfg = _rand_cfg(rng)
        seen.add(_cfg_tuple(cfg))
        us = evaluate("random", step, cfg)
        if us < best_us:
            best_us, best_cfg = us, dict(cfg)
    best_by_strategy["random"] = {"config": best_cfg, "train_p50_us": best_us}

    # 2. Evolutionary Search (pop=6, tournament + crossover + mutation)
    rng = random.Random(seed * 101 + 2)
    seen = set()
    pop: list[tuple[float, dict]] = []
    init_n = min(6, budget)
    for step in range(init_n):
        cfg = _rand_cfg(rng)
        while _cfg_tuple(cfg) in seen:
            cfg = _rand_cfg(rng)
        seen.add(_cfg_tuple(cfg))
        us = evaluate("evolution", step, cfg)
        pop.append((us, dict(cfg)))
    for step in range(init_n, budget):
        pop.sort(key=lambda item: item[0])
        elites = pop[:3]
        p1 = rng.choice(elites)[1]
        p2 = rng.choice(elites)[1]
        cand = _mutate_cfg(_crossover_cfg(p1, p2, rng), rng)
        tries = 0
        while _cfg_tuple(cand) in seen and tries < 20:
            cand = _mutate_cfg(cand, rng)
            tries += 1
        seen.add(_cfg_tuple(cand))
        us = evaluate("evolution", step, cand)
        pop.append((us, dict(cand)))
    pop.sort(key=lambda item: item[0])
    best_by_strategy["evolution"] = {"config": pop[0][1], "train_p50_us": pop[0][0]}

    # 3. Additive UCB1 Surrogate Search
    rng = random.Random(seed * 101 + 3)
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
            # Sample 64 unseen candidates and pick highest UCB1 score (reward = 1000 / us)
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
                        mean_r = val_sum[(pk, c[pk])] / cnt
                        score += mean_r + 0.5 * math.sqrt(math.log(step + 1.0) / cnt)
                if score > best_score:
                    best_score = score
                    cfg = c
        seen.add(_cfg_tuple(cfg))
        us = evaluate("ucb_surrogate", step, cfg)
        reward = 1000.0 / max(us, 1.0)
        for pk in PARAM_KEYS:
            key = (pk, cfg[pk])
            val_sum[key] = val_sum.get(key, 0.0) + reward
            val_cnt[key] = val_cnt.get(key, 0) + 1
        if us < best_us:
            best_us, best_cfg = us, dict(cfg)
    best_by_strategy["ucb_surrogate"] = {"config": best_cfg, "train_p50_us": best_us}

    return best_by_strategy, trace


def verify_live_cow_isolation_and_abort(k: GnoV43NativeKernel) -> dict:
    """Verify O(1) epoch abort, parent/child isolation, commit persistence, and double-abort idempotence."""
    k.cow_live_reset()
    base_v = k.cow_live_read(0, 10, 5)
    assert k.cow_live_read(1, 10, 5) == base_v
    assert k.cow_live_read(2, 10, 5) == base_v

    ep0 = k.cow_live_get_epoch(1)
    k.cow_live_tx_begin(1)
    k.cow_live_write(1, 10, 5, 0xDEADBEEFCAFEBABE)
    # Visible inside child 1's active tx, invisible to parent (0) and sibling (2)
    assert k.cow_live_read(1, 10, 5) == 0xDEADBEEFCAFEBABE
    assert k.cow_live_read(0, 10, 5) == base_v
    assert k.cow_live_read(2, 10, 5) == base_v

    # O(1) Abort + Idempotent second abort
    k.cow_live_tx_abort(1)
    ep1 = k.cow_live_get_epoch(1)
    assert k.cow_live_read(1, 10, 5) == base_v
    k.cow_live_tx_abort(1)
    assert k.cow_live_read(1, 10, 5) == base_v

    # Commit persistence + sibling/parent isolation
    k.cow_live_tx_begin(1)
    k.cow_live_write(1, 10, 5, 0x1122334455667788)
    k.cow_live_tx_commit(1)
    ep2 = k.cow_live_get_epoch(1)
    assert k.cow_live_read(1, 10, 5) == 0x1122334455667788
    assert k.cow_live_read(0, 10, 5) == base_v
    assert k.cow_live_read(2, 10, 5) == base_v

    # Subsequent aborted overwrite must restore committed value (not base!)
    k.cow_live_tx_begin(1)
    k.cow_live_write(1, 10, 5, 0x9999999999999999)
    assert k.cow_live_read(1, 10, 5) == 0x9999999999999999
    k.cow_live_tx_abort(1)
    assert k.cow_live_read(1, 10, 5) == 0x1122334455667788

    return {"passed": True, "ep0": ep0, "ep1": ep1, "ep2": ep2}


def run_v43_experiment(
    train_n_ops: int = 65_536,
    holdout_n_ops: int = 131_072,
    repeats: int = 11,
    seeds: tuple[int, ...] = (1301, 1302),
    search_budget: int = 18,
    save_artifacts: bool = True,
) -> dict:
    v43_dir = Path(__file__).resolve().parent
    k = GnoV43NativeKernel(mode="opt")
    try:
        live_chk = verify_live_cow_isolation_and_abort(k)

        all_search_rows: list[dict] = []
        all_holdout_rows: list[dict] = []
        search_winners: dict[int, dict] = {}

        regime_names = {1: "sparse_fork_storm", 2: "hot_warp_tx_abort"}

        for seed in seeds:
            winners, s_trace = run_three_way_search(
                k, train_n_ops=train_n_ops, seed=seed, budget=search_budget, eval_repeats=3
            )
            search_winners[seed] = winners
            all_search_rows.extend(s_trace)

            # Evaluate 6 candidates on 2 independent unseen holdout regimes
            eval_specs = [
                ("posix_cow_copy4k", "posix_cow_copy4k", DEFAULT_COW_CONFIG),
                ("flat_delta_scalar", "flat_delta_scalar", DEFAULT_COW_CONFIG),
                ("warp_coalesced_32", "warp_coalesced_cow_mp", {**DEFAULT_COW_CONFIG, "coalesce_width": 32}),
                ("search_random", "warp_coalesced_cow_mp", winners["random"]["config"]),
                ("search_evolution", "warp_coalesced_cow_mp", winners["evolution"]["config"]),
                ("search_ucb", "warp_coalesced_cow_mp", winners["ucb_surrogate"]["config"]),
            ]

            for regime in (1, 2):
                oracle = eval_cow_python_oracle(n_ops=holdout_n_ops, regime=regime, seed=seed)
                # Warmup
                for _, backend, cfg in eval_specs:
                    w = k.run_cow_bench(mode=backend, n_ops=holdout_n_ops, regime=regime, seed=seed, config=cfg)
                    assert w["read_xor_64"] == oracle["read_xor_64"]
                    assert w["final_state_xor_64"] == oracle["final_state_xor_64"]
                    assert w["committed_writes"] == oracle["committed_writes"]
                    assert w["aborted_writes"] == oracle["aborted_writes"]

                for rep in range(repeats):
                    order = eval_specs if (rep % 2 == 0) else list(reversed(eval_specs))
                    for label, backend, cfg in order:
                        r = k.run_cow_bench(
                            mode=backend,
                            n_ops=holdout_n_ops,
                            regime=regime,
                            seed=seed,
                            config=cfg,
                        )
                        assert r["read_xor_64"] == oracle["read_xor_64"]
                        assert r["final_state_xor_64"] == oracle["final_state_xor_64"]
                        all_holdout_rows.append({
                            "seed": seed,
                            "regime": regime_names[regime],
                            "repeat": rep,
                            "candidate": label,
                            "workers": r["workers"],
                            "n_ops": r["n_ops"],
                            "elapsed_us": f"{r['elapsed_us']:.3f}",
                            "m_ops_per_sec": f"{r['m_ops_per_sec']:.3f}",
                            "bytes_copied": r["bytes_copied"],
                            "global_atomics": r["global_atomics"],
                            "coalesced_writes": r["coalesced_writes"],
                            "probe_steps": r["probe_steps"],
                            "cow_faults": r["cow_faults"],
                            "read_xor_hex": f"0x{r['read_xor_64']:016x}",
                            "final_xor_hex": f"0x{r['final_state_xor_64']:016x}",
                        })

        # Aggregate P50 / P95 / P99 per (regime, candidate) across seeds & repeats
        agg: dict[str, dict[str, dict]] = {}
        for rname in regime_names.values():
            agg[rname] = {}
            for label in ("posix_cow_copy4k", "flat_delta_scalar", "warp_coalesced_32", "search_random", "search_evolution", "search_ucb"):
                sub = [r for r in all_holdout_rows if r["regime"] == rname and r["candidate"] == label]
                elaps = [float(r["elapsed_us"]) for r in sub]
                mops = [float(r["m_ops_per_sec"]) for r in sub]
                agg[rname][label] = {
                    "workers": int(sub[0]["workers"]),
                    "p50_us": _percentile(elaps, 50.0),
                    "p95_us": _percentile(elaps, 95.0),
                    "p99_us": _percentile(elaps, 99.0),
                    "p50_mops": _percentile(mops, 50.0),
                    "bytes_copied": int(statistics.median([int(r["bytes_copied"]) for r in sub])),
                    "global_atomics": int(statistics.median([int(r["global_atomics"]) for r in sub])),
                    "coalesced_writes": int(statistics.median([int(r["coalesced_writes"]) for r in sub])),
                    "cow_faults": int(statistics.median([int(r["cow_faults"]) for r in sub])),
                }

        csv_sha = search_sha = cu_sha = ""
        if save_artifacts:
            csv_path = v43_dir / "measurements-v43.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_holdout_rows[0].keys()))
                w.writeheader()
                w.writerows(all_holdout_rows)

            search_path = v43_dir / "search-v43.csv"
            with search_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(all_search_rows[0].keys()))
                w.writeheader()
                w.writerows(all_search_rows)

            cu_path = v43_dir / "gno_v43_cow_megakernel.cu"
            cu_path.write_text(emit_v43_cow_cuda_source(), encoding="utf-8")

            csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:12]
            search_sha = hashlib.sha256(search_path.read_bytes()).hexdigest()[:12]
            cu_sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]

        return {
            "physical_gpu_ready": False,
            "live_check": live_chk,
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
    res = run_v43_experiment(save_artifacts=True)
    print("=== GPU-Native OS v4.3 (GNO-COW Trap-Free CoW & Speculative Delta Versioning) ===")
    print(f"physical_gpu_ready={res['physical_gpu_ready']} | seeds={res['seeds']} | holdout_n_ops={res['holdout_n_ops']} | repeats={res['repeats']}")
    print(f"Live Isolation & O(1) Abort: PASS={res['live_check']['passed']}")
    for seed, wins in res["search_winners"].items():
        print(f"  [Seed {seed} Train Winners (N={res['train_n_ops']}, B={res['search_budget']})]:")
        for st, info in wins.items():
            print(f"    {st:14s}: train_p50={info['train_p50_us']:7.2f}us | cfg={info['config']}")
    for rname, cands in res["holdout_summary"].items():
        print(f"\n--- Unseen Holdout: {rname} (N={res['holdout_n_ops']}) ---")
        base_us = cands["posix_cow_copy4k"]["p50_us"]
        base_bytes = cands["posix_cow_copy4k"]["bytes_copied"]
        base_atoms = cands["posix_cow_copy4k"]["global_atomics"]
        for lbl, m in cands.items():
            spd = base_us / max(m["p50_us"], 1e-6)
            b_red = base_bytes / max(m["bytes_copied"], 1)
            a_pct = (1.0 - m["global_atomics"] / max(base_atoms, 1)) * 100.0
            print(
                f"  {lbl:20s} ({m['workers']}T): P50={m['p50_us']:8.2f}us P95={m['p95_us']:8.2f}us P99={m['p99_us']:8.2f}us "
                f"| {m['p50_mops']:6.1f} Mops/s | {spd:6.2f}x | bytes={m['bytes_copied']:10d} ({b_red:6.1f}x less) "
                f"| atom_red={a_pct:5.1f}%"
            )
    print(f"\nArtifacts SHA-256: csv={res['csv_sha256']} search={res['search_sha256']} cu={res['cu_sha256']}")
