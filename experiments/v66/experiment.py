"""GPU-Native OS v6.6 (`GNO-XACTOR-MPMC-REG`) Experiment Suite.

Part 1 (H1 — Hybrid Spin-Then-Yield P99 Tail Latency Control):
  `n_msgs = 32,768`, `128 B/msg`, `20 samples/cand` (2 seeds x 10 repeats) on `epoch_revoke` & `bidir_rpc`,
  comparing `yield_after_spins in {0 (pure spin), 64, 256, 1024}`.

Part 2 (H2 — 4-Producer -> 1-Consumer Capability Service Mesh `mpsc_mesh`):
  `n_msgs = 32,768` (`8,192`/producer, `128 B/msg`, `14 samples/cand`),
  comparing `posix_mpsc_mutex` vs `gno_mpsc_cas` vs `gno_mpsc_sharded`.

Part 3 (H3 — Strictly Equal-Budget `B = 18` Regularized Median-of-3 UCB Search):
  Trained on mini-train `n_msgs = 4,096`, `epoch_revoke`, `128 B/msg`:
    - `search_random`  : 18 single-sample random evals
    - `search_ucb_raw` : 18 single-sample unregularized UCB evals (v6.5 baseline)
    - `search_reg_ucb` : 6 candidates x median-of-3 evals (= 18 total evals) with
                         objective `log(median_us) + 0.15 * log1p(atomic_pubs)`
  Validated on unseen 8x-scale / 2x-payload holdouts (`n_msgs = 32,768`, `256 B/msg`, `bidir_rpc` & `mpsc_mesh`).
"""
import csv
import hashlib
import math
import os
import random
import statistics
from typing import Any, Dict, List, Tuple

from experiments.v66.runtime import GnoV66MpmcKernel, eval_v66_python_oracle

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def _pct(vals: List[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def _search_space() -> List[Dict[str, int]]:
    space = []
    for bs in (1, 4, 16, 64):
        for rs in (256, 1024, 4096):
            for ya in (0, 256):
                space.append({
                    "num_producers": 1, "ring_size": rs, "batch_size": bs,
                    "slice_len": 16, "num_epochs": 8, "yield_after_spins": ya,
                    "use_simd_payload": 1,
                })
    return space


def _key(c: Dict[str, int]) -> Tuple[int, int, int]:
    return (c["batch_size"], c["ring_size"], c["yield_after_spins"])


def _run_random_search(k: GnoV66MpmcKernel, budget: int, seed: int) -> Dict[str, int]:
    rng = random.Random(seed)
    space = _search_space()
    chosen = rng.sample(space, min(budget, len(space)))
    best_cfg, best_us = chosen[0], float("inf")
    for cfg in chosen:
        r = k.run_bench(mode="gno_mpsc_sharded", workload="epoch_revoke", n_msgs=4096, seed=seed, config=cfg)
        if r["elapsed_us"] < best_us:
            best_us = r["elapsed_us"]
            best_cfg = cfg
    return dict(best_cfg)


def _run_ucb_raw(k: GnoV66MpmcKernel, budget: int, seed: int) -> Dict[str, int]:
    rng = random.Random(seed + 77)
    space = _search_space()
    anchors = [
        {"num_producers": 1, "ring_size": 256, "batch_size": 1, "slice_len": 16, "num_epochs": 8, "yield_after_spins": 0, "use_simd_payload": 1},
        {"num_producers": 1, "ring_size": 1024, "batch_size": 4, "slice_len": 16, "num_epochs": 8, "yield_after_spins": 256, "use_simd_payload": 1},
        {"num_producers": 1, "ring_size": 1024, "batch_size": 16, "slice_len": 16, "num_epochs": 8, "yield_after_spins": 0, "use_simd_payload": 1},
        {"num_producers": 1, "ring_size": 4096, "batch_size": 64, "slice_len": 16, "num_epochs": 8, "yield_after_spins": 256, "use_simd_payload": 1},
    ]
    obs: List[Tuple[Dict[str, int], float]] = []
    seen = set()
    for cfg in anchors:
        r = k.run_bench(mode="gno_mpsc_sharded", workload="epoch_revoke", n_msgs=4096, seed=seed, config=cfg)
        obs.append((cfg, r["elapsed_us"]))
        seen.add(_key(cfg))

    for _ in range(len(anchors), budget):
        best_cand, best_score = None, -float("inf")
        for cand in space:
            if _key(cand) in seen:
                continue
            num, den, min_d = 0.0, 0.0, 10.0
            for oc, ous in obs:
                d = (
                    abs(math.log2(cand["batch_size"]) - math.log2(oc["batch_size"])) / 6.0
                    + (0.0 if cand["ring_size"] == oc["ring_size"] else 0.35)
                    + (0.0 if cand["yield_after_spins"] == oc["yield_after_spins"] else 0.25)
                )
                min_d = min(min_d, d)
                w = math.exp(-3.0 * d)
                num += w * (-math.log(max(ous, 1.0)))
                den += w
            score = (num / max(den, 1e-9)) + 0.15 * min_d + rng.uniform(0.0, 1e-4)
            if score > best_score:
                best_score = score
                best_cand = cand
        if best_cand is None:
            break
        r = k.run_bench(mode="gno_mpsc_sharded", workload="epoch_revoke", n_msgs=4096, seed=seed, config=best_cand)
        obs.append((best_cand, r["elapsed_us"]))
        seen.add(_key(best_cand))

    obs.sort(key=lambda x: x[1])
    return dict(obs[0][0])


def _run_reg_ucb_med3(k: GnoV66MpmcKernel, total_budget: int, seed: int) -> Dict[str, int]:
    """Regularized Median-of-3 UCB under strictly equal total evaluation budget (`total_budget // 3` configs x 3 evals)."""
    n_cands = max(4, total_budget // 3)
    rng = random.Random(seed + 133)
    space = _search_space()
    anchors = [
        {"num_producers": 1, "ring_size": 256, "batch_size": 1, "slice_len": 16, "num_epochs": 8, "yield_after_spins": 256, "use_simd_payload": 1},
        {"num_producers": 1, "ring_size": 1024, "batch_size": 16, "slice_len": 16, "num_epochs": 8, "yield_after_spins": 256, "use_simd_payload": 1},
        {"num_producers": 1, "ring_size": 4096, "batch_size": 64, "slice_len": 16, "num_epochs": 8, "yield_after_spins": 256, "use_simd_payload": 1},
    ]

    def _eval_med3(cfg: Dict[str, int]) -> float:
        times, pubs = [], []
        for r_i in range(3):
            res = k.run_bench(mode="gno_mpsc_sharded", workload="epoch_revoke", n_msgs=4096, seed=seed + r_i, config=cfg)
            times.append(res["elapsed_us"])
            pubs.append(res["atomic_pubs"])
        med_us = statistics.median(times)
        med_pubs = statistics.median(pubs)
        # Regularized objective: penalize excessive atomic publishes so config transfers to bidir_rpc & MPSC!
        return math.log(max(med_us, 1.0)) + 0.15 * math.log1p(med_pubs)

    obs: List[Tuple[Dict[str, int], float]] = []
    seen = set()
    for cfg in anchors:
        loss = _eval_med3(cfg)
        obs.append((cfg, loss))
        seen.add(_key(cfg))

    for _ in range(len(anchors), n_cands):
        best_cand, best_score = None, -float("inf")
        for cand in space:
            if _key(cand) in seen:
                continue
            num, den, min_d = 0.0, 0.0, 10.0
            for oc, oloss in obs:
                d = (
                    abs(math.log2(cand["batch_size"]) - math.log2(oc["batch_size"])) / 6.0
                    + (0.0 if cand["ring_size"] == oc["ring_size"] else 0.35)
                    + (0.0 if cand["yield_after_spins"] == oc["yield_after_spins"] else 0.25)
                )
                min_d = min(min_d, d)
                w = math.exp(-3.0 * d)
                num += w * (-oloss)
                den += w
            score = (num / max(den, 1e-9)) + 0.12 * min_d + rng.uniform(0.0, 1e-4)
            if score > best_score:
                best_score = score
                best_cand = cand
        if best_cand is None:
            break
        loss = _eval_med3(best_cand)
        obs.append((best_cand, loss))
        seen.add(_key(best_cand))

    obs.sort(key=lambda x: x[1])
    return dict(obs[0][0])


def run_experiment(n_msgs: int = 32_768) -> Dict[str, Any]:
    seeds = [4601, 4602]
    k = GnoV66MpmcKernel()
    try:
        # Warmup
        k.run_bench(mode="gno_mpsc_sharded", workload="mpsc_mesh", n_msgs=2048, seed=4601)

        rows: List[Dict[str, Any]] = []
        cross_mismatches = 0
        total_checked = 0

        # PART 1: Hybrid Spin-Then-Yield P99 Tail Latency Control (20 samples/cand)
        p1_cands = [
            ("spin_pure_0", 0),
            ("yield_64", 64),
            ("yield_256", 256),
            ("yield_1024", 1024),
        ]
        for wl in ("epoch_revoke", "bidir_rpc"):
            for seed in seeds:
                ref_sig = None
                for rep in range(10):
                    order = p1_cands[rep % len(p1_cands):] + p1_cands[:rep % len(p1_cands)]
                    for cname, ya in order:
                        cfg = {
                            "num_producers": 1, "ring_size": 1024, "batch_size": 64,
                            "slice_len": 16, "num_epochs": 8, "yield_after_spins": ya,
                            "use_simd_payload": 1,
                        }
                        r = k.run_bench(mode="gno_mpsc_sharded", workload=wl, n_msgs=n_msgs, seed=seed, config=cfg)
                        sig = (r["ipc_xor_64"], r["rpc_xor_64"], r["epoch_xor_64"], r["msgs_delivered"], r["cap_faults"])
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        total_checked += 1
                        rows.append({
                            "suite": "p99_backoff", "workload": wl, "seed": seed, "repeat": rep,
                            "candidate": cname, "ring_size": r["ring_size"], "batch_size": r["batch_size"],
                            "slice_len": r["slice_len"], "yield_after": ya,
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "effective_gb_per_sec": round(r["effective_gb_per_sec"], 3),
                            "payload_copied_bytes": r["payload_copied_bytes"],
                            "atomic_pubs": r["atomic_pubs"], "cas_retries": r["cas_retries"],
                            "hot_alloc_calls": r["hot_alloc_calls"], "yields_issued": r["yields_issued"],
                        })

        # PART 2: 4-Producer -> 1-Consumer Capability Service Mesh (14 samples/cand)
        p2_cands = [
            ("posix_mpsc_mutex", "posix_mpsc_mutex", {"num_producers": 4, "ring_size": 1024, "batch_size": 64, "slice_len": 16, "num_epochs": 8, "yield_after_spins": 0, "use_simd_payload": 0}),
            ("gno_mpsc_cas", "gno_mpsc_cas", {"num_producers": 4, "ring_size": 1024, "batch_size": 64, "slice_len": 16, "num_epochs": 8, "yield_after_spins": 256, "use_simd_payload": 1}),
            ("gno_mpsc_sharded", "gno_mpsc_sharded", {"num_producers": 4, "ring_size": 1024, "batch_size": 64, "slice_len": 16, "num_epochs": 8, "yield_after_spins": 256, "use_simd_payload": 1}),
        ]
        for seed in seeds:
            ref_sig = None
            for rep in range(7):
                order = p2_cands[rep % len(p2_cands):] + p2_cands[:rep % len(p2_cands)]
                for cname, mode, cfg in order:
                    r = k.run_bench(mode=mode, workload="mpsc_mesh", n_msgs=n_msgs, seed=seed, config=cfg)
                    sig = (r["ipc_xor_64"], r["rpc_xor_64"], r["epoch_xor_64"], r["msgs_delivered"], r["cap_faults"])
                    if ref_sig is None:
                        ref_sig = sig
                    elif sig != ref_sig:
                        cross_mismatches += 1
                    total_checked += 1
                    rows.append({
                        "suite": "mpsc_mesh_4p", "workload": "mpsc_mesh", "seed": seed, "repeat": rep,
                        "candidate": cname, "ring_size": r["ring_size"], "batch_size": r["batch_size"],
                        "slice_len": r["slice_len"], "yield_after": cfg["yield_after_spins"],
                        "elapsed_us": round(r["elapsed_us"], 3),
                        "effective_gb_per_sec": round(r["effective_gb_per_sec"], 3),
                        "payload_copied_bytes": r["payload_copied_bytes"],
                        "atomic_pubs": r["atomic_pubs"], "cas_retries": r["cas_retries"],
                        "hot_alloc_calls": r["hot_alloc_calls"], "yields_issued": r["yields_issued"],
                    })

        # PART 3: Equal-Budget B=18 Regularized Median-of-3 UCB vs Raw UCB vs Random -> Unseen 256B Holdout
        reg_cfg = _run_reg_ucb_med3(k, total_budget=18, seed=4601)
        raw_cfg = _run_ucb_raw(k, budget=18, seed=4601)
        rnd_cfg = _run_random_search(k, budget=18, seed=4601)

        p3_cands = [
            ("search_random", rnd_cfg),
            ("search_ucb_raw", raw_cfg),
            ("search_reg_ucb", reg_cfg),
        ]
        for wl in ("bidir_rpc", "mpsc_mesh"):
            np = 4 if wl == "mpsc_mesh" else 1
            for seed in seeds:
                ref_sig = None
                for rep in range(5):
                    for cname, scfg in p3_cands:
                        cfg = dict(scfg, num_producers=np, slice_len=32)
                        r = k.run_bench(mode="gno_mpsc_sharded", workload=wl, n_msgs=n_msgs, seed=seed, config=cfg)
                        sig = (r["ipc_xor_64"], r["rpc_xor_64"], r["epoch_xor_64"], r["msgs_delivered"], r["cap_faults"])
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        total_checked += 1
                        rows.append({
                            "suite": "holdout_reg_search", "workload": wl, "seed": seed, "repeat": rep,
                            "candidate": cname, "ring_size": r["ring_size"], "batch_size": r["batch_size"],
                            "slice_len": r["slice_len"], "yield_after": cfg["yield_after_spins"],
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "effective_gb_per_sec": round(r["effective_gb_per_sec"], 3),
                            "payload_copied_bytes": r["payload_copied_bytes"],
                            "atomic_pubs": r["atomic_pubs"], "cas_retries": r["cas_retries"],
                            "hot_alloc_calls": r["hot_alloc_calls"], "yields_issued": r["yields_issued"],
                        })

        # Independent pure-Python oracle check across all 3 workloads & all 3 MPSC modes
        oracle_mismatches = 0
        oracle_checked = 0
        for wl in ("epoch_revoke", "bidir_rpc"):
            o = eval_v66_python_oracle(workload=wl, n_msgs=2048, seed=4601, num_producers=1, slice_len=16, num_epochs=8)
            r = k.run_bench(mode="gno_mpsc_sharded", workload=wl, n_msgs=2048, seed=4601, config={"num_producers": 1, "batch_size": 16, "yield_after_spins": 256})
            if (r["ipc_xor_64"], r["rpc_xor_64"], r["epoch_xor_64"], r["msgs_delivered"], r["cap_faults"]) != (
                o["ipc_xor_64"], o["rpc_xor_64"], o["epoch_xor_64"], o["msgs_delivered"], o["cap_faults"]
            ):
                oracle_mismatches += 1
            oracle_checked += 1

        om = eval_v66_python_oracle(workload="mpsc_mesh", n_msgs=2048, seed=4601, num_producers=4, slice_len=16, num_epochs=8)
        for mode in ("posix_mpsc_mutex", "gno_mpsc_cas", "gno_mpsc_sharded"):
            r = k.run_bench(mode=mode, workload="mpsc_mesh", n_msgs=2048, seed=4601, config={"num_producers": 4, "batch_size": 16, "yield_after_spins": 256})
            if (r["ipc_xor_64"], r["epoch_xor_64"], r["msgs_delivered"], r["cap_faults"]) != (
                om["ipc_xor_64"], om["epoch_xor_64"], om["msgs_delivered"], om["cap_faults"]
            ):
                oracle_mismatches += 1
            oracle_checked += 1

        csv_path = os.path.join(OUT_DIR, "measurements-v66.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        def _sha12(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(
            f"GNO-XACTOR-MPMC-REG v6.6 Verification | cross_mismatches={cross_mismatches}/{total_checked} | "
            f"oracle_mismatches={oracle_mismatches}/{oracle_checked} | physical_gpu_ready=false"
        )
        print(
            f"Artifacts SHA256 | measurements-v66.csv={_sha12(csv_path)} ({len(rows)} rows) | "
            f"v66_kernel.c={_sha12(os.path.join(OUT_DIR, 'v66_kernel.c'))}"
        )
        print(f"Search Selected (B=18) | RegUCB-Med3={reg_cfg} | RawUCB={raw_cfg} | Random={rnd_cfg}")

        print("\n=== PART 1: Hybrid Spin-Yield P99 Tail Latency Control (n_msgs=32,768, 128B/msg, 20 samples/cand) ===")
        for wl in ("epoch_revoke", "bidir_rpc"):
            wrows = [r for r in rows if r["suite"] == "p99_backoff" and r["workload"] == wl]
            p99_pure = _pct([r["elapsed_us"] for r in wrows if r["candidate"] == "spin_pure_0"], 0.99)
            print(f"\n--- {wl} ---")
            for cname, _ in p1_cands:
                crows = [r for r in wrows if r["candidate"] == cname]
                vals = [r["elapsed_us"] for r in crows]
                p50, p95, p99 = statistics.median(vals), _pct(vals, 0.95), _pct(vals, 0.99)
                ymed = statistics.median(r["yields_issued"] for r in crows)
                print(f"  {cname:14s} P50={p50:7.1f}us P95={p95:7.1f}us P99={p99:7.1f}us ({p99_pure/p99:5.2f}x P99) yields={ymed:6.0f}")

        print("\n=== PART 2: 4-Producer -> 1-Consumer Capability Service Mesh (n_msgs=32,768, 128B/msg, 14 samples/cand) ===")
        mrows = [r for r in rows if r["suite"] == "mpsc_mesh_4p"]
        p50_mut = statistics.median(r["elapsed_us"] for r in mrows if r["candidate"] == "posix_mpsc_mutex")
        p50_cas = statistics.median(r["elapsed_us"] for r in mrows if r["candidate"] == "gno_mpsc_cas")
        for cname, _, _ in p2_cands:
            crows = [r for r in mrows if r["candidate"] == cname]
            vals = [r["elapsed_us"] for r in crows]
            p50, p95, p99 = statistics.median(vals), _pct(vals, 0.95), _pct(vals, 0.99)
            gbps = statistics.median(r["effective_gb_per_sec"] for r in crows)
            cpy = crows[0]["payload_copied_bytes"]
            casr = statistics.median(r["cas_retries"] for r in crows)
            apub = statistics.median(r["atomic_pubs"] for r in crows)
            alc = crows[0]["hot_alloc_calls"]
            print(
                f"  {cname:17s} P50={p50:7.1f}us P95={p95:7.1f}us P99={p99:7.1f}us "
                f"({p50_mut/p50:5.2f}x mutex, {p50_cas/p50:4.2f}x CAS) {gbps:4.2f} GB/s "
                f"copy={cpy:7d}B cas_ret={casr:6.0f} apub={apub:6.0f} alloc={alc:5d}"
            )

        print("\n=== PART 3: Equal-Budget B=18 Regularized Search -> Unseen 256B/msg Holdout (10 samples/cand) ===")
        for wl in ("bidir_rpc", "mpsc_mesh"):
            wrows = [r for r in rows if r["suite"] == "holdout_reg_search" and r["workload"] == wl]
            print(f"\n--- {wl} [unseen 256B/msg] ---")
            for cname, _ in p3_cands:
                crows = [r for r in wrows if r["candidate"] == cname]
                vals = [r["elapsed_us"] for r in crows]
                p50, p95, p99 = statistics.median(vals), _pct(vals, 0.95), _pct(vals, 0.99)
                gbps = statistics.median(r["effective_gb_per_sec"] for r in crows)
                print(
                    f"  {cname:15s} P50={p50:7.1f}us P95={p95:7.1f}us P99={p99:7.1f}us "
                    f"{gbps:5.2f} GB/s (rs={crows[0]['ring_size']} bs={crows[0]['batch_size']} ya={crows[0]['yield_after']})"
                )
        return {"cross_mismatches": cross_mismatches, "oracle_mismatches": oracle_mismatches}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
