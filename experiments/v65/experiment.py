"""GPU-Native OS v6.5 (`GNO-XACTOR-IPC`) Cross-Actor IPC Benchmark & Equal-Budget Search.

Part 1 — Controlled Cross-Thread IPC Comparison (`n_msgs = 32,768`, `slice_len = 16` = 128 B/msg, `E = 8`, 14 samples/cand):
  - `posix_pipe`       : Real Linux `pipe()` syscalls (`write`/`read`) + kernel copy
  - `posix_mutex`      : `pthread_mutex_t`/`pthread_cond_t` + `malloc`/`memcpy`/`free`
  - `gno_lf_b1_scalar` : Lock-free 64B-padded capability arena ring, `batch=1`, scalar payload/MAC
  - `gno_lf_b16_simd`  : Lock-free capability arena ring, `batch=16`, AVX-512DQ 8-wide payload/MAC
  - `gno_lf_b64_simd`  : Lock-free capability arena ring, `batch=64`, AVX-512DQ 8-wide payload/MAC

Part 2 — Equal-Budget Autonomous Parameter Search (`B = 12` evals on mini-train `n_msgs = 4,096`, `spsc_pipe`, `slice_len = 16`)
         validated on unseen 8x-scale / 2x-payload holdout (`n_msgs = 32,768`, `slice_len = 32` = 256 B/msg, `epoch_revoke` & `bidir_rpc`):
  - `random_search` vs `ucb_bandit_search` over `(batch_size in {1,4,16,64}, ring_size in {256,1024,4096}, spin_pause in {0,1})`
"""
import csv
import hashlib
import math
import os
import random
import statistics
from typing import Any, Dict, List, Tuple

from experiments.v65.runtime import GnoV65XActorKernel, eval_xactor_python_oracle

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKLOADS = ["spsc_pipe", "epoch_revoke", "bidir_rpc"]


def _pct(vals: List[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def _search_space() -> List[Dict[str, int]]:
    space = []
    for bs in (1, 4, 16, 64):
        for rs in (256, 1024, 4096):
            for sp in (0, 1):
                space.append({
                    "ring_size": rs, "batch_size": bs, "slice_len": 16,
                    "num_epochs": 8, "spin_pause": sp, "use_simd_payload": 1,
                })
    return space


def _run_random_search(k: GnoV65XActorKernel, budget: int, seed: int) -> Dict[str, int]:
    rng = random.Random(seed)
    space = _search_space()
    chosen = rng.sample(space, min(budget, len(space)))
    best_cfg, best_us = chosen[0], float("inf")
    for cfg in chosen:
        r = k.run_bench(mode="gno_lf_ring", workload="spsc_pipe", n_msgs=4096, seed=seed, config=cfg)
        if r["elapsed_us"] < best_us:
            best_us = r["elapsed_us"]
            best_cfg = cfg
    return dict(best_cfg)


def _run_ucb_search(k: GnoV65XActorKernel, budget: int, seed: int) -> Dict[str, int]:
    """Structured factor-aware UCB search over (batch_size, ring_size, spin_pause) under equal budget."""
    rng = random.Random(seed + 99)
    space = _search_space()
    # Evaluate 4 diverse Latin-hypercube anchors first, then greedily exploit + explore via factor UCB
    anchors = [
        {"ring_size": 256, "batch_size": 1, "slice_len": 16, "num_epochs": 8, "spin_pause": 1, "use_simd_payload": 1},
        {"ring_size": 1024, "batch_size": 4, "slice_len": 16, "num_epochs": 8, "spin_pause": 0, "use_simd_payload": 1},
        {"ring_size": 1024, "batch_size": 16, "slice_len": 16, "num_epochs": 8, "spin_pause": 1, "use_simd_payload": 1},
        {"ring_size": 4096, "batch_size": 64, "slice_len": 16, "num_epochs": 8, "spin_pause": 0, "use_simd_payload": 1},
    ]
    obs: List[Tuple[Dict[str, int], float]] = []
    seen = set()

    def _key(c: Dict[str, int]) -> Tuple[int, int, int]:
        return (c["batch_size"], c["ring_size"], c["spin_pause"])

    for cfg in anchors:
        r = k.run_bench(mode="gno_lf_ring", workload="spsc_pipe", n_msgs=4096, seed=seed, config=cfg)
        obs.append((cfg, r["elapsed_us"]))
        seen.add(_key(cfg))

    for step in range(len(anchors), budget):
        # Score unvisited candidates by inverse-distance weighted mean + UCB bonus
        best_cand, best_score = None, -float("inf")
        for cand in space:
            if _key(cand) in seen:
                continue
            num, den = 0.0, 0.0
            min_d = 10.0
            for oc, ous in obs:
                d = (
                    (0.0 if cand["batch_size"] == oc["batch_size"] else abs(math.log2(cand["batch_size"]) - math.log2(oc["batch_size"])) / 6.0)
                    + (0.0 if cand["ring_size"] == oc["ring_size"] else 0.35)
                    + (0.0 if cand["spin_pause"] == oc["spin_pause"] else 0.25)
                )
                min_d = min(min_d, d)
                w = math.exp(-3.0 * d)
                num += w * (-math.log(max(ous, 1.0)))
                den += w
            pred = num / max(den, 1e-9)
            score = pred + 0.15 * min_d + rng.uniform(0.0, 1e-4)
            if score > best_score:
                best_score = score
                best_cand = cand
        if best_cand is None:
            break
        r = k.run_bench(mode="gno_lf_ring", workload="spsc_pipe", n_msgs=4096, seed=seed, config=best_cand)
        obs.append((best_cand, r["elapsed_us"]))
        seen.add(_key(best_cand))

    obs.sort(key=lambda x: x[1])
    return dict(obs[0][0])


def run_experiment(n_msgs: int = 32_768, repeats: int = 7) -> Dict[str, Any]:
    seeds = [4501, 4502]
    k = GnoV65XActorKernel()
    try:
        # Warmup
        k.run_bench(mode="gno_lf_ring", workload="spsc_pipe", n_msgs=2048, seed=4501)

        base = {"ring_size": 1024, "slice_len": 16, "num_epochs": 8, "spin_pause": 1}
        cands = [
            ("posix_pipe", "posix_pipe", dict(base, batch_size=16, use_simd_payload=0)),
            ("posix_mutex", "posix_mutex", dict(base, batch_size=16, use_simd_payload=0)),
            ("gno_lf_b1_sc", "gno_lf_ring", dict(base, batch_size=1, use_simd_payload=0)),
            ("gno_lf_b16_v", "gno_lf_ring", dict(base, batch_size=16, use_simd_payload=1)),
            ("gno_lf_b64_v", "gno_lf_ring", dict(base, batch_size=64, use_simd_payload=1)),
        ]

        rows: List[Dict[str, Any]] = []
        cross_mismatches = 0
        total_checked = 0

        for wl in WORKLOADS:
            for seed in seeds:
                ref_sig = None
                for rep in range(repeats):
                    order = cands[rep % len(cands):] + cands[:rep % len(cands)]
                    for cname, mode, cfg in order:
                        r = k.run_bench(mode=mode, workload=wl, n_msgs=n_msgs, seed=seed, config=cfg)
                        sig = (
                            r["ipc_xor_64"], r["rpc_xor_64"], r["epoch_xor_64"],
                            r["msgs_delivered"], r["cap_faults"], r["epochs_synced"],
                        )
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        total_checked += 1
                        rows.append({
                            "suite": "xactor_ipc", "workload": wl, "seed": seed, "repeat": rep,
                            "candidate": cname, "ring_size": r["ring_size"], "batch_size": r["batch_size"],
                            "slice_len": r["slice_len"], "elapsed_us": round(r["elapsed_us"], 3),
                            "msgs_per_sec": round(r["msgs_per_sec"], 1),
                            "effective_gb_per_sec": round(r["effective_gb_per_sec"], 3),
                            "payload_copied_bytes": r["payload_copied_bytes"],
                            "syscalls_issued": r["syscalls_issued"],
                            "atomic_pubs": r["atomic_pubs"],
                            "hot_alloc_calls": r["hot_alloc_calls"],
                            "cap_faults": r["cap_faults"],
                        })

        # Part 2: Equal-budget search (B=12 on mini-train n_msgs=4,096, slice_len=16) -> Unseen 2x-payload Holdout
        ucb_cfg = _run_ucb_search(k, budget=12, seed=4501)
        rnd_cfg = _run_random_search(k, budget=12, seed=4501)

        holdout_cands = [
            ("posix_pipe_ho", "posix_pipe", {"ring_size": 1024, "batch_size": 16, "slice_len": 32, "num_epochs": 8, "spin_pause": 1, "use_simd_payload": 0}),
            ("search_random", "gno_lf_ring", dict(rnd_cfg, slice_len=32)),
            ("search_ucb", "gno_lf_ring", dict(ucb_cfg, slice_len=32)),
        ]
        for wl in ("epoch_revoke", "bidir_rpc"):
            for seed in seeds:
                ref_sig = None
                for rep in range(5):
                    for cname, mode, cfg in holdout_cands:
                        r = k.run_bench(mode=mode, workload=wl, n_msgs=n_msgs, seed=seed, config=cfg)
                        sig = (
                            r["ipc_xor_64"], r["rpc_xor_64"], r["epoch_xor_64"],
                            r["msgs_delivered"], r["cap_faults"], r["epochs_synced"],
                        )
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        total_checked += 1
                        rows.append({
                            "suite": "holdout_2x_payload", "workload": wl, "seed": seed, "repeat": rep,
                            "candidate": cname, "ring_size": r["ring_size"], "batch_size": r["batch_size"],
                            "slice_len": r["slice_len"], "elapsed_us": round(r["elapsed_us"], 3),
                            "msgs_per_sec": round(r["msgs_per_sec"], 1),
                            "effective_gb_per_sec": round(r["effective_gb_per_sec"], 3),
                            "payload_copied_bytes": r["payload_copied_bytes"],
                            "syscalls_issued": r["syscalls_issued"],
                            "atomic_pubs": r["atomic_pubs"],
                            "hot_alloc_calls": r["hot_alloc_calls"],
                            "cap_faults": r["cap_faults"],
                        })

        # Independent pure-Python oracle check across all 3 workloads x 3 modes
        oracle_mismatches = 0
        oracle_checked = 0
        for wl in WORKLOADS:
            o = eval_xactor_python_oracle(workload=wl, n_msgs=2048, seed=4501, slice_len=16, num_epochs=8)
            for mode in ("posix_pipe", "posix_mutex", "gno_lf_ring"):
                r = k.run_bench(mode=mode, workload=wl, n_msgs=2048, seed=4501, config=dict(base, batch_size=16, use_simd_payload=1))
                if (r["ipc_xor_64"], r["rpc_xor_64"], r["epoch_xor_64"], r["msgs_delivered"], r["cap_faults"], r["epochs_synced"]) != (
                    o["ipc_xor_64"], o["rpc_xor_64"], o["epoch_xor_64"], o["msgs_delivered"], o["cap_faults"], o["epochs_synced"]
                ):
                    oracle_mismatches += 1
                oracle_checked += 1

        csv_path = os.path.join(OUT_DIR, "measurements-v65.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        def _sha12(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(
            f"GNO-XACTOR-IPC v6.5 Verification | cross_mismatches={cross_mismatches}/{total_checked} | "
            f"oracle_mismatches={oracle_mismatches}/{oracle_checked} | physical_gpu_ready=false"
        )
        print(
            f"Artifacts SHA256 | measurements-v65.csv={_sha12(csv_path)} ({len(rows)} rows) | "
            f"v65_kernel.c={_sha12(os.path.join(OUT_DIR, 'v65_kernel.c'))}"
        )
        print(f"Search Selected (B=12) | UCB={ucb_cfg} | Random={rnd_cfg}")

        print("\n=== PART 1: Cross-Actor IPC Comparison (n_msgs=32,768, 128B/msg, E=8, 14 samples/cand) ===")
        for wl in WORKLOADS:
            wrows = [r for r in rows if r["suite"] == "xactor_ipc" and r["workload"] == wl]
            p50_pipe = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_pipe")
            p50_mut = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_mutex")
            print(f"\n--- {wl} ---")
            for cname, _, _ in cands:
                crows = [r for r in wrows if r["candidate"] == cname]
                vals = [r["elapsed_us"] for r in crows]
                p50, p95, p99 = statistics.median(vals), _pct(vals, 0.95), _pct(vals, 0.99)
                gbps = statistics.median(r["effective_gb_per_sec"] for r in crows)
                cpy = crows[0]["payload_copied_bytes"]
                sys_c = crows[0]["syscalls_issued"]
                apub = crows[0]["atomic_pubs"]
                alc = crows[0]["hot_alloc_calls"]
                print(
                    f"  {cname:14s} P50={p50:8.1f}us P95={p95:8.1f}us P99={p99:8.1f}us "
                    f"({p50_pipe/p50:5.2f}x pipe, {p50_mut/p50:5.2f}x mutex) "
                    f"{gbps:5.2f} GB/s copy={cpy:8d}B sys={sys_c:6d} apub={apub:6d} alloc={alc:5d}"
                )

        print("\n=== PART 2: Unseen 2x-Payload Holdout (n_msgs=32,768, 256B/msg, 10 samples/cand) ===")
        for wl in ("epoch_revoke", "bidir_rpc"):
            wrows = [r for r in rows if r["suite"] == "holdout_2x_payload" and r["workload"] == wl]
            p50_pipe = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_pipe_ho")
            print(f"\n--- {wl} [unseen 256B/msg] ---")
            for cname, _, _ in holdout_cands:
                crows = [r for r in wrows if r["candidate"] == cname]
                vals = [r["elapsed_us"] for r in crows]
                p50, p95, p99 = statistics.median(vals), _pct(vals, 0.95), _pct(vals, 0.99)
                gbps = statistics.median(r["effective_gb_per_sec"] for r in crows)
                print(
                    f"  {cname:14s} P50={p50:8.1f}us P95={p95:8.1f}us P99={p99:8.1f}us "
                    f"({p50_pipe/p50:5.2f}x pipe) {gbps:5.2f} GB/s "
                    f"(rs={crows[0]['ring_size']} bs={crows[0]['batch_size']})"
                )
        return {"cross_mismatches": cross_mismatches, "oracle_mismatches": oracle_mismatches}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
