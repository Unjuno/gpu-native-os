"""GPU-Native OS v6.3 (`GNO-UNI-SUPER`) Controlled Ablation & Multi-Worker Parallel Actor Benchmark.

Evaluates:
  Part 1 — Single-Actor Ablation (`n_ops = 32,768`, `E = 8`, 2 seeds x 7 repeats = 14 samples/cand):
    - `posix_emu`      : Copy-based POSIX/CRIU baseline
    - `v62_base`       : v6.2 winner config (`nb=512, q=1, kf=1, rr=1, vt=1, th=1`)
    - `v63_vec_ipc`    : + AVX-512DQ 8-wide exact 64-bit `splitmix64` in `IPC_RECV`
    - `v63_super`      : + Peephole superinstruction fusion pass

  Part 2 — Sharded Multi-Actor Parallel Scaling (`num_actors = 8`, `n_ops = 65,536` total, `E = 8`, 14 samples/cand):
    - `posix_8a_1w`    : POSIX baseline (8 actors, 1 worker)
    - `v63_8a_1w`      : GNO-UNI-SUPER (8 actors, 1 worker)
    - `v63_8a_2w`      : GNO-UNI-SUPER (8 actors, 2 persistent pthread workers on 2-core Xeon)
"""
import csv
import hashlib
import os
import statistics
from typing import Any, Dict, List

from experiments.v63.runtime import (
    GnoV63NativeKernel,
    eval_multi_actor_python_oracle,
    eval_uni_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKLOADS = ["tx_kv", "ipc_pipe", "fb_render", "tensor_svc", "mixed_os"]


def _pct(vals: List[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def run_experiment(n_ops: int = 32_768, repeats: int = 7) -> Dict[str, Any]:
    seeds = [4301, 4302]
    k = GnoV63NativeKernel()
    try:
        # Warmup
        k.run_super_bench(mode="v63_super", workload="mixed_os", n_ops=2048, seed=4301)

        base = {"num_buckets": 512, "probe_quad": 1, "use_rev_rec": 1, "use_vec_tensor": 1, "num_actors": 1, "workers": 1, "num_epochs": 8}
        cands_1a = [
            ("posix_emu", "posix_emu", dict(base, use_vec_ipc=0, use_superinsn=0)),
            ("v62_base", "v62_base", dict(base, use_vec_ipc=0, use_superinsn=0)),
            ("v63_vec_ipc", "v63_super", dict(base, use_vec_ipc=1, use_superinsn=0)),
            ("v63_super", "v63_super", dict(base, use_vec_ipc=1, use_superinsn=1)),
        ]

        rows: List[Dict[str, Any]] = []
        cross_mismatches = 0
        total_checked = 0

        for wl in WORKLOADS:
            for seed in seeds:
                ref_sig = None
                for rep in range(repeats):
                    order = cands_1a[rep % len(cands_1a):] + cands_1a[:rep % len(cands_1a)]
                    for cname, mode, cfg in order:
                        r = k.run_super_bench(mode=mode, workload=wl, n_ops=n_ops, seed=seed, config=cfg)
                        sig = (
                            r["kv_xor_64"], r["ipc_xor_64"], r["fb_xor_64"],
                            r["tensor_xor_64"], r["recovered_xor_64"],
                            r["committed_tx"], r["aborted_tx"], r["cap_faults"],
                        )
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        total_checked += 1
                        rows.append({
                            "suite": "single_actor", "workload": wl, "seed": seed, "repeat": rep,
                            "candidate": cname, "actors": 1, "workers": 1,
                            "n_insns_orig": r["n_insns_orig"], "n_insns_fused": r["n_insns_fused"],
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "exec_us": round(r["exec_us"], 3),
                            "ipc_us": round(r["ipc_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3),
                            "recover_us": round(r["recover_us"], 3),
                            "m_insns_per_sec": round(r["m_insns_per_sec"], 3),
                            "superinsns_fused": r["superinsns_fused"],
                            "hot_alloc_calls": r["hot_alloc_calls"],
                        })

        # Part 2: 8-Actor Parallel Scaling (n_ops = 65,536 total -> 8,192 ops/actor)
        multi_wls = ["tx_kv", "ipc_pipe", "tensor_svc", "mixed_os"]
        cands_8a = [
            ("posix_8a_1w", "posix_emu", dict(base, num_actors=8, workers=1, use_vec_ipc=0, use_superinsn=0)),
            ("v63_8a_1w", "v63_super", dict(base, num_actors=8, workers=1, use_vec_ipc=1, use_superinsn=1)),
            ("v63_8a_2w", "v63_super", dict(base, num_actors=8, workers=2, use_vec_ipc=1, use_superinsn=1)),
        ]
        for wl in multi_wls:
            for seed in seeds:
                ref_sig = None
                for rep in range(repeats):
                    order = cands_8a[rep % len(cands_8a):] + cands_8a[:rep % len(cands_8a)]
                    for cname, mode, cfg in order:
                        r = k.run_super_bench(mode=mode, workload=wl, n_ops=65_536, seed=seed, config=cfg)
                        sig = (
                            r["kv_xor_64"], r["ipc_xor_64"], r["fb_xor_64"],
                            r["tensor_xor_64"], r["recovered_xor_64"],
                            r["committed_tx"], r["aborted_tx"], r["cap_faults"],
                        )
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        total_checked += 1
                        rows.append({
                            "suite": "multi_actor_8a", "workload": wl, "seed": seed, "repeat": rep,
                            "candidate": cname, "actors": 8, "workers": cfg["workers"],
                            "n_insns_orig": r["n_insns_orig"], "n_insns_fused": r["n_insns_fused"],
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "exec_us": round(r["exec_us"], 3),
                            "ipc_us": round(r["ipc_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3),
                            "recover_us": round(r["recover_us"], 3),
                            "m_insns_per_sec": round(r["m_insns_per_sec"], 3),
                            "superinsns_fused": r["superinsns_fused"],
                            "hot_alloc_calls": r["hot_alloc_calls"],
                        })

        # Independent pure-Python oracle check (1-actor & 8-actor)
        oracle_mismatches = 0
        oracle_checked = 0
        for wl in WORKLOADS:
            o1 = eval_uni_python_oracle(workload=wl, n_ops=2048, seed=4301, num_epochs=8)
            r1 = k.run_super_bench(mode="v63_super", workload=wl, n_ops=2048, seed=4301, config=dict(base, use_vec_ipc=1, use_superinsn=1))
            if (r1["kv_xor_64"], r1["ipc_xor_64"], r1["fb_xor_64"], r1["tensor_xor_64"], r1["recovered_xor_64"]) != (
                o1["kv_xor_64"], o1["ipc_xor_64"], o1["fb_xor_64"], o1["tensor_xor_64"], o1["recovered_xor_64"]
            ):
                oracle_mismatches += 1
            oracle_checked += 1

        for wl in multi_wls:
            o8 = eval_multi_actor_python_oracle(workload=wl, n_ops=4096, num_actors=8, seed=4301, num_epochs=8)
            r8 = k.run_super_bench(mode="v63_super", workload=wl, n_ops=4096, seed=4301, config=dict(base, num_actors=8, workers=2, use_vec_ipc=1, use_superinsn=1))
            if (r8["kv_xor_64"], r8["ipc_xor_64"], r8["fb_xor_64"], r8["tensor_xor_64"], r8["recovered_xor_64"]) != (
                o8["kv_xor_64"], o8["ipc_xor_64"], o8["fb_xor_64"], o8["tensor_xor_64"], o8["recovered_xor_64"]
            ):
                oracle_mismatches += 1
            oracle_checked += 1

        csv_path = os.path.join(OUT_DIR, "measurements-v63.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        def _sha12(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(
            f"GNO-UNI-SUPER v6.3 Verification | cross_mismatches={cross_mismatches}/{total_checked} | "
            f"oracle_mismatches={oracle_mismatches}/{oracle_checked} | physical_gpu_ready=false"
        )
        print(
            f"Artifacts SHA256 | measurements-v63.csv={_sha12(csv_path)} ({len(rows)} rows) | "
            f"v63_kernel.c={_sha12(os.path.join(OUT_DIR, 'v63_kernel.c'))}"
        )

        print("\n=== PART 1: Single-Actor Ablation (n_ops=32,768, E=8, 14 samples/cand) ===")
        for wl in WORKLOADS:
            wrows = [r for r in rows if r["suite"] == "single_actor" and r["workload"] == wl]
            p50_posix = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_emu")
            p50_v62 = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "v62_base")
            print(f"\n--- {wl} ---")
            for cname, _, _ in cands_1a:
                crows = [r for r in wrows if r["candidate"] == cname]
                vals = [r["elapsed_us"] for r in crows]
                p50, p95, p99 = statistics.median(vals), _pct(vals, 0.95), _pct(vals, 0.99)
                ex = statistics.median(r["exec_us"] for r in crows)
                ip = statistics.median(r["ipc_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                orig, fused = crows[0]["n_insns_orig"], crows[0]["n_insns_fused"]
                red_pct = 100.0 * (1.0 - fused / orig) if orig else 0.0
                print(
                    f"  {cname:14s} P50={p50:7.1f}us P95={p95:7.1f}us P99={p99:7.1f}us "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v62/p50:4.2f}x v6.2) "
                    f"exec={ex:6.1f} ipc={ip:6.1f} rec={rc:4.1f} insns={fused:6d}/{orig:6d} (-{red_pct:4.1f}%)"
                )

        print("\n=== PART 2: 8-Actor Parallel Scaling (n_ops=65,536 total, E=8, 14 samples/cand) ===")
        for wl in multi_wls:
            wrows = [r for r in rows if r["suite"] == "multi_actor_8a" and r["workload"] == wl]
            p50_posix = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_8a_1w")
            p50_1w = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "v63_8a_1w")
            print(f"\n--- {wl} (8 actors) ---")
            for cname, _, _ in cands_8a:
                crows = [r for r in wrows if r["candidate"] == cname]
                vals = [r["elapsed_us"] for r in crows]
                p50, p95, p99 = statistics.median(vals), _pct(vals, 0.95), _pct(vals, 0.99)
                mips = statistics.median(r["m_insns_per_sec"] for r in crows)
                print(
                    f"  {cname:14s} P50={p50:7.1f}us P95={p95:7.1f}us P99={p99:7.1f}us "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_1w/p50:4.2f}x 1W) {mips:6.1f} M-insns/s"
                )
        return {"cross_mismatches": cross_mismatches, "oracle_mismatches": oracle_mismatches}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
