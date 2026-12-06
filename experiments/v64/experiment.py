"""GPU-Native OS v6.4 (`GNO-UNI-LAZY-POOL`) Controlled 2x2 Ablation & Persistent Worker Pool Scaling.

Tests two falsifiable hypotheses directly targeting v6.3's negative findings:
  - H1a (Lazy-Miss Vectorized IPC):
      Gating `splitmix64_avx512` on `miss_mask != 0` in `IPC_RECV` (`use_lazy_vec_ipc=1`)
      eliminates v6.3's dense `ipc_pipe` regression vs scalar `IPC_RECV` (`v63_base`).
  - H1b (Pattern-5 `GNO_SOP_IPC_PUT_SEND_RECV` Superinstruction Fusion):
      Fusing `MOVI+MOVI+KV_PUT+IPC_SEND+IPC_RECV` (5 insns -> 1) speeds up `ipc_pipe`
      and `mixed_os` by > 1.20x over `v63_base` with 0 bit mismatches.
  - H2 (Persistent Spin-Wait `pthread` Worker Pool + Pre-Compiled Zero-Malloc Actor Programs):
      On 8-actor `n_ops = 65,536`, `E = 8` (14 samples/cand), removing per-call `pthread_create`
      and `malloc`/`free` inside the timed window turns `v64_8a_2w` into a genuine speedup
      (> 1.25x) over `v64_8a_1w` on the 2-vCPU Xeon container with 0 cross-worker mismatches.
"""
import csv
import hashlib
import os
import statistics
from typing import Any, Dict, List

from experiments.v64.runtime import (
    GnoV64NativeKernel,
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
    seeds = [4401, 4402]
    k = GnoV64NativeKernel()
    try:
        # Warmup both single-actor and persistent 2-worker pool
        k.run_bench(mode="v64_opt", workload="mixed_os", n_ops=2048, seed=4401, config={"use_lazy_vec_ipc": 0, "use_ipc_fusion": 1})
        k.run_bench(
            mode="v64_opt", workload="mixed_os", n_ops=4096, seed=4401,
            config={"num_actors": 8, "workers": 2, "use_lazy_vec_ipc": 0, "use_ipc_fusion": 1},
        )

        base = {"num_buckets": 512, "probe_quad": 1, "num_actors": 1, "workers": 1, "num_epochs": 8}
        cands_1a = [
            ("posix_emu", "posix_emu", dict(base, use_lazy_vec_ipc=0, use_ipc_fusion=0)),
            ("v63_base", "v63_base", dict(base, use_lazy_vec_ipc=0, use_ipc_fusion=0)),
            ("v64_lazy_ipc", "v64_opt", dict(base, use_lazy_vec_ipc=1, use_ipc_fusion=0)),
            ("v64_ipc_fused", "v64_opt", dict(base, use_lazy_vec_ipc=1, use_ipc_fusion=1)),
            ("v64_fused_opt", "v64_opt", dict(base, use_lazy_vec_ipc=0, use_ipc_fusion=1)),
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
                        r = k.run_bench(mode=mode, workload=wl, n_ops=n_ops, seed=seed, config=cfg)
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
                            "lazy_vdef_skipped": r["lazy_vdef_skipped"],
                            "superinsns_fused": r["superinsns_fused"],
                            "hot_alloc_calls": r["hot_alloc_calls"],
                        })

        # Part 2: 8-Actor Parallel Scaling with persistent worker pool (n_ops = 65,536 total)
        # Uses empirically winning single-actor config (`use_lazy_vec_ipc=0, use_ipc_fusion=1`).
        multi_wls = ["tx_kv", "ipc_pipe", "tensor_svc", "mixed_os"]
        cands_8a = [
            ("posix_8a_1w", "posix_emu", dict(base, num_actors=8, workers=1, use_lazy_vec_ipc=0, use_ipc_fusion=0)),
            ("v64_8a_1w", "v64_opt", dict(base, num_actors=8, workers=1, use_lazy_vec_ipc=0, use_ipc_fusion=1)),
            ("v64_8a_2w", "v64_opt", dict(base, num_actors=8, workers=2, use_lazy_vec_ipc=0, use_ipc_fusion=1)),
        ]
        for wl in multi_wls:
            for seed in seeds:
                ref_sig = None
                for rep in range(repeats):
                    order = cands_8a[rep % len(cands_8a):] + cands_8a[:rep % len(cands_8a)]
                    for cname, mode, cfg in order:
                        r = k.run_bench(mode=mode, workload=wl, n_ops=65_536, seed=seed, config=cfg)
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
                            "lazy_vdef_skipped": r["lazy_vdef_skipped"],
                            "superinsns_fused": r["superinsns_fused"],
                            "hot_alloc_calls": r["hot_alloc_calls"],
                        })

        # Independent pure-Python oracle check (1-actor & 8-actor)
        oracle_mismatches = 0
        oracle_checked = 0
        for wl in WORKLOADS:
            o1 = eval_uni_python_oracle(workload=wl, n_ops=2048, seed=4401, num_epochs=8)
            r1 = k.run_bench(
                mode="v64_opt", workload=wl, n_ops=2048, seed=4401,
                config=dict(base, use_lazy_vec_ipc=0, use_ipc_fusion=1),
            )
            if (r1["kv_xor_64"], r1["ipc_xor_64"], r1["fb_xor_64"], r1["tensor_xor_64"], r1["recovered_xor_64"]) != (
                o1["kv_xor_64"], o1["ipc_xor_64"], o1["fb_xor_64"], o1["tensor_xor_64"], o1["recovered_xor_64"]
            ):
                oracle_mismatches += 1
            oracle_checked += 1

        for wl in multi_wls:
            o8 = eval_multi_actor_python_oracle(workload=wl, n_ops=4096, num_actors=8, seed=4401, num_epochs=8)
            r8 = k.run_bench(
                mode="v64_opt", workload=wl, n_ops=4096, seed=4401,
                config=dict(base, num_actors=8, workers=2, use_lazy_vec_ipc=0, use_ipc_fusion=1),
            )
            if (r8["kv_xor_64"], r8["ipc_xor_64"], r8["fb_xor_64"], r8["tensor_xor_64"], r8["recovered_xor_64"]) != (
                o8["kv_xor_64"], o8["ipc_xor_64"], o8["fb_xor_64"], o8["tensor_xor_64"], o8["recovered_xor_64"]
            ):
                oracle_mismatches += 1
            oracle_checked += 1

        csv_path = os.path.join(OUT_DIR, "measurements-v64.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        def _sha12(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(
            f"GNO-UNI-LAZY-POOL v6.4 Verification | cross_mismatches={cross_mismatches}/{total_checked} | "
            f"oracle_mismatches={oracle_mismatches}/{oracle_checked} | physical_gpu_ready=false"
        )
        print(
            f"Artifacts SHA256 | measurements-v64.csv={_sha12(csv_path)} ({len(rows)} rows) | "
            f"v64_kernel.c={_sha12(os.path.join(OUT_DIR, 'v64_kernel.c'))}"
        )

        print("\n=== PART 1: Single-Actor 2x2 Ablation (n_ops=32,768, E=8, 14 samples/cand) ===")
        for wl in WORKLOADS:
            wrows = [r for r in rows if r["suite"] == "single_actor" and r["workload"] == wl]
            p50_posix = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_emu")
            p50_v63 = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "v63_base")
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
                lskip = crows[0]["lazy_vdef_skipped"]
                sfused = crows[0]["superinsns_fused"]
                print(
                    f"  {cname:14s} P50={p50:7.1f}us P95={p95:7.1f}us P99={p99:7.1f}us "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v63/p50:4.2f}x v6.3) "
                    f"exec={ex:6.1f} ipc={ip:6.1f} rec={rc:4.1f} insns={fused:6d}/{orig:6d} (-{red_pct:4.1f}%) "
                    f"lazy_skip={lskip} fused={sfused}"
                )

        print("\n=== PART 2: 8-Actor Persistent Pool Scaling (n_ops=65,536 total, E=8, 14 samples/cand) ===")
        for wl in multi_wls:
            wrows = [r for r in rows if r["suite"] == "multi_actor_8a" and r["workload"] == wl]
            p50_posix = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_8a_1w")
            p50_1w = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "v64_8a_1w")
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
