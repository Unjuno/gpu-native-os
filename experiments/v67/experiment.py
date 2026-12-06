"""GPU-Native OS v6.7 (`GNO-MICROKERNEL-E2E`) End-to-End Multi-Service Microkernel Benchmark.

Evaluates 3 complete multi-threaded OS microkernel architectures across 3 workloads
(`mixed_microkernel`, `tx_heavy`, `ai_display`) with `n_reqs = 24,576` (`8,192`/client x 3 clients),
`E = 8` epochs, `2 seeds (4701, 4702) x 7 interleaved repeats = 14 samples/candidate`:
  - `posix_ukernel`    : `pthread_mutex` + `malloc`/`memcpy` IPC + scalar KV/Tensor + full-table CRIU snapshot
  - `gno_ukernel_base` : Sharded lock-free MPSC mesh (`batch=1`, pure spin, scalar KV/Tensor)
  - `gno_ukernel_opt`  : Full v6.7 (`batch=64`, `yield_after=256`, AVX-512 16-way KV + 8-wide Tensor + O(K_dirty) ckpt + reverse recovery)
"""
import csv
import hashlib
import os
import statistics
from typing import Any, Dict, List

from experiments.v67.runtime import GnoV67Microkernel, eval_microkernel_python_oracle

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKLOADS = ["mixed_microkernel", "tx_heavy", "ai_display"]


def _pct(vals: List[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def run_experiment(n_reqs: int = 24_576, repeats: int = 7) -> Dict[str, Any]:
    seeds = [4701, 4702]
    k = GnoV67Microkernel()
    try:
        # Warmup
        k.run_bench(mode="gno_ukernel_opt", workload="mixed_microkernel", n_reqs=3072, seed=4701)

        cands = [
            ("posix_ukernel", "posix_ukernel", {"batch_size": 1, "yield_after_spins": 0, "use_simd": 0, "num_epochs": 8}),
            ("gno_ukernel_base", "gno_ukernel_base", {"batch_size": 1, "yield_after_spins": 0, "use_simd": 0, "num_epochs": 8}),
            ("gno_ukernel_opt", "gno_ukernel_opt", {"batch_size": 64, "yield_after_spins": 256, "use_simd": 1, "num_epochs": 8}),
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
                        r = k.run_bench(mode=mode, workload=wl, n_reqs=n_reqs, seed=seed, config=cfg)
                        sig = (
                            r["kv_xor_64"], r["fb_xor_64"], r["tensor_xor_64"],
                            r["epoch_xor_64"], r["recovered_xor_64"],
                            r["committed_tx"], r["aborted_tx"], r["cap_faults"], r["epochs_synced"],
                        )
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        total_checked += 1
                        rows.append({
                            "workload": wl, "seed": seed, "repeat": rep, "candidate": cname,
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "service_us": round(r["service_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3),
                            "recover_us": round(r["recover_us"], 3),
                            "reqs_per_sec": round(r["reqs_per_sec"], 1),
                            "ckpt_bytes": r["ckpt_bytes_written"],
                            "ipc_copied_bytes": r["ipc_copied_bytes"],
                            "hot_alloc_calls": r["hot_alloc_calls"],
                            "atomic_pubs": r["atomic_pubs"],
                            "yields_issued": r["yields_issued"],
                            "cap_faults": r["cap_faults"],
                        })

        # Independent pure-Python microkernel oracle check across all 3 workloads x 3 modes
        oracle_mismatches = 0
        oracle_checked = 0
        for wl in WORKLOADS:
            o = eval_microkernel_python_oracle(workload=wl, n_reqs=3072, seed=4701, num_epochs=8)
            for cname, mode, cfg in cands:
                r = k.run_bench(mode=mode, workload=wl, n_reqs=3072, seed=4701, config=cfg)
                if (
                    r["kv_xor_64"], r["fb_xor_64"], r["tensor_xor_64"],
                    r["epoch_xor_64"], r["recovered_xor_64"],
                    r["committed_tx"], r["aborted_tx"], r["cap_faults"], r["epochs_synced"],
                ) != (
                    o["kv_xor_64"], o["fb_xor_64"], o["tensor_xor_64"],
                    o["epoch_xor_64"], o["recovered_xor_64"],
                    o["committed_tx"], o["aborted_tx"], o["cap_faults"], o["epochs_synced"],
                ):
                    oracle_mismatches += 1
                oracle_checked += 1

        csv_path = os.path.join(OUT_DIR, "measurements-v67.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        def _sha12(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(
            f"GNO-MICROKERNEL-E2E v6.7 Verification | cross_mismatches={cross_mismatches}/{total_checked} | "
            f"oracle_mismatches={oracle_mismatches}/{oracle_checked} | physical_gpu_ready=false"
        )
        print(
            f"Artifacts SHA256 | measurements-v67.csv={_sha12(csv_path)} ({len(rows)} rows) | "
            f"v67_kernel.c={_sha12(os.path.join(OUT_DIR, 'v67_kernel.c'))}"
        )

        print("\n=== Unified End-to-End Multi-Service Microkernel (3 Clients -> 1 Router, n_reqs=24,576, E=8, 14 samples/cand) ===")
        for wl in WORKLOADS:
            wrows = [r for r in rows if r["workload"] == wl]
            p50_posix = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_ukernel")
            p99_posix = _pct([r["elapsed_us"] for r in wrows if r["candidate"] == "posix_ukernel"], 0.99)
            p50_base = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "gno_ukernel_base")
            ckpt_posix = wrows[0]["ckpt_bytes"] if wrows[0]["candidate"] == "posix_ukernel" else next(r["ckpt_bytes"] for r in wrows if r["candidate"] == "posix_ukernel")
            print(f"\n--- {wl} ---")
            for cname, _, _ in cands:
                crows = [r for r in wrows if r["candidate"] == cname]
                vals = [r["elapsed_us"] for r in crows]
                p50, p95, p99 = statistics.median(vals), _pct(vals, 0.95), _pct(vals, 0.99)
                svc = statistics.median(r["service_us"] for r in crows)
                ck = statistics.median(r["ckpt_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                mrps = statistics.median(r["reqs_per_sec"] for r in crows) / 1e6
                ckb = crows[0]["ckpt_bytes"]
                ck_red = 100.0 * (1.0 - ckb / ckpt_posix) if ckpt_posix > 0 else 0.0
                cpy = crows[0]["ipc_copied_bytes"]
                alc = crows[0]["hot_alloc_calls"]
                print(
                    f"  {cname:16s} P50={p50:7.1f}us P95={p95:7.1f}us P99={p99:7.1f}us "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_base/p50:4.2f}x base, {p99_posix/p99:5.2f}x P99) "
                    f"{mrps:5.2f} Mreq/s svc={svc:6.1f} ckpt={ck:5.1f} rec={rc:4.1f} "
                    f"ckpt={ckb:7d}B (-{ck_red:4.1f}%) copy={cpy:7d}B alloc={alc:5d}"
                )
        return {"cross_mismatches": cross_mismatches, "oracle_mismatches": oracle_mismatches}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
