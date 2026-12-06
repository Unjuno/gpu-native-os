"""GPU-Native OS v6.8 (`GNO-DET-OCC`) Contended Shared-Key Concurrency Control Benchmark.

Compares 4 real concurrency control engines across 3 contention regimes
(`uniform_low`, `zipf_med`, `hotspot_extreme`) at `n_tx = 65,536`, `work_iters = 8`,
`wave_size = 256`, `2 seeds (4801, 4802) x 7 interleaved repeats = 14 samples/cand`:
  - `posix_2pl_2w`    : 2-worker Pessimistic 2PL (sorted per-key `pthread_mutex_t`)
  - `gno_occ_cas_2w`  : 2-worker Lock-Free Versioned OCC (atomic seq-lock + retry)
  - `gno_det_wave_1w` : 1-worker Deterministic Wavefront OCC (0 locks, 0 aborts, bit-exact)
  - `gno_det_wave_2w` : 2-worker Parallel Deterministic Wavefront OCC (0 locks, 0 aborts, bit-exact)
"""
import csv
import hashlib
import os
import statistics
from typing import Any, Dict, List

from experiments.v68.runtime import GnoV68DetOccKernel, eval_det_occ_python_oracle

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WORKLOADS = ["uniform_low", "zipf_med", "hotspot_extreme"]


def _pct(vals: List[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def run_experiment(n_tx: int = 65_536, repeats: int = 7) -> Dict[str, Any]:
    seeds = [4801, 4802]
    k = GnoV68DetOccKernel()
    try:
        # Warmup persistent helper worker
        k.run_bench(mode="gno_det_wave_2w", workload="zipf_med", n_tx=4096, seed=4801)

        cands = [
            ("posix_2pl_2w", "posix_2pl_2w"),
            ("gno_occ_cas_2w", "gno_occ_cas_2w"),
            ("gno_det_wave_1w", "gno_det_wave_1w"),
            ("gno_det_wave_2w", "gno_det_wave_2w"),
        ]
        cfg = {"wave_size": 256, "work_iters": 8}

        rows: List[Dict[str, Any]] = []
        sum_violations = 0
        det_mismatches = 0
        total_checked = 0

        for wl in WORKLOADS:
            for seed in seeds:
                det_ref = None
                for rep in range(repeats):
                    order = cands[rep % len(cands):] + cands[:rep % len(cands)]
                    for cname, mode in order:
                        r = k.run_bench(mode=mode, workload=wl, n_tx=n_tx, seed=seed, config=cfg)
                        if r["total_sum_64"] != r["expected_sum_64"]:
                            sum_violations += 1
                        if r["tx_committed"] + r["tx_overdraft_rejected"] != n_tx:
                            sum_violations += 1
                        if mode in ("gno_det_wave_1w", "gno_det_wave_2w"):
                            sig = (r["state_xor_64"], r["tx_committed"], r["tx_overdraft_rejected"])
                            if det_ref is None:
                                det_ref = sig
                            elif sig != det_ref:
                                det_mismatches += 1
                        total_checked += 1
                        rows.append({
                            "workload": wl, "seed": seed, "repeat": rep, "candidate": cname,
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "m_tx_per_sec": round(r["m_tx_per_sec"], 3),
                            "occ_aborts": r["occ_aborts"],
                            "abort_rate_pct": round(100.0 * r["occ_aborts"] / max(1, n_tx), 2),
                            "conflict_deferred": r["conflict_deferred"],
                            "mutex_acquires": r["mutex_acquires"],
                            "sum_ok": int(r["total_sum_64"] == r["expected_sum_64"]),
                        })

        # Independent pure-Python sequential oracle check for deterministic serializability
        oracle_mismatches = 0
        oracle_checked = 0
        for wl in WORKLOADS:
            o = eval_det_occ_python_oracle(workload=wl, n_tx=4096, seed=4801, work_iters=8)
            for mode in ("gno_det_wave_1w", "gno_det_wave_2w"):
                r = k.run_bench(mode=mode, workload=wl, n_tx=4096, seed=4801, config=cfg)
                if (r["state_xor_64"], r["total_sum_64"], r["tx_committed"], r["tx_overdraft_rejected"]) != (
                    o["state_xor_64"], o["total_sum_64"], o["tx_committed"], o["tx_overdraft_rejected"]
                ):
                    oracle_mismatches += 1
                oracle_checked += 1

        csv_path = os.path.join(OUT_DIR, "measurements-v68.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        def _sha12(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(
            f"GNO-DET-OCC v6.8 Verification | sum_violations={sum_violations}/{total_checked} | "
            f"det_mismatches={det_mismatches} | oracle_mismatches={oracle_mismatches}/{oracle_checked} | "
            f"physical_gpu_ready=false"
        )
        print(
            f"Artifacts SHA256 | measurements-v68.csv={_sha12(csv_path)} ({len(rows)} rows) | "
            f"v68_kernel.c={_sha12(os.path.join(OUT_DIR, 'v68_kernel.c'))}"
        )

        print("\n=== Contended Shared-Key Concurrency Control (n_tx=65,536, work_iters=8, wave=256, 14 samples/cand) ===")
        for wl in WORKLOADS:
            wrows = [r for r in rows if r["workload"] == wl]
            p50_2pl = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_2pl_2w")
            p50_occ = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "gno_occ_cas_2w")
            print(f"\n--- {wl} ---")
            for cname, _ in cands:
                crows = [r for r in wrows if r["candidate"] == cname]
                vals = [r["elapsed_us"] for r in crows]
                p50, p95, p99 = statistics.median(vals), _pct(vals, 0.95), _pct(vals, 0.99)
                mtx = statistics.median(r["m_tx_per_sec"] for r in crows)
                ab = statistics.median(r["occ_aborts"] for r in crows)
                abr = statistics.median(r["abort_rate_pct"] for r in crows)
                dfd = crows[0]["conflict_deferred"]
                mac = crows[0]["mutex_acquires"]
                print(
                    f"  {cname:16s} P50={p50:7.1f}us P95={p95:7.1f}us P99={p99:7.1f}us "
                    f"({p50_2pl/p50:5.2f}x 2PL, {p50_occ/p50:5.2f}x OCC) {mtx:6.2f} Mtx/s "
                    f"aborts={ab:7.0f} ({abr:5.1f}%) deferred={dfd:5d} mutex={mac:6d}"
                )
        return {"sum_violations": sum_violations, "det_mismatches": det_mismatches, "oracle_mismatches": oracle_mismatches}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
