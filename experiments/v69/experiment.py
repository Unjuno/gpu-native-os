"""GPU-Native OS v6.9 (`GNO-ADAPT-WAVE`) Mini-Train Calibration & Unseen Contended Holdout Sweep.

Step 1 — Mini-Train Calibration (`n_tx = 8,192`, `uniform_low`, disjoint from holdout):
  Sweeps `work_iters in {16, 64, 128, 256, 512}` (5 repeats) to find the empirical
  `work_threshold = n_tx * work_iters` where `vec_wave_2w` beats `vec_wave_1w`.

Step 2 — Unseen 8x-Scale Contended Holdouts (`n_tx = 65,536`, `zipf_med` & `hotspot_extreme`,
         `work_iters in {4, 16, 64, 256}`, 10 interleaved samples/cand):
  Compares `posix_2pl_2w`, `scalar_wave_1w` (v6.8), `vec_wave_1w`, `vec_wave_2w`, and `adapt_wave`.
"""
import csv
import hashlib
import os
import statistics
from typing import Any, Dict, List

from experiments.v69.runtime import GnoV69AdaptWaveKernel, eval_det_occ_python_oracle

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def _pct(vals: List[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def calibrate_work_threshold(k: GnoV69AdaptWaveKernel, seed: int = 4901) -> int:
    """Calibrate 1W->2W crossover threshold on disjoint mini-train (`n_tx=8,192`, `uniform_low`)."""
    train_n = 8192
    grid = [16, 64, 128, 256, 512]
    threshold = train_n * 512
    prev_w = train_n * 16
    for wi in grid:
        t1 = [k.run_bench("vec_wave_1w", "uniform_low", train_n, seed, {"wave_size": 256, "work_iters": wi})["elapsed_us"] for _ in range(5)]
        t2 = [k.run_bench("vec_wave_2w", "uniform_low", train_n, seed, {"wave_size": 256, "work_iters": wi})["elapsed_us"] for _ in range(5)]
        m1, m2 = statistics.median(t1), statistics.median(t2)
        tot_w = train_n * wi
        if m2 < m1 * 0.95:
            threshold = (prev_w + tot_w) // 2
            break
        prev_w = tot_w
    return threshold


def run_experiment(n_tx: int = 65_536, repeats: int = 5) -> Dict[str, Any]:
    seeds = [4901, 4902]
    k = GnoV69AdaptWaveKernel()
    try:
        # Warmup
        k.run_bench("vec_wave_2w", "uniform_low", 4096, 4901, {"wave_size": 256, "work_iters": 16})

        cal_thresh = calibrate_work_threshold(k, seed=4901)

        cands = [
            ("posix_2pl_2w", "posix_2pl_2w"),
            ("scalar_wave_1w", "scalar_wave_1w"),
            ("vec_wave_1w", "vec_wave_1w"),
            ("vec_wave_2w", "vec_wave_2w"),
            ("adapt_wave", "adapt_wave"),
        ]
        work_grid = [4, 16, 64, 256]
        holdout_wls = ["zipf_med", "hotspot_extreme"]

        rows: List[Dict[str, Any]] = []
        sum_violations = 0
        det_mismatches = 0
        total_checked = 0

        for wl in holdout_wls:
            for wi in work_grid:
                cfg = {"wave_size": 256, "work_iters": wi, "work_threshold": cal_thresh}
                for seed in seeds:
                    det_ref = None
                    for rep in range(repeats):
                        order = cands[rep % len(cands):] + cands[:rep % len(cands)]
                        for cname, mode in order:
                            r = k.run_bench(mode=mode, workload=wl, n_tx=n_tx, seed=seed, config=cfg)
                            if r["total_sum_64"] != r["expected_sum_64"]:
                                sum_violations += 1
                            if mode != "posix_2pl_2w":
                                sig = (r["state_xor_64"], r["tx_committed"], r["tx_overdraft_rejected"])
                                if det_ref is None:
                                    det_ref = sig
                                elif sig != det_ref:
                                    det_mismatches += 1
                            total_checked += 1
                            rows.append({
                                "workload": wl, "work_iters": wi, "seed": seed, "repeat": rep,
                                "candidate": cname, "workers_used": r["workers_used"],
                                "elapsed_us": round(r["elapsed_us"], 3),
                                "phase1_us": round(r["phase1_us"], 3),
                                "phase2_us": round(r["phase2_us"], 3),
                                "m_tx_per_sec": round(r["m_tx_per_sec"], 3),
                            })

        # Independent pure-Python sequential oracle check
        oracle_mismatches = 0
        oracle_checked = 0
        for wl in holdout_wls:
            for wi in (4, 64):
                o = eval_det_occ_python_oracle(workload=wl, n_tx=4096, seed=4901, work_iters=wi)
                for mode in ("vec_wave_1w", "vec_wave_2w", "adapt_wave"):
                    r = k.run_bench(mode=mode, workload=wl, n_tx=4096, seed=4901, config={"wave_size": 256, "work_iters": wi, "work_threshold": cal_thresh})
                    if (r["state_xor_64"], r["total_sum_64"], r["tx_committed"], r["tx_overdraft_rejected"]) != (
                        o["state_xor_64"], o["total_sum_64"], o["tx_committed"], o["tx_overdraft_rejected"]
                    ):
                        oracle_mismatches += 1
                    oracle_checked += 1

        csv_path = os.path.join(OUT_DIR, "measurements-v69.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        def _sha12(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(
            f"GNO-ADAPT-WAVE v6.9 Verification | sum_violations={sum_violations}/{total_checked} | "
            f"det_mismatches={det_mismatches} | oracle_mismatches={oracle_mismatches}/{oracle_checked} | "
            f"physical_gpu_ready=false"
        )
        print(
            f"Artifacts SHA256 | measurements-v69.csv={_sha12(csv_path)} ({len(rows)} rows) | "
            f"v69_kernel.c={_sha12(os.path.join(OUT_DIR, 'v69_kernel.c'))}"
        )
        print(f"Calibrated Crossover Threshold (mini-train uniform_low n=8192) | work_threshold={cal_thresh:,}")

        for wl in holdout_wls:
            print(f"\n=== Unseen Holdout: {wl} (n_tx={n_tx:,}, 10 samples/cand) ===")
            for wi in work_grid:
                wrows = [r for r in rows if r["workload"] == wl and r["work_iters"] == wi]
                p50_2pl = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_2pl_2w")
                p50_sc = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "scalar_wave_1w")
                p50_v1 = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "vec_wave_1w")
                print(f"\n  --- work_iters={wi} (total_work={n_tx * wi:,}) ---")
                for cname, _ in cands:
                    crows = [r for r in wrows if r["candidate"] == cname]
                    vals = [r["elapsed_us"] for r in crows]
                    p50, p95, p99 = statistics.median(vals), _pct(vals, 0.95), _pct(vals, 0.99)
                    p1 = statistics.median(r["phase1_us"] for r in crows)
                    p2 = statistics.median(r["phase2_us"] for r in crows)
                    mtx = statistics.median(r["m_tx_per_sec"] for r in crows)
                    wu = crows[0]["workers_used"]
                    print(
                        f"    {cname:15s} (W={wu}) P50={p50:8.1f}us P95={p95:8.1f}us P99={p99:8.1f}us "
                        f"({p50_2pl/p50:5.2f}x 2PL, {p50_sc/p50:5.2f}x v6.8sc, {p50_v1/p50:4.2f}x v1W) "
                        f"{mtx:6.2f} Mtx/s p1={p1:7.1f} p2={p2:5.1f}"
                    )
        return {"sum_violations": sum_violations, "det_mismatches": det_mismatches, "oracle_mismatches": oracle_mismatches}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
