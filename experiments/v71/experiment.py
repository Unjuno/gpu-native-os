"""GPU-Native OS v7.1 (`GNO-COMPACT16`) paired interleaved ablation & POSIX comparison."""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
from typing import Dict, List, Tuple

import numpy as np

from experiments.v71.runtime import GnoV71NativeKernel, eval_compact16_python_oracle

REGIME_NAMES = {
    0: "mixed_skew_ipc_8ckpt",
    1: "massive_sparse_ipc_8ckpt",
    2: "hot_overwrite_ipc_8ckpt",
}

CANDIDATES: Dict[str, Dict[str, int]] = {
    "v70_equiv":    {"simd_rwhaz_mode": 0, "epoch_only_bm_mode": 0, "rec_dense_ptr_mode": 0},
    "v71_h1_simd":  {"simd_rwhaz_mode": 1, "epoch_only_bm_mode": 0, "rec_dense_ptr_mode": 0},
    "v71_h2_epbm":  {"simd_rwhaz_mode": 0, "epoch_only_bm_mode": 1, "rec_dense_ptr_mode": 0},
    "v71_h3_recdp": {"simd_rwhaz_mode": 0, "epoch_only_bm_mode": 0, "rec_dense_ptr_mode": 1},
    "v71_h12":      {"simd_rwhaz_mode": 1, "epoch_only_bm_mode": 1, "rec_dense_ptr_mode": 0},
    "v71_all":      {"simd_rwhaz_mode": 1, "epoch_only_bm_mode": 1, "rec_dense_ptr_mode": 1},
}


def wilcoxon_signed_rank_p(diffs: List[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(abs(nz[order[j]]) - abs(nz[order[i]])) <= 1e-12:
            j += 1
        r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = r
        i = j
    w_pos = sum(ranks[k] for k in range(n) if nz[k] > 0.0)
    w_neg = sum(ranks[k] for k in range(n) if nz[k] < 0.0)
    w = min(w_pos, w_neg)
    mean = n * (n + 1) / 4.0
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sd == 0.0:
        return 1.0
    z = (abs(w - mean) - 0.5) / sd if abs(w - mean) > 0.5 else 0.0
    return float(math.erfc(z / math.sqrt(2.0)))


def bootstrap_median_ci(vals: List[float], seed: int = 7101, n_boot: int = 4000) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def verify_oracle(k71: GnoV71NativeKernel) -> int:
    passed = 0
    for reg in (0, 1, 2):
        orc = eval_compact16_python_oracle(n_ops=4096, regime=reg, seed=4601)
        for name, cfg in CANDIDATES.items():
            for bw in (8, 16):
                c = dict(cfg)
                c["bucket_way"] = bw
                r = k71.run_compact16_bench("v71_compact16_avx512", 2, 4096, reg, 4601, c)
                assert r["read_xor_64"] == orc["read_xor_64"], f"{name} reg={reg} bw={bw} read_xor"
                assert r["ipc_xor_64"] == orc["ipc_xor_64"], f"{name} reg={reg} bw={bw} ipc_xor"
                assert r["recovered_xor_64"] == orc["recovered_xor_64"], f"{name} reg={reg} bw={bw} rec_xor"
                assert r["fault_cnt"] == orc["fault_cnt"]
                assert r["cap_fault_cnt"] == orc["cap_fault_cnt"]
                passed += 1
    return passed


def run_benchmark(workers: int, n_ops: int, n_samples: int, out_csv: str) -> None:
    k71 = GnoV71NativeKernel()
    try:
        n_ok = verify_oracle(k71)
        print(f"[v7.1 Oracle] {n_ok}/{n_ok} PASS (0 mismatches)")

        rows: List[Dict[str, object]] = []
        posix_med: Dict[int, float] = {}
        for reg in (0, 1, 2):
            p_times: List[float] = []
            for s in range(3):
                seed = 4601 + s
                r = k71.run_compact16_bench("posix_pipe_criu", workers, n_ops, reg, seed, {})
                p_times.append(r["elapsed_us"])
                rows.append({
                    "regime": reg, "regime_name": REGIME_NAMES[reg], "candidate": "posix_pipe_criu",
                    "sample": s, "seed": seed,
                    "elapsed_us": r["elapsed_us"], "exec_us": r["exec_us"],
                    "ipc_us": r["ipc_us"], "ckpt_us": r["ckpt_us"], "recover_us": r["recover_us"],
                    "simd_rwhaz_batches": 0, "epoch_only_bm_folds": 0, "rec_dense_ptr_hits": 0,
                })
            posix_med[reg] = float(np.median(p_times))

        for reg in (0, 1, 2):
            k71.run_compact16_bench("v71_compact16_avx512", workers, n_ops, reg, 4600, CANDIDATES["v71_all"])

        cand_names = list(CANDIDATES.keys())
        rng = random.Random(7101 + workers)
        for reg in (0, 1, 2):
            by_cand: Dict[str, List[Dict[str, float]]] = {c: [] for c in cand_names}
            for s in range(n_samples):
                seed = 4601 + s
                order = list(cand_names)
                rng.shuffle(order)
                for cname in order:
                    r = k71.run_compact16_bench("v71_compact16_avx512", workers, n_ops, reg, seed, CANDIDATES[cname])
                    by_cand[cname].append(r)
                    rows.append({
                        "regime": reg, "regime_name": REGIME_NAMES[reg], "candidate": cname,
                        "sample": s, "seed": seed,
                        "elapsed_us": r["elapsed_us"], "exec_us": r["exec_us"],
                        "ipc_us": r["ipc_us"], "ckpt_us": r["ckpt_us"], "recover_us": r["recover_us"],
                        "simd_rwhaz_batches": r["simd_rwhaz_batches"],
                        "epoch_only_bm_folds": r["epoch_only_bm_folds"],
                        "rec_dense_ptr_hits": r["rec_dense_ptr_hits"],
                    })

            base_list = by_cand["v70_equiv"]
            base_tot = float(np.median([x["elapsed_us"] for x in base_list]))
            base_exe = float(np.median([x["exec_us"] for x in base_list]))
            base_rec = float(np.median([x["recover_us"] for x in base_list]))
            print(f"\n=== Regime {reg}: {REGIME_NAMES[reg]} (workers={workers}, N={n_ops}, n={n_samples}, POSIX med={posix_med[reg]:.1f} us) ===")
            print(f"  v70_equiv   : tot={base_tot:8.1f} us | exec={base_exe:7.1f} | rec={base_rec:6.1f} | {posix_med[reg]/base_tot:.2f}x POSIX")
            for cname in cand_names[1:]:
                cur = by_cand[cname]
                pct_tot = [100.0 * (cur[i]["elapsed_us"] - base_list[i]["elapsed_us"]) / base_list[i]["elapsed_us"] for i in range(n_samples)]
                pct_exe = [100.0 * (cur[i]["exec_us"] - base_list[i]["exec_us"]) / base_list[i]["exec_us"] for i in range(n_samples)]
                pct_rec = [100.0 * (cur[i]["recover_us"] - base_list[i]["recover_us"]) / base_list[i]["recover_us"] for i in range(n_samples)]
                med_tot = float(np.median([x["elapsed_us"] for x in cur]))
                med_exe = float(np.median([x["exec_us"] for x in cur]))
                med_rec = float(np.median([x["recover_us"] for x in cur]))
                d_tot = float(np.median(pct_tot))
                lo, hi = bootstrap_median_ci(pct_tot)
                wins = sum(1 for d in pct_tot if d < 0.0)
                p_tot = wilcoxon_signed_rank_p(pct_tot)
                d_exe = float(np.median(pct_exe))
                p_exe = wilcoxon_signed_rank_p(pct_exe)
                d_rec = float(np.median(pct_rec))
                p_rec = wilcoxon_signed_rank_p(pct_rec)
                print(
                    f"  {cname:12s}: tot={med_tot:8.1f} us ({d_tot:+6.2f}% [{lo:+6.2f}%, {hi:+6.2f}%], {wins:2d}/{n_samples}, p={p_tot:.5f}) "
                    f"| exec={med_exe:7.1f} ({d_exe:+5.2f}%, p={p_exe:.4f}) "
                    f"| rec={med_rec:6.1f} ({d_rec:+5.2f}%, p={p_rec:.4f}) | {posix_med[reg]/med_tot:.2f}x POSIX"
                )

        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nSaved raw measurements to {out_csv} ({len(rows)} rows).")
    finally:
        k71.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-ops", type=int, default=184_320)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--out-csv", type=str, default="experiments/v71/measurements-v71-w1.csv")
    args = ap.parse_args()
    run_benchmark(args.workers, args.n_ops, args.samples, args.out_csv)


if __name__ == "__main__":
    main()
