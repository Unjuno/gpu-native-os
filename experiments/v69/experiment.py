"""GPU-Native OS v6.9 (`GNO-FAST16`) Experimental Harness.

Evaluates three falsifiable microarchitectural hypotheses stacked on v6.8 (`GNO-OPT16`, PR #88):
  - H1 (`cmpge_probe_mode`): 1-op monotonic-generation unsigned compare (`_mm512_cmplt_epu32_mask`)
  - H2 (`dense_fast_mode`): Compact 16B `Fast16Undo` + dense-first read + `epoch_bm` hot-overwrite skip
  - H3 (`rec_ilp2_mode`): Clean-block 4-page 2x-ILP AVX-512DQ recovery verification
"""
import csv
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from experiments.v69.runtime import GnoV69NativeKernel, eval_fast16_python_oracle


REGIMES = [
    (0, "mixed_skew_ipc_8ckpt"),
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
]

CANDIDATES = [
    ("v68_equiv",      {"cmpge_probe_mode": 0, "dense_fast_mode": 0, "rec_ilp2_mode": 0}),
    ("v69_h1_cmpge",   {"cmpge_probe_mode": 1, "dense_fast_mode": 0, "rec_ilp2_mode": 0}),
    ("v69_h2_df1",     {"cmpge_probe_mode": 0, "dense_fast_mode": 1, "rec_ilp2_mode": 0}),
    ("v69_h2_df2_ebr", {"cmpge_probe_mode": 0, "dense_fast_mode": 2, "rec_ilp2_mode": 0}),
    ("v69_h3_recilp2", {"cmpge_probe_mode": 0, "dense_fast_mode": 0, "rec_ilp2_mode": 1}),
    ("v69_h1_h2",      {"cmpge_probe_mode": 1, "dense_fast_mode": 1, "rec_ilp2_mode": 0}),
]


def _wilcoxon_signed_rank_p(diffs: List[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    if n <= 16:
        # Exact two-sided permutation over signed ranks
        order = sorted(range(n), key=lambda i: abs(nz[i]))
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and abs(abs(nz[order[j + 1]]) - abs(nz[order[i]])) < 1e-12:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        w_obs = sum(ranks[k] for k in range(n) if nz[k] > 0)
        tot_r = sum(ranks)
        t_obs = min(w_obs, tot_r - w_obs)
        # Exact enumeration via DP over 2*ranks (integers)
        r2 = [int(round(2.0 * r)) for r in ranks]
        max_s = sum(r2)
        dp = [0] * (max_s + 1)
        dp[0] = 1
        for rv in r2:
            for s in range(max_s, rv - 1, -1):
                dp[s] += dp[s - rv]
        thresh = int(round(2.0 * t_obs + 1e-9))
        tail = sum(dp[s] for s in range(thresh + 1))
        p = min(1.0, 2.0 * tail / float(1 << n))
        return p
    # Normal approximation fallback
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    w_pos = sum(idx + 1 for idx, orig in enumerate(order) if nz[orig] > 0)
    mu = n * (n + 1) / 4.0
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = abs(w_pos - mu) / max(sd, 1e-12)
    return math.erfc(z / math.sqrt(2.0))


def _paired_bootstrap_ci(ratios: List[float], seed: int = 4401, n_boot: int = 4000) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(ratios, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return float(lo), float(hi)


def run_v69_experiment(
    n_ops: int = 184_320,
    workers: int = 2,
    n_samples: int = 16,
    seed: int = 4401,
    out_csv: str = "experiments/v69/measurements-v69.csv",
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    k69 = GnoV69NativeKernel()
    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {"n_ops": n_ops, "workers": workers, "n_samples": n_samples, "regimes": {}}

    try:
        # 1. Pure-Python scalar oracle check (36-way across H1/H2/H3)
        oracle_pass = 0
        for reg, _ in REGIMES:
            orc = eval_fast16_python_oracle(n_ops=4096, regime=reg, seed=seed)
            for cmpge in (0, 1):
                for df in (0, 1, 2):
                    for ilp2 in (0, 1):
                        r = k69.run_fast16_bench(
                            "v69_fast16_avx512", workers, 4096, reg, seed,
                            {"cmpge_probe_mode": cmpge, "dense_fast_mode": df, "rec_ilp2_mode": ilp2},
                        )
                        for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "fault_cnt", "cap_fault_cnt"):
                            assert r[key] == orc[key], f"Oracle mismatch reg={reg} {key}"
                        oracle_pass += 1
        summary["oracle_pass"] = oracle_pass
        print(f"[v6.9] Pure-Python scalar oracle: {oracle_pass}/{oracle_pass} PASS")

        # 2. Paired interleaved ablation per regime
        rng = random.Random(seed)
        for reg, reg_name in REGIMES:
            # Warmup persistent pool & flat slabs
            k69.run_fast16_bench("v69_fast16_avx512", workers, n_ops, reg, seed)
            posix_runs = [k69.run_fast16_bench("posix_pipe_criu", 1, n_ops, reg, seed + s) for s in range(3)]
            posix_med = statistics.median(r["elapsed_us"] for r in posix_runs)
            posix_rec_med = statistics.median(r["recover_us"] for r in posix_runs)
            for s, r in enumerate(posix_runs):
                rows.append({
                    "regime": reg, "regime_name": reg_name, "candidate": "posix_pipe_criu",
                    "sample": s, "seed": seed + s,
                    "elapsed_us": r["elapsed_us"], "exec_us": r["exec_us"],
                    "ipc_us": r["ipc_us"], "ckpt_us": r["ckpt_us"], "recover_us": r["recover_us"],
                    "dense_hot_overwrites": 0, "rec_ilp2_quads": 0, "promo_slot_scans": 0,
                })

            by_cand: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in CANDIDATES}
            for s in range(n_samples):
                order = list(CANDIDATES)
                rng.shuffle(order)
                for cname, cfg in order:
                    r = k69.run_fast16_bench("v69_fast16_avx512", workers, n_ops, reg, seed + s, cfg)
                    by_cand[cname].append(r)
                    rows.append({
                        "regime": reg, "regime_name": reg_name, "candidate": cname,
                        "sample": s, "seed": seed + s,
                        "elapsed_us": r["elapsed_us"], "exec_us": r["exec_us"],
                        "ipc_us": r["ipc_us"], "ckpt_us": r["ckpt_us"], "recover_us": r["recover_us"],
                        "dense_hot_overwrites": r["dense_hot_overwrites"],
                        "rec_ilp2_quads": r["rec_ilp2_quads"],
                        "promo_slot_scans": r["promo_slot_scans"],
                    })

            base_el = [r["elapsed_us"] for r in by_cand["v68_equiv"]]
            base_ex = [r["exec_us"] for r in by_cand["v68_equiv"]]
            base_rc = [r["recover_us"] for r in by_cand["v68_equiv"]]
            print(f"\n=== Regime {reg}: {reg_name} (POSIX med={posix_med:.1f} us, rec={posix_rec_med:.1f} us) ===")
            reg_sum: Dict[str, Any] = {"posix_med_us": posix_med, "candidates": {}}
            for cname, _ in CANDIDATES:
                rs = by_cand[cname]
                el = [r["elapsed_us"] for r in rs]
                ex = [r["exec_us"] for r in rs]
                rc = [r["recover_us"] for r in rs]
                med_el = statistics.median(el)
                med_ex = statistics.median(ex)
                med_rc = statistics.median(rc)
                pct_el = [(el[i] - base_el[i]) / base_el[i] * 100.0 for i in range(n_samples)]
                pct_rc = [(rc[i] - base_rc[i]) / base_rc[i] * 100.0 for i in range(n_samples)]
                med_pct = statistics.median(pct_el)
                ci_lo, ci_hi = _paired_bootstrap_ci(pct_el, seed=seed + reg * 100)
                wins = sum(1 for i in range(n_samples) if el[i] < base_el[i])
                p_el = _wilcoxon_signed_rank_p([el[i] - base_el[i] for i in range(n_samples)])
                p_rc = _wilcoxon_signed_rank_p([rc[i] - base_rc[i] for i in range(n_samples)])
                med_rc_pct = statistics.median(pct_rc)
                wins_rc = sum(1 for i in range(n_samples) if rc[i] < base_rc[i])
                hot_ow = rs[-1]["dense_hot_overwrites"]
                ilp2_q = rs[-1]["rec_ilp2_quads"]
                print(
                    f"  {cname:15s}: med={med_el:7.1f} us (exec={med_ex:6.1f}, rec={med_rc:5.1f}) | "
                    f"vs v68: {med_pct:+6.2f}% [{ci_lo:+6.2f}%, {ci_hi:+6.2f}%] {wins:2d}/{n_samples} p={p_el:.5f} | "
                    f"rec: {med_rc_pct:+6.2f}% {wins_rc:2d}/{n_samples} p={p_rc:.5f} | "
                    f"POSIX={posix_med/med_el:5.2f}x | hot_ow={hot_ow} ilp2_q={ilp2_q}"
                )
                reg_sum["candidates"][cname] = {
                    "med_us": med_el, "med_exec_us": med_ex, "med_rec_us": med_rc,
                    "vs_v68_pct": med_pct, "ci95": [ci_lo, ci_hi], "wins": wins, "p_el": p_el,
                    "rec_pct": med_rc_pct, "wins_rc": wins_rc, "p_rc": p_rc,
                    "vs_posix_x": posix_med / med_el,
                    "dense_hot_overwrites": hot_ow, "rec_ilp2_quads": ilp2_q,
                }
            summary["regimes"][reg_name] = reg_sum
    finally:
        k69.close()

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary["wall_s"] = time.perf_counter() - t0
    print(f"\n[v6.9] Saved {len(rows)} rows to {out_csv} in {summary['wall_s']:.1f}s")
    return summary


if __name__ == "__main__":
    run_v69_experiment()
