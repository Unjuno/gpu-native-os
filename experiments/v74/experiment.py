"""Benchmark harness for GPU-Native OS v7.4 (`GNO-REGIME`)."""
import csv
import json
import os
import platform
import statistics
import time
from typing import Any, Dict, List

import numpy as np

from .runtime import DEFAULT_CFG_V74, GnoV74NativeKernel

DIR = os.path.dirname(os.path.abspath(__file__))
REGIME_NAMES = {0: "mixed_skew", 1: "massive_sparse", 2: "hot_overwrite"}


def _pct(vals: List[float], q: float) -> float:
    return float(np.percentile(np.array(vals, dtype=np.float64), q))


def run_paired_ab(
    k: GnoV74NativeKernel,
    hyp: str,
    ctrl_val: int,
    regime: int,
    workers: int,
    n_ops: int = 184_320,
    pairs: int = 24,
    seed: int = 5001,
) -> Dict[str, Any]:
    cfg_a = dict(DEFAULT_CFG_V74, regime_adapt_ctrl=0)
    cfg_b = dict(DEFAULT_CFG_V74, regime_adapt_ctrl=ctrl_val)
    k.run_regime_bench("v74_regime", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_a)
    k.run_regime_bench("v74_regime", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_b)

    ratios_tot, ratios_exec = [], []
    a_tots, b_tots, a_execs, b_execs = [], [], [], []
    wins_tot = wins_exec = 0
    trig = 0
    a_mem = b_mem = 0

    for p in range(pairs):
        if (p & 1) == 0:
            ra = k.run_regime_bench("v74_regime", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_a)
            rb = k.run_regime_bench("v74_regime", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_b)
        else:
            rb = k.run_regime_bench("v74_regime", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_b)
            ra = k.run_regime_bench("v74_regime", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_a)

        assert ra["read_xor_64"] == rb["read_xor_64"], f"read_xor mismatch in {hyp}"
        assert ra["ipc_xor_64"] == rb["ipc_xor_64"], f"ipc_xor mismatch in {hyp}"
        assert ra["recovered_xor_64"] == rb["recovered_xor_64"], f"recovered_xor mismatch in {hyp}"

        trig = int(rb["regime_ctrl_triggered"])
        a_mem = int(ra["retained_bytes"]); b_mem = int(rb["retained_bytes"])
        a_tots.append(ra["elapsed_us"]); b_tots.append(rb["elapsed_us"])
        a_execs.append(ra["exec_us"]); b_execs.append(rb["exec_us"])

        rt = rb["elapsed_us"] / ra["elapsed_us"]
        re = rb["exec_us"] / ra["exec_us"]
        ratios_tot.append(rt); ratios_exec.append(re)
        if rt < 1.0:
            wins_tot += 1
        if re < 1.0:
            wins_exec += 1

    return {
        "hypothesis": hyp,
        "regime": REGIME_NAMES[regime],
        "workers": workers,
        "n_ops": n_ops,
        "pairs": pairs,
        "ctrl_triggered": trig,
        "a_tot_med_us": round(statistics.median(a_tots), 2),
        "b_tot_med_us": round(statistics.median(b_tots), 2),
        "tot_delta_pct": round((statistics.median(ratios_tot) - 1.0) * 100.0, 2),
        "tot_wins": f"{wins_tot}/{pairs}",
        "a_exec_med_us": round(statistics.median(a_execs), 2),
        "b_exec_med_us": round(statistics.median(b_execs), 2),
        "exec_delta_pct": round((statistics.median(ratios_exec) - 1.0) * 100.0, 2),
        "exec_wins": f"{wins_exec}/{pairs}",
        "a_mem_bytes": a_mem,
        "b_mem_bytes": b_mem,
    }


def run_v74_experiment(n_ops: int = 184_320, pairs: int = 24, holdout_reps: int = 9) -> Dict[str, Any]:
    t0 = time.time()
    k = GnoV74NativeKernel()
    ab_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    try:
        for hyp, ctrl_val in (("H1_regime_ctrl_p8", 1), ("H2_regime_ctrl_p8_lf45", 2)):
            for reg in (0, 1, 2):
                for w in (1, 2):
                    row = run_paired_ab(k, hyp, ctrl_val, reg, w, n_ops=n_ops, pairs=pairs)
                    ab_rows.append(row)
                    print(
                        f"[{hyp:22s}] {row['regime']:14s} w={w}: tot={row['tot_delta_pct']:+6.2f}% ({row['tot_wins']}) | "
                        f"exec={row['exec_delta_pct']:+6.2f}% ({row['exec_wins']}) | trig={row['ctrl_triggered']} mem={row['b_mem_bytes']}"
                    )

        for reg in (0, 1, 2):
            for mode in ("posix_pipe_criu", "v74_regime"):
                runs = [
                    k.run_regime_bench(mode=mode, workers=2, n_ops=n_ops, regime=reg, seed=6001)
                    for _ in range(holdout_reps)
                ]
                tots = [r["elapsed_us"] for r in runs]
                mops = [r["m_ops_per_sec"] for r in runs]
                summary_rows.append({
                    "regime": REGIME_NAMES[reg],
                    "mode": mode,
                    "workers": 2,
                    "n_ops": n_ops,
                    "reps": holdout_reps,
                    "p50_us": round(_pct(tots, 50), 2),
                    "p95_us": round(_pct(tots, 95), 2),
                    "p99_us": round(_pct(tots, 99), 2),
                    "m_ops_p50": round(_pct(mops, 50), 3),
                    "retained_bytes": int(runs[-1]["retained_bytes"]),
                    "ctrl_triggered": int(runs[-1]["regime_ctrl_triggered"]),
                })
    finally:
        k.close()

    ab_csv = os.path.join(DIR, "paired-ab-v74.csv")
    with open(ab_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ab_rows[0].keys()))
        w.writeheader()
        w.writerows(ab_rows)

    sum_csv = os.path.join(DIR, "summary-v74.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    return {
        "host": platform.platform(),
        "physical_gpu_ready": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "paired_ab_csv": ab_csv,
        "summary_csv": sum_csv,
    }


if __name__ == "__main__":
    meta = run_v74_experiment()
    print(json.dumps(meta, indent=2))
