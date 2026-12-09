"""Benchmark harness for GPU-Native OS v7.1 (`GNO-SPLIT`)."""
import csv
import json
import os
import platform
import statistics
import time
from typing import Any, Dict, List

from .formal_verify import run_differential_v71_fuzzer, verify_inv7_rw_split_soundness
from .runtime import DEFAULT_CFG_V71, GnoV71NativeKernel, emit_v71_cuda_megakernel

DIR = os.path.dirname(os.path.abspath(__file__))
REGIME_NAMES = {0: "mixed_skew", 1: "massive_sparse", 2: "hot_overwrite"}


def _iqr(vals: List[float]) -> float:
    if len(vals) < 4:
        return 0.0
    qs = statistics.quantiles(vals, n=4)
    return qs[2] - qs[0]


def run_paired_ab(
    k: GnoV71NativeKernel,
    hyp: str,
    cfg_a: Dict[str, int],
    cfg_b: Dict[str, int],
    regime: int,
    workers: int,
    n_ops: int = 184_320,
    pairs: int = 24,
    seed: int = 3001,
) -> Dict[str, Any]:
    k.run_split_bench("v71_split", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_a)
    k.run_split_bench("v71_split", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_b)

    ratios_tot, ratios_exec = [], []
    a_tots, b_tots, a_execs, b_execs = [], [], [], []
    wins_tot = wins_exec = 0
    split_reads = 0

    for p in range(pairs):
        if (p & 1) == 0:
            ra = k.run_split_bench("v71_split", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_a)
            rb = k.run_split_bench("v71_split", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_b)
        else:
            rb = k.run_split_bench("v71_split", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_b)
            ra = k.run_split_bench("v71_split", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_a)

        assert ra["read_xor_64"] == rb["read_xor_64"], f"read_xor mismatch in {hyp}"
        assert ra["ipc_xor_64"] == rb["ipc_xor_64"], f"ipc_xor mismatch in {hyp}"
        assert ra["recovered_xor_64"] == rb["recovered_xor_64"], f"recovered_xor mismatch in {hyp}"

        split_reads = int(rb["rw_split_vec8_reads"])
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
        "rw_split_vec8_reads": split_reads,
        "a_tot_med_us": round(statistics.median(a_tots), 2),
        "b_tot_med_us": round(statistics.median(b_tots), 2),
        "tot_delta_pct": round((statistics.median(ratios_tot) - 1.0) * 100.0, 2),
        "tot_wins": f"{wins_tot}/{pairs}",
        "a_exec_med_us": round(statistics.median(a_execs), 2),
        "b_exec_med_us": round(statistics.median(b_execs), 2),
        "exec_delta_pct": round((statistics.median(ratios_exec) - 1.0) * 100.0, 2),
        "exec_wins": f"{wins_exec}/{pairs}",
    }


def run_v71_experiment(n_ops: int = 184_320, pairs: int = 24, holdout_reps: int = 7) -> Dict[str, Any]:
    t0 = time.time()
    cuda_meta = emit_v71_cuda_megakernel()
    inv7 = verify_inv7_rw_split_soundness()
    fuzz = run_differential_v71_fuzzer(trials=9)
    assert inv7["passed"] and fuzz["passed"], "Formal checks failed!"

    k = GnoV71NativeKernel()
    ab_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    try:
        for reg in (0, 1, 2):
            for w in (1, 2):
                cfg_a = dict(DEFAULT_CFG_V71, ro_sparse_pf=0, rw_batch_split=0)
                cfg_b = dict(DEFAULT_CFG_V71, ro_sparse_pf=1, rw_batch_split=0)
                row = run_paired_ab(k, "H1_ro_sparse_pf", cfg_a, cfg_b, reg, w, n_ops=n_ops, pairs=pairs)
                ab_rows.append(row)
                print(
                    f"[H1] {row['regime']:14s} w={w}: tot={row['tot_delta_pct']:+6.2f}% ({row['tot_wins']}) | "
                    f"exec={row['exec_delta_pct']:+6.2f}% ({row['exec_wins']})"
                )

        for reg in (0, 1, 2):
            for w in (1, 2):
                cfg_a = dict(DEFAULT_CFG_V71, ro_sparse_pf=0, rw_batch_split=0)
                cfg_b = dict(DEFAULT_CFG_V71, ro_sparse_pf=0, rw_batch_split=1)
                row = run_paired_ab(k, "H2_rw_batch_split", cfg_a, cfg_b, reg, w, n_ops=n_ops, pairs=pairs)
                ab_rows.append(row)
                print(
                    f"[H2] {row['regime']:14s} w={w}: tot={row['tot_delta_pct']:+6.2f}% ({row['tot_wins']}) | "
                    f"exec={row['exec_delta_pct']:+6.2f}% ({row['exec_wins']}) | split_reads={row['rw_split_vec8_reads']}"
                )

        for reg in (0, 1, 2):
            for mode in ("posix_pipe_criu", "v71_split"):
                runs = [
                    k.run_split_bench(mode=mode, workers=2, n_ops=n_ops, regime=reg, seed=4001)
                    for _ in range(holdout_reps)
                ]
                tots = [r["elapsed_us"] for r in runs]
                execs = [r["exec_us"] for r in runs]
                recs = [r["recover_us"] for r in runs]
                mops = [r["m_ops_per_sec"] for r in runs]
                summary_rows.append({
                    "regime": REGIME_NAMES[reg],
                    "mode": mode,
                    "workers": 2,
                    "n_ops": n_ops,
                    "reps": holdout_reps,
                    "elapsed_med_us": round(statistics.median(tots), 2),
                    "elapsed_iqr_us": round(_iqr(tots), 2),
                    "exec_med_us": round(statistics.median(execs), 2),
                    "rec_med_us": round(statistics.median(recs), 2),
                    "m_ops_med": round(statistics.median(mops), 3),
                    "retained_bytes": int(runs[-1]["retained_bytes"]),
                    "rw_split_vec8_reads": int(runs[-1]["rw_split_vec8_reads"]),
                })
    finally:
        k.close()

    ab_csv = os.path.join(DIR, "paired-ab-v71.csv")
    with open(ab_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ab_rows[0].keys()))
        w.writeheader()
        w.writerows(ab_rows)

    sum_csv = os.path.join(DIR, "summary-v71.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    return {
        "host": platform.platform(),
        "physical_gpu_ready": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "cuda": cuda_meta,
        "inv7": inv7,
        "fuzz": fuzz,
        "paired_ab_csv": ab_csv,
        "summary_csv": sum_csv,
    }


if __name__ == "__main__":
    meta = run_v71_experiment()
    print(json.dumps({k: v for k, v in meta.items() if k not in ("inv7", "fuzz")}, indent=2))
