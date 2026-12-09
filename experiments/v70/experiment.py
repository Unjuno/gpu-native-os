"""Benchmark harness for GPU-Native OS v7.0 (`GNO-PROVE`).

Runs:
  1. Unconfounded paired interleaved A/B tests (n=24 pairs, AB/BA order-balanced) at N=184,320
     across all 3 regimes (mixed_skew, massive_sparse, hot_overwrite) and workers={1, 2} for:
       - H1: avx512_cmpge_probe (0 vs 1)
       - H2: tx_lookahead_pf (0 vs 1, on top of adopted H1)
  2. Formal verification summary + unified SM80+/SM90+ CUDA megakernel emission.
  3. 2x2 holdout summary (`summary-v70.csv`) vs POSIX reference (`posix_pipe_criu`).
"""
import csv
import json
import os
import platform
import statistics
import time
from typing import Any, Dict, List

from .formal_verify import run_all_formal_checks
from .runtime import DEFAULT_CFG_V70, GnoV70NativeKernel, emit_v70_cuda_megakernel

DIR = os.path.dirname(os.path.abspath(__file__))
REGIME_NAMES = {0: "mixed_skew", 1: "massive_sparse", 2: "hot_overwrite"}


def _iqr(vals: List[float]) -> float:
    if len(vals) < 4:
        return 0.0
    qs = statistics.quantiles(vals, n=4)
    return qs[2] - qs[0]


def run_paired_ab(
    k: GnoV70NativeKernel,
    hyp: str,
    cfg_a: Dict[str, int],
    cfg_b: Dict[str, int],
    regime: int,
    workers: int,
    n_ops: int = 184_320,
    pairs: int = 24,
    seed: int = 3001,
) -> Dict[str, Any]:
    k.run_prove_bench("v70_prove", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_a)
    k.run_prove_bench("v70_prove", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_b)

    ratios_tot, ratios_exec, ratios_rec = [], [], []
    a_tots, b_tots, a_execs, b_execs, a_recs, b_recs = [], [], [], [], [], []
    wins_tot = wins_exec = wins_rec = 0
    cmpge_active = 0

    for p in range(pairs):
        if (p & 1) == 0:
            ra = k.run_prove_bench("v70_prove", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_a)
            rb = k.run_prove_bench("v70_prove", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_b)
        else:
            rb = k.run_prove_bench("v70_prove", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_b)
            ra = k.run_prove_bench("v70_prove", workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=cfg_a)

        assert ra["read_xor_64"] == rb["read_xor_64"], f"read_xor mismatch in {hyp}"
        assert ra["ipc_xor_64"] == rb["ipc_xor_64"], f"ipc_xor mismatch in {hyp}"
        assert ra["recovered_xor_64"] == rb["recovered_xor_64"], f"recovered_xor mismatch in {hyp}"

        cmpge_active = int(rb["avx512_cmpge_active"])
        a_tots.append(ra["elapsed_us"]); b_tots.append(rb["elapsed_us"])
        a_execs.append(ra["exec_us"]); b_execs.append(rb["exec_us"])
        a_recs.append(ra["recover_us"]); b_recs.append(rb["recover_us"])

        rt = rb["elapsed_us"] / ra["elapsed_us"]
        re = rb["exec_us"] / ra["exec_us"]
        rr = rb["recover_us"] / ra["recover_us"]
        ratios_tot.append(rt); ratios_exec.append(re); ratios_rec.append(rr)
        if rt < 1.0:
            wins_tot += 1
        if re < 1.0:
            wins_exec += 1
        if rr < 1.0:
            wins_rec += 1

    return {
        "hypothesis": hyp,
        "regime": REGIME_NAMES[regime],
        "workers": workers,
        "n_ops": n_ops,
        "pairs": pairs,
        "avx512_cmpge_active": cmpge_active,
        "a_tot_med_us": round(statistics.median(a_tots), 2),
        "b_tot_med_us": round(statistics.median(b_tots), 2),
        "tot_delta_pct": round((statistics.median(ratios_tot) - 1.0) * 100.0, 2),
        "tot_wins": f"{wins_tot}/{pairs}",
        "a_exec_med_us": round(statistics.median(a_execs), 2),
        "b_exec_med_us": round(statistics.median(b_execs), 2),
        "exec_delta_pct": round((statistics.median(ratios_exec) - 1.0) * 100.0, 2),
        "exec_wins": f"{wins_exec}/{pairs}",
        "a_rec_med_us": round(statistics.median(a_recs), 2),
        "b_rec_med_us": round(statistics.median(b_recs), 2),
        "rec_delta_pct": round((statistics.median(ratios_rec) - 1.0) * 100.0, 2),
        "rec_wins": f"{wins_rec}/{pairs}",
    }


def run_v70_experiment(n_ops: int = 184_320, pairs: int = 24, holdout_reps: int = 7) -> Dict[str, Any]:
    t0 = time.time()
    cuda_meta = emit_v70_cuda_megakernel()
    formal_meta = run_all_formal_checks(trials=12)
    assert formal_meta["all_passed"], "Formal checks failed!"

    k = GnoV70NativeKernel()
    ab_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    try:
        for reg in (0, 1, 2):
            for w in (1, 2):
                cfg_a = dict(DEFAULT_CFG_V70, avx512_cmpge_probe=0, tx_lookahead_pf=0)
                cfg_b = dict(DEFAULT_CFG_V70, avx512_cmpge_probe=1, tx_lookahead_pf=0)
                row = run_paired_ab(k, "H1_avx512_cmpge", cfg_a, cfg_b, reg, w, n_ops=n_ops, pairs=pairs)
                ab_rows.append(row)
                print(
                    f"[H1] {row['regime']:14s} w={w}: tot={row['tot_delta_pct']:+6.2f}% ({row['tot_wins']}) | "
                    f"exec={row['exec_delta_pct']:+6.2f}% ({row['exec_wins']}) | rec={row['rec_delta_pct']:+6.2f}% ({row['rec_wins']})"
                )

        for reg in (0, 1, 2):
            for w in (1, 2):
                cfg_a = dict(DEFAULT_CFG_V70, avx512_cmpge_probe=1, tx_lookahead_pf=0)
                cfg_b = dict(DEFAULT_CFG_V70, avx512_cmpge_probe=1, tx_lookahead_pf=1)
                row = run_paired_ab(k, "H2_tx_lookahead_pf", cfg_a, cfg_b, reg, w, n_ops=n_ops, pairs=pairs)
                ab_rows.append(row)
                print(
                    f"[H2] {row['regime']:14s} w={w}: tot={row['tot_delta_pct']:+6.2f}% ({row['tot_wins']}) | "
                    f"exec={row['exec_delta_pct']:+6.2f}% ({row['exec_wins']}) | rec={row['rec_delta_pct']:+6.2f}% ({row['rec_wins']})"
                )

        for reg in (0, 1, 2):
            for mode in ("posix_pipe_criu", "v70_prove"):
                runs = [
                    k.run_prove_bench(mode=mode, workers=2, n_ops=n_ops, regime=reg, seed=4001)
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
                    "ipc_alloc_calls": int(runs[-1]["ipc_alloc_calls"]),
                    "avx512_cmpge_active": int(runs[-1]["avx512_cmpge_active"]),
                })
    finally:
        k.close()

    ab_csv = os.path.join(DIR, "paired-ab-v70.csv")
    with open(ab_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ab_rows[0].keys()))
        w.writeheader()
        w.writerows(ab_rows)

    sum_csv = os.path.join(DIR, "summary-v70.csv")
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    return {
        "host": platform.platform(),
        "physical_gpu_ready": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "cuda": cuda_meta,
        "formal": formal_meta,
        "paired_ab_csv": ab_csv,
        "summary_csv": sum_csv,
    }


if __name__ == "__main__":
    meta = run_v70_experiment()
    print(json.dumps({k: v for k, v in meta.items() if k != "formal"}, indent=2))
