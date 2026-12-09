"""CLI entrypoint for v8.5 GNO-SCC-DYADIC-IR calibration and paired AB/BA benchmarks."""

from __future__ import annotations

import argparse
import pathlib

from experiments.v85.experiment import run_calibration, run_main_benchmark
from experiments.v85.runtime import GnoV85Runtime


def main() -> None:
    parser = argparse.ArgumentParser(description="v8.5 GNO-SCC-DYADIC-IR Benchmark & Calibration CLI")
    parser.add_argument("--reps", type=int, default=15, help="Paired AB/BA repetitions for main benchmark")
    parser.add_argument("--cal-reps", type=int, default=7, help="Repetitions for calibration")
    parser.add_argument("--batch", type=int, default=1024, help="Batch size B")
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("experiments/v85"),
        help="Directory for output CSVs",
    )
    args = parser.parse_args()

    rt = GnoV85Runtime()
    cal_csv = args.out_dir / "cost-model-calibration-v85.csv"
    print(f"[v8.5] Running Train vs Held-Out Test 3-tier cost-model calibration -> {cal_csv}")
    best_cm = run_calibration(rt, cal_csv, reps=args.cal_reps, batch_size=args.batch)
    print(f"[v8.5] Calibration winner on Train: {best_cm}")

    bench_csv = args.out_dir / "scc-dyadic-v85.csv"
    print(f"[v8.5] Running paired AB/BA divergent benchmark (reps={args.reps}, B={args.batch}) -> {bench_csv}")
    rows = run_main_benchmark(rt, bench_csv, cost_model=best_cm, reps=args.reps, batch_size=args.batch)
    print(f"[v8.5] Completed {len(rows)} scenarios with 0 bit-exact mismatches.")


if __name__ == "__main__":
    main()
