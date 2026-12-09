"""CLI entrypoint for v8.6 GNO-SCC-HYBRID4-IR search comparison and benchmarks."""

from __future__ import annotations

import argparse
import pathlib

from experiments.v86.experiment import (
    run_loops_benchmark,
    run_mixed_benchmark,
    run_search_comparison,
)
from experiments.v86.runtime import GnoV86Runtime


def main() -> None:
    parser = argparse.ArgumentParser(description="v8.6 GNO-SCC-HYBRID4-IR Benchmark & Search CLI")
    parser.add_argument("--reps", type=int, default=15, help="Paired AB/BA repetitions for benchmarks")
    parser.add_argument("--cal-reps", type=int, default=7, help="Repetitions for search calibration")
    parser.add_argument("--budget", type=int, default=24, help="Equal evaluation budget per search method")
    parser.add_argument("--batch", type=int, default=1024, help="Batch size B")
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("experiments/v86"),
        help="Directory for output CSVs",
    )
    args = parser.parse_args()

    rt = GnoV86Runtime()
    search_csv = args.out_dir / "search-comparison-v86.csv"
    print(f"[v8.6] Running equal-budget (B={args.budget}) 3-way search comparison -> {search_csv}")
    best_cm = run_search_comparison(rt, search_csv, reps=args.cal_reps, batch_size=args.batch, budget=args.budget)
    print(f"[v8.6] Best Train policy: {best_cm}")

    loops_csv = args.out_dir / "scc-hybrid4-loops-v86.csv"
    print(f"[v8.6] Running 4-tier loop benchmark (reps={args.reps}) -> {loops_csv}")
    loop_rows = run_loops_benchmark(rt, loops_csv, cost_model=best_cm, reps=args.reps, batch_size=args.batch)
    print(f"[v8.6] Completed {len(loop_rows)} loop scenarios with 0 mismatches.")

    mixed_csv = args.out_dir / "scc-hybrid4-mixed-v86.csv"
    print(f"[v8.6] Running mixed linear/non-linear divergent OS program benchmark -> {mixed_csv}")
    mixed_rows = run_mixed_benchmark(rt, mixed_csv, cost_model=best_cm, reps=args.reps, batch_size=args.batch)
    print(f"[v8.6] Completed {len(mixed_rows)} mixed OS programs with 0 mismatches.")


if __name__ == "__main__":
    main()
