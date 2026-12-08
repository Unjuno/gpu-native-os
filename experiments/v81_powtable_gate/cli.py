"""CLI entrypoint for v8.1 (GNO-OS-V81-POWTABLE-GATE)."""

from __future__ import annotations

import argparse
import json
import sys

from .experiment import SAMPLES_PER_CELL, run_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run v8.1 GNO-OS-V81-POWTABLE-GATE benchmark")
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_CELL, help="Samples per workload/mode cell")
    parser.add_argument("--csv-out", type=str, default=None, help="Output CSV path")
    parser.add_argument("--no-search", action="store_true", help="Skip tau search comparison")
    args = parser.parse_args(argv)

    summary = run_benchmark(samples=args.samples, csv_out=args.csv_out, run_search=not args.no_search)
    print(json.dumps(summary, indent=2))
    if not (summary["sympy_verified"] and summary["oracle_all_match"] and summary["all_mutants_killed"]):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
