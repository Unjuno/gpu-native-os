"""CLI entry point for GNO-OS-V84-SCAN-RESISTANT-CACHE."""

from __future__ import annotations

import argparse
import json
import os

from .experiment import DEFAULT_SAMPLES, DEFAULT_SEED, SEARCH_BUDGET, run_full_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GNO-OS-V84-SCAN-RESISTANT-CACHE experiment.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--budget", type=int, default=SEARCH_BUDGET)
    parser.add_argument(
        "--csv",
        type=str,
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "measurements_summary-v84.csv"),
    )
    args = parser.parse_args()
    summary = run_full_experiment(
        seed=args.seed,
        samples=args.samples,
        search_budget=args.budget,
        csv_path=args.csv,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
