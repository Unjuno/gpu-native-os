"""CLI entry point for GNO-OS-V95-TEMPORAL-CHAIN-ARENA."""

from __future__ import annotations

import argparse
import json

from .experiment import DEFAULT_SAMPLES, DEFAULT_SEARCH_BUDGET, DEFAULT_SEED, run_full_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GNO-OS-V95-TEMPORAL-CHAIN-ARENA benchmark & verification.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--search-budget", type=int, default=DEFAULT_SEARCH_BUDGET)
    parser.add_argument("--no-csv", action="store_true")
    args = parser.parse_args()

    res = run_full_experiment(
        seed=args.seed,
        samples=args.samples,
        search_budget=args.search_budget,
        write_csv=not args.no_csv,
    )
    summary = {k: v for k, v in res.items() if k != "rows"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
