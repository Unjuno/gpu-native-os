"""CLI entry point for GNO-OS-V86-WARP-BATCH-COALESCE."""

from __future__ import annotations

import argparse
import json

from .experiment import run_full_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GNO-OS-V86-WARP-BATCH-COALESCE benchmark & verification.")
    parser.add_argument("--seed", type=int, default=86202612)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--search-budget", type=int, default=16)
    parser.add_argument("--no-csv", action="store_true")
    args = parser.parse_args()

    res = run_full_experiment(
        seed=args.seed,
        samples=args.samples,
        search_budget=args.search_budget,
        write_csv=not args.no_csv,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
