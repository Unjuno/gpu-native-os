"""CLI entry point for v10.1 Ghost-Gated Direct Execution & Adaptive Phase-Shift Decay experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiment import run_v101_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run v10.1 GNO-OS-V101-GHOST-GATED-DIRECT-EXEC "
            "verification and benchmark suite."
        )
    )
    parser.add_argument("--seed", type=int, default=101202612, help="Master RNG seed")
    parser.add_argument(
        "--samples",
        type=int,
        default=15,
        help="Paired round-robin samples per workload",
    )
    parser.add_argument(
        "--search-budget",
        type=int,
        default=16,
        help="Equal evaluation budget per optimizer",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Output directory for CSV artifacts",
    )
    args = parser.parse_args()

    summary = run_v101_experiment(
        seed=args.seed,
        samples=args.samples,
        search_budget=args.search_budget,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
