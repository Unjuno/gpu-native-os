"""CLI entry point for v10.3 (GNO-OS-V103-ZEROCOPY-PINGPONG-ADAPTIVE-MW)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiment import run_v103_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run v10.3 GNO-OS-V103-ZEROCOPY-PINGPONG-ADAPTIVE-MW "
            "verification, 4-tier build, policy search, and paired benchmark suite."
        )
    )
    parser.add_argument("--seed", type=int, default=103202612, help="Master RNG seed")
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
    parser.add_argument(
        "--skip-tier-check",
        action="store_true",
        help="Skip 4-tier compiler verification (Native/AVX2/Scalar/ASan+UBSan)",
    )
    args = parser.parse_args()

    summary = run_v103_experiment(
        seed=args.seed,
        samples=args.samples,
        search_budget=args.search_budget,
        out_dir=args.out_dir,
        run_tier_check=not args.skip_tier_check,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
