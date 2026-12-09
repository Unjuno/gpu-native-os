"""CLI entrypoint for v8.2 GNO-DIVERGENT-TENSOR-ISA."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.v82.experiment import run_v82_crossover, run_v82_policy_search
from experiments.v82.runtime import emit_cuda_v82_megakernel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v8.2 GNO-DIVERGENT-TENSOR-ISA experiments.")
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--skip-evo", action="store_true")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    emit_cuda_v82_megakernel(here / "gno_v82_divergent_megakernel.cu")
    run_v82_crossover(reps=args.reps, B=args.batch_size, out_csv=here / "crossover-v82.csv")
    if not args.skip_evo:
        run_v82_policy_search(reps=max(5, args.reps // 3), B=args.batch_size, out_csv=here / "evolution-v82.csv")


if __name__ == "__main__":
    main()
