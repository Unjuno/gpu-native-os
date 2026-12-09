"""CLI entrypoint for v8.5 GNO-OCC-WAVE-TENSOR-ISA."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.v85_occ_wave.experiment import run_v85_crossover, run_v85_search_comparison
from experiments.v85_occ_wave.runtime import emit_cuda_v85_megakernel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v8.5 GNO-OCC-WAVE-TENSOR-ISA experiments.")
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--skip-search", action="store_true")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    emit_cuda_v85_megakernel(here / "gno_v85_occ_wave_megakernel.cu")
    run_v85_crossover(reps=args.reps, B=args.batch_size, out_csv=here / "crossover-v85.csv")
    if not args.skip_search:
        run_v85_search_comparison(
            reps=max(5, args.reps // 3), B=args.batch_size, budget=args.budget, out_csv=here / "search-compare-v85.csv"
        )


if __name__ == "__main__":
    main()
