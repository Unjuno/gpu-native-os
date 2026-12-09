"""Command-line entry point for v8.1 GNO-HYBRID-TENSOR-ISA."""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.v81.experiment import (
    run_crossover_benchmark,
    run_evolutionary_policy_search,
)
from experiments.v81.runtime import emit_cuda_hybrid_megakernel


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v8.1 GNO-HYBRID-TENSOR-ISA experiments.")
    parser.add_argument("--reps", type=int, default=15, help="Paired interleaved repetitions per workload.")
    parser.add_argument("--batch-size", type=int, default=1024, help="Batch size B of parallel OS task contexts.")
    parser.add_argument("--skip-evo", action="store_true", help="Skip train/test policy search.")
    args = parser.parse_args()

    here = Path(__file__).resolve().parent
    emit_cuda_hybrid_megakernel(here / "gno_v81_hybrid_tensor_isa_megakernel.cu")
    run_crossover_benchmark(reps=args.reps, batch_size=args.batch_size, out_csv=here / "crossover-v81.csv")
    if not args.skip_evo:
        run_evolutionary_policy_search(reps=max(5, args.reps // 2), batch_size=args.batch_size, out_csv=here / "evolution-v81.csv")


if __name__ == "__main__":
    main()
