"""CLI entry point for GPU-Native OS v8.3 (`GNO-BLOCKDIAG-IR`)."""
import argparse
import json

from .experiment import run_v83_experiment


def main() -> None:
    p = argparse.ArgumentParser(description="Run GPU-Native OS v8.3 GNO-BLOCKDIAG-IR benchmark")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--reps", type=int, default=15)
    args = p.parse_args()
    meta = run_v83_experiment(batch_size=args.batch_size, reps=args.reps)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
