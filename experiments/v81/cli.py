"""CLI entry point for GPU-Native OS v8.1 (`GNO-MATPOW-IR`)."""
import argparse
import json
from .experiment import run_v81_experiment


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-Native OS v8.1 (GNO-MATPOW-IR) CLI")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=15)
    args = ap.parse_args()
    meta = run_v81_experiment(batch_size=args.batch_size, reps=args.reps)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
