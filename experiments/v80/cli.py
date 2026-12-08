"""CLI entry point for GPU-Native OS v8.0 (`GNO-TENSOR-ISA`)."""
import argparse
import json
from .experiment import run_v80_experiment


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-Native OS v8.0 (GNO-TENSOR-ISA) CLI")
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--density-thresh-permille", type=int, default=400)
    args = ap.parse_args()
    meta = run_v80_experiment(
        batch_size=args.batch_size,
        reps=args.reps,
        density_thresh_permille=args.density_thresh_permille,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
