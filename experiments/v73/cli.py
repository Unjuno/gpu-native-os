"""CLI entry point for GPU-Native OS v7.3 (`GNO-EVO-BO`)."""
import argparse
import json
from .experiment import run_v73_experiment


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-Native OS v7.3 (GNO-EVO-BO) CLI")
    ap.add_argument("--budget", type=int, default=36)
    ap.add_argument("--train-n-ops", type=int, default=36_864)
    ap.add_argument("--holdout-n-ops", type=int, default=184_320)
    args = ap.parse_args()
    meta = run_v73_experiment(budget=args.budget, train_n_ops=args.train_n_ops, holdout_n_ops=args.holdout_n_ops)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
