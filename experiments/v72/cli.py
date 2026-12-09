"""CLI entry point for GPU-Native OS v7.2 (`GNO-ADAPT-SPLIT`)."""
import argparse
import json
from .experiment import run_v72_experiment


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-Native OS v7.2 (GNO-ADAPT-SPLIT) CLI")
    ap.add_argument("--n-ops", type=int, default=184_320)
    ap.add_argument("--pairs", type=int, default=24)
    args = ap.parse_args()
    meta = run_v72_experiment(n_ops=args.n_ops, pairs=args.pairs)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
