"""CLI entry point for GPU-Native OS v7.0 (`GNO-PROVE`)."""
import argparse
import json
from .experiment import run_v70_experiment
from .formal_verify import run_all_formal_checks


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-Native OS v7.0 (GNO-PROVE) CLI")
    ap.add_argument("--verify-only", action="store_true", help="Run formal invariant proofs and differential fuzzer only")
    ap.add_argument("--n-ops", type=int, default=184_320)
    ap.add_argument("--pairs", type=int, default=24)
    args = ap.parse_args()
    if args.verify_only:
        rep = run_all_formal_checks(trials=12)
        print(json.dumps(rep, indent=2))
        if not rep["all_passed"]:
            raise SystemExit(1)
    else:
        meta = run_v70_experiment(n_ops=args.n_ops, pairs=args.pairs)
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
