"""CLI entry point for GPU-Native OS v7.1 (`GNO-SPLIT`)."""
import argparse
import json
from .experiment import run_v71_experiment
from .formal_verify import run_differential_v71_fuzzer, verify_inv7_rw_split_soundness


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-Native OS v7.1 (GNO-SPLIT) CLI")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--n-ops", type=int, default=184_320)
    ap.add_argument("--pairs", type=int, default=24)
    args = ap.parse_args()
    if args.verify_only:
        inv7 = verify_inv7_rw_split_soundness()
        fuzz = run_differential_v71_fuzzer()
        print(json.dumps({"inv7": inv7, "fuzz": fuzz}, indent=2))
        if not (inv7["passed"] and fuzz["passed"]):
            raise SystemExit(1)
    else:
        meta = run_v71_experiment(n_ops=args.n_ops, pairs=args.pairs)
        print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
