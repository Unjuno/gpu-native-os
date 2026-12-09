"""CLI entry point for GPU-Native OS v6.7 (`GNO-INDEX`)."""
import argparse
import json
from .shell import GnoV67Shell


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.7 (GNO-INDEX) CLI")
    p.add_argument("--mode", default="v67_index", choices=["posix_pipe_criu", "v67_index"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=9600)
    p.add_argument("--regime", type=int, default=1)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--pg-slot-idx", type=int, default=1)
    p.add_argument("--pre-promote-rec", type=int, default=0)
    args = p.parse_args()
    sh = GnoV67Shell()
    try:
        res = sh.run_index_bench(
            mode=args.mode,
            workers=args.workers,
            n_ops=args.n_ops,
            regime=args.regime,
            seed=args.seed,
            config={
                "pg_slot_idx": args.pg_slot_idx,
                "pre_promote_rec": args.pre_promote_rec,
            },
        )
        print(json.dumps(res, indent=2))
    finally:
        sh.close()


if __name__ == "__main__":
    main()
