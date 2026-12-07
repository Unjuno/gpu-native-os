"""CLI entry point for GPU-Native OS v6.8 (`GNO-GATE`)."""
import argparse
import json
from .shell import GnoV68Shell


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.8 (GNO-GATE) CLI")
    p.add_argument("--mode", default="v68_gate", choices=["posix_pipe_criu", "v68_gate"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=9600)
    p.add_argument("--regime", type=int, default=1)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--adapt-pg-idx", type=int, default=1)
    p.add_argument("--rec-wave8", type=int, default=0)
    args = p.parse_args()
    sh = GnoV68Shell()
    try:
        res = sh.run_gate_bench(
            mode=args.mode,
            workers=args.workers,
            n_ops=args.n_ops,
            regime=args.regime,
            seed=args.seed,
            config={
                "adapt_pg_idx": args.adapt_pg_idx,
                "rec_wave8": args.rec_wave8,
            },
        )
        print(json.dumps(res, indent=2))
    finally:
        sh.close()


if __name__ == "__main__":
    main()
