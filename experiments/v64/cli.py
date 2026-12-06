"""CLI entry point for GPU-Native OS v6.4 (`GNO-PIPE`)."""
import argparse
import json
from .shell import GnoV64Shell


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.4 (GNO-PIPE) CLI")
    p.add_argument("--mode", default="v64_pipe", choices=["posix_pipe_criu", "v64_pipe"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=9600)
    p.add_argument("--regime", type=int, default=1)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--union-filter", type=int, default=1)
    p.add_argument("--pf-root", type=int, default=0)
    args = p.parse_args()
    sh = GnoV64Shell()
    try:
        res = sh.run_pipe_bench(
            mode=args.mode,
            workers=args.workers,
            n_ops=args.n_ops,
            regime=args.regime,
            seed=args.seed,
            config={"union_filter": args.union_filter, "pf_root": args.pf_root},
        )
        print(json.dumps(res, indent=2))
    finally:
        sh.close()


if __name__ == "__main__":
    main()
