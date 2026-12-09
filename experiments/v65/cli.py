"""CLI entry point for GPU-Native OS v6.5 (`GNO-ADAPT`)."""
import argparse
import json
from .shell import GnoV65Shell


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.5 (GNO-ADAPT) CLI")
    p.add_argument("--mode", default="v65_adapt", choices=["posix_pipe_criu", "v65_adapt"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=9600)
    p.add_argument("--regime", type=int, default=1)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--adapt-union", type=int, default=1)
    p.add_argument("--wave-read-batch", type=int, default=0)
    args = p.parse_args()
    sh = GnoV65Shell()
    try:
        res = sh.run_adapt_bench(
            mode=args.mode,
            workers=args.workers,
            n_ops=args.n_ops,
            regime=args.regime,
            seed=args.seed,
            config={"adapt_union": args.adapt_union, "wave_read_batch": args.wave_read_batch},
        )
        print(json.dumps(res, indent=2))
    finally:
        sh.close()


if __name__ == "__main__":
    main()
