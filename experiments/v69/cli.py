"""CLI entry point for GPU-Native OS v6.9 (`GNO-COMPACT`)."""
import argparse
import json
from .shell import GnoV69Shell


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.9 (GNO-COMPACT) CLI")
    p.add_argument("--mode", default="v69_compact", choices=["posix_pipe_criu", "v69_compact"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=9600)
    p.add_argument("--regime", type=int, default=1)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--rec-wave8", type=int, default=1)
    p.add_argument("--hot-dense-fast", type=int, default=0)
    args = p.parse_args()
    sh = GnoV69Shell()
    try:
        res = sh.run_compact_bench(
            mode=args.mode,
            workers=args.workers,
            n_ops=args.n_ops,
            regime=args.regime,
            seed=args.seed,
            config={
                "rec_wave8": args.rec_wave8,
                "hot_dense_fast": args.hot_dense_fast,
            },
        )
        print(json.dumps(res, indent=2))
    finally:
        sh.close()


if __name__ == "__main__":
    main()
