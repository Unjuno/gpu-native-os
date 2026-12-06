"""CLI entry point for GPU-Native OS v6.6 (`GNO-FUSE`)."""
import argparse
import json
from .shell import GnoV66Shell


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.6 (GNO-FUSE) CLI")
    p.add_argument("--mode", default="v66_fuse", choices=["posix_pipe_criu", "v66_fuse"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=9600)
    p.add_argument("--regime", type=int, default=1)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--flat-ring", type=int, default=1)
    p.add_argument("--rec-fused-unique", type=int, default=0)
    p.add_argument("--rec-pf", type=int, default=0)
    args = p.parse_args()
    sh = GnoV66Shell()
    try:
        res = sh.run_fuse_bench(
            mode=args.mode,
            workers=args.workers,
            n_ops=args.n_ops,
            regime=args.regime,
            seed=args.seed,
            config={
                "flat_ring": args.flat_ring,
                "rec_fused_unique": args.rec_fused_unique,
                "rec_pf": args.rec_pf,
            },
        )
        print(json.dumps(res, indent=2))
    finally:
        sh.close()


if __name__ == "__main__":
    main()
