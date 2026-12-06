"""GPU-Native OS v6.3 CLI (`GNO-FUSE16`)."""
import argparse
import json

from experiments.v63.shell import GnoV63Shell


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.3 (GNO-FUSE16) CLI")
    p.add_argument("--mode", default="v63_fuse16_avx512", choices=["posix_pipe_criu", "v63_fuse16_avx512"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=46_080)
    p.add_argument("--regime", type=int, default=1, choices=[0, 1, 2])
    p.add_argument("--seed", type=int, default=4001)
    p.add_argument("--bucket-way", type=int, default=16, choices=[8, 16])
    p.add_argument("--prefetch-dist", type=int, default=4, choices=[0, 4, 8])
    p.add_argument("--rec-m4-mode", type=int, default=1, choices=[0, 1])
    args = p.parse_args()
    sh = GnoV63Shell()
    try:
        res = sh.run_bench(
            mode=args.mode,
            workers=args.workers,
            n_ops=args.n_ops,
            regime=args.regime,
            seed=args.seed,
            config={
                "bucket_way": args.bucket_way,
                "prefetch_dist": args.prefetch_dist,
                "rec_m4_mode": args.rec_m4_mode,
            },
        )
        print(json.dumps(res, indent=2))
    finally:
        sh.close()


if __name__ == "__main__":
    main()
