"""CLI entrypoint for GPU-Native OS v6.2 (`GNO-VEC16`)."""
import argparse
import json

from experiments.v62.shell import GnoShellV62


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.2 (GNO-VEC16) CLI")
    p.add_argument("--mode", default="v62_vec16_avx512")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=46_080)
    p.add_argument("--regime", type=int, default=1)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--bucket-way", type=int, default=16)
    p.add_argument("--prefetch-dist", type=int, default=4)
    p.add_argument("--parent-pf-mode", type=int, default=1)
    args = p.parse_args()
    sh = GnoShellV62()
    res = sh.cmd_vec16_bench(
        mode=args.mode,
        workers=args.workers,
        n_ops=args.n_ops,
        regime=args.regime,
        seed=args.seed,
        config={
            "bucket_way": args.bucket_way,
            "prefetch_dist": args.prefetch_dist,
            "parent_pf_mode": args.parent_pf_mode,
        },
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
