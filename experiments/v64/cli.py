"""GPU-Native OS v6.4 CLI (`GNO-ADAPT16`)."""
import argparse
import json
from experiments.v64.shell import GnoV64Shell


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.4 (GNO-ADAPT16) CLI")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--regime", type=int, default=1, help="0=mixed_skew, 1=massive_sparse, 2=hot_overwrite")
    p.add_argument("--n-ops", type=int, default=46_080)
    p.add_argument("--seed", type=int, default=4001)
    p.add_argument("--bucket-way", type=int, default=16, choices=[8, 16])
    p.add_argument("--load-factor", type=int, default=85, choices=[70, 80, 85])
    p.add_argument("--adapt-pf-mode", type=int, default=2, choices=[0, 1, 2])
    p.add_argument("--rec-m4-mode", type=int, default=1, choices=[0, 1])
    args = p.parse_args()

    sh = GnoV64Shell(workers=args.workers)
    res = sh.run_bench(
        regime=args.regime,
        n_ops=args.n_ops,
        seed=args.seed,
        config={
            "bucket_way": args.bucket_way,
            "load_factor_pct": args.load_factor,
            "adapt_pf_mode": args.adapt_pf_mode,
            "rec_m4_mode": args.rec_m4_mode,
        },
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
