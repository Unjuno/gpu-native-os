"""CLI entrypoint for GPU-Native OS v6.1 (`GNO-KV16-P2`)."""
import argparse
import json

from experiments.v61.shell import GnoV61Shell


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.1 (GNO-KV16-P2) runner")
    p.add_argument("--mode", default="v61_kv16p2", choices=["posix_pipe_criu", "v61_kv16p2"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=184_320)
    p.add_argument("--regime", type=int, default=1)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--prefetch-dist", type=int, default=8)
    p.add_argument("--avx512-mix", type=int, default=1)
    args = p.parse_args()
    sh = GnoV61Shell()
    try:
        res = sh.run(
            mode=args.mode,
            workers=args.workers,
            n_ops=args.n_ops,
            regime=args.regime,
            seed=args.seed,
            config={"prefetch_dist": args.prefetch_dist, "use_avx512_mix": args.avx512_mix},
        )
        print(json.dumps(res, indent=2))
    finally:
        sh.close()


if __name__ == "__main__":
    main()
