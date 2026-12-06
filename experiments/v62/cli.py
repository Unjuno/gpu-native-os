"""CLI entrypoint for GPU-Native OS v6.2 (`GNO-KV16-S4`)."""
import argparse
import json

from experiments.v62.shell import GnoV62Shell


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.2 (GNO-KV16-S4) runner")
    p.add_argument("--mode", default="v62_kv16s4", choices=["posix_pipe_criu", "v62_kv16s4"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=184_320)
    p.add_argument("--regime", type=int, default=1)
    p.add_argument("--seed", type=int, default=3001)
    p.add_argument("--prefetch-dist", type=int, default=8)
    p.add_argument("--batch-read-mix", type=int, default=1)
    p.add_argument("--dense-ptr-fast", type=int, default=1)
    args = p.parse_args()
    sh = GnoV62Shell()
    try:
        res = sh.run(
            mode=args.mode,
            workers=args.workers,
            n_ops=args.n_ops,
            regime=args.regime,
            seed=args.seed,
            config={
                "prefetch_dist": args.prefetch_dist,
                "batch_read_mix": args.batch_read_mix,
                "dense_ptr_fast": args.dense_ptr_fast,
            },
        )
        print(json.dumps(res, indent=2))
    finally:
        sh.close()


if __name__ == "__main__":
    main()
