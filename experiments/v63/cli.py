"""CLI entry point for GPU-Native OS v6.3 (`GNO-KV16-S5`)."""
import argparse
import json

from experiments.v63.runtime import DEFAULT_V63_CONFIG, GnoV63NativeKernel


def main() -> None:
    ap = argparse.ArgumentParser(description="GPU-Native OS v6.3 (GNO-KV16-S5) benchmark CLI")
    ap.add_argument("--mode", default="v63_kv16s5", choices=["posix_pipe_criu", "v63_kv16s5"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-ops", type=int, default=184_320)
    ap.add_argument("--regime", type=int, default=1)
    ap.add_argument("--seed", type=int, default=3001)
    ap.add_argument("--batch-read-mix", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--dense-ptr-fast", type=int, default=1, choices=[0, 1])
    ap.add_argument("--rec-wide8", type=int, default=1, choices=[0, 1])
    args = ap.parse_args()

    cfg = dict(DEFAULT_V63_CONFIG)
    cfg["batch_read_mix"] = args.batch_read_mix
    cfg["dense_ptr_fast"] = args.dense_ptr_fast
    cfg["rec_wide8"] = args.rec_wide8

    k = GnoV63NativeKernel()
    try:
        rep = k.run_kv16s5_bench(
            mode=args.mode, workers=args.workers, n_ops=args.n_ops,
            regime=args.regime, seed=args.seed, config=cfg,
        )
        print(json.dumps(rep, indent=2))
    finally:
        k.close()


if __name__ == "__main__":
    main()
