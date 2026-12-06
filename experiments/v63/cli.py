"""CLI entrypoint for GPU-Native OS v6.3 (`GNO-WAVE`)."""
import argparse
import json
from experiments.v63.shell import run_wave_command


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v6.3 GNO-WAVE CLI")
    p.add_argument("--mode", default="v63_wave", choices=["posix_pipe_criu", "v63_wave"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--n-ops", type=int, default=9600)
    p.add_argument("--regime", type=int, default=1)
    p.add_argument("--seed", type=int, default=3001)
    args = p.parse_args()
    res = run_wave_command(args.mode, args.workers, args.n_ops, args.regime, args.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
