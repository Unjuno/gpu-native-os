"""CLI entry point for GPU-Native OS v4.7 (`GNO-COMPACT`)."""
import argparse
from experiments.v47.experiment import run_v47_experiment
from experiments.v47.runtime import GnoV47NativeKernel
from experiments.v47.shell import GnoShellV47


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v4.7 GNO-COMPACT CLI")
    p.add_argument("--bench", action="store_true", help="Run full v4.7 experiment & save CSV/CUDA artifacts")
    p.add_argument("--cmd", type=str, default="compact_bench 46080 2 1701", help="Shell command to execute")
    args = p.parse_args()
    if args.bench:
        run_v47_experiment(save_artifacts=True)
        return
    k = GnoV47NativeKernel(mode="opt")
    try:
        sh = GnoShellV47(k, boot_banner=False, use_native_exec=True)
        print(sh.execute(args.cmd, echo_prompt=True))
    finally:
        k.close()


if __name__ == "__main__":
    main()
