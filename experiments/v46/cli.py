"""CLI entry point for GPU-Native OS v4.6 (`GNO-FLOW`)."""
import argparse
from experiments.v46.experiment import run_v46_experiment
from experiments.v46.runtime import GnoV46NativeKernel
from experiments.v46.shell import GnoShellV46


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v4.6 GNO-FLOW CLI")
    p.add_argument("--bench", action="store_true", help="Run full v4.6 experiment & save CSV/CUDA artifacts")
    p.add_argument("--cmd", type=str, default="flow_bench 30720 1 1601", help="Shell command to execute")
    args = p.parse_args()
    if args.bench:
        run_v46_experiment(save_artifacts=True)
        return
    k = GnoV46NativeKernel(mode="opt")
    try:
        sh = GnoShellV46(k, boot_banner=False, use_native_exec=True)
        print(sh.execute(args.cmd, echo_prompt=True))
    finally:
        k.close()


if __name__ == "__main__":
    main()
