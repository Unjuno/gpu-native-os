"""CLI entrypoint for GPU-Native OS v5.1 (`GNO-SCALE`)."""
import argparse
from experiments.v51.runtime import GnoV51NativeKernel
from experiments.v51.shell import GnoShellV51


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-Native OS v5.1 (GNO-SCALE) CLI")
    parser.add_argument("-c", "--cmd", type=str, default="scalestat", help="Single shell command to run")
    args = parser.parse_args()
    k = GnoV51NativeKernel()
    try:
        sh = GnoShellV51(k, boot_banner=False)
        print(sh.execute(args.cmd, echo_prompt=False))
    finally:
        k.close()


if __name__ == "__main__":
    main()
