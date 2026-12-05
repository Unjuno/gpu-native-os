"""CLI entrypoint for GPU-Native OS v5.2 (`GNO-ZERO`)."""
import argparse
from experiments.v52.runtime import GnoV52NativeKernel
from experiments.v52.shell import GnoShellV52


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-Native OS v5.2 (GNO-ZERO) CLI")
    parser.add_argument("-c", "--cmd", type=str, default="zerostat", help="Single shell command to run")
    args = parser.parse_args()
    k = GnoV52NativeKernel()
    try:
        sh = GnoShellV52(k, boot_banner=False)
        print(sh.execute(args.cmd, echo_prompt=False))
    finally:
        k.close()


if __name__ == "__main__":
    main()
