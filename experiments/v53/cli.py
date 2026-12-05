"""CLI entrypoint for GPU-Native OS v5.3 (`GNO-CLINE`)."""
import argparse
from experiments.v53.runtime import GnoV53NativeKernel
from experiments.v53.shell import GnoShellV53


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU-Native OS v5.3 (GNO-CLINE) CLI")
    parser.add_argument("-c", "--cmd", type=str, default="clinestat", help="Single shell command to run")
    args = parser.parse_args()
    k = GnoV53NativeKernel()
    try:
        sh = GnoShellV53(k, boot_banner=False)
        print(sh.execute(args.cmd, echo_prompt=False))
    finally:
        k.close()


if __name__ == "__main__":
    main()
