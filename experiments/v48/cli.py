"""CLI entrypoint for GPU-Native OS v4.8 (`GNO-IPC`)."""
import argparse
from experiments.v48.runtime import GnoV48NativeKernel
from experiments.v48.shell import GnoShellV48, DEFAULT_V48_SCRIPT


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v4.8 (GNO-IPC) CLI")
    p.add_argument("--script", type=str, default=None, help="Inline shell script to execute")
    args = p.parse_args()
    k = GnoV48NativeKernel()
    try:
        sh = GnoShellV48(k, boot_banner=False)
        out = sh.execute(args.script if args.script else DEFAULT_V48_SCRIPT, echo_prompt=False)
        if out:
            print(out)
    finally:
        k.close()


if __name__ == "__main__":
    main()
