"""CLI entrypoint for GPU-Native OS v4.9 (`GNO-HYBRID`)."""
import argparse
from experiments.v49.runtime import GnoV49NativeKernel
from experiments.v49.shell import GnoShellV49, DEFAULT_V49_SCRIPT


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v4.9 (GNO-HYBRID) CLI")
    p.add_argument("--script", type=str, default=None, help="Inline shell script to execute")
    args = p.parse_args()
    k = GnoV49NativeKernel()
    try:
        sh = GnoShellV49(k, boot_banner=False)
        out = sh.execute(args.script if args.script else DEFAULT_V49_SCRIPT, echo_prompt=False)
        if out:
            print(out)
    finally:
        k.close()


if __name__ == "__main__":
    main()
