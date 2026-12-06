"""CLI entrypoint for GPU-Native OS v5.0 (`GNO-ARENA`)."""
import argparse
from experiments.v50.runtime import GnoV50NativeKernel
from experiments.v50.shell import GnoShellV50, DEFAULT_V50_SCRIPT


def main() -> None:
    p = argparse.ArgumentParser(description="GPU-Native OS v5.0 (GNO-ARENA) CLI")
    p.add_argument("--script", type=str, default=None, help="Inline shell script to execute")
    args = p.parse_args()
    k = GnoV50NativeKernel()
    try:
        sh = GnoShellV50(k, boot_banner=False)
        out = sh.execute(args.script if args.script else DEFAULT_V50_SCRIPT, echo_prompt=False)
        if out:
            print(out)
    finally:
        k.close()


if __name__ == "__main__":
    main()
