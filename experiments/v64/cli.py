"""CLI entry point for GPU-Native OS v6.4 (`GNO-ADAPT`)."""
import sys
from experiments.v64.shell import GnoShellV64


def main() -> None:
    sh = GnoShellV64(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("adaptstat")
            sh.execute("adapt_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
