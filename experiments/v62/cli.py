"""CLI entry point for GPU-Native OS v6.2 (`GNO-GATE`)."""
import sys
from experiments.v62.shell import GnoShellV62


def main() -> None:
    sh = GnoShellV62(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("gtstat")
            sh.execute("gt_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
