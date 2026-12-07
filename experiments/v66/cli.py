"""CLI entry point for GPU-Native OS v6.6 (`GNO-PIPE16`)."""
import sys

from experiments.v66.shell import V66Shell


def main() -> None:
    sh = V66Shell(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("pipe16stat")
            sh.execute("pipe16_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
