"""CLI entry point for GPU-Native OS v6.9 (`GNO-DENSE16`)."""
import sys

from experiments.v69.shell import V69Shell


def main() -> None:
    sh = V69Shell(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("dense16stat")
            sh.execute("dense16_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
