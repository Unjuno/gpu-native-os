"""CLI entry point for GPU-Native OS v7.1 (`GNO-DPTR16`)."""
import sys

from experiments.v71.shell import V71Shell


def main() -> None:
    sh = V71Shell(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("dptr16stat")
            sh.execute("dptr16_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
