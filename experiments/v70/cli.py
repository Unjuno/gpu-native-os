"""CLI entry point for GPU-Native OS v7.0 (`GNO-ROBUST16`)."""
import sys

from experiments.v70.shell import V70Shell


def main() -> None:
    sh = V70Shell(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("robust16stat")
            sh.execute("robust16_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
