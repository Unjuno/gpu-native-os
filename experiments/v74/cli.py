"""CLI entry point for GPU-Native OS v7.3 (`GNO-PHB16`)."""
import sys

from experiments.v74.shell import V73Shell


def main() -> None:
    sh = V73Shell(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("simt16stat")
            sh.execute("simt16_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
