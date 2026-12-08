"""CLI entry point for GPU-Native OS v7.2 (`GNO-LAZYBM16`)."""
import sys

from experiments.v72.shell import V72Shell


def main() -> None:
    sh = V72Shell(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("lazybm16stat")
            sh.execute("lazybm16_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
