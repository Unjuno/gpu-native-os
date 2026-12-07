"""CLI entry point for GPU-Native OS v6.7 (`GNO-CMPGE16`)."""
import sys

from experiments.v67.shell import V67Shell


def main() -> None:
    sh = V67Shell(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("cmpge16stat")
            sh.execute("cmpge16_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
