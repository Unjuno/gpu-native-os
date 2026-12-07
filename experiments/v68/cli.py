"""CLI entry point for GPU-Native OS v6.8 (`GNO-PACK16`)."""
import sys

from experiments.v68.shell import V68Shell


def main() -> None:
    sh = V68Shell(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("pack16stat")
            sh.execute("pack16_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
