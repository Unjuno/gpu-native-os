"""CLI entry point for GPU-Native OS v6.3 (`GNO-HASH`)."""
import sys
from experiments.v63.shell import GnoShellV63


def main() -> None:
    sh = GnoShellV63(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("hashstat")
            sh.execute("hash_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
