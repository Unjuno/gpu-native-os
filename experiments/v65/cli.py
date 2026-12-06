"""CLI entry point for GPU-Native OS v6.5 (`GNO-SOA16`)."""
import sys
from experiments.v65.shell import GnoShellV65


def main() -> None:
    sh = GnoShellV65(boot_banner=True)
    try:
        if len(sys.argv) > 1:
            sh.execute(" ".join(sys.argv[1:]))
        else:
            sh.execute("soa16stat")
            sh.execute("soa16_bench 9600 1 3101")
    finally:
        sh.close()


if __name__ == "__main__":
    main()
