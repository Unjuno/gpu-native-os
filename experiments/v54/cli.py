"""CLI entrypoint for GPU-Native OS v5.4 (`GNO-SECTOR`)."""
import sys
from experiments.v54.shell import GnoShellV54


def main() -> int:
    sh = GnoShellV54(boot_banner=False)
    if len(sys.argv) > 1:
        print(sh.execute(" ".join(sys.argv[1:]), echo_prompt=False))
        return 0
    print(sh.execute("sectorstat", echo_prompt=False))
    print(sh.execute("sector_bench 9600 1 2401", echo_prompt=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
