"""CLI entrypoint for GPU-Native OS v5.5 (`GNO-BATCH`)."""
import sys
from experiments.v55.shell import GnoShellV55


def main() -> int:
    sh = GnoShellV55(boot_banner=False)
    if len(sys.argv) > 1:
        print(sh.execute(" ".join(sys.argv[1:]), echo_prompt=False))
        return 0
    print(sh.execute("batchstat", echo_prompt=False))
    print(sh.execute("batch_bench 9600 1 2501", echo_prompt=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
