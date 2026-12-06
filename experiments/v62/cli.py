"""CLI entrypoint for GPU-Native OS v6.2 (`GNO-STREAM`)."""
import sys
from experiments.v62.runtime import GnoV62NativeKernel
from experiments.v62.shell import GnoShellV62


def main() -> None:
    k = GnoV62NativeKernel()
    try:
        sh = GnoShellV62(k)
        cmd = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "streamstat"
        print(sh.execute(cmd))
    finally:
        k.close()


if __name__ == "__main__":
    main()
