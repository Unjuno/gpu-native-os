"""CLI entrypoint for GPU-Native OS v5.8 (`GNO-SPLIT`)."""
import sys
from experiments.v58.runtime import GnoV58NativeKernel
from experiments.v58.shell import GnoShellV58


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    k = GnoV58NativeKernel()
    try:
        sh = GnoShellV58(k, boot_banner=False)
        cmd = " ".join(args) if args else "splitstat"
        print(sh.execute(cmd, echo_prompt=False))
        return 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
