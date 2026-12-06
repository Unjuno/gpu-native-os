"""CLI entrypoint for GPU-Native OS v5.9 (`GNO-HOIST`)."""
import sys
from experiments.v59.runtime import GnoV59NativeKernel
from experiments.v59.shell import GnoShellV59


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    k = GnoV59NativeKernel()
    try:
        sh = GnoShellV59(k, boot_banner=False)
        cmd = " ".join(args) if args else "hoiststat"
        print(sh.execute(cmd, echo_prompt=False))
        return 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
