"""CLI entrypoint for GPU-Native OS v6.1 (`GNO-PIPE16`)."""
import sys
from experiments.v61.runtime import GnoV61NativeKernel
from experiments.v61.shell import GnoShellV61


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    k = GnoV61NativeKernel()
    try:
        sh = GnoShellV61(k, boot_banner=False)
        cmd = " ".join(args) if args else "pipe16stat"
        print(sh.execute(cmd, echo_prompt=False))
        return 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
