"""CLI entrypoint for GPU-Native OS v5.7 (`GNO-FUSE`)."""
import sys
from experiments.v57.runtime import GnoV57NativeKernel
from experiments.v57.shell import GnoShellV57


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    k = GnoV57NativeKernel()
    try:
        sh = GnoShellV57(k, boot_banner=False)
        cmd = " ".join(args) if args else "fusestat"
        print(sh.execute(cmd, echo_prompt=False))
        return 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
