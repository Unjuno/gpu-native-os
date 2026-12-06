"""CLI entrypoint for GPU-Native OS v6.0 (`GNO-SIMD8`)."""
import sys
from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v60.shell import GnoShellV60


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    k = GnoV60NativeKernel()
    try:
        sh = GnoShellV60(k, boot_banner=False)
        cmd = " ".join(args) if args else "simd8stat"
        print(sh.execute(cmd, echo_prompt=False))
        return 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
