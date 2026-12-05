"""CLI entrypoint for GPU-Native OS v5.6 (`GNO-SIMD4`)."""
import sys
from experiments.v56.runtime import GnoV56NativeKernel
from experiments.v56.shell import GnoShellV56


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    k = GnoV56NativeKernel()
    try:
        sh = GnoShellV56(k, boot_banner=False)
        cmd = " ".join(args) if args else "simd4stat"
        print(sh.execute(cmd, echo_prompt=False))
        return 0
    finally:
        k.close()


if __name__ == "__main__":
    raise SystemExit(main())
