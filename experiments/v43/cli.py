"""Developer CLI Entrypoint for GPU-Native OS v4.3 (Trap-Free GNO-COW)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v43.runtime import GnoV43NativeKernel
from experiments.v43.shell import GnoShellV43


def main():
    parser = argparse.ArgumentParser(description="GPU-Native OS v4.3 Developer CLI (GNO-COW)")
    parser.add_argument("--image", type=str, default="")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--save-png", type=str, default="")
    args = parser.parse_args()

    boot_bytes = Path(args.image).read_bytes() if (args.image and Path(args.image).exists()) else None
    k = GnoV43NativeKernel(mode="opt")
    try:
        sh = GnoShellV43(k, boot_banner=True, use_native_exec=True, boot_image_bytes=boot_bytes)

        if args.demo or not args.interactive:
            print(sh.execute("sh /home/v43_demo.sh", echo_prompt=True))
            if args.save_png and hasattr(k, "save_png"):
                k.save_png(args.save_png, scale=2)
                print(f"Saved GPU framebuffer PNG -> {args.save_png}")
            return

        print('GPU-Native OS v4.3 Interactive Shell (type "exit" to quit)')
        while True:
            try:
                cwd = k.pwd() if hasattr(k, "pwd") else "/"
                line = input(f"gno@gpu:{cwd}$ ")
            except EOFError:
                break
            if line.strip().lower() in ("exit", "quit"):
                break
            out = sh.execute(line, echo_prompt=True)
            if out:
                print(out)
            if args.save_png and hasattr(k, "save_png"):
                k.save_png(args.save_png, scale=2)
    finally:
        k.close()


if __name__ == "__main__":
    main()
