"""Developer CLI Entrypoint for GPU-Native OS v4.0 (Unified 5-Pillar Developer Platform)."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v40.runtime import GnoV40NativeKernel
from experiments.v40.shell import GnoShellV40


def main():
    parser = argparse.ArgumentParser(description="GPU-Native OS v4.0 Developer CLI (Unified 5-Pillar Platform)")
    parser.add_argument("--image", type=str, default="")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--scorecard-json", type=str, default="")
    parser.add_argument("--save-png", type=str, default="")
    args = parser.parse_args()

    boot_bytes = Path(args.image).read_bytes() if (args.image and Path(args.image).exists()) else None
    k = GnoV40NativeKernel(mode="opt")
    try:
        sh = GnoShellV40(k, boot_banner=True, use_native_exec=True, boot_image_bytes=boot_bytes)

        if args.demo or not args.interactive:
            print(sh.execute("sh /home/v40_demo.sh", echo_prompt=True))
            if args.scorecard_json and k._last_scorecard is not None:
                Path(args.scorecard_json).write_text(json.dumps(k._last_scorecard, indent=2), encoding="utf-8")
            if args.save_png:
                k.save_png(args.save_png, scale=2)
                print(f"Saved GPU framebuffer PNG -> {args.save_png}")
            return

        print('GPU-Native OS v4.0 Interactive Shell (type "exit" to quit)')
        while True:
            try:
                line = input(f"gno@gpu:{k.pwd()}$ ")
            except EOFError:
                break
            if line.strip().lower() in ("exit", "quit"):
                break
            out = sh.execute(line, echo_prompt=True)
            if out:
                print(out)
            if args.save_png:
                k.save_png(args.save_png, scale=2)
    finally:
        k.close()


if __name__ == "__main__":
    main()
