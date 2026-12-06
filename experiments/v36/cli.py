"""Developer CLI Entrypoint for GPU-Native OS v3.6 (Persistent Multi-SM Pool + C11 GNO-FSIMG)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import GnoV30NativeKernel
from experiments.v36.shell import GnoShellV36


def main():
    parser = argparse.ArgumentParser(description='GPU-Native OS v3.6 Developer CLI (Multi-SM Pool)')
    parser.add_argument('--image', type=str, default='')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--save-png', type=str, default='')
    args = parser.parse_args()

    boot_bytes = Path(args.image).read_bytes() if (args.image and Path(args.image).exists()) else None
    k = GnoV30NativeKernel(mode='opt')
    sh = GnoShellV36(k, boot_banner=True, use_native_exec=True, boot_image_bytes=boot_bytes)

    if args.demo or not args.interactive:
        print(sh.execute('sh /home/mp_demo.sh', echo_prompt=True))
        if args.save_png:
            k.save_png(args.save_png, scale=2)
            print(f'Saved GPU framebuffer PNG -> {args.save_png}')
        return

    print('GPU-Native OS v3.6 Interactive Shell (type "exit" to quit)')
    while True:
        try:
            line = input(f'gno@gpu:{k.pwd()}$ ')
        except EOFError:
            break
        if line.strip().lower() in ('exit', 'quit'):
            break
        out = sh.execute(line, echo_prompt=True)
        if out:
            print(out)
        if args.save_png:
            k.save_png(args.save_png, scale=2)


if __name__ == '__main__':
    main()
