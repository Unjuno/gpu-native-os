"""Developer CLI Entrypoint for GPU-Native OS v3.1.

Usage:
  python3 -m experiments.v31.cli --demo --save-png experiments/v31/gno_v31_terminal.png
  python3 -m experiments.v31.cli --interactive
  python3 -m experiments.v31.cli --emit-cuda experiments/v31/gno_v31_megakernel.cu
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import GnoV30NativeKernel
from experiments.v31.runtime import emit_v31_cuda_megakernel
from experiments.v31.shell import GnoShellV31

DEMO_COMMANDS_V31 = [
    'cat /home/hash32.gno | grep XOR',
    'ls /home | wc',
    'sh /home/dev_pipeline.sh',
]


def main():
    parser = argparse.ArgumentParser(description='GPU-Native OS v3.1 Developer CLI')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--save-png', type=str, default='')
    parser.add_argument('--emit-cuda', type=str, default='')
    args = parser.parse_args()

    if args.emit_cuda:
        Path(args.emit_cuda).write_text(emit_v31_cuda_megakernel(), encoding='utf-8')
        print(f'Wrote unified SM70+ CUDA megakernel to {args.emit_cuda}')
        if not args.demo and not args.interactive:
            return

    k = GnoV30NativeKernel(mode='opt')
    sh = GnoShellV31(k, boot_banner=True, use_native_exec=True)

    if args.demo or not args.interactive:
        for cmd in DEMO_COMMANDS_V31:
            print(f'gno@gpu:{k.pwd()}$ {cmd}')
            out = sh.execute(cmd, echo_prompt=True)
            if out:
                print(out)
        if args.save_png:
            k.save_png(args.save_png, scale=2)
            print(f'Saved live GPU framebuffer PNG -> {args.save_png}')
        return

    print('GPU-Native OS v3.1 Interactive Shell (type "exit" to quit)')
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
