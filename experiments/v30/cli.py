"""Developer CLI Entrypoint for GPU-Native OS v3.0.

Usage:
  python3 -m experiments.v30.cli --demo --save-png experiments/v30/gno_v30_terminal.png
  python3 -m experiments.v30.cli --interactive
  python3 -m experiments.v30.cli --emit-cuda experiments/v30/gno_v30_kernel.cu
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import GnoV30NativeKernel, V30ReferenceOS, emit_v30_cuda_kernel
from experiments.v30.shell import GnoShell

DEMO_COMMANDS = [
    'uname',
    'ls /',
    'cd /home',
    'ls',
    'cat vecadd.gno',
    'compile vecadd.gno /bin/vecadd',
    'run /bin/vecadd 2048',
    'write /tmp/dev.log GPU-Native-OS-v3.0-Ready',
    'sync',
    'crash_test',
    'ps',
]


def main():
    parser = argparse.ArgumentParser(description='GPU-Native OS v3.0 Developer CLI')
    parser.add_argument('--demo', action='store_true', help='Run scripted developer demo session')
    parser.add_argument('--interactive', action='store_true', help='Start interactive GNO-Shell REPL')
    parser.add_argument('--backend', choices=['opt', 'scalar', 'python'], default='opt')
    parser.add_argument('--save-png', type=str, default='', help='Save 640x200 GPU framebuffer PNG')
    parser.add_argument('--emit-cuda', type=str, default='', help='Write SM70+ CUDA megakernel .cu')
    args = parser.parse_args()

    if args.emit_cuda:
        Path(args.emit_cuda).write_text(emit_v30_cuda_kernel(), encoding='utf-8')
        print(f'Wrote SM70+ CUDA megakernel to {args.emit_cuda}')
        if not args.demo and not args.interactive:
            return

    kernel = V30ReferenceOS() if args.backend == 'python' else GnoV30NativeKernel(mode=args.backend)
    sh = GnoShell(kernel, boot_banner=True)

    if args.demo or not args.interactive:
        for cmd in DEMO_COMMANDS:
            print(f'gno@gpu:{kernel.pwd()}$ {cmd}')
            out = sh.execute(cmd, echo_prompt=True)
            if out:
                print(out)
        if args.save_png and hasattr(kernel, 'save_png'):
            kernel.save_png(args.save_png, scale=2)
            print(f'Saved live GPU framebuffer PNG -> {args.save_png}')
            print(f'VFS SHA-256: {kernel.vfs_sha256()[:16]} | FB SHA-256: {kernel.fb_sha256()[:16]}')
        return

    print('GPU-Native OS v3.0 Interactive Shell (type "exit" to quit)')
    while True:
        try:
            line = input(f'gno@gpu:{kernel.pwd()}$ ')
        except EOFError:
            break
        if line.strip().lower() in ('exit', 'quit'):
            break
        out = sh.execute(line, echo_prompt=True)
        if out:
            print(out)
        if args.save_png and hasattr(kernel, 'save_png'):
            kernel.save_png(args.save_png, scale=2)


if __name__ == '__main__':
    main()
