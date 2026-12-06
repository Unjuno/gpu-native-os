"""Developer CLI Entrypoint for GPU-Native OS v3.3 (Zero-Copy GNO-IPC Multi-Process DAG)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import GnoV30NativeKernel
from experiments.v33.runtime import emit_v33_cuda_megakernel
from experiments.v33.shell import GnoShellV33


def main():
    parser = argparse.ArgumentParser(description='GPU-Native OS v3.3 Developer CLI (GNO-IPC)')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--save-png', type=str, default='')
    parser.add_argument('--emit-cuda', type=str, default='')
    args = parser.parse_args()

    if args.emit_cuda:
        Path(args.emit_cuda).write_text(emit_v33_cuda_megakernel(), encoding='utf-8')
        print(f'Wrote unified v3.3 SM70+ CUDA IPC megakernel to {args.emit_cuda}')
        if not args.demo and not args.interactive:
            return

    k = GnoV30NativeKernel(mode='opt')
    sh = GnoShellV33(k, boot_banner=True, use_native_exec=True)

    if args.demo or not args.interactive:
        out = sh.execute('sh /home/ipc_demo.sh', echo_prompt=True)
        print(out)
        if args.save_png:
            k.save_png(args.save_png, scale=2)
            print(f'Saved live GPU framebuffer PNG -> {args.save_png}')
        return

    print('GPU-Native OS v3.3 Interactive Shell (type "exit" to quit)')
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
