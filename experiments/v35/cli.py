"""Developer CLI Entrypoint for GPU-Native OS v3.5 (Persistent Disk Images & In-OS Editor)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import GnoV30NativeKernel
from experiments.v35.fsimg import emit_v35_cuda_megakernel
from experiments.v35.shell import GnoShellV35


def main():
    parser = argparse.ArgumentParser(description='GPU-Native OS v3.5 Developer CLI (GNO-FSIMG)')
    parser.add_argument('--image', type=str, default='', help='Boot from existing .gnoi disk image')
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--interactive', action='store_true')
    parser.add_argument('--save-png', type=str, default='')
    parser.add_argument('--emit-cuda', type=str, default='')
    args = parser.parse_args()

    if args.emit_cuda:
        Path(args.emit_cuda).write_text(emit_v35_cuda_megakernel(), encoding='utf-8')
        print(f'Wrote unified v3.5 SM70+ CUDA megakernel to {args.emit_cuda}')
        if not args.demo and not args.interactive:
            return

    boot_bytes = Path(args.image).read_bytes() if (args.image and Path(args.image).exists()) else None
    k = GnoV30NativeKernel(mode='opt')
    sh = GnoShellV35(k, boot_banner=True, use_native_exec=True, boot_image_bytes=boot_bytes)

    if args.demo or not args.interactive:
        demo_img = Path(__file__).resolve().parent / 'demo_disk.gnoi'
        for cmd in [
            'edit /home/scorer.gnoc 6     y = (y - 32768) ^ 0x2468;',
            'head /home/scorer.gnoc 8',
            'cc /home/scorer.gnoc /bin/s3_custom',
            f'save_img {demo_img}',
        ]:
            print(sh.execute(cmd, echo_prompt=True))
        k2 = GnoV30NativeKernel(mode='opt')
        sh2 = GnoShellV35(k2, boot_banner=True, use_native_exec=True, boot_image_bytes=demo_img.read_bytes())
        for cmd in [
            'ls /bin',
            'cc /home/producer.gnoc /bin/s1',
            'cc /home/consumer.gnoc /bin/s2',
            'dag_n /bin/s1 /bin/s2 /bin/s3_custom 65536',
            'ps',
        ]:
            print(sh2.execute(cmd, echo_prompt=True))
        if args.save_png:
            k2.save_png(args.save_png, scale=2)
            print(f'Saved cold-boot GPU framebuffer PNG -> {args.save_png}')
        demo_img.unlink(missing_ok=True)
        return

    print('GPU-Native OS v3.5 Interactive Shell (type "exit" to quit)')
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
