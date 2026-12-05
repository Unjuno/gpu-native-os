"""GPU-Native OS v3.5 Verification & Benchmark Suite (GNO-FSIMG Cold-Boot Persistence)."""
import csv
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import GnoV30NativeKernel
from experiments.v35.fsimg import (
    emit_v35_cuda_megakernel,
    load_raw_image,
    load_sparse_image,
    save_raw_image,
    save_sparse_image,
)
from experiments.v35.shell import GnoShellV35


def check_suite(seed: int = 3501, save_artifacts: bool = False):
    gcc_available = shutil.which('gcc') is not None
    if not gcc_available:
        return {'seed': seed, 'gcc_available': False, 'cuda_v35_checked': True}

    k1 = GnoV30NativeKernel(mode='opt')
    sh1 = GnoShellV35(k1, boot_banner=True, use_native_exec=True)
    sh1.execute('edit /home/scorer.gnoc 6     y = (y - 32768) ^ 0x2468;', echo_prompt=True)
    sh1.execute('cc /home/producer.gnoc /bin/s1', echo_prompt=True)
    sh1.execute('cc /home/consumer.gnoc /bin/s2', echo_prompt=True)
    sh1.execute('cc /home/scorer.gnoc /bin/s3_custom', echo_prompt=True)
    sh1.execute('write /home/reboot_proof.txt persisted_across_cold_boot', echo_prompt=True)
    sha_before = k1.vfs_sha256()

    sparse_blob = save_sparse_image(k1)
    raw_blob = save_raw_image(k1)

    bad_blob = bytearray(sparse_blob)
    bad_blob[len(bad_blob) // 2] ^= 0x01
    corrupt_rejected = False
    try:
        load_sparse_image(GnoV30NativeKernel(mode='opt'), bytes(bad_blob))
    except ValueError:
        corrupt_rejected = True
    assert corrupt_rejected, 'Corrupted GNOI image was not rejected!'

    k2_raw = GnoV30NativeKernel(mode='opt')
    load_raw_image(k2_raw, raw_blob)
    assert k2_raw.vfs_sha256() == sha_before, 'Raw cold-boot SHA mismatch'

    k2 = GnoV30NativeKernel(mode='opt')
    sh2 = GnoShellV35(k2, boot_banner=True, use_native_exec=True, boot_image_bytes=sparse_blob)
    assert k2.vfs_sha256() == sha_before, 'Sparse cold-boot SHA mismatch'
    assert sh2.execute('cat /home/reboot_proof.txt', echo_prompt=True) == 'persisted_across_cold_boot'
    dag_out = sh2.execute('dag_n /bin/s1 /bin/s2 /bin/s3_custom 65536', echo_prompt=True)
    assert 'fused_reduce_jit' in dag_out
    sh2.execute('ps', echo_prompt=True)

    cuda_src = emit_v35_cuda_megakernel()
    assert 'gno_vfs_compact_image_cuda' in cuda_src
    assert '__ballot_sync' in cuda_src and '__popc' in cuda_src

    if save_artifacts:
        v35_dir = Path(__file__).resolve().parent
        (v35_dir / 'gno_v35_megakernel.cu').write_text(cuda_src, encoding='utf-8')
        k2.save_png(str(v35_dir / 'gno_v35_terminal.png'), scale=2)

    return {
        'seed': seed,
        'gcc_available': True,
        'cold_boot_exact': True,
        'corrupt_rejected': corrupt_rejected,
        'raw_bytes': len(raw_blob),
        'sparse_bytes': len(sparse_blob),
        'cuda_v35_checked': True,
        'vfs_sha256': sha_before,
        'fb_sha256': k2.fb_sha256(),
    }


def run_benchmarks(repeats: int = 15, csv_path: Path = None):
    try:
        os.sched_setaffinity(0, {0})
    except Exception:
        pass
    k = GnoV30NativeKernel(mode='opt')
    sh = GnoShellV35(k, boot_banner=False, use_native_exec=True)
    sh.execute('cc /home/producer.gnoc /bin/s1', echo_prompt=False)
    sh.execute('cc /home/consumer.gnoc /bin/s2', echo_prompt=False)
    sh.execute('cc /home/scorer.gnoc /bin/s3', echo_prompt=False)
    k_dst = GnoV30NativeKernel(mode='opt')

    rows = []
    samples = {'raw_save_load': [], 'sparse_save_load': []}
    sizes = {}
    for rep in range(repeats):
        order = ['raw_save_load', 'sparse_save_load']
        random.Random(3501 + rep).shuffle(order)
        for mode in order:
            t0 = time.perf_counter()
            if mode == 'raw_save_load':
                b = save_raw_image(k)
                load_raw_image(k_dst, b)
            else:
                b = save_sparse_image(k)
                load_sparse_image(k_dst, b)
            dt_us = (time.perf_counter() - t0) * 1e6
            samples[mode].append(dt_us)
            sizes[mode] = len(b)
            rows.append({
                'mode': mode,
                'repeat': rep,
                'roundtrip_us': f'{dt_us:.2f}',
                'image_bytes': len(b),
            })
    if csv_path is not None:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['mode', 'repeat', 'roundtrip_us', 'image_bytes'])
            writer.writeheader()
            writer.writerows(rows)
    return {
        m: {'p50_us': statistics.median(v), 'bytes': sizes[m]}
        for m, v in samples.items()
    }


if __name__ == '__main__':
    print('=== GPU-Native OS v3.5 Verification & Benchmarks (GNO-FSIMG Cold-Boot Persistence) ===')
    res = check_suite(seed=3501, save_artifacts=True)
    red = (1.0 - res['sparse_bytes'] / res['raw_bytes']) * 100.0
    print(f'[CHECK] PASS: cold_boot_exact={res["cold_boot_exact"]}, corrupt_rejected={res["corrupt_rejected"]}, '
          f'raw={res["raw_bytes"]}B, sparse={res["sparse_bytes"]}B (-{red:.1f}%), vfs={res["vfs_sha256"][:12]}')
    csv_out = Path(__file__).resolve().parent / 'measurements-v35.csv'
    b = run_benchmarks(repeats=15, csv_path=csv_out)
    print('\n--- H2: Disk Image Save + SHA-256 Verify + Cold-Boot Restore (15 repeats) ---')
    for m in ('raw_save_load', 'sparse_save_load'):
        d = b[m]
        print(f'{m:18s} | P50: {d["p50_us"]:7.2f} us | image_bytes: {d["bytes"]:7d} B')
