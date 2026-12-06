"""GPU-Native OS v3.6 Verification & Benchmark Suite:
  - H1: Bit-exact 1T vs NT multi-core 3-stage collective reduction (`n=4,096` vs Python AST oracle
        and `n=1,048,576` 1T vs NT) + bit-exact Native C11 `GNO-FSIMG` cold-boot restore.
  - H2: Persistent multi-core worker pool scaling on 1,048,576 tasks (1T vs all online cores).
  - H3: Native C11 `__builtin_ctzll` `GNO-FSIMG` save+load speedup vs v3.5 Python implementation.
"""
import csv
import ctypes
import os
from pathlib import Path
import random
import shutil
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import GnoV30NativeKernel
from experiments.v33.runtime import compile_gnoc_v33
from experiments.v33.shell import DEFAULT_STAGE1_PRODUCER, DEFAULT_STAGE2_CONSUMER
from experiments.v34.runtime import eval_nstage_ast_reference
from experiments.v34.shell import DEFAULT_STAGE3_SCORER
from experiments.v36.runtime import (
    _get_v36_fs_lib,
    execute_nstage_mp,
    load_sparse_image_c11,
    save_sparse_image_c11,
)
from experiments.v36.shell import GnoShellV36


def check_suite(seed: int = 3601, save_artifacts: bool = False):
    gcc_available = shutil.which('gcc') is not None
    if not gcc_available:
        return {'seed': seed, 'gcc_available': False}

    avail = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    sources = [DEFAULT_STAGE1_PRODUCER, DEFAULT_STAGE2_CONSUMER, DEFAULT_STAGE3_SCORER]
    blobs = [compile_gnoc_v33(s) for s in sources]

    ref = eval_nstage_ast_reference(sources, n_tasks=4096)
    for nt in sorted({1, avail}):
        got = execute_nstage_mp(blobs, n_tasks=4096, n_threads=nt)
        for field in ('r0_sum', 'r0_xor', 'r0_min', 'r0_max', 'r0_count_nz'):
            assert got[field] == ref[field], f'{nt}T {field} mismatch'

    r1m = execute_nstage_mp(blobs, n_tasks=1048576, n_threads=1)
    rnm = execute_nstage_mp(blobs, n_tasks=1048576, n_threads=avail)
    for field in ('r0_sum', 'r0_xor', 'r0_min', 'r0_max', 'r0_count_nz'):
        assert r1m[field] == rnm[field], f'1M-task 1T vs {avail}T {field} mismatch'

    k1 = GnoV30NativeKernel(mode='opt')
    sh1 = GnoShellV36(k1, boot_banner=True, use_native_exec=True)
    out = sh1.execute('sh /home/mp_demo.sh', echo_prompt=True)
    assert 'GNO-MP (3 stages, 1048576 tasks' in out
    sha_before = k1.vfs_sha256()
    img_blob = save_sparse_image_c11(k1)
    k2 = GnoV30NativeKernel(mode='opt')
    load_sparse_image_c11(k2, img_blob)
    assert k2.vfs_sha256() == sha_before, 'C11 GNO-FSIMG cold-boot SHA mismatch'

    if save_artifacts:
        v36_dir = Path(__file__).resolve().parent
        k1.save_png(str(v36_dir / 'gno_v36_terminal.png'), scale=2)

    return {
        'seed': seed,
        'gcc_available': True,
        'avail_cores': avail,
        'c11_fsimg_bytes': len(img_blob),
        'mp_1m_exact': True,
        'vfs_sha256': sha_before,
        'fb_sha256': k1.fb_sha256(),
    }


def run_benchmarks(n_tasks: int = 1048576, repeats: int = 15, csv_path: Path = None):
    avail = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    blobs = [compile_gnoc_v33(s) for s in (DEFAULT_STAGE1_PRODUCER, DEFAULT_STAGE2_CONSUMER, DEFAULT_STAGE3_SCORER)]

    t_modes = sorted({1, avail})
    for nt in t_modes:
        execute_nstage_mp(blobs, n_tasks=n_tasks, n_threads=nt)

    rows = []
    mp_samples = {nt: [] for nt in t_modes}
    for rep in range(repeats):
        order = list(t_modes)
        random.Random(3601 + rep).shuffle(order)
        for nt in order:
            r = execute_nstage_mp(blobs, n_tasks=n_tasks, n_threads=nt)
            mp_samples[nt].append(r['elapsed_us'])
            rows.append({
                'category': 'MP_DAG_1M',
                'mode': f'{nt}T',
                'repeat': rep,
                'us': f'{r["elapsed_us"]:.4f}',
                'm_tasks_per_sec': f'{n_tasks / r["elapsed_us"]:.2f}',
                'bytes': 0,
            })

    k_src = GnoV30NativeKernel(mode='opt')
    sh = GnoShellV36(k_src, boot_banner=False, use_native_exec=True)
    sh.execute('cc /home/producer.gnoc /bin/s1', echo_prompt=False)
    sh.execute('cc /home/consumer.gnoc /bin/s2', echo_prompt=False)
    sh.execute('cc /home/scorer.gnoc /bin/s3', echo_prompt=False)
    k_dst = GnoV30NativeKernel(mode='opt')
    lib = _get_v36_fs_lib()
    buf = (ctypes.c_uint8 * 200000)()
    out_b = ctypes.c_uint32(0)
    lib.gno_bench_fsimg_c(ctypes.byref(k_src.vfs), ctypes.byref(k_dst.vfs), buf, len(buf), 50, ctypes.byref(out_b))
    fs_samples = []
    for rep in range(repeats):
        dt_us = lib.gno_bench_fsimg_c(ctypes.byref(k_src.vfs), ctypes.byref(k_dst.vfs), buf, len(buf), 500, ctypes.byref(out_b))
        fs_samples.append(dt_us)
        rows.append({
            'category': 'FSIMG_C11',
            'mode': 'c11_sparse_save_load',
            'repeat': rep,
            'us': f'{dt_us:.4f}',
            'm_tasks_per_sec': '0',
            'bytes': int(out_b.value),
        })

    if csv_path is not None:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['category', 'mode', 'repeat', 'us', 'm_tasks_per_sec', 'bytes'])
            writer.writeheader()
            writer.writerows(rows)

    return {
        'mp': {nt: {'p50': statistics.median(v), 'mtps': n_tasks / statistics.median(v)} for nt, v in mp_samples.items()},
        'fsimg_c11': {'p50_us': statistics.median(fs_samples), 'bytes': int(out_b.value)},
    }


if __name__ == '__main__':
    print('=== GPU-Native OS v3.6 Verification & Benchmarks (Multi-SM Pool + C11 FSIMG) ===')
    res = check_suite(seed=3601, save_artifacts=True)
    print(f'[CHECK] PASS: cores={res["avail_cores"]}, mp_1m_exact={res["mp_1m_exact"]}, '
          f'c11_fsimg={res["c11_fsimg_bytes"]}B, vfs={res["vfs_sha256"][:12]}')
    csv_out = Path(__file__).resolve().parent / 'measurements-v36.csv'
    b = run_benchmarks(n_tasks=1048576, repeats=15, csv_path=csv_out)
    print('\n--- H2: 1,048,576-Task 3-Stage Collective DAG Scaling (0B DRAM, 15 repeats) ---')
    base = b['mp'][1]['p50']
    for nt, d in b['mp'].items():
        print(f'  {nt}T pool | P50: {d["p50"]:7.2f} us | {d["mtps"]:7.1f} M tasks/s | {base / d["p50"]:4.2f}x scaling')
    fs = b['fsimg_c11']
    print(f'\n--- H3: Native C11 Sparse GNO-FSIMG Save+Load (15 repeats) ---')
    print(f'  c11_sparse_save_load | P50: {fs["p50_us"]:6.2f} us | payload: {fs["bytes"]} B '
          f'(vs v3.5 Python 165.63 us = {165.63 / fs["p50_us"]:5.1f}x faster)')
