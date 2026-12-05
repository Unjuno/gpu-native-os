"""GPU-Native OS v3.4 Verification & Benchmark Suite (3-Stage Zero-Materialization Collective DAG)."""
import csv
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
from experiments.v34.runtime import (
    emit_v34_cuda_megakernel,
    eval_nstage_ast_reference,
    execute_nstage_native,
)
from experiments.v34.shell import DEFAULT_STAGE3_SCORER, GnoShellV34


def check_suite(seed: int = 3401, save_artifacts: bool = False):
    gcc_available = shutil.which('gcc') is not None
    sources = [DEFAULT_STAGE1_PRODUCER, DEFAULT_STAGE2_CONSUMER, DEFAULT_STAGE3_SCORER]
    ref = eval_nstage_ast_reference(sources, n_tasks=4096)
    blobs = [compile_gnoc_v33(s) for s in sources]
    verified = 0
    if gcc_available:
        for mode in ('staged_copy', 'zero_copy_soa', 'fused_reduce_jit'):
            got = execute_nstage_native(blobs, n_tasks=4096, mode=mode)
            for k in ('r0_sum', 'r0_xor', 'r0_min', 'r0_max', 'r0_count_nz'):
                assert got[k] == ref[k], f'{mode} {k} mismatch: {got[k]} != {ref[k]}'
            if mode == 'fused_reduce_jit':
                assert got['dram_bytes_moved'] == 0
            verified += 1

    k = GnoV30NativeKernel(mode='opt')
    sh = GnoShellV34(k, boot_banner=True, use_native_exec=gcc_available)
    out = sh.execute('sh /home/nstage_demo.sh', echo_prompt=True)
    assert 'GNO-DAG (3 stages:' in out
    assert 'fused_reduce_jit' in out
    assert 'REDUCE: sum=' in out

    cuda_src = emit_v34_cuda_megakernel()
    assert 'gno_dag_nstage_reduce_cuda' in cuda_src
    assert '__shfl_down_sync' in cuda_src

    if save_artifacts and gcc_available:
        v34_dir = Path(__file__).resolve().parent
        (v34_dir / 'gno_v34_megakernel.cu').write_text(cuda_src, encoding='utf-8')
        k.save_png(str(v34_dir / 'gno_v34_terminal.png'), scale=2)

    return {
        'seed': seed,
        'gcc_available': gcc_available,
        'verified_modes': verified,
        'cuda_v34_checked': True,
        'vfs_sha256': k.vfs_sha256(),
        'fb_sha256': k.fb_sha256(),
    }


def run_benchmarks(n_tasks: int = 65536, repeats: int = 15, csv_path: Path = None):
    try:
        os.sched_setaffinity(0, {0})
    except Exception:
        pass
    blobs = [compile_gnoc_v33(s) for s in (DEFAULT_STAGE1_PRODUCER, DEFAULT_STAGE2_CONSUMER, DEFAULT_STAGE3_SCORER)]
    ref = execute_nstage_native(blobs, n_tasks=n_tasks, mode='staged_copy')
    for m in ('staged_copy', 'zero_copy_soa', 'fused_reduce_jit'):
        got = execute_nstage_native(blobs, n_tasks=n_tasks, mode=m)
        for k in ('r0_sum', 'r0_xor', 'r0_min', 'r0_max', 'r0_count_nz'):
            assert got[k] == ref[k], f'65536 {m} {k} mismatch'

    rows = []
    samples = {'staged_copy': [], 'zero_copy_soa': [], 'fused_reduce_jit': []}
    dram_bytes = {}
    for rep in range(repeats):
        order = ['staged_copy', 'zero_copy_soa', 'fused_reduce_jit']
        random.Random(3401 + rep).shuffle(order)
        for m in order:
            r = execute_nstage_native(blobs, n_tasks=n_tasks, mode=m)
            samples[m].append(r['elapsed_us'])
            dram_bytes[m] = r['dram_bytes_moved']
            rows.append({
                'pipeline': 's1_gen|s2_mix|s3_score',
                'n_tasks': n_tasks,
                'mode': m,
                'repeat': rep,
                'elapsed_us': f'{r["elapsed_us"]:.4f}',
                'm_tasks_per_sec': f'{n_tasks / r["elapsed_us"]:.2f}',
                'dram_bytes_moved': r['dram_bytes_moved'],
                'r0_sum': f'0x{r["r0_sum"]:08x}',
                'r0_count_nz': r['r0_count_nz'],
            })
    if csv_path is not None:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(
                f, fieldnames=['pipeline', 'n_tasks', 'mode', 'repeat', 'elapsed_us',
                               'm_tasks_per_sec', 'dram_bytes_moved', 'r0_sum', 'r0_count_nz'])
            writer.writeheader()
            writer.writerows(rows)
    return {
        m: {
            'p50': statistics.median(v),
            'mtps_p50': n_tasks / statistics.median(v),
            'dram_bytes': dram_bytes[m],
        }
        for m, v in samples.items()
    }


if __name__ == '__main__':
    print('=== GPU-Native OS v3.4 Verification & Benchmarks (3-Stage Collective DAG) ===')
    res = check_suite(seed=3401, save_artifacts=True)
    print(f'[CHECK] PASS: verified_modes={res["verified_modes"]}, cuda={res["cuda_v34_checked"]}, '
          f'vfs={res["vfs_sha256"][:12]}, fb={res["fb_sha256"][:12]}')
    csv_out = Path(__file__).resolve().parent / 'measurements-v34.csv'
    b = run_benchmarks(n_tasks=65536, repeats=15, csv_path=csv_out)
    print('\n--- H2: 3-Stage Collective Pipeline (`s1_gen | s2_mix | s3_score`, 65,536 tasks, 15 repeats) ---')
    base = b['staged_copy']['p50']
    for m in ('staged_copy', 'zero_copy_soa', 'fused_reduce_jit'):
        d = b[m]
        print(f'{m:18s} | P50: {d["p50"]:7.2f} us | {d["mtps_p50"]:7.1f} M/s | '
              f'{base / d["p50"]:6.2f}x | dram_bytes={d["dram_bytes"]:7d} B')
