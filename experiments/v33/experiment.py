"""GPU-Native OS v3.3 Verification & Benchmark Suite (GNO-IPC Zero-Copy & Register-Fused DAG)."""
import csv
import os
from pathlib import Path
import random
import shutil
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import GnoV30NativeKernel
from experiments.v33.runtime import (
    compile_gnoc_v33,
    emit_v33_cuda_megakernel,
    eval_dag_ast_reference,
    execute_dag_native,
)
from experiments.v33.shell import DEFAULT_STAGE1_PRODUCER, DEFAULT_STAGE2_CONSUMER, GnoShellV33


def check_suite(seed: int = 3301, save_artifacts: bool = False):
    gcc_available = shutil.which('gcc') is not None
    ref = eval_dag_ast_reference(DEFAULT_STAGE1_PRODUCER, DEFAULT_STAGE2_CONSUMER, n_tasks=4096)
    ba = compile_gnoc_v33(DEFAULT_STAGE1_PRODUCER)
    bb = compile_gnoc_v33(DEFAULT_STAGE2_CONSUMER)
    verified = 0
    if gcc_available:
        for mode in ('staged_copy', 'zero_copy_soa', 'fused_jit'):
            got = execute_dag_native(ba, bb, n_tasks=4096, mode=mode)
            assert got['r0_sum'] == ref['r0_sum'], f'{mode} r0_sum mismatch'
            assert got['r0_xor'] == ref['r0_xor'], f'{mode} r0_xor mismatch'
            assert got['r0_sha256'] == ref['r0_sha256'], f'{mode} full-array SHA mismatch'
            assert got['sample_r0'] == ref['sample_r0'], f'{mode} sample mismatch'
            if mode == 'fused_jit':
                assert got['ipc_bytes_moved'] == 0
            verified += 1

    k = GnoV30NativeKernel(mode='opt')
    sh = GnoShellV33(k, boot_banner=True, use_native_exec=gcc_available)
    out = sh.execute('sh /home/ipc_demo.sh', echo_prompt=True)
    assert 'GNO-IPC DAG /bin/producer | /bin/consumer' in out
    assert 'fused_jit' in out

    cuda_src = emit_v33_cuda_megakernel()
    assert 'gno_ipc_fused_dag_cuda' in cuda_src
    assert 'GNO_OP_IN0' in cuda_src

    if save_artifacts and gcc_available:
        v33_dir = Path(__file__).resolve().parent
        (v33_dir / 'gno_v33_megakernel.cu').write_text(cuda_src, encoding='utf-8')
        k.save_png(str(v33_dir / 'gno_v33_terminal.png'), scale=2)

    return {
        'seed': seed,
        'gcc_available': gcc_available,
        'verified_modes': verified,
        'cuda_v33_checked': True,
        'vfs_sha256': k.vfs_sha256(),
        'fb_sha256': k.fb_sha256(),
    }


def run_benchmarks(n_tasks: int = 65536, repeats: int = 15, csv_path: Path = None):
    try:
        os.sched_setaffinity(0, {0})
    except Exception:
        pass
    ba = compile_gnoc_v33(DEFAULT_STAGE1_PRODUCER)
    bb = compile_gnoc_v33(DEFAULT_STAGE2_CONSUMER)
    ref_sha = execute_dag_native(ba, bb, n_tasks=n_tasks, mode='staged_copy')['r0_sha256']
    for m in ('staged_copy', 'zero_copy_soa', 'fused_jit'):
        assert execute_dag_native(ba, bb, n_tasks=n_tasks, mode=m)['r0_sha256'] == ref_sha

    rows = []
    samples = {'staged_copy': [], 'zero_copy_soa': [], 'fused_jit': []}
    ipc_bytes = {}
    for rep in range(repeats):
        order = ['staged_copy', 'zero_copy_soa', 'fused_jit']
        random.Random(3301 + rep).shuffle(order)
        for m in order:
            r = execute_dag_native(ba, bb, n_tasks=n_tasks, mode=m)
            samples[m].append(r['elapsed_us'])
            ipc_bytes[m] = r['ipc_bytes_moved']
            rows.append({
                'pipeline': 'producer|consumer',
                'n_tasks': n_tasks,
                'mode': m,
                'repeat': rep,
                'elapsed_us': f'{r["elapsed_us"]:.4f}',
                'm_tasks_per_sec': f'{n_tasks / r["elapsed_us"]:.2f}',
                'ipc_bytes_moved': r['ipc_bytes_moved'],
                'r0_sha256': r['r0_sha256'][:16],
            })
    if csv_path is not None:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(
                f, fieldnames=['pipeline', 'n_tasks', 'mode', 'repeat', 'elapsed_us', 'm_tasks_per_sec', 'ipc_bytes_moved', 'r0_sha256'])
            writer.writeheader()
            writer.writerows(rows)
    return {
        m: {
            'p50': statistics.median(v),
            'mtps_p50': n_tasks / statistics.median(v),
            'ipc_bytes': ipc_bytes[m],
        }
        for m, v in samples.items()
    }


if __name__ == '__main__':
    print('=== GPU-Native OS v3.3 Verification & Benchmarks (GNO-IPC Multi-Process DAG) ===')
    res = check_suite(seed=3301, save_artifacts=True)
    print(f'[CHECK] PASS: verified_modes={res["verified_modes"]}, cuda={res["cuda_v33_checked"]}, '
          f'vfs={res["vfs_sha256"][:12]}, fb={res["fb_sha256"][:12]}')
    csv_out = Path(__file__).resolve().parent / 'measurements-v33.csv'
    b = run_benchmarks(n_tasks=65536, repeats=15, csv_path=csv_out)
    print('\n--- H2: 2-Stage GPU Process Pipeline (`producer | consumer`, 65,536 tasks, 15 repeats) ---')
    base = b['staged_copy']['p50']
    for m in ('staged_copy', 'zero_copy_soa', 'fused_jit'):
        d = b[m]
        print(f'{m:15s} | P50: {d["p50"]:7.2f} us | {d["mtps_p50"]:7.1f} M/s | '
              f'{base / d["p50"]:6.2f}x | ipc_bytes={d["ipc_bytes"]:6d} B')
