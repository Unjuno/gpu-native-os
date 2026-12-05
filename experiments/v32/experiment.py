"""GPU-Native OS v3.2 Verification & Benchmark Suite (GNO-C Predicated Compiler)."""
import csv
import os
from pathlib import Path
import random
import shutil
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import GnoV30NativeKernel
from experiments.v32.gnoc_compiler import compile_gnoc_to_gnob32, eval_gnoc_ast_reference
from experiments.v32.runtime import emit_v32_cuda_megakernel, execute_gnb2_native
from experiments.v32.shell import DEFAULT_CLAMP_GNOC, DEFAULT_COLLATZ_GNOC, GnoShellV32


def check_suite(seed: int = 3201, save_artifacts: bool = False):
    gcc_available = shutil.which('gcc') is not None
    programs = {
        'collatz': DEFAULT_COLLATZ_GNOC,
        'clamp': DEFAULT_CLAMP_GNOC,
    }
    verified_pairs = 0
    for pname, src in programs.items():
        ref = eval_gnoc_ast_reference(src, n_tasks=4096)
        blob = compile_gnoc_to_gnob32(src)
        if gcc_available:
            for bk in ('interp', 'soa', 'jit'):
                got = execute_gnb2_native(blob, n_tasks=4096, backend=bk)
                assert got['r0_sum'] == ref['r0_sum'], f'{pname}/{bk} r0_sum mismatch'
                assert got['r0_xor'] == ref['r0_xor'], f'{pname}/{bk} r0_xor mismatch'
                assert got['r0_sha256'] == ref['r0_sha256'], f'{pname}/{bk} SHA mismatch'
                assert got['sample_r0'] == ref['sample_r0'], f'{pname}/{bk} sample mismatch'
                verified_pairs += 1

    k = GnoV30NativeKernel(mode='opt')
    sh = GnoShellV32(k, boot_banner=True, use_native_exec=gcc_available)
    out = sh.execute('sh /home/gnoc_demo.sh', echo_prompt=True)
    assert 'cc: compiled /home/collatz.gnoc -> /bin/collatz' in out
    assert '[GNOC-JIT]' in out
    assert 'BENCH GNO-C /bin/collatz' in out

    cuda_src = emit_v32_cuda_megakernel()
    assert 'gno_exec_gnb2_predicated_cuda' in cuda_src
    assert 'GNO_OP_SEL' in cuda_src

    if save_artifacts and gcc_available:
        v32_dir = Path(__file__).resolve().parent
        (v32_dir / 'gno_v32_megakernel.cu').write_text(cuda_src, encoding='utf-8')
        k.save_png(str(v32_dir / 'gno_v32_terminal.png'), scale=2)

    return {
        'seed': seed,
        'gcc_available': gcc_available,
        'verified_pairs': verified_pairs,
        'cuda_v32_checked': True,
        'vfs_sha256': k.vfs_sha256(),
        'fb_sha256': k.fb_sha256(),
    }


def run_benchmarks(n_tasks: int = 65536, repeats: int = 15, csv_path: Path = None):
    try:
        os.sched_setaffinity(0, {0})
    except Exception:
        pass
    programs = {
        'collatz': compile_gnoc_to_gnob32(DEFAULT_COLLATZ_GNOC),
        'clamp': compile_gnoc_to_gnob32(DEFAULT_CLAMP_GNOC),
    }
    rows = []
    summary = {}
    for pname, blob in programs.items():
        ref_sha = execute_gnb2_native(blob, n_tasks=n_tasks, backend='interp')['r0_sha256']
        for bk in ('interp', 'soa', 'jit'):
            assert execute_gnb2_native(blob, n_tasks=n_tasks, backend=bk)['r0_sha256'] == ref_sha
        samples = {'interp': [], 'soa': [], 'jit': []}
        for rep in range(repeats):
            order = ['interp', 'soa', 'jit']
            random.Random(3201 + rep).shuffle(order)
            for bk in order:
                r = execute_gnb2_native(blob, n_tasks=n_tasks, backend=bk)
                samples[bk].append(r['elapsed_us'])
                rows.append({
                    'program': pname,
                    'n_tasks': n_tasks,
                    'backend': bk,
                    'repeat': rep,
                    'elapsed_us': f'{r["elapsed_us"]:.4f}',
                    'm_tasks_per_sec': f'{n_tasks / r["elapsed_us"]:.2f}',
                    'r0_sha256': r['r0_sha256'][:16],
                })
        summary[pname] = {
            bk: {'p50': statistics.median(v), 'mtps_p50': n_tasks / statistics.median(v)}
            for bk, v in samples.items()
        }
    if csv_path is not None:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(
                f, fieldnames=['program', 'n_tasks', 'backend', 'repeat', 'elapsed_us', 'm_tasks_per_sec', 'r0_sha256'])
            writer.writeheader()
            writer.writerows(rows)
    return summary


if __name__ == '__main__':
    print('=== GPU-Native OS v3.2 Verification & Benchmarks (GNO-C Predicated Compiler) ===')
    res = check_suite(seed=3201, save_artifacts=True)
    print(f'[CHECK] PASS: verified_pairs={res["verified_pairs"]}, cuda={res["cuda_v32_checked"]}, '
          f'vfs={res["vfs_sha256"][:12]}, fb={res["fb_sha256"][:12]}')
    csv_out = Path(__file__).resolve().parent / 'measurements-v32.csv'
    bench = run_benchmarks(n_tasks=65536, repeats=15, csv_path=csv_out)
    print('\n--- H2: High-Level GNO-C (if/else -> SEL + for loops, 65,536 tasks, 15 repeats) ---')
    for pname, d in bench.items():
        ip, sp, jp = d['interp']['p50'], d['soa']['p50'], d['jit']['p50']
        print(f'{pname:8s} | interp: {ip:8.2f} us ({d["interp"]["mtps_p50"]:6.1f} M/s) | '
              f'soa: {sp:6.2f} us ({d["soa"]["mtps_p50"]:7.1f} M/s, {ip/sp:5.2f}x) | '
              f'jit: {jp:5.2f} us ({d["jit"]["mtps_p50"]:8.1f} M/s, {ip/jp:6.2f}x)')
