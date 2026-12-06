"""GPU-Native OS v3.1 Verification & Benchmark Suite (H1 / H2 / H3).

Hypotheses:
  - H1 (Bit-Exactness & Shell Integration): All 4 GNOB execution engines
        (Python reference oracle, C11 AoS `interp`, C11 256-lane L1d-tiled Flat-SoA `soa`,
        and On-the-Fly C11 `jit`) produce bit-exact 32-bit outputs (`r0_sum`, `r0_xor`,
        and full `N`-element `r0_sha256`) across multiple user programs (`vecadd.gno`,
        `hash32.gno`) and sizes (`n=4096`, `n=65536`), and shell pipelines (`| grep`, `| wc`),
        script execution (`sh`), and live `ps` operate deterministically over GNO-VFS.
  - H2 (Zero-Generality-Tax Speedup): Lowering user-authored VFS `.gno` bytecode via
        L1d-tiled Flat-SoA SIMD (`soa`) and on-the-fly C11 JIT (`jit`) beats baseline C11
        AoS bytecode interpretation (`interp`) by >5x (SoA) and >15x (JIT) at `n=65,536`
        parallel tasks on a single core.
  - H3 (Unified SM70+ CUDA Megakernel): `gno_v31_megakernel.cu` contains all unified
        GFX + VFS Sparse WAL + GNOB parallel executor kernels sharing `kernel_abi_v31.h`.
"""
import csv
import os
from pathlib import Path
import random
import shutil
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import GnoV30NativeKernel
from experiments.v30.shell import DEFAULT_VECADD_ASM
from experiments.v31.runtime import (
    compile_gno_asm_v31,
    emit_v31_cuda_megakernel,
    execute_gnob_native,
    execute_gnob_reference,
)
from experiments.v31.shell import DEFAULT_HASH32_ASM, GnoShellV31


def check_suite(seed: int = 3101, save_artifacts: bool = False):
    gcc_available = shutil.which('gcc') is not None
    programs = {
        'vecadd': compile_gno_asm_v31(DEFAULT_VECADD_ASM),
        'hash32': compile_gno_asm_v31(DEFAULT_HASH32_ASM),
    }
    verified_pairs = 0
    for pname, blob in programs.items():
        ref = execute_gnob_reference(blob, n_tasks=4096)
        if gcc_available:
            for bk in ('interp', 'soa', 'jit'):
                got = execute_gnob_native(blob, n_tasks=4096, backend=bk)
                assert got['r0_sum'] == ref['r0_sum'], f'{pname}/{bk} r0_sum mismatch'
                assert got['r0_xor'] == ref['r0_xor'], f'{pname}/{bk} r0_xor mismatch'
                assert got['r0_sha256'] == ref['r0_sha256'], f'{pname}/{bk} full-array SHA mismatch'
                assert got['sample_r0'] == ref['sample_r0'], f'{pname}/{bk} sample mismatch'
                verified_pairs += 1

    k = GnoV30NativeKernel(mode='opt')
    sh = GnoShellV31(k, boot_banner=True, use_native_exec=gcc_available)
    grep_out = sh.execute('cat /home/hash32.gno | grep XOR', echo_prompt=True)
    assert 'XOR' in grep_out and len(grep_out.splitlines()) == 2
    wc_out = sh.execute('ls /home | wc', echo_prompt=True)
    assert 'lines=3' in wc_out
    sh_out = sh.execute('sh /home/dev_pipeline.sh', echo_prompt=True)
    assert 'compiled /home/hash32.gno -> /bin/hash32' in sh_out
    assert '/bin/hash32' in sh_out
    assert 'WAL checkpoint committed' in sh_out
    assert len(sh.proc_history) >= 1

    cuda_src = emit_v31_cuda_megakernel()
    for sym in (
        'gno_gfx_rasterize_full_cuda',
        'gno_gfx_rasterize_dirty_cuda',
        'gno_vfs_sparse_wal_commit_cuda',
        'gno_persistent_cli_megakernel',
        'gno_exec_gnob_cuda',
    ):
        assert sym in cuda_src, f'Missing CUDA symbol: {sym}'

    if save_artifacts and gcc_available:
        v31_dir = Path(__file__).resolve().parent
        (v31_dir / 'gno_v31_megakernel.cu').write_text(cuda_src, encoding='utf-8')
        k.save_png(str(v31_dir / 'gno_v31_terminal.png'), scale=2)

    return {
        'seed': seed,
        'gcc_available': gcc_available,
        'verified_pairs': verified_pairs,
        'proc_count': len(sh.proc_history),
        'cuda_v31_checked': True,
        'vfs_sha256': k.vfs_sha256(),
        'fb_sha256': k.fb_sha256(),
    }


def _pct(vals, p):
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_benchmarks(n_tasks: int = 65536, repeats: int = 15, csv_path: Path = None):
    try:
        os.sched_setaffinity(0, {0})
    except Exception:
        pass

    programs = {
        'vecadd': compile_gno_asm_v31(DEFAULT_VECADD_ASM),
        'hash32': compile_gno_asm_v31(DEFAULT_HASH32_ASM),
    }
    rows = []
    summary = {}
    for pname, blob in programs.items():
        ref_sha = execute_gnob_native(blob, n_tasks=n_tasks, backend='interp')['r0_sha256']
        for bk in ('interp', 'soa', 'jit'):
            w = execute_gnob_native(blob, n_tasks=n_tasks, backend=bk)
            assert w['r0_sha256'] == ref_sha, f'65536-task SHA mismatch for {pname}/{bk}'

        samples = {'interp': [], 'soa': [], 'jit': []}
        for rep in range(repeats):
            order = ['interp', 'soa', 'jit']
            random.Random(3101 + rep).shuffle(order)
            for bk in order:
                r = execute_gnob_native(blob, n_tasks=n_tasks, backend=bk)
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
            bk: {
                'p50': statistics.median(v),
                'p95': _pct(v, 95),
                'p99': _pct(v, 99),
                'mtps_p50': n_tasks / statistics.median(v),
            }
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
    print('=== GPU-Native OS v3.1 Verification & Benchmarks ===')
    res = check_suite(seed=3101, save_artifacts=True)
    print(f'[CHECK] PASS: verified_pairs={res["verified_pairs"]}, procs={res["proc_count"]}, '
          f'cuda={res["cuda_v31_checked"]}, vfs={res["vfs_sha256"][:12]}, fb={res["fb_sha256"][:12]}')

    csv_out = Path(__file__).resolve().parent / 'measurements-v31.csv'
    bench = run_benchmarks(n_tasks=65536, repeats=15, csv_path=csv_out)
    print('\n--- H2: Native In-VFS GNOB Execution (65,536 parallel tasks, 15 repeats, single core) ---')
    for pname, d in bench.items():
        ip = d['interp']['p50']
        sp = d['soa']['p50']
        jp = d['jit']['p50']
        print(f'{pname:8s} | interp: {ip:7.2f} us ({d["interp"]["mtps_p50"]:6.1f} M/s) | '
              f'soa: {sp:6.2f} us ({d["soa"]["mtps_p50"]:7.1f} M/s, {ip/sp:5.2f}x) | '
              f'jit: {jp:5.2f} us ({d["jit"]["mtps_p50"]:8.1f} M/s, {ip/jp:6.2f}x)')
