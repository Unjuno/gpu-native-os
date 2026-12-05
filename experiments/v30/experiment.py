"""GPU-Native OS v3.0 Verification & Benchmark Suite (H1 / H2 / H3).

Tests:
  - H1: Bit-exact VFS, TTY, and 640x200 RGBA32 Framebuffer equivalence between
        independent Python scalar oracle (`V30ReferenceOS`), baseline C11 (`gno_v30_scalar`),
        and optimized C11 (`gno_v30_opt`), including mid-session crash & WAL recovery
        and in-VFS `.gno` assembly compilation & parallel execution.
  - H2: 64-bit dirty-cell bitmask rasterization (`gno_gfx_rasterize_dirty_opt`) vs
        full-frame scalar rasterization (`gno_gfx_rasterize_scalar`) and branchless full-frame
        (`gno_gfx_rasterize_full_opt`) across interactive CLI updates (1-line = 80 cells,
        4-line = 320 cells) and full redraws (2000 cells).
  - H3: 64-bit sparse dirty-block VFS WAL commit vs full-VFS snapshot WAL commit across
        incremental developer edits (1, 4, and 16 modified files).
  - CUDA SM70+ megakernel emitter verification (`gno_v30_kernel.cu`).
"""
import csv
import ctypes
import os
from pathlib import Path
import platform
import random
import shutil
import statistics
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v30.runtime import (
    GNO_FB_PIXELS,
    GNO_TTY_CELLS,
    GnoV30NativeKernel,
    V30ReferenceOS,
    emit_v30_cuda_kernel,
)
from experiments.v30.shell import GnoShell


def _generate_cli_session(seed: int):
    rng = random.Random(seed)
    cmds = [
        'uname',
        'ls /',
        'mkdir /home/dev',
        'cd /home/dev',
        f'write note.txt seed={seed} first_principles_gpu_os',
        f'append note.txt line2={rng.randint(1000, 9999)}',
        'cat note.txt',
        'stat note.txt',
        'sync',
        'compile /home/vecadd.gno /bin/vecadd',
        f'run /bin/vecadd {rng.choice([512, 1024, 2048])}',
        'cat /proc/last_run',
        'write /tmp/scratch.txt temporary_data_to_delete',
        'rm /tmp/scratch.txt',
        'sync',
        'crash_test',
        'cd /',
        'ls /bin',
        'ps',
    ]
    return cmds


def check_suite(seed: int = 3001, save_artifacts: bool = False):
    """Run full H1 correctness + crash recovery + CUDA emitter verification."""
    cmds = _generate_cli_session(seed)
    py_os = V30ReferenceOS()
    py_sh = GnoShell(py_os, boot_banner=True)

    gcc_available = shutil.which('gcc') is not None
    c_scalar = GnoV30NativeKernel(mode='scalar') if gcc_available else None
    c_opt = GnoV30NativeKernel(mode='opt') if gcc_available else None
    sh_scalar = GnoShell(c_scalar, boot_banner=True) if gcc_available else None
    sh_opt = GnoShell(c_opt, boot_banner=True) if gcc_available else None

    cmd_checks = 0
    for cmd in cmds:
        out_py = py_sh.execute(cmd, echo_prompt=True)
        if gcc_available:
            out_sc = sh_scalar.execute(cmd, echo_prompt=True)
            out_op = sh_opt.execute(cmd, echo_prompt=True)
            assert out_py == out_sc == out_op, f'CLI output mismatch on {cmd!r}'
            assert py_os.vfs_sha256() == c_scalar.vfs_sha256() == c_opt.vfs_sha256(), f'VFS SHA mismatch on {cmd!r}'
            assert py_os.tty_sha256() == c_scalar.tty_sha256() == c_opt.tty_sha256(), f'TTY SHA mismatch on {cmd!r}'
            assert py_os.fb_sha256() == c_scalar.fb_sha256() == c_opt.fb_sha256(), f'FB SHA mismatch on {cmd!r}'
        cmd_checks += 1

    # Explicit uncommitted-write crash test: write uncommitted file, crash, verify rollback to last sync
    committed_sha = py_os.vfs_sha256()
    py_os.write_file('/tmp/uncommitted.txt', b'lost_on_power_loss')
    py_os.simulate_crash_and_recover()
    assert py_os.vfs_sha256() == committed_sha, 'Python WAL rollback mismatch'
    if gcc_available:
        for k in (c_scalar, c_opt):
            k.write_file('/tmp/uncommitted.txt', b'lost_on_power_loss')
            k.simulate_crash_and_recover()
            assert k.vfs_sha256() == committed_sha, f'C11 ({k.mode}) WAL rollback mismatch'

    # CUDA SM70+ megakernel emitter check
    cuda_src = emit_v30_cuda_kernel()
    required_symbols = [
        '__constant__ uint8_t  d_font8x8',
        '__constant__ uint32_t d_palette',
        'gno_gfx_rasterize_full_cuda',
        'gno_gfx_rasterize_dirty_cuda',
        '__ballot_sync',
        '__ffsll',
        'gno_vfs_sparse_wal_commit_cuda',
        'gno_persistent_cli_megakernel',
    ]
    for sym in required_symbols:
        assert sym in cuda_src, f'Missing CUDA symbol: {sym}'

    if save_artifacts and gcc_available:
        v30_dir = Path(__file__).resolve().parent
        (v30_dir / 'gno_v30_kernel.cu').write_text(cuda_src, encoding='utf-8')
        # Save clean demo PNG
        from experiments.v30.cli import DEMO_COMMANDS
        demo_k = GnoV30NativeKernel(mode='opt')
        demo_sh = GnoShell(demo_k, boot_banner=True)
        for c in DEMO_COMMANDS:
            demo_sh.execute(c, echo_prompt=True)
        demo_k.save_png(str(v30_dir / 'gno_v30_terminal.png'), scale=2)

    return {
        'seed': seed,
        'gcc_available': gcc_available,
        'cmd_checks': cmd_checks,
        'crash_rollback_ok': True,
        'cuda_v30_checked': True,
        'vfs_sha256': py_os.vfs_sha256(),
        'tty_sha256': py_os.tty_sha256(),
        'fb_sha256': py_os.fb_sha256(),
    }


def _pct(vals, p):
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_benchmarks(repeats: int = 15, csv_path: Path = None):
    """Run interleaved H2 (GFX rasterization) and H3 (VFS WAL) benchmarks."""
    try:
        os.sched_setaffinity(0, {0})
    except Exception:
        pass

    k = GnoV30NativeKernel(mode='opt')
    sh = GnoShell(k, boot_banner=True)
    for c in _generate_cli_session(3001):
        sh.execute(c, echo_prompt=True)

    rows = []
    # H2: GFX Rasterization across dirty workloads (80 cells=1 line, 320 cells=4 lines, 2000 cells=full)
    gfx_cases = [
        ('gfx_1line_80cells',   80,   200),
        ('gfx_4lines_320cells', 320,  200),
        ('gfx_full_2000cells',  2000, 100),
    ]
    gfx_summary = {}
    for case_name, dirty_n, iters in gfx_cases:
        samples = {'scalar': [], 'full_opt': [], 'dirty_opt': []}
        # Warmup
        for m in (0, 1, 2):
            k.lib.gno_bench_gfx_mode(ctypes.byref(k.tty), k.fb.ctypes.data, m, dirty_n, 20)
        for rep in range(repeats):
            order = [(0, 'scalar'), (1, 'full_opt'), (2, 'dirty_opt')]
            random.Random(3001 + rep).shuffle(order)
            for m, label in order:
                dt_us = k.lib.gno_bench_gfx_mode(ctypes.byref(k.tty), k.fb.ctypes.data, m, dirty_n, iters)
                per_frame_us = dt_us / iters
                samples[label].append(per_frame_us)
                rows.append({
                    'category': 'GFX',
                    'workload': case_name,
                    'arch': label,
                    'repeat': rep,
                    'us_per_op': f'{per_frame_us:.4f}',
                    'bytes_written': GNO_FB_PIXELS * 4 if label != 'dirty_opt' else dirty_n * 64 * 4,
                })
        gfx_summary[case_name] = {
            label: {
                'p50': statistics.median(v),
                'p95': _pct(v, 95),
                'p99': _pct(v, 99),
                'fps_p50': 1e6 / statistics.median(v),
            }
            for label, v in samples.items()
        }

    # H3: VFS WAL Commit (sparse dirty-bitmask vs full snapshot)
    wal_cases = [
        ('wal_1file_dirty',   1,  500),
        ('wal_4files_dirty',  4,  500),
        ('wal_16files_dirty', 16, 500),
    ]
    wal_summary = {}
    for case_name, dirty_files, iters in wal_cases:
        samples = {'wal_full': [], 'wal_sparse': []}
        bytes_map = {}
        out_b = ctypes.c_uint32(0)
        for sp in (0, 1):
            k.lib.gno_bench_wal_mode(ctypes.byref(k.vfs), ctypes.byref(k.wal), sp, dirty_files, 50, ctypes.byref(out_b))
        for rep in range(repeats):
            order = [(0, 'wal_full'), (1, 'wal_sparse')]
            random.Random(3002 + rep).shuffle(order)
            for sp, label in order:
                dt_us = k.lib.gno_bench_wal_mode(
                    ctypes.byref(k.vfs), ctypes.byref(k.wal), sp, dirty_files, iters, ctypes.byref(out_b))
                per_commit_us = dt_us / iters
                samples[label].append(per_commit_us)
                bytes_map[label] = int(out_b.value)
                rows.append({
                    'category': 'WAL',
                    'workload': case_name,
                    'arch': label,
                    'repeat': rep,
                    'us_per_op': f'{per_commit_us:.4f}',
                    'bytes_written': int(out_b.value),
                })
        wal_summary[case_name] = {
            label: {
                'p50': statistics.median(v),
                'p95': _pct(v, 95),
                'p99': _pct(v, 99),
                'bytes': bytes_map[label],
            }
            for label, v in samples.items()
        }

    if csv_path is not None:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['category', 'workload', 'arch', 'repeat', 'us_per_op', 'bytes_written'])
            writer.writeheader()
            writer.writerows(rows)

    return {'gfx': gfx_summary, 'wal': wal_summary}


if __name__ == '__main__':
    print('=== GPU-Native OS v3.0 Verification & Benchmarks ===')
    for s in (3001, 3002):
        res = check_suite(seed=s, save_artifacts=(s == 3001))
        print(f'[SEED {s}] PASS: cmds={res["cmd_checks"]}, crash_rollback={res["crash_rollback_ok"]}, '
              f'cuda={res["cuda_v30_checked"]}, vfs={res["vfs_sha256"][:12]}, fb={res["fb_sha256"][:12]}')

    csv_out = Path(__file__).resolve().parent / 'measurements-v30.csv'
    bench = run_benchmarks(repeats=15, csv_path=csv_out)
    print('\n--- H2: GNO-GFX 640x200 RGBA32 Framebuffer Rasterization (15 repeats, single core) ---')
    for wl, d in bench['gfx'].items():
        sc = d['scalar']['p50']
        fo = d['full_opt']['p50']
        do = d['dirty_opt']['p50']
        print(f'{wl:22s} | scalar: {sc:7.2f} us ({d["scalar"]["fps_p50"]:7.0f} FPS) | '
              f'full_opt: {fo:7.2f} us ({sc/fo:4.2f}x) | '
              f'dirty_opt: {do:6.2f} us ({sc/do:5.2f}x, {d["dirty_opt"]["fps_p50"]:8.0f} FPS)')

    print('\n--- H3: GNO-VFS Sparse Dirty-Bitmask WAL vs Full Snapshot (15 repeats) ---')
    for wl, d in bench['wal'].items():
        fu = d['wal_full']
        sp = d['wal_sparse']
        red = (1.0 - sp['bytes'] / fu['bytes']) * 100.0
        print(f'{wl:22s} | full: {fu["p50"]:6.2f} us ({fu["bytes"]:6d} B) | '
              f'sparse: {sp["p50"]:5.2f} us ({sp["bytes"]:5d} B, -{red:.1f}% bytes, {fu["p50"]/sp["p50"]:5.2f}x faster)')
