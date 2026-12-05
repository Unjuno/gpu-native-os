"""v1.0: End-to-end verification, crash-recovery consistency, and Hostless vs. Minimal-CPU vs. CPU-centric benchmarks."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v07'))

from gpu_codegen import check_gpu_environment
from runtime import (
    OSTask,
    APP_XADD,
    APP_TX_CAS,
    APP_SPAWN,
    REGS,
    build_os_apps,
    os_reference,
    OSArchLibrary,
    pack_os_buffers,
    emit_hostless_os_cuda,
    verify_affine_basis,
)


def gen_os_workload(bits, n, seed):
    """Multi-application OS workload: 50% hot XADD waves, 25% stateful CAS waves, 25% parent->child spawn waves + ACL faults."""
    rng = random.Random(seed)
    mask = (1 << bits) - 1
    mem = [rng.randrange(0, 1024) for _ in range(64)]
    # Owner 3 has read-only on addresses 48..63 -> triggers deterministic ACL faults & rollback
    rights = [
        [3] * 64,
        [3] * 64,
        [3] * 64,
        [3] * 48 + [1] * 16,
    ]
    tasks = []
    for i in range(n):
        wave_id = i // 32
        mod = wave_id % 4
        owner = i % 4
        if mod in (0, 1):
            app = APP_XADD
            addr = 0 if mod == 0 else (48 + (i % 16))  # wave 0 hot, wave 1 includes owner-3 ACL faults
        elif mod == 2:
            app = APP_TX_CAS
            addr = (i % 4) if (i % 8 != 7) else (48 + (i % 16))
        else:
            app = APP_SPAWN
            addr = 16 + (i % 32) if owner != 3 else (48 + (i % 16))
        regs = tuple([addr] + [rng.randrange(mask + 1) for _ in range(REGS - 1)])
        tasks.append(OSTask(i, owner, app, regs))
    return mem, rights, tasks


def check_suite(bits, seed=1210):
    """Verify basis proofs, CUDA hostless OS emission, exact 3-arch equivalence, and mid-flight crash recovery."""
    apps = build_os_apps()
    for name, ops in apps.items():
        ok, ce = verify_affine_basis(ops, bits)
        if not ok:
            raise AssertionError(f'v10 basis proof failed on {name}: {ce}')

    cu_src = emit_hostless_os_cuda(bits)
    assert '__global__ void gpu_native_os_v10' in cu_src
    assert 'atomicExch(&os_ctrl[0], 1u)' in cu_src
    assert '__match_any_sync' in cu_src
    assert 'atomicSub(&os_ctrl[3], 1u)' in cu_src

    comparisons = 0
    crash_checks = 0
    if shutil.which('gcc'):
        lib = OSArchLibrary(bits, checkpoint_waves=4, wave_size=32)
        try:
            for n in (37, 256):
                mem, rights, tasks = gen_os_workload(bits, n, seed + n + bits)
                gold = os_reference(bits, mem, rights, tasks, checkpoint_waves=4, wave_size=32)
                for crash_w in (0, 3, 6):
                    if crash_w > 0:
                        gold_c = os_reference(bits, mem, rights, tasks, checkpoint_waves=4, wave_size=32, crash_after_wave=crash_w)
                        assert gold_c['mem'] == gold['mem'] and gold_c['io_ring'] == gold['io_ring'], 'oracle crash consistency failed'
                    for arch in ('cpu_centric', 'minimal_cpu', 'hostless'):
                        layout = 'aos' if arch == 'cpu_centric' else 'soa'
                        bufs = pack_os_buffers(bits, mem, rights, tasks, layout)
                        lib.run(arch, bufs, crash_after_wave=crash_w)
                        regs_in, regs_out, owners, app_ids, ok_b, mem_b, nv_b, acl_b, io_tid, io_val, _, _, _, stats = bufs
                        io_len = int(stats[0])
                        got_io = tuple((int(io_tid[k]), int(io_val[k])) for k in range(io_len))
                        got_mem = tuple(map(int, mem_b.tolist()))
                        got_nv = tuple(map(int, nv_b.tolist()))
                        assert got_mem == gold['mem'], f'mem mismatch: {bits}b {arch} crash={crash_w}'
                        assert got_nv == gold['nv_mem'], f'nv_mem mismatch: {bits}b {arch} crash={crash_w}'
                        assert got_io == gold['io_ring'], f'io_ring mismatch (phantom/dup I/O!): {bits}b {arch} crash={crash_w}'
                        assert int(stats[1]) == gold['spawned_children']
                        assert int(stats[2]) == gold['faults']
                        comparisons += 1
                        if crash_w > 0:
                            crash_checks += 1
        finally:
            lib.close()

    return dict(
        bits=bits,
        affine_blocks_proved=len(apps),
        cuda_hostless_checked=True,
        arch_comparisons=comparisons,
        crash_recovery_checks=crash_checks,
        gcc_available=bool(shutil.which('gcc')),
    )


def benchmark_architectures(bits, seed, reps):
    lib = OSArchLibrary(bits, checkpoint_waves=4, wave_size=32)
    rows = []
    try:
        for idx, n in enumerate((1024, 16384, 65536)):
            hseed = seed + 40000 + bits * 100 + idx
            mem, rights, tasks = gen_os_workload(bits, n, hseed)
            gold = os_reference(bits, mem, rights, tasks, checkpoint_waves=4, wave_size=32)
            # Verify all 3 architectures bit-for-bit before timing
            arch_stats = {}
            base_bufs = {}
            for arch in ('cpu_centric', 'minimal_cpu', 'hostless'):
                layout = 'aos' if arch == 'cpu_centric' else 'soa'
                b0 = pack_os_buffers(bits, mem, rights, tasks, layout)
                base_bufs[arch] = b0
                # Verification copy
                bv = tuple(arr.copy() for arr in b0)
                lib.run(arch, bv, crash_after_wave=0)
                io_len = int(bv[-1][0])
                got_io = tuple((int(bv[8][k]), int(bv[9][k])) for k in range(io_len))
                assert tuple(map(int, bv[5].tolist())) == gold['mem']
                assert tuple(map(int, bv[6].tolist())) == gold['nv_mem']
                assert got_io == gold['io_ring']
                st = bv[-1]
                arch_stats[arch] = dict(
                    io_committed=int(st[0]),
                    spawned_children=int(st[1]),
                    faults=int(st[2]),
                    host_syncs=int(st[3]),
                    global_atomics=int(st[4]),
                    wal_checkpoints=int(st[5]),
                )

            # Interleaved timing across the 3 architectures
            archs = ['cpu_centric', 'minimal_cpu', 'hostless']
            times = {a: [] for a in archs}
            rng = random.Random(hseed)
            inner = 3 if n == 65536 else (5 if n == 16384 else 15)
            for _ in range(reps):
                rng.shuffle(archs)
                for arch in archs:
                    b0 = base_bufs[arch]
                    t_tot = 0
                    for _ in range(inner):
                        bv = (
                            b0[0], b0[1], b0[2], b0[3], b0[4],
                            b0[5].copy(), b0[6], b0[7],
                            b0[8], b0[9], b0[10], b0[11], b0[12], b0[13],
                        )
                        t0 = time.perf_counter_ns()
                        lib.run(arch, bv, crash_after_wave=0)
                        t_tot += time.perf_counter_ns() - t0
                    times[arch].append(t_tot / inner)

            total_exec_tasks = n + gold['spawned_children']
            modes = {}
            for arch in ('cpu_centric', 'minimal_cpu', 'hostless'):
                ns = times[arch]
                med_us = statistics.median(ns) / 1e3
                modes[arch] = dict(
                    samples_ns=[round(x, 1) for x in ns],
                    median_us=med_us,
                    range_us=[min(ns) / 1e3, max(ns) / 1e3],
                    throughput_mtasks_s=(total_exec_tasks / med_us) if med_us > 0 else 0.0,
                    **arch_stats[arch],
                )
            rows.append(dict(
                bits=bits,
                root_tasks=n,
                spawned_children=gold['spawned_children'],
                total_tasks=total_exec_tasks,
                seed=hseed,
                all_match=True,
                modes=modes,
            ))
            print(
                f'{bits}b roots={n:5d} total={total_exec_tasks:5d}',
                {k: f"{round(v['median_us'],2)}us (sync={v['host_syncs']}, atom={v['global_atomics']})" for k, v in modes.items()},
                flush=True,
            )
    finally:
        lib.close()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', action='store_true')
    p.add_argument('--seed', type=int, default=1210)
    p.add_argument('--reps', type=int, default=7)
    p.add_argument('--out', default='results.json')
    p.add_argument('--csv', default=None)
    a = p.parse_args()
    if not __debug__ or a.reps < 3:
        p.error('assertions required, reps >= 3')

    tests = [check_suite(b, a.seed) for b in (32, 64)]
    print(json.dumps(tests), flush=True)
    if a.test:
        return

    out = Path(a.out)
    if out.exists():
        p.error('output exists')

    benches = []
    for bits in (32, 64):
        benches.extend(benchmark_architectures(bits, a.seed, a.reps))

    root = Path(__file__).resolve().parent
    gcc_ver = subprocess.check_output(['gcc', '--version'], text=True).splitlines()[0] if shutil.which('gcc') else None
    env = dict(
        cpu=next((x.split(':', 1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')), None) if Path('/proc/cpuinfo').exists() else None,
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        gcc=gcc_ver,
        gpu=check_gpu_environment(),
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        clock='unfixed; perf_counter_ns wall time',
        threads={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        source_sha256={
            str(f.relative_to(root.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (
                root / 'runtime.py',
                root / 'experiment.py',
                root.parent / 'v06' / 'compiler.py',
            )
        },
    )
    report = dict(status='PASS', environment=env, seed=a.seed, reps=a.reps, tests=tests, benchmarks=benches)
    with out.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')

    if a.csv:
        with Path(a.csv).open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['run_seed', 'bits', 'root_tasks', 'total_tasks', 'arch'] + [f't{i+1}_ns' for i in range(a.reps)] + ['median_us', 'throughput_mtasks_s', 'host_syncs', 'global_atomics', 'io_committed', 'faults', 'wal_checkpoints'])
            for b in benches:
                for arch, m in b['modes'].items():
                    w.writerow([a.seed, b['bits'], b['root_tasks'], b['total_tasks'], arch] + m['samples_ns'] + [round(m['median_us'], 3), round(m['throughput_mtasks_s'], 3), m['host_syncs'], m['global_atomics'], m['io_committed'], m['faults'], m['wal_checkpoints']])


if __name__ == '__main__':
    main()
