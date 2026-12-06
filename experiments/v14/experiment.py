"""v1.4: General-Purpose GPU-Native OS verification (6 diverse bytecode programs, IPC, gas limits, crash recovery) & benchmark."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v07'))
from gpu_codegen import check_gpu_environment

_v14_spec = importlib.util.spec_from_file_location('v14_runtime', str(Path(__file__).resolve().parent / 'runtime.py'))
_v14 = importlib.util.module_from_spec(_v14_spec)
_v14_spec.loader.exec_module(_v14)

ProcessTask = _v14.ProcessTask
REGS = _v14.REGS
build_general_programs = _v14.build_general_programs
general_os_reference = _v14.general_os_reference
GeneralOSLibrary = _v14.GeneralOSLibrary
pack_general_buffers = _v14.pack_general_buffers
emit_general_os_cuda = _v14.emit_general_os_cuda


def percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def gen_general_workload(bits, n, seed):
    """Mixed general-purpose OS workload across all 5 root programs (plus adversarial gas-limit trap):
    - Wave % 4 == 0: Prog 0 (Atomic Counter Service)
    - Wave % 4 == 1: Prog 1 (4-Round Bounded-Loop Hash Service) + 1/16 adversarial Prog 5 (gas-limit trap)
    - Wave % 4 == 2: Prog 2 (Transactional KV/Ledger with LOAD+STORE+CAS)
    - Wave % 4 == 3: Prog 3 (IPC Producer -> dynamically spawns Prog 4 IPC Consumer)
    """
    rng = random.Random(seed)
    mask = (1 << bits) - 1
    mem = [rng.randrange(0, 1024) for _ in range(64)]
    rights = [
        [3] * 64,
        [3] * 64,
        [3] * 64,
        [3] * 48 + [1] * 16,  # Owner 3 read-only on 48..63
    ]
    tasks = []
    for i in range(n):
        w = i // 32
        mod = w % 4
        owner = i % 4
        if mod == 0:
            pid = 0
            addr = 0 if (w % 8 == 0) else (48 + (i % 16))
        elif mod == 1:
            pid = 5 if (i % 16 == 15) else 1  # Adversarial infinite-loop trap mixed into wave!
            addr = i % 16
        elif mod == 2:
            pid = 2
            addr = (i % 4) if (i % 8 != 7) else (48 + (i % 16))
        else:
            pid = 3
            addr = 16 + (i % 32) if owner != 3 else (48 + (i % 16))
        regs = tuple([addr] + [rng.randrange(mask + 1) for _ in range(REGS - 1)])
        tasks.append(ProcessTask(i, owner, pid, regs))
    return mem, rights, tasks


def check_suite(bits, seed=1610):
    programs = build_general_programs()
    cu_src = emit_general_os_cuda(programs, bits)
    assert '__global__ void gpu_native_general_os_v14' in cu_src
    assert '__shared__' in cu_src

    comparisons = 0
    crash_checks = 0
    affine_runs = 0
    if shutil.which('gcc'):
        lib = GeneralOSLibrary(programs, bits, checkpoint_waves=4, wave_size=32, gas_limit=64)
        affine_runs = lib.affine_runs_proved
        try:
            for n in (37, 256):
                mem, rights, tasks = gen_general_workload(bits, n, seed + n + bits)
                gold = general_os_reference(bits, programs, mem, rights, tasks, checkpoint_waves=4, wave_size=32, gas_limit=64)
                for crash_w in (0, 3, 6):
                    if crash_w > 0:
                        gold_c = general_os_reference(bits, programs, mem, rights, tasks, checkpoint_waves=4, wave_size=32, gas_limit=64, crash_after_wave=crash_w)
                        assert gold_c['mem'] == gold['mem'] and gold_c['io_ring'] == gold['io_ring'] and gold_c['ipc_val'] == gold['ipc_val']
                    for arch in lib.archs:
                        layout = 'aos' if arch == 'bytecode_interp' else 'soa'
                        bufs = pack_general_buffers(bits, programs, mem, rights, tasks, layout)
                        lib.run(arch, bufs, crash_after_wave=crash_w)
                        io_len = int(bufs[-1][0])
                        got_io = tuple((int(bufs[16][k]), int(bufs[17][k])) for k in range(io_len))
                        got_mem = tuple(map(int, bufs[5].tolist()))
                        got_nv = tuple(map(int, bufs[6].tolist()))
                        got_ipc = tuple(map(int, bufs[7].tolist()))
                        assert got_mem == gold['mem'], f'mem mismatch: {bits}b {arch} crash={crash_w}'
                        assert got_nv == gold['nv_mem'], f'nv_mem mismatch: {bits}b {arch} crash={crash_w}'
                        assert got_ipc == gold['ipc_val'], f'ipc mismatch: {bits}b {arch} crash={crash_w}'
                        assert got_io == gold['io_ring'], f'io_ring mismatch: {bits}b {arch} crash={crash_w}'
                        assert int(bufs[-1][1]) == gold['spawned_children']
                        assert int(bufs[-1][2]) == gold['faults']
                        comparisons += 1
                        if crash_w > 0:
                            crash_checks += 1
        finally:
            lib.close()

    return dict(
        bits=bits,
        programs_registered=len(programs),
        affine_runs_proved=affine_runs,
        cuda_v14_checked=True,
        arch_comparisons=comparisons,
        crash_recovery_checks=crash_checks,
        gcc_available=bool(shutil.which('gcc')),
    )


def benchmark_general_os(bits, seed, reps):
    programs = build_general_programs()
    lib = GeneralOSLibrary(programs, bits, checkpoint_waves=4, wave_size=32, gas_limit=64)
    rows = []
    try:
        for idx, n in enumerate((1024, 16384, 65536)):
            hseed = seed + 80000 + bits * 100 + idx
            mem, rights, tasks = gen_general_workload(bits, n, hseed)
            gold = general_os_reference(bits, programs, mem, rights, tasks, checkpoint_waves=4, wave_size=32, gas_limit=64)
            arch_stats = {}
            base_bufs = {}
            for arch in lib.archs:
                layout = 'aos' if arch == 'bytecode_interp' else 'soa'
                b0 = pack_general_buffers(bits, programs, mem, rights, tasks, layout)
                base_bufs[arch] = b0
                bv = tuple(arr.copy() for arr in b0)
                lib.run(arch, bv, crash_after_wave=0)
                io_len = int(bv[-1][0])
                got_io = tuple((int(bv[16][k]), int(bv[17][k])) for k in range(io_len))
                assert tuple(map(int, bv[5].tolist())) == gold['mem']
                assert tuple(map(int, bv[6].tolist())) == gold['nv_mem']
                assert tuple(map(int, bv[7].tolist())) == gold['ipc_val']
                assert got_io == gold['io_ring']
                st = bv[-1]
                arch_stats[arch] = dict(
                    io_committed=int(st[0]),
                    spawned_children=int(st[1]),
                    faults=int(st[2]),
                    host_syncs=int(st[3]),
                    global_atomics=int(st[4]),
                    wal_checkpoints=int(st[5]),
                    wal_words_copied=int(st[7]),
                )

            archs = list(lib.archs)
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
                            b0[5].copy(), b0[6], b0[7].copy(), b0[8].copy(), b0[9],
                            b0[10], b0[11], b0[12], b0[13], b0[14], b0[15],
                            b0[16], b0[17], b0[18], b0[19], b0[20], b0[21], b0[22],
                        )
                        t0 = time.perf_counter_ns()
                        lib.run(arch, bv, crash_after_wave=0)
                        t_tot += time.perf_counter_ns() - t0
                    times[arch].append(t_tot / inner)

            total_exec_tasks = n + gold['spawned_children']
            modes = {}
            for arch in lib.archs:
                ns = times[arch]
                s_us = sorted(x / 1e3 for x in ns)
                p50 = percentile(s_us, 50)
                p95 = percentile(s_us, 95)
                p99 = percentile(s_us, 99)
                modes[arch] = dict(
                    samples_ns=[round(x, 1) for x in ns],
                    p50_us=p50,
                    p95_us=p95,
                    p99_us=p99,
                    range_us=[s_us[0], s_us[-1]],
                    throughput_mtasks_s=(total_exec_tasks / p50) if p50 > 0 else 0.0,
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
            speedup = modes['bytecode_interp']['p50_us'] / modes['jit_hostless']['p50_us']
            print(
                f"{bits}b roots={n:5d} total={total_exec_tasks:5d} "
                f"interp={modes['bytecode_interp']['p50_us']:.2f}us "
                f"jit_hostless={modes['jit_hostless']['p50_us']:.2f}us "
                f"speedup={speedup:.2f}x (sync {modes['bytecode_interp']['host_syncs']}->{modes['jit_hostless']['host_syncs']}, "
                f"atom {modes['bytecode_interp']['global_atomics']}->{modes['jit_hostless']['global_atomics']})",
                flush=True,
            )
    finally:
        lib.close()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', action='store_true')
    p.add_argument('--seed', type=int, default=1610)
    p.add_argument('--reps', type=int, default=15)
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
        benches.extend(benchmark_general_os(bits, a.seed, a.reps))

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
            for f in (root / 'runtime.py', root / 'experiment.py', root.parent / 'v06' / 'compiler.py')
        },
    )
    report = dict(status='PASS', environment=env, seed=a.seed, reps=a.reps, tests=tests, benchmarks=benches)
    with out.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')

    if a.csv:
        with Path(a.csv).open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(
                ['run_seed', 'bits', 'root_tasks', 'total_tasks', 'arch']
                + [f't{i+1}_ns' for i in range(a.reps)]
                + ['p50_us', 'p95_us', 'p99_us', 'throughput_mtasks_s', 'host_syncs', 'global_atomics', 'wal_words_copied', 'io_committed', 'faults', 'wal_checkpoints']
            )
            for b in benches:
                for arch, m in b['modes'].items():
                    w.writerow(
                        [a.seed, b['bits'], b['root_tasks'], b['total_tasks'], arch]
                        + m['samples_ns']
                        + [
                            round(m['p50_us'], 3),
                            round(m['p95_us'], 3),
                            round(m['p99_us'], 3),
                            round(m['throughput_mtasks_s'], 3),
                            m['host_syncs'],
                            m['global_atomics'],
                            m['wal_words_copied'],
                            m['io_committed'],
                            m['faults'],
                            m['wal_checkpoints'],
                        ]
                    )


if __name__ == '__main__':
    main()
