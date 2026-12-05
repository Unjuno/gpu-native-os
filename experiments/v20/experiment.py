"""v2.0: Persistent Device-Resident Multi-Hop GPU-Native OS (GNO-Lang v2.0 + Static Call-Graph Inlining) verification & benchmark."""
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

_v20_spec = importlib.util.spec_from_file_location('v20_runtime', str(Path(__file__).resolve().parent / 'runtime.py'))
_v20 = importlib.util.module_from_spec(_v20_spec)
_v20_spec.loader.exec_module(_v20)

ProcessTask = _v20.ProcessTask
REGS = _v20.REGS
MEM_WORDS = _v20.MEM_WORDS
compile_gno_module = _v20.compile_gno_module
build_v20_gno_lang_programs = _v20.build_v20_gno_lang_programs
build_2level_page_tables = _v20.build_2level_page_tables
v20_os_reference = _v20.v20_os_reference
pack_v20_buffers = _v20.pack_v20_buffers
emit_v20_persistent_os_cuda = _v20.emit_v20_persistent_os_cuda
V20PersistentOSLibrary = _v20.V20PersistentOSLibrary


def percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def gen_v20_workload(bits, n, seed):
    """Multi-hop 3-stage pipeline + composable helper-function OS workload compiled from GNO-Lang v2.0."""
    rng = random.Random(seed)
    mask = (1 << bits) - 1
    mem = [rng.randrange(0, 1024) for _ in range(MEM_WORDS)]
    pt_pfn, pt_perm = build_2level_page_tables(4)
    tasks = []
    for i in range(n):
        w = i // 32
        mod = w % 4
        owner = i % 4
        if mod == 0:
            pid = 0
            vaddr = 0 if (w % 8 == 0) else (48 + (i % 16) if (i % 8 != 7) else (240 + (i % 16)))
        elif mod == 1:
            pid = 6 if (i % 16 == 15) else 1  # pid=6 is recursive stack_bomb -> trap!
            vaddr = i % 64
        elif mod == 2:
            pid = 2
            vaddr = (64 + (i % 128)) if (i % 8 != 7) else (192 + (i % 64))
        else:
            pid = 3  # Stage 0 -> spawns Stage 1 (pid=4) -> spawns Stage 2 (pid=5) -> frees heap!
            vaddr = (64 + (i % 128)) if owner != 3 else (192 + (i % 48))
        regs = tuple([vaddr] + [rng.randrange(mask + 1) for _ in range(REGS - 1)])
        tasks.append(ProcessTask(i, owner, pid, regs))
    return mem, pt_pfn, pt_perm, tasks


def check_v20_safety_and_conditionals(bits):
    """Verify GNO-Lang v2.0 structured if/else, nested helper calls, stack overflow trap, and UAF/Double-Free."""
    progs = [
        # 0: Structured if/else + nested 2-level helper calls
        compile_gno_module("""
def branch_service():
    if r0 == 0:
        path_zero()
    else:
        path_nz()
    io(r1)

def path_zero():
    r1 += 100
    leaf_mix()

def path_nz():
    r1 *= 3
    leaf_mix()

def leaf_mix():
    r1 += 7
"""),
        # 1: Mutual recursion stack-overflow bomb -> must trap cleanly!
        compile_gno_module("""
def ping():
    pong()
    io(r1)

def pong():
    ping()
"""),
        # 2: UAF after helper free -> must trap cleanly!
        compile_gno_module("""
def uaf_service():
    r6 = alloc()
    hstore(r6, r1)
    do_free()
    r2 = hload(r6)
    io(r2)

def do_free():
    free(r6)
"""),
    ]
    pt_pfn, pt_perm = build_2level_page_tables(4)
    mem = [0] * MEM_WORDS
    tasks = [
        ProcessTask(0, 0, 0, (0, 10, 0, 0, 0, 0, 0, 0)),  # if r0==0 -> (10+100)+7 = 117
        ProcessTask(1, 0, 0, (1, 10, 0, 0, 0, 0, 0, 0)),  # else     -> (10*3)+7  = 37
        ProcessTask(2, 0, 1, (0, 5, 0, 0, 0, 0, 0, 0)),   # mutual recursion -> fault
        ProcessTask(3, 0, 2, (0, 9, 0, 0, 0, 0, 0, 0)),   # UAF -> fault
    ]
    gold = v20_os_reference(bits, progs, mem, pt_pfn, pt_perm, tasks)
    assert gold['faults'] == 2 and gold['io_ring'] == ((0, 117), (1, 37)) and gold['leaked_blocks'] == 0
    if shutil.which('gcc'):
        lib = V20PersistentOSLibrary(progs, bits)
        try:
            for arch in lib.archs:
                layout = 'aos' if arch == 'persist_interp' else 'soa'
                bufs = pack_v20_buffers(bits, progs, mem, pt_pfn, pt_perm, tasks, layout)
                lib.run(arch, bufs, crash_after_wave=0)
                st = bufs[-1]
                io_len = int(st[0])
                got_io = tuple((int(bufs[17][k]), int(bufs[18][k])) for k in range(io_len))
                assert int(st[2]) == 2 and got_io == ((0, 117), (1, 37)) and int(st[8]) == 0
        finally:
            lib.close()
    return True


def check_suite(bits, seed=2210):
    programs = build_v20_gno_lang_programs()
    cu_src = emit_v20_persistent_os_cuda(programs, bits)
    assert '__global__ void gpu_native_persistent_os_v20' in cu_src
    assert 's_hop_tail' in cu_src
    safety_ok = check_v20_safety_and_conditionals(bits)

    comparisons, crash_checks, affine_runs, elided_progs, inlined_sites, vec_loops = 0, 0, 0, 0, 0, 0
    if shutil.which('gcc'):
        lib = V20PersistentOSLibrary(programs, bits, checkpoint_waves=4, wave_size=32, quantum=20, gas_limit=80)
        affine_runs = lib.affine_runs_proved
        elided_progs = lib.escape_elided_programs
        inlined_sites = lib.call_sites_inlined
        vec_loops = len(lib.vec_notes)
        try:
            for n in (37, 256):
                mem, pt_pfn, pt_perm, tasks = gen_v20_workload(bits, n, seed + n + bits)
                gold = v20_os_reference(bits, programs, mem, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=20, gas_limit=80)
                assert gold['leaked_blocks'] == 0
                if n >= 128:
                    assert gold['spawned_children'] > 0
                for crash_w in (0, 3, 6):
                    if crash_w > 0:
                        gold_c = v20_os_reference(bits, programs, mem, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=20, gas_limit=80, crash_after_wave=crash_w)
                        assert gold_c['mem'] == gold['mem'] and gold_c['io_ring'] == gold['io_ring'] and gold_c['leaked_blocks'] == 0
                    for arch in lib.archs:
                        layout = 'aos' if arch == 'persist_interp' else 'soa'
                        bufs = pack_v20_buffers(bits, programs, mem, pt_pfn, pt_perm, tasks, layout)
                        lib.run(arch, bufs, crash_after_wave=crash_w)
                        io_len = int(bufs[-1][0])
                        got_io = tuple((int(bufs[17][k]), int(bufs[18][k])) for k in range(io_len))
                        assert tuple(map(int, bufs[5].tolist())) == gold['mem'], f'mem mismatch {bits}b {arch} crash={crash_w}'
                        assert tuple(map(int, bufs[6].tolist())) == gold['nv_mem']
                        assert tuple(map(int, bufs[7].tolist())) == gold['ipc_val']
                        assert got_io == gold['io_ring'], f'io mismatch {bits}b {arch} crash={crash_w}'
                        assert int(bufs[-1][1]) == gold['spawned_children']
                        assert int(bufs[-1][2]) == gold['faults']
                        assert int(bufs[-1][8]) == 0
                        if arch == 'gno_jit_v7':
                            assert int(bufs[-1][9]) == 0, 'gno_jit_v7 must have 0 runtime call_ops'
                        comparisons += 1
                        if crash_w > 0: crash_checks += 1
        finally:
            lib.close()

    return dict(
        bits=bits, programs_compiled_from_gno_v20=len(programs),
        call_sites_inlined=inlined_sites, affine_runs_proved=affine_runs,
        escape_elided_programs=elided_progs, gcc_vectorized_loops=vec_loops,
        safety_conditionals_and_stack_bomb_ok=safety_ok, cuda_v20_checked=True,
        arch_comparisons=comparisons, crash_recovery_checks=crash_checks,
        gcc_available=bool(shutil.which('gcc')),
    )


def benchmark_v20(bits, seed, reps):
    programs = build_v20_gno_lang_programs()
    lib = V20PersistentOSLibrary(programs, bits, checkpoint_waves=4, wave_size=32, quantum=20, gas_limit=80)
    rows = []
    try:
        for idx, n in enumerate((1024, 16384, 65536)):
            hseed = seed + 109500 + bits * 100 + idx
            mem, pt_pfn, pt_perm, tasks = gen_v20_workload(bits, n, hseed)
            gold = v20_os_reference(bits, programs, mem, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=20, gas_limit=80)
            arch_stats, base_bufs = {}, {}
            for arch in lib.archs:
                layout = 'aos' if arch == 'persist_interp' else 'soa'
                b0 = pack_v20_buffers(bits, programs, mem, pt_pfn, pt_perm, tasks, layout)
                base_bufs[arch] = b0
                bv = tuple(arr.copy() for arr in b0)
                lib.run(arch, bv, crash_after_wave=0)
                io_len = int(bv[-1][0])
                got_io = tuple((int(bv[17][k]), int(bv[18][k])) for k in range(io_len))
                assert tuple(map(int, bv[5].tolist())) == gold['mem']
                assert tuple(map(int, bv[6].tolist())) == gold['nv_mem']
                assert tuple(map(int, bv[7].tolist())) == gold['ipc_val']
                assert got_io == gold['io_ring']
                st = bv[-1]
                assert int(st[8]) == 0
                arch_stats[arch] = dict(
                    io_committed=int(st[0]), spawned_children=int(st[1]), faults=int(st[2]),
                    host_syncs=int(st[3]), heap_ops=int(st[4]), wal_checkpoints=int(st[5]),
                    ctx_switches=int(st[6]), wal_words_copied=int(st[7]), leaked_blocks=int(st[8]),
                    call_ops=int(st[9]),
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
                            b0[5].copy(), b0[6], b0[7].copy(), b0[8].copy(), b0[9], b0[10],
                            b0[11], b0[12], b0[13], b0[14], b0[15], b0[16],
                            b0[17], b0[18], b0[19], b0[20], b0[21], b0[22],
                            b0[23], b0[24], b0[25], b0[26],
                            b0[27], b0[28], b0[29], b0[30], b0[31], b0[32], b0[33],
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
                p50, p95, p99 = percentile(s_us, 50), percentile(s_us, 95), percentile(s_us, 99)
                modes[arch] = dict(
                    samples_ns=[round(x, 1) for x in ns],
                    p50_us=p50, p95_us=p95, p99_us=p99, range_us=[s_us[0], s_us[-1]],
                    throughput_mtasks_s=(total_exec_tasks / p50) if p50 > 0 else 0.0,
                    **arch_stats[arch],
                )
            rows.append(dict(
                bits=bits, root_tasks=n, spawned_children=gold['spawned_children'],
                total_tasks=total_exec_tasks, seed=hseed, all_match=True, modes=modes,
            ))
            sp_vs_interp = modes['persist_interp']['p50_us'] / modes['gno_jit_v7']['p50_us']
            sp_vs_no_inl = modes['persist_jit_no_inline']['p50_us'] / modes['gno_jit_v7']['p50_us']
            print(
                f"{bits}b roots={n:5d} total={total_exec_tasks:5d} "
                f"interp={modes['persist_interp']['p50_us']:.2f}us "
                f"no_inl={modes['persist_jit_no_inline']['p50_us']:.2f}us "
                f"jit_v7={modes['gno_jit_v7']['p50_us']:.2f}us "
                f"({sp_vs_interp:.2f}x vs interp, {sp_vs_no_inl:.2f}x vs no_inl, call_ops {modes['persist_interp']['call_ops']}->{modes['gno_jit_v7']['call_ops']})",
                flush=True,
            )
    finally:
        lib.close()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', action='store_true')
    p.add_argument('--seed', type=int, default=2210)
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
        benches.extend(benchmark_v20(bits, a.seed, a.reps))

    root = Path(__file__).resolve().parent
    gcc_ver = subprocess.check_output(['gcc', '--version'], text=True).splitlines()[0] if shutil.which('gcc') else None
    env = dict(
        cpu=next((x.split(':', 1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')), None) if Path('/proc/cpuinfo').exists() else None,
        platform=platform.platform(), python=platform.python_version(), numpy=np.__version__, gcc=gcc_ver,
        gpu=check_gpu_environment(),
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        clock='unfixed; perf_counter_ns wall time',
        threads={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        source_sha256={
            str(f.relative_to(root.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (root / 'compiler_frontend.py', root / 'runtime.py', root / 'experiment.py')
        },
    )
    report = dict(status='PASS', environment=env, seed=a.seed, reps=a.reps, tests=tests, benchmarks=benches)
    with out.open('x') as f:
        json.dump(report, f, indent=2); f.write('\n')

    if a.csv:
        with Path(a.csv).open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(
                ['run_seed', 'bits', 'root_tasks', 'total_tasks', 'arch']
                + [f't{i+1}_ns' for i in range(a.reps)]
                + ['p50_us', 'p95_us', 'p99_us', 'throughput_mtasks_s', 'host_syncs', 'heap_ops', 'wal_words_copied', 'ctx_switches', 'leaked_blocks', 'call_ops', 'io_committed', 'faults', 'wal_checkpoints']
            )
            for b in benches:
                for arch, m in b['modes'].items():
                    w.writerow(
                        [a.seed, b['bits'], b['root_tasks'], b['total_tasks'], arch]
                        + m['samples_ns']
                        + [
                            round(m['p50_us'], 3), round(m['p95_us'], 3), round(m['p99_us'], 3),
                            round(m['throughput_mtasks_s'], 3),
                            m['host_syncs'], m['heap_ops'], m['wal_words_copied'],
                            m['ctx_switches'], m['leaked_blocks'], m['call_ops'],
                            m['io_committed'], m['faults'], m['wal_checkpoints'],
                        ]
                    )


if __name__ == '__main__':
    main()
