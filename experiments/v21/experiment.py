"""v2.1: Device-Resident ACID Key-Value Filesystem GPU-Native OS verification & benchmark."""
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

_v21_spec = importlib.util.spec_from_file_location('v21_runtime', str(Path(__file__).resolve().parent / 'runtime.py'))
_v21 = importlib.util.module_from_spec(_v21_spec)
_v21_spec.loader.exec_module(_v21)

ProcessTask = _v21.ProcessTask
REGS = _v21.REGS
MEM_WORDS = _v21.MEM_WORDS
compile_gno_v21 = _v21.compile_gno_v21
build_v21_kvfs_programs = _v21.build_v21_kvfs_programs
build_2level_page_tables = _v21.build_2level_page_tables
v21_os_reference = _v21.v21_os_reference
pack_v21_buffers = _v21.pack_v21_buffers
extract_kv_items = _v21.extract_kv_items
emit_v21_kvfs_cuda = _v21.emit_v21_kvfs_cuda
V21KVFSOSLibrary = _v21.V21KVFSOSLibrary


def percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def gen_v21_workload(bits, n, seed):
    """ACID Multi-Tenant KVFS + 3-Stage Persistent Pipeline + Composable Services workload."""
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
            pid = 6 if (i % 16 == 15) else 1
            vaddr = i % 64
        elif mod == 2:
            pid = 2
            # Key space bounded to 64 keys/tenant (256 total across 4 tenants -> fits cleanly in 512-slot table)
            vaddr = (64 + (i % 64)) if (i % 8 != 7) else (192 + (i % 64))
        else:
            pid = 3
            vaddr = (64 + (i % 64)) if owner != 3 else (192 + (i % 48))
        regs = tuple([vaddr] + [rng.randrange(mask + 1) for _ in range(REGS - 1)])
        tasks.append(ProcessTask(i, owner, pid, regs))
    return mem, pt_pfn, pt_perm, tasks


def check_kvfs_acid_and_isolation(bits):
    """Verify multi-tenant KV namespace isolation, ACID rollback on fault, and KV_DEL / missing-key traps."""
    progs = [
        # 0: kv_put(r0, r1) + kv_get(r0) -> io
        compile_gno_v21("kv_put(r0, r1)\nr2 = kv_get(r0)\nio(r2)"),
        # 1: kv_get(r0) -> io (must trap if key belongs to another tenant or deleted!)
        compile_gno_v21("r2 = kv_get(r0)\nio(r2)"),
        # 2: ACID rollback test: kv_put(r0, r1), then fault on missing key r2 -> kv_put MUST be rolled back!
        compile_gno_v21("kv_put(r0, r1)\nr3 = kv_get(r2)\nio(r3)"),
        # 3: kv_del(r0) -> io(r0)
        compile_gno_v21("kv_del(r0)\nio(r0)"),
    ]
    pt_pfn, pt_perm = build_2level_page_tables(4)
    mem = [0] * MEM_WORDS
    tasks = [
        ProcessTask(0, 0, 0, (42, 777, 0, 0, 0, 0, 0, 0)),   # Tenant 0 puts (42 -> 777)
        ProcessTask(1, 1, 1, (42, 0, 0, 0, 0, 0, 0, 0)),     # Tenant 1 tries to read key 42 -> Cross-tenant FAULT!
        ProcessTask(2, 1, 0, (42, 999, 0, 0, 0, 0, 0, 0)),   # Tenant 1 puts own (42 -> 999)
        ProcessTask(3, 0, 2, (42, 111, 99, 0, 0, 0, 0, 0)),  # Tenant 0 puts (42 -> 111), faults on missing 99 -> rollback!
        ProcessTask(4, 0, 1, (42, 0, 0, 0, 0, 0, 0, 0)),     # Tenant 0 reads key 42 -> MUST still be 777!
        ProcessTask(5, 1, 3, (42, 0, 0, 0, 0, 0, 0, 0)),     # Tenant 1 deletes key 42 -> OK
        ProcessTask(6, 1, 1, (42, 0, 0, 0, 0, 0, 0, 0)),     # Tenant 1 reads deleted key 42 -> FAULT!
    ]
    gold = v21_os_reference(bits, progs, mem, pt_pfn, pt_perm, tasks)
    assert gold['faults'] == 3
    assert gold['io_ring'] == ((0, 777), (2, 999), (4, 777), (5, 42))
    assert gold['kv_items'] == (((0, 42), 777),)
    if shutil.which('gcc'):
        lib = V21KVFSOSLibrary(progs, bits)
        try:
            for arch in lib.archs:
                layout = 'aos' if arch == 'kvfs_interp' else 'soa'
                bufs = pack_v21_buffers(bits, progs, mem, pt_pfn, pt_perm, tasks, layout)
                lib.run(arch, bufs, crash_after_wave=0)
                st = bufs[-1]
                io_len = int(st[0])
                got_io = tuple((int(bufs[21][k]), int(bufs[22][k])) for k in range(io_len))
                assert int(st[2]) == 3 and got_io == gold['io_ring']
                assert extract_kv_items(bufs) == gold['kv_items']
        finally:
            lib.close()
    return True


def check_suite(bits, seed=2310):
    programs = build_v21_kvfs_programs()
    cu_src = emit_v21_kvfs_cuda(programs, bits)
    assert '__global__ void gpu_native_kvfs_os_v21' in cu_src
    assert 's_kv_dirty' in cu_src
    acid_ok = check_kvfs_acid_and_isolation(bits)

    comparisons, crash_checks, affine_runs, elided_progs, inlined_sites, kv_fwd, vec_loops = 0, 0, 0, 0, 0, 0, 0
    if shutil.which('gcc'):
        lib = V21KVFSOSLibrary(programs, bits, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96)
        affine_runs = lib.affine_runs_proved
        elided_progs = lib.escape_elided_programs
        inlined_sites = lib.call_sites_inlined
        kv_fwd = lib.kv_reads_forwarded
        vec_loops = len(lib.vec_notes)
        try:
            for n in (37, 256):
                mem, pt_pfn, pt_perm, tasks = gen_v21_workload(bits, n, seed + n + bits)
                gold = v21_os_reference(bits, programs, mem, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96)
                assert gold['leaked_blocks'] == 0
                if n >= 128:
                    assert gold['spawned_children'] > 0 and len(gold['kv_items']) > 0
                for crash_w in (0, 3, 6):
                    if crash_w > 0:
                        gold_c = v21_os_reference(bits, programs, mem, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96, crash_after_wave=crash_w)
                        assert gold_c['mem'] == gold['mem'] and gold_c['kv_items'] == gold['kv_items'] and gold_c['io_ring'] == gold['io_ring']
                    for arch in lib.archs:
                        layout = 'aos' if arch == 'kvfs_interp' else 'soa'
                        bufs = pack_v21_buffers(bits, programs, mem, pt_pfn, pt_perm, tasks, layout)
                        lib.run(arch, bufs, crash_after_wave=crash_w)
                        io_len = int(bufs[-1][0])
                        got_io = tuple((int(bufs[21][k]), int(bufs[22][k])) for k in range(io_len))
                        assert tuple(map(int, bufs[5].tolist())) == gold['mem'], f'mem mismatch {bits}b {arch} crash={crash_w}'
                        assert tuple(map(int, bufs[6].tolist())) == gold['nv_mem']
                        assert tuple(map(int, bufs[7].tolist())) == gold['ipc_val']
                        assert extract_kv_items(bufs) == gold['kv_items'], f'kv mismatch {bits}b {arch} crash={crash_w}'
                        assert got_io == gold['io_ring'], f'io mismatch {bits}b {arch} crash={crash_w}'
                        assert int(bufs[-1][1]) == gold['spawned_children']
                        assert int(bufs[-1][2]) == gold['faults']
                        assert int(bufs[-1][8]) == 0
                        if arch == 'gno_jit_v8':
                            assert int(bufs[-1][9]) == 0
                        comparisons += 1
                        if crash_w > 0: crash_checks += 1
        finally:
            lib.close()

    return dict(
        bits=bits, programs_compiled_from_gno_v21=len(programs),
        call_sites_inlined=inlined_sites, kv_reads_forwarded=kv_fwd,
        affine_runs_proved=affine_runs, escape_elided_programs=elided_progs,
        gcc_vectorized_loops=vec_loops, kvfs_acid_and_isolation_ok=acid_ok,
        cuda_v21_checked=True, arch_comparisons=comparisons,
        crash_recovery_checks=crash_checks, gcc_available=bool(shutil.which('gcc')),
    )


def benchmark_v21(bits, seed, reps):
    programs = build_v21_kvfs_programs()
    lib = V21KVFSOSLibrary(programs, bits, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96)
    rows = []
    try:
        for idx, n in enumerate((1024, 16384, 65536)):
            hseed = seed + 119500 + bits * 100 + idx
            mem, pt_pfn, pt_perm, tasks = gen_v21_workload(bits, n, hseed)
            gold = v21_os_reference(bits, programs, mem, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96)
            arch_stats, base_bufs = {}, {}
            for arch in lib.archs:
                layout = 'aos' if arch == 'kvfs_interp' else 'soa'
                b0 = pack_v21_buffers(bits, programs, mem, pt_pfn, pt_perm, tasks, layout)
                base_bufs[arch] = b0
                bv = tuple(arr.copy() for arr in b0)
                lib.run(arch, bv, crash_after_wave=0)
                io_len = int(bv[-1][0])
                got_io = tuple((int(bv[21][k]), int(bv[22][k])) for k in range(io_len))
                assert tuple(map(int, bv[5].tolist())) == gold['mem']
                assert extract_kv_items(bv) == gold['kv_items']
                assert got_io == gold['io_ring']
                st = bv[-1]
                assert int(st[8]) == 0
                arch_stats[arch] = dict(
                    io_committed=int(st[0]), spawned_children=int(st[1]), faults=int(st[2]),
                    host_syncs=int(st[3]), heap_ops=int(st[4]), wal_checkpoints=int(st[5]),
                    ctx_switches=int(st[6]), wal_words_copied=int(st[7]), leaked_blocks=int(st[8]),
                    call_ops=int(st[9]), kv_probes=int(st[10]),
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
                            b0[5].copy(), b0[6], b0[7].copy(), b0[8].copy(),
                            b0[9].copy(), b0[10].copy(), b0[11].copy(), b0[12].copy(),
                            b0[13], b0[14], b0[15], b0[16], b0[17], b0[18], b0[19], b0[20],
                            b0[21], b0[22], b0[23], b0[24], b0[25], b0[26],
                            b0[27], b0[28], b0[29], b0[30],
                            b0[31], b0[32], b0[33], b0[34], b0[35], b0[36], b0[37],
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
            sp_vs_interp = modes['kvfs_interp']['p50_us'] / modes['gno_jit_v8']['p50_us']
            sp_vs_no_kv = modes['kvfs_jit_no_kvopt']['p50_us'] / modes['gno_jit_v8']['p50_us']
            wal_cut = 100.0 * (1.0 - modes['gno_jit_v8']['wal_words_copied'] / modes['kvfs_interp']['wal_words_copied'])
            print(
                f"{bits}b roots={n:5d} total={total_exec_tasks:5d} "
                f"interp={modes['kvfs_interp']['p50_us']:.2f}us "
                f"no_kvopt={modes['kvfs_jit_no_kvopt']['p50_us']:.2f}us "
                f"jit_v8={modes['gno_jit_v8']['p50_us']:.2f}us "
                f"({sp_vs_interp:.2f}x vs interp, {sp_vs_no_kv:.2f}x vs no_kvopt, wal -{wal_cut:.1f}%, kv_probes {modes['kvfs_interp']['kv_probes']}->{modes['gno_jit_v8']['kv_probes']})",
                flush=True,
            )
    finally:
        lib.close()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', action='store_true')
    p.add_argument('--seed', type=int, default=2310)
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
        benches.extend(benchmark_v21(bits, a.seed, a.reps))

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
                + ['p50_us', 'p95_us', 'p99_us', 'throughput_mtasks_s', 'host_syncs', 'heap_ops', 'wal_words_copied', 'ctx_switches', 'leaked_blocks', 'call_ops', 'kv_probes', 'io_committed', 'faults', 'wal_checkpoints']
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
                            m['ctx_switches'], m['leaked_blocks'], m['call_ops'], m['kv_probes'],
                            m['io_committed'], m['faults'], m['wal_checkpoints'],
                        ]
                    )


if __name__ == '__main__':
    main()
