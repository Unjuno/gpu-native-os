"""v2.4: Real-Time Priority-Bucketed Preemptive Scheduler & Multi-Tenant ACID Pub/Sub verification & benchmark."""
import argparse
import csv
import hashlib
import importlib.util
import json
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

_v21_exp_spec = importlib.util.spec_from_file_location('v21_exp', str(Path(__file__).resolve().parents[1] / 'v21' / 'experiment.py'))
_v21_exp = importlib.util.module_from_spec(_v21_exp_spec)
_v21_exp_spec.loader.exec_module(_v21_exp)

_v24_spec = importlib.util.spec_from_file_location('v24_runtime', str(Path(__file__).resolve().parent / 'runtime.py'))
_v24 = importlib.util.module_from_spec(_v24_spec)
_v24_spec.loader.exec_module(_v24)

percentile = _v21_exp.percentile
PriorityTask = _v24.PriorityTask
build_v24_prio_pubsub_programs = _v24.build_v24_prio_pubsub_programs
build_2level_page_tables = _v24.build_2level_page_tables
v24_os_reference = _v24.v24_os_reference
pack_v24_buffers = _v24.pack_v24_buffers
extract_kv_items_v24 = _v24.extract_kv_items_v24
extract_pub_topics_v24 = _v24.extract_pub_topics_v24
emit_v24_prio_pubsub_cuda = _v24.emit_v24_prio_pubsub_cuda
V24PrioPubSubLibrary = _v24.V24PrioPubSubLibrary
MEM_WORDS = _v24.MEM_WORDS


def gen_v24_workload(bits, n, seed, owners_cnt=4):
    """Generate realistic interleaved mixed-criticality workload (RT=0, Interactive=1, Batch=2)."""
    rng = random.Random(seed)
    mask = (1 << bits) - 1
    mem = [rng.getrandbits(bits) & mask for _ in range(MEM_WORDS)]
    pt_pfn, pt_perm = build_2level_page_tables(owners_cnt)
    tasks = []
    # Within each 128-task epoch, RT (prio=0, PID 0), Interactive (prio=1, PID 1),
    # and Batch (prio=2, PID 2/3/6) arrive INTERLEAVED in arrival order!
    # Priority-bucketed dispatch restores intra-tier homogeneity while enforcing RT -> Interactive -> Batch SLA.
    for i in range(n):
        m = i & 7
        own = i % owners_cnt
        base_va = own * 64
        key = base_va + ((i >> 3) & 3)  # matches topic = key & 3 in [0..3]
        if m in (0, 3):  # 25% RT telemetry publisher (prio=0)
            pid, prio = 0, 0
            r0 = key
        elif m in (1, 4):  # 25% Interactive Pub/Sub + KVFS subscriber (prio=1)
            pid, prio = 1, 1
            r0 = key
        elif m in (2, 5):  # 25% Batch compute SIMD (prio=2)
            pid, prio = 2, 2
            r0 = base_va + (i & 15)
        elif m == 6:  # 12.5% Batch atomic counter (prio=2)
            pid, prio = 3, 2
            r0 = base_va + (i & 15)
        else:  # 12.5% Batch mix: mostly SIMD compute, occasional guaranteed stack-bomb fault
            if (i & 31) == 31:
                pid, prio = 6, 2
            else:
                pid, prio = 2, 2
            r0 = base_va + (i & 15)
        regs = tuple([r0] + [rng.getrandbits(bits) & mask for _ in range(7)])
        tasks.append(PriorityTask(tid=i, owner=own, prog_id=pid, prio=prio, regs=regs))
    return mem, pt_pfn, pt_perm, tasks


def check_suite(bits, seed=2610):
    programs = build_v24_prio_pubsub_programs()
    cu_src = emit_v24_prio_pubsub_cuda(programs, bits)
    assert '__global__ void gpu_native_prio_pubsub_os_v24' in cu_src
    assert 's_pub_dirty' in cu_src and 's_pb_cnt' in cu_src

    comparisons, crash_checks, affine_runs, elided_progs, inlined_sites, kv_fwd, rmw_cached, direct_pub, vec_loops = 0, 0, 0, 0, 0, 0, 0, 0, 0
    if shutil.which('gcc'):
        lib = V24PrioPubSubLibrary(programs, bits, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96)
        affine_runs = lib.affine_runs_proved
        elided_progs = lib.escape_elided_programs
        inlined_sites = lib.call_sites_inlined
        kv_fwd = lib.kv_reads_forwarded
        rmw_cached = lib.kv_rmw_slots_cached
        direct_pub = lib.direct_pub_programs
        vec_loops = len(lib.vec_notes)
        try:
            for n, crash_eps in ((64, (0,)), (384, (0, 1, 2))):
                mem, pt_pfn, pt_perm, tasks = gen_v24_workload(bits, n, seed + n + bits)
                gold = v24_os_reference(bits, programs, mem, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96)
                assert gold['leaked_blocks'] == 0
                assert gold['prio_inversions'] == 0
                assert len(gold['pub_topics']) > 0
                for crash_ep in crash_eps:
                    if crash_ep > 0:
                        gold_c = v24_os_reference(bits, programs, mem, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96, crash_after_wave=crash_ep)
                        assert gold_c['mem'] == gold['mem'] and gold_c['kv_items'] == gold['kv_items']
                        assert gold_c['pub_topics'] == gold['pub_topics'] and gold_c['io_ring'] == gold['io_ring']
                    for arch in lib.archs:
                        layout = 'aos' if arch == 'prio_pubsub_interp' else 'soa'
                        bufs = pack_v24_buffers(bits, programs, mem, pt_pfn, pt_perm, tasks, layout)
                        lib.run(arch, bufs, crash_after_wave=crash_ep)
                        io_len = int(bufs[-1][0])
                        got_io = tuple((int(bufs[24][k]), int(bufs[25][k])) for k in range(io_len))
                        assert tuple(map(int, bufs[6].tolist())) == gold['mem'], f'mem mismatch {bits}b n={n} {arch} crash={crash_ep}'
                        assert tuple(map(int, bufs[7].tolist())) == gold['nv_mem']
                        assert tuple(map(int, bufs[8].tolist())) == gold['ipc_val']
                        assert extract_kv_items_v24(bufs) == gold['kv_items'], f'kv mismatch {bits}b n={n} {arch} crash={crash_ep}'
                        assert extract_pub_topics_v24(bufs) == gold['pub_topics'], f'pub mismatch {bits}b n={n} {arch} crash={crash_ep}'
                        assert got_io == gold['io_ring'], f'io mismatch {bits}b n={n} {arch} crash={crash_ep}'
                        assert int(bufs[-1][1]) == gold['spawned_children']
                        assert int(bufs[-1][2]) == gold['faults']
                        assert int(bufs[-1][8]) == 0
                        if arch != 'prio_pubsub_interp':
                            assert int(bufs[-1][9]) == 0
                        comparisons += 1
                        if crash_ep > 0: crash_checks += 1
        finally:
            lib.close()

    return dict(
        bits=bits, call_sites_inlined=inlined_sites, kv_reads_forwarded=kv_fwd,
        kv_rmw_slots_cached=rmw_cached, direct_pub_programs=direct_pub,
        affine_runs_proved=affine_runs, escape_elided_programs=elided_progs,
        gcc_vectorized_loops=vec_loops, cuda_v24_checked=True,
        arch_comparisons=comparisons, crash_recovery_checks=crash_checks,
        gcc_available=bool(shutil.which('gcc')),
    )


def benchmark_v24(bits, seed, reps):
    programs = build_v24_prio_pubsub_programs()
    lib = V24PrioPubSubLibrary(programs, bits, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96)
    rows = []
    try:
        for idx, n in enumerate((1024, 16384, 65536)):
            hseed = seed + 141500 + bits * 100 + idx
            mem, pt_pfn, pt_perm, tasks = gen_v24_workload(bits, n, hseed)
            gold = v24_os_reference(bits, programs, mem, pt_pfn, pt_perm, tasks, checkpoint_waves=4, wave_size=32, quantum=24, gas_limit=96)
            assert gold['prio_inversions'] == 0
            arch_stats, base_bufs = {}, {}
            for arch in lib.archs:
                layout = 'aos' if arch == 'prio_pubsub_interp' else 'soa'
                b0 = pack_v24_buffers(bits, programs, mem, pt_pfn, pt_perm, tasks, layout)
                base_bufs[arch] = b0
                bv = tuple(arr.copy() for arr in b0)
                lib.run(arch, bv, crash_after_wave=0)
                io_len = int(bv[-1][0])
                got_io = tuple((int(bv[24][k]), int(bv[25][k])) for k in range(io_len))
                assert tuple(map(int, bv[6].tolist())) == gold['mem']
                assert extract_kv_items_v24(bv) == gold['kv_items']
                assert extract_pub_topics_v24(bv) == gold['pub_topics']
                assert got_io == gold['io_ring']
                st = bv[-1]
                assert int(st[8]) == 0
                arch_stats[arch] = dict(
                    io_committed=int(st[0]), spawned_children=int(st[1]), faults=int(st[2]),
                    host_syncs=int(st[3]), heap_ops=int(st[4]), wal_checkpoints=int(st[5]),
                    ctx_switches=int(st[6]), wal_words_copied=int(st[7]), leaked_blocks=int(st[8]),
                    call_ops=int(st[9]), kv_probes=int(st[10]), prio_inversions=int(st[11]),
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
                            b0[0], b0[1], b0[2], b0[3], b0[4], b0[5],
                            b0[6].copy(), b0[7], b0[8].copy(), b0[9].copy(),
                            b0[10].copy(), b0[11].copy(), b0[12].copy(), b0[13].copy(),
                            b0[14].copy(), b0[15].copy(),
                            b0[16], b0[17], b0[18], b0[19], b0[20], b0[21], b0[22], b0[23],
                            b0[24], b0[25], b0[26], b0[27], b0[28], b0[29],
                            b0[30], b0[31], b0[32], b0[33],
                            b0[34], b0[35], b0[36], b0[37], b0[38], b0[39], b0[40],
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
            sp_i = modes['prio_pubsub_interp']['p50_us'] / modes['gno_jit_v11_opt']['p50_us']
            sp_n = modes['gno_jit_v11_naive']['p50_us'] / modes['gno_jit_v11_opt']['p50_us']
            print(
                f"{bits}b roots={n:5d} total={total_exec_tasks:5d} "
                f"interp={modes['prio_pubsub_interp']['p50_us']:.2f}us "
                f"naive={modes['gno_jit_v11_naive']['p50_us']:.2f}us "
                f"opt={modes['gno_jit_v11_opt']['p50_us']:.2f}us "
                f"({sp_i:.2f}x interp, {sp_n:.2f}x naive, "
                f"wal {modes['gno_jit_v11_naive']['wal_words_copied']}->{modes['gno_jit_v11_opt']['wal_words_copied']})",
                flush=True,
            )
    finally:
        lib.close()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', action='store_true')
    p.add_argument('--seed', type=int, default=2610)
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
        benches.extend(benchmark_v24(bits, a.seed, a.reps))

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
                + ['p50_us', 'p95_us', 'p99_us', 'throughput_mtasks_s', 'host_syncs', 'heap_ops', 'wal_words_copied', 'ctx_switches', 'leaked_blocks', 'call_ops', 'kv_probes', 'prio_inversions', 'io_committed', 'faults', 'wal_checkpoints']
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
                            m['prio_inversions'], m['io_committed'], m['faults'], m['wal_checkpoints'],
                        ]
                    )


if __name__ == '__main__':
    main()
