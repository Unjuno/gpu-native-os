"""v1.1: Verification, P50/P95/P99 latency & WAL bandwidth benchmarks, and equal-budget policy autotuning."""
import argparse
import csv
import hashlib
import json
import math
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

import importlib.util

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v06'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v07'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gpu_codegen import check_gpu_environment
_v10_exp_spec = importlib.util.spec_from_file_location('v10_experiment', str(Path(__file__).resolve().parents[1] / 'v10' / 'experiment.py'))
_v10_exp = importlib.util.module_from_spec(_v10_exp_spec)
_v10_exp_spec.loader.exec_module(_v10_exp)
gen_os_workload = _v10_exp.gen_os_workload
_v11_rt_spec = importlib.util.spec_from_file_location('v11_runtime', str(Path(__file__).resolve().parent / 'runtime.py'))
_v11_rt = importlib.util.module_from_spec(_v11_rt_spec)
_v11_rt_spec.loader.exec_module(_v11_rt)
HostlessPolicy = _v11_rt.HostlessPolicy
V11Library = _v11_rt.V11Library
pack_v11_buffers = _v11_rt.pack_v11_buffers
emit_hostless_os_v2_cuda = _v11_rt.emit_hostless_os_v2_cuda
os_reference = _v11_rt.os_reference
build_os_apps = _v11_rt.build_os_apps
from compiler import verify_affine_basis


def percentile(sorted_vals, pct):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def check_suite(bits, seed=1310):
    apps = build_os_apps()
    for name, ops in apps.items():
        ok, ce = verify_affine_basis(ops, bits)
        if not ok:
            raise AssertionError(f'v11 basis proof failed on {name}: {ce}')

    cu_src = emit_hostless_os_v2_cuda(bits)
    assert '__global__ void gpu_native_os_v11' in cu_src
    assert '__match_any_sync' in cu_src
    assert 'atomicExch(&mem[(size_t)addr], next_val)' in cu_src
    assert 'atomicOr(dirty_bitmap' in cu_src

    comparisons = 0
    crash_checks = 0
    if shutil.which('gcc'):
        variants = {
            'cpu_centric': ('cpu_centric', HostlessPolicy(32, 'none', 'full', False, 4)),
            'minimal_cpu': ('minimal_cpu', HostlessPolicy(32, 'none', 'full', False, 4)),
            'hostless_v1': ('hostless_v1', HostlessPolicy(32, 'xadd_only', 'full', False, 4)),
            'hostless_v2': ('hostless_v2', HostlessPolicy(32, 'xadd_and_cas', 'dirty_bitmap', True, 4)),
            'hostless_v2_nobucket': ('hostless_v2', HostlessPolicy(32, 'xadd_and_cas', 'dirty_bitmap', False, 4)),
        }
        lib = V11Library(bits, variants)
        try:
            for n in (37, 256):
                mem, rights, tasks = gen_os_workload(bits, n, seed + n + bits)
                gold = os_reference(bits, mem, rights, tasks, checkpoint_waves=4, wave_size=32)
                for crash_w in (0, 3, 6):
                    for vname in variants:
                        layout = 'aos' if vname == 'cpu_centric' else 'soa'
                        bufs = pack_v11_buffers(bits, mem, rights, tasks, layout)
                        lib.run(vname, bufs, crash_after_wave=crash_w)
                        io_len = int(bufs[-1][0])
                        got_io = tuple((int(bufs[8][k]), int(bufs[9][k])) for k in range(io_len))
                        got_mem = tuple(map(int, bufs[5].tolist()))
                        got_nv = tuple(map(int, bufs[6].tolist()))
                        assert got_mem == gold['mem'], f'mem mismatch: {bits}b {vname} crash={crash_w}'
                        assert got_nv == gold['nv_mem'], f'nv_mem mismatch: {bits}b {vname} crash={crash_w}'
                        assert got_io == gold['io_ring'], f'io_ring mismatch: {bits}b {vname} crash={crash_w}'
                        assert int(bufs[-1][1]) == gold['spawned_children']
                        assert int(bufs[-1][2]) == gold['faults']
                        comparisons += 1
                        if crash_w > 0:
                            crash_checks += 1
        finally:
            lib.close()

    return dict(
        bits=bits,
        affine_blocks_proved=len(apps),
        cuda_v11_checked=True,
        arch_comparisons=comparisons,
        crash_recovery_checks=crash_checks,
        gcc_available=bool(shutil.which('gcc')),
    )


def benchmark_architectures(bits, seed, reps):
    variants = {
        'cpu_centric': ('cpu_centric', HostlessPolicy(32, 'none', 'full', False, 4)),
        'minimal_cpu': ('minimal_cpu', HostlessPolicy(32, 'none', 'full', False, 4)),
        'hostless_v1': ('hostless_v1', HostlessPolicy(32, 'xadd_only', 'full', False, 4)),
        'hostless_v2': ('hostless_v2', HostlessPolicy(32, 'xadd_and_cas', 'dirty_bitmap', True, 4)),
    }
    lib = V11Library(bits, variants)
    rows = []
    try:
        for idx, n in enumerate((1024, 16384, 65536)):
            hseed = seed + 50000 + bits * 100 + idx
            mem, rights, tasks = gen_os_workload(bits, n, hseed)
            gold = os_reference(bits, mem, rights, tasks, checkpoint_waves=4, wave_size=32)
            arch_stats = {}
            base_bufs = {}
            for arch in variants:
                layout = 'aos' if arch == 'cpu_centric' else 'soa'
                b0 = pack_v11_buffers(bits, mem, rights, tasks, layout)
                base_bufs[arch] = b0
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
                    wal_words_copied=int(st[7]),
                )

            archs = list(variants.keys())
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
            for arch in variants:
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
            print(
                f'{bits}b roots={n:5d} total={total_exec_tasks:5d}',
                {k: f"{round(v['p50_us'],2)}us (atom={v['global_atomics']}, wal_w={v['wal_words_copied']})" for k, v in modes.items()},
                flush=True,
            )
    finally:
        lib.close()
    return rows


def search_hostless_policies(bits, seed, budget=12):
    space = [
        HostlessPolicy(ws, cm, wm, uf, 4)
        for ws in (16, 32, 64)
        for cm in ('none', 'xadd_only', 'xadd_and_cas')
        for wm in ('full', 'dirty_bitmap')
        for uf in (False, True)
        if not (cm == 'none' and uf)
    ]
    variants = {f'p{i}': ('hostless_v2', pol) for i, pol in enumerate(space)}
    lib = V11Library(bits, variants)
    try:
        t_mem, t_rights, t_tasks = gen_os_workload(bits, 16384, seed + 70000 + bits)
        h_mem, h_rights, h_tasks = gen_os_workload(bits, 16384, seed + 80000 + bits)
        h_gold = os_reference(bits, h_mem, h_rights, h_tasks, checkpoint_waves=4, wave_size=32)

        t_buf0 = pack_v11_buffers(bits, t_mem, t_rights, t_tasks, 'soa')
        h_buf0 = pack_v11_buffers(bits, h_mem, h_rights, h_tasks, 'soa')

        cache = {}

        def eval_idx(idx):
            if idx in cache:
                return cache[idx]
            name = f'p{idx}'
            ns = []
            for _ in range(5):
                bv = (
                    t_buf0[0], t_buf0[1], t_buf0[2], t_buf0[3], t_buf0[4],
                    t_buf0[5].copy(), t_buf0[6], t_buf0[7],
                    t_buf0[8], t_buf0[9], t_buf0[10], t_buf0[11], t_buf0[12], t_buf0[13],
                )
                t0 = time.perf_counter_ns()
                lib.run(name, bv, crash_after_wave=0)
                ns.append(time.perf_counter_ns() - t0)
            us = statistics.median(ns) / 1e3
            st = bv[-1]
            score = us + 0.002 * int(st[4]) + 0.001 * int(st[7])
            cache[idx] = dict(idx=idx, policy=space[idx].key(), train_us=us, atomics=int(st[4]), wal_words=int(st[7]), score=score)
            return cache[idx]

        rng_r = random.Random(seed + 1)
        r_picks = rng_r.sample(range(len(space)), budget)
        r_best = min((eval_idx(i) for i in r_picks), key=lambda x: x['score'])

        rng_e = random.Random(seed + 2)
        pop = rng_e.sample(range(len(space)), 4)
        e_seen = list(pop)
        for _ in range(2):
            pop_eval = sorted((eval_idx(i) for i in pop), key=lambda x: x['score'])
            parents = [x['idx'] for x in pop_eval[:2]]
            children = []
            for _ in range(4):
                p = space[rng_e.choice(parents)]
                cand = HostlessPolicy(
                    rng_e.choice((16, 32, 64)) if rng_e.random() < 0.35 else p.wave_size,
                    rng_e.choice(('none', 'xadd_only', 'xadd_and_cas')) if rng_e.random() < 0.4 else p.coalesce_mode,
                    rng_e.choice(('full', 'dirty_bitmap')) if rng_e.random() < 0.4 else p.wal_mode,
                    (not p.uniform_fastpath) if rng_e.random() < 0.35 else p.uniform_fastpath,
                    4,
                )
                if cand.coalesce_mode == 'none':
                    cand = HostlessPolicy(cand.wave_size, 'none', cand.wal_mode, False, 4)
                c_idx = space.index(cand)
                if c_idx in e_seen:
                    rem = [k for k in range(len(space)) if k not in e_seen]
                    c_idx = rng_e.choice(rem) if rem else c_idx
                e_seen.append(c_idx)
                children.append(c_idx)
            pop = parents + children[:2]
        e_best = min((eval_idx(i) for i in e_seen[:budget]), key=lambda x: x['score'])

        rng_u = random.Random(seed + 3)

        def feat(pol):
            return np.array([
                1.0,
                1.0 if pol.wave_size == 32 else 0.0,
                1.0 if pol.wave_size == 64 else 0.0,
                1.0 if pol.coalesce_mode == 'xadd_only' else 0.0,
                1.0 if pol.coalesce_mode == 'xadd_and_cas' else 0.0,
                1.0 if pol.wal_mode == 'dirty_bitmap' else 0.0,
                1.0 if pol.uniform_fastpath else 0.0,
            ])

        X_all = np.array([feat(p) for p in space])
        u_seen = rng_u.sample(range(len(space)), 4)
        for step in range(budget - 4):
            X = X_all[u_seen]
            y = np.array([eval_idx(i)['score'] for i in u_seen])
            A = X.T @ X + 0.5 * np.eye(X.shape[1])
            w = np.linalg.solve(A, X.T @ y)
            A_inv = np.linalg.inv(A)
            rem = [i for i in range(len(space)) if i not in u_seen]
            best_i, best_lcb = None, float('inf')
            for i in rem:
                xi = X_all[i]
                mu = float(xi @ w)
                sig = math.sqrt(max(1e-9, float(xi @ A_inv @ xi)))
                lcb = mu - 1.25 * sig
                if lcb < best_lcb:
                    best_lcb, best_i = lcb, i
            u_seen.append(best_i)
        u_best = min((eval_idx(i) for i in u_seen), key=lambda x: x['score'])

        out = {}
        for mname, best in (('random', r_best), ('evolution', e_best), ('ucb_surrogate', u_best)):
            bv = tuple(arr.copy() for arr in h_buf0)
            lib.run(f"p{best['idx']}", bv, crash_after_wave=0)
            io_len = int(bv[-1][0])
            got_io = tuple((int(bv[8][k]), int(bv[9][k])) for k in range(io_len))
            assert tuple(map(int, bv[5].tolist())) == h_gold['mem']
            assert tuple(map(int, bv[6].tolist())) == h_gold['nv_mem']
            assert got_io == h_gold['io_ring']
            ns = []
            for _ in range(7):
                bv2 = (
                    h_buf0[0], h_buf0[1], h_buf0[2], h_buf0[3], h_buf0[4],
                    h_buf0[5].copy(), h_buf0[6], h_buf0[7],
                    h_buf0[8], h_buf0[9], h_buf0[10], h_buf0[11], h_buf0[12], h_buf0[13],
                )
                t0 = time.perf_counter_ns()
                lib.run(f"p{best['idx']}", bv2, crash_after_wave=0)
                ns.append(time.perf_counter_ns() - t0)
            out[mname] = dict(
                policy=list(best['policy']),
                train_score=round(best['score'], 3),
                heldout_p50_us=round(statistics.median(ns) / 1e3, 3),
                heldout_atomics=int(bv[-1][4]),
                heldout_wal_words=int(bv[-1][7]),
                heldout_exact_match=True,
            )
        return dict(bits=bits, space_size=len(space), budget=budget, methods=out)
    finally:
        lib.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', action='store_true')
    p.add_argument('--seed', type=int, default=1310)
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
    searches = []
    for bits in (32, 64):
        benches.extend(benchmark_architectures(bits, a.seed, a.reps))
        searches.append(search_hostless_policies(bits, a.seed, budget=12))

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
                root.parent / 'v10' / 'runtime.py',
            )
        },
    )
    report = dict(status='PASS', environment=env, seed=a.seed, reps=a.reps, tests=tests, benchmarks=benches, search=searches)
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
