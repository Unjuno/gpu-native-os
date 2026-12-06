"""v07: CUDA/OpenCL codegen verification, 32-lane warp atomic coalescing, and multi-scale autotuning (up to 65,536 tasks)."""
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v04'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v06'))

from transactions import reference
from compiler import (
    CompilePlan,
    CompiledLibrary,
    VALID_LAYOUTS,
    VALID_TILES,
    VALID_FUSIONS,
    pack_buffers,
    unpack_result,
)
import importlib.util as _ilu
_v06_spec = _ilu.spec_from_file_location('v06_experiment', str(Path(__file__).resolve().parents[1] / 'v06' / 'experiment.py'))
_v06_mod = _ilu.module_from_spec(_v06_spec)
_v06_spec.loader.exec_module(_v06_mod)
workloads_catalog = _v06_mod.workloads_catalog
gen_tasks = _v06_mod.gen_tasks
all_candidate_plans = _v06_mod.all_candidate_plans
time_compiled_kernel = _v06_mod.time_compiled_kernel
from gpu_codegen import (
    check_gpu_environment,
    emit_cuda_kernel,
    emit_opencl_kernel,
    WarpSimLibrary,
)


def check_suite(bits, seed=1107):
    """Verify CUDA/OpenCL code emission and exact bit-for-bit 32-lane warp-coalescing equivalence."""
    progs = workloads_catalog()
    cuda_kernels_checked = 0
    opencl_kernels_checked = 0

    for pname, code in progs.items():
        for persistent in (False, True):
            cu = emit_cuda_kernel(f'cu_{pname}', code, bits, CompilePlan('soa', 256, 'full', True, True), persistent=persistent)
            assert '__global__ void' in cu and 'acl[' in cu
            if persistent:
                assert 'atomicAdd(work_head, 32u)' in cu
            if pname != 'unseen_tx':
                assert '__match_any_sync' in cu and '__shfl_sync' in cu
            cuda_kernels_checked += 1

        ocl = emit_opencl_kernel(f'cl_{pname}', code, bits, CompilePlan('soa', 256, 'full', False, True))
        assert '__kernel void' in ocl and 'acl[' in ocl
        opencl_kernels_checked += 1

    warp_comparisons = 0
    coalescing_verified = False
    if shutil.which('gcc'):
        plans = [
            CompilePlan('aos', 256, 'full', True, False),
            CompilePlan('soa', 256, 'full', True, True),
            CompilePlan('soa', 256, 'none', True, True),
        ]
        specs = []
        for pname in ('train_xadd', 'unseen_xadd'):
            for idx, pl in enumerate(plans):
                specs.append((f'w_{pname}_{idx}', progs[pname], bits, pl))
        wlib = WarpSimLibrary(specs)
        try:
            for pname in ('train_xadd', 'unseen_xadd'):
                for pat in ('hot', 'mixed', 'disjoint'):
                    mem, rights, tasks = gen_tasks(bits, 131, progs[pname], pat, seed + len(pname))
                    gold = reference(bits, mem, rights, tasks)
                    for idx, pl in enumerate(plans):
                        rb, ob, okb, mb, aclb = pack_buffers(bits, mem, rights, tasks, pl.layout)
                        stats = np.zeros(4, dtype=np.uint64)
                        wlib.run(f'w_{pname}_{idx}', rb, ob, okb, mb, aclb, stats)
                        got = unpack_result(rb, okb, mb, pl.layout)
                        if got != gold:
                            raise AssertionError(f'warp coalescing mismatch: bits={bits} {pname} {pat} {pl}')
                        if pat == 'hot':
                            # Every 32-lane warp on hot address 0 must issue at most 1 global atomic
                            assert int(stats[0]) <= (len(tasks) + 31) // 32
                            coalescing_verified = True
                        warp_comparisons += 1
        finally:
            wlib.close()

    return dict(
        bits=bits,
        cuda_kernels_checked=cuda_kernels_checked,
        opencl_kernels_checked=opencl_kernels_checked,
        warp_comparisons=warp_comparisons,
        coalescing_verified=coalescing_verified,
        gcc_available=bool(shutil.which('gcc')),
    )


def measure_warp_counters(bits, code, seed):
    """Measure exact hardware-independent GPU warp atomic coalescing & register I/O counters at n=16,384."""
    pl_live = CompilePlan('soa', 256, 'full', True, True)
    pl_full = CompilePlan('soa', 256, 'full', True, False)
    wlib = WarpSimLibrary([('w_live', code, bits, pl_live), ('w_full', code, bits, pl_full)])
    rows = []
    try:
        for pat in ('hot', 'mixed', 'disjoint'):
            mem, rights, tasks = gen_tasks(bits, 16384, code, pat, seed + bits)
            gold = reference(bits, mem, rights, tasks)
            rb1, ob1, okb1, mb1, aclb1 = pack_buffers(bits, mem, rights, tasks, 'soa')
            st_live = np.zeros(4, dtype=np.uint64)
            wlib.run('w_live', rb1, ob1, okb1, mb1, aclb1, st_live)
            assert unpack_result(rb1, okb1, mb1, 'soa') == gold

            rb2, ob2, okb2, mb2, aclb2 = pack_buffers(bits, mem, rights, tasks, 'soa')
            st_full = np.zeros(4, dtype=np.uint64)
            wlib.run('w_full', rb2, ob2, okb2, mb2, aclb2, st_full)
            assert unpack_result(rb2, okb2, mb2, 'soa') == gold

            g_atom, n_atom = int(st_live[0]), int(st_live[1])
            io_live, io_full = int(st_live[2]), int(st_full[2])
            rows.append(dict(
                bits=bits,
                pattern=pat,
                n=16384,
                global_atomics=g_atom,
                naive_atomics=n_atom,
                atomic_reduction_x=round(n_atom / g_atom, 2) if g_atom else 0.0,
                reg_bytes_live=io_live,
                reg_bytes_full=io_full,
                reg_io_reduction_pct=round(100.0 * (1.0 - io_live / io_full), 1) if io_full else 0.0,
                faults=int(st_live[3]),
            ))
    finally:
        wlib.close()
    return rows


def run_multiscale_vs_singlescale_search(bits, code, budget, seed):
    """Compare single-scale search (n=4096 only, budget B) vs. multi-scale regime search ({1024, 16384}, total budget B)."""
    pool = all_candidate_plans()
    specs = [(f'p_{i}', code, bits, pl) for i, pl in enumerate(pool)]
    plan_to_kname = {pl: f'p_{i}' for i, pl in enumerate(pool)}

    train_sizes = (1024, 4096, 16384)
    datasets = {}
    for n in train_sizes:
        mem, rights, tasks = gen_tasks(bits, n, code, 'hot', seed + bits + n)
        gold = reference(bits, mem, rights, tasks)
        bufs = {lay: pack_buffers(bits, mem, rights, tasks, lay) for lay in VALID_LAYOUTS}
        datasets[n] = (gold, bufs)

    clib = CompiledLibrary(specs)
    try:
        def search_one_size(n, sub_budget, rng_seed):
            gold, bufs = datasets[n]
            rng = random.Random(rng_seed)
            cache = {}
            seeds = [
                CompilePlan('aos', 256, 'none', False, False),
                CompilePlan('soa', 256, 'full', True, True),
                CompilePlan('soa', 256, 'full', False, True),
            ]
            while len(cache) < sub_budget:
                pl = seeds.pop(0) if seeds else rng.choice([p for p in pool if p not in cache])
                kname = plan_to_kname[pl]
                rb0, ob, okb, mb0, aclb = bufs[pl.layout]
                rb_v, mb_v = rb0.copy(), mb0.copy()
                clib.run(kname, rb_v, ob, okb, mb_v, aclb)
                assert unpack_result(rb_v, okb, mb_v, pl.layout) == gold
                ns = time_compiled_kernel(clib, kname, rb0, ob, okb, mb0, aclb, reps=3, inner=3 if n == 16384 else 8)
                cache[pl] = statistics.median(ns) / 1e3
            finalists = sorted(cache, key=lambda p: cache[p])[:3]
            retimed = {}
            for pl in finalists:
                kname = plan_to_kname[pl]
                rb0, ob, okb, mb0, aclb = bufs[pl.layout]
                ns = time_compiled_kernel(clib, kname, rb0, ob, okb, mb0, aclb, reps=5, inner=3 if n == 16384 else 8)
                retimed[pl] = statistics.median(ns) / 1e3
            win = min(retimed, key=lambda p: retimed[p])
            return win, retimed[win]

        # Single-scale baseline: spends entire budget B at n=4096 (L2-resident)
        single_win, single_us = search_one_size(4096, budget, seed + bits)

        # Multi-scale regime-aware search: splits SAME total budget B into B/2 at n=1024 and B/2 at n=16384
        half_b = max(4, budget // 2)
        small_win, small_us = search_one_size(1024, half_b, seed + bits + 100)
        large_win, large_us = search_one_size(16384, budget - half_b, seed + bits + 200)

        return (
            dict(single=single_win, multi_small=small_win, multi_large=large_win),
            dict(
                single_scale=dict(budget=budget, train_n=4096, train_us=single_us, winner=vars(single_win)),
                multi_scale=dict(
                    total_budget=budget,
                    small_regime=dict(budget=half_b, train_n=1024, train_us=small_us, winner=vars(small_win)),
                    large_regime=dict(budget=budget - half_b, train_n=16384, train_us=large_us, winner=vars(large_win)),
                ),
            ),
        )
    finally:
        clib.close()


def benchmark_multiscale_holdouts(bits, progs, selected, seed, reps):
    """Evaluate controls, single-scale winner, and multi-scale regime dispatcher across n={1024, 4096, 16384, 65536}."""
    base_plans = {
        'c_direct_aos': CompilePlan('aos', 256, 'none', False, False),
        'c_fused_soa': CompilePlan('soa', 256, 'full', False, True),
        'c_scan_soa256': CompilePlan('soa', 256, 'full', True, True),
        'single_scale': selected['single'],
        'multi_small': selected['multi_small'],
        'multi_large': selected['multi_large'],
    }

    specs = []
    for pname in ('unseen_xadd', 'unseen_tx'):
        for mname, pl in base_plans.items():
            specs.append((f'h_{pname}_{mname}', progs[pname], bits, pl))
    clib = CompiledLibrary(specs)

    # Also compile warp-coalesced C11 simulator for unseen_xadd
    wlib = WarpSimLibrary([('w_unseen_xadd', progs['unseen_xadd'], bits, CompilePlan('soa', 256, 'full', True, True))])

    holdouts = [
        ('unseen_xadd', 'hot', 1024),
        ('unseen_xadd', 'hot', 4096),
        ('unseen_xadd', 'hot', 16384),
        ('unseen_xadd', 'hot', 65536),
        ('unseen_tx', 'mixed', 65536),
    ]

    results = []
    try:
        for idx, (pname, pat, n) in enumerate(holdouts):
            code = progs[pname]
            hseed = seed + 30000 + bits * 100 + idx
            mem, rights, tasks = gen_tasks(bits, n, code, pat, hseed)
            # Independent scalar oracle verification (for n=65536 verify on full 65,536 tasks!)
            gold = reference(bits, mem, rights, tasks)
            bufs = {lay: pack_buffers(bits, mem, rights, tasks, lay) for lay in VALID_LAYOUTS}

            # Multi-scale dispatcher chooses multi_small for n <= 4096, multi_large for n > 4096
            multi_key = 'multi_small' if n <= 4096 else 'multi_large'
            eval_modes = {
                'c_direct_aos': ('c_direct_aos', base_plans['c_direct_aos']),
                'c_fused_soa': ('c_fused_soa', base_plans['c_fused_soa']),
                'c_scan_soa256': ('c_scan_soa256', base_plans['c_scan_soa256']),
                'single_scale': ('single_scale', base_plans['single_scale']),
                'multi_scale': (multi_key, base_plans[multi_key]),
            }

            # Verify every mode bit-for-bit against independent scalar reference
            for mname, (kref, pl) in eval_modes.items():
                rb0, ob, okb, mb0, aclb = bufs[pl.layout]
                rb_v, mb_v = rb0.copy(), mb0.copy()
                clib.run(f'h_{pname}_{kref}', rb_v, ob, okb, mb_v, aclb)
                assert unpack_result(rb_v, okb, mb_v, pl.layout) == gold, f'mismatch: {pname} n={n} {mname}'

            if pname == 'unseen_xadd':
                rb0, ob, okb, mb0, aclb = bufs['soa']
                rb_v, mb_v = rb0.copy(), mb0.copy()
                st_v = np.zeros(4, dtype=np.uint64)
                wlib.run('w_unseen_xadd', rb_v, ob, okb, mb_v, aclb, st_v)
                assert unpack_result(rb_v, okb, mb_v, 'soa') == gold, f'warp sim mismatch: {pname} n={n}'

            keys = list(eval_modes.keys()) + (['c_warp_coalesced'] if pname == 'unseen_xadd' else [])
            times = {k: [] for k in keys}
            rng = random.Random(hseed)
            inner = 3 if n == 65536 else (5 if n == 16384 else 15)

            for _ in range(reps):
                rng.shuffle(keys)
                for k in keys:
                    if k == 'c_warp_coalesced':
                        rb0, ob, okb, mb0, aclb = bufs['soa']
                        st_tmp = np.zeros(4, dtype=np.uint64)
                        t_tot = 0
                        for _ in range(inner):
                            rb, mb = rb0.copy(), mb0.copy()
                            t0 = time.perf_counter_ns()
                            wlib.run('w_unseen_xadd', rb, ob, okb, mb, aclb, st_tmp)
                            t_tot += time.perf_counter_ns() - t0
                        times[k].append(t_tot / inner)
                    else:
                        kref, pl = eval_modes[k]
                        rb0, ob, okb, mb0, aclb = bufs[pl.layout]
                        t_tot = 0
                        for _ in range(inner):
                            rb, mb = rb0.copy(), mb0.copy()
                            t0 = time.perf_counter_ns()
                            clib.run(f'h_{pname}_{kref}', rb, ob, okb, mb, aclb)
                            t_tot += time.perf_counter_ns() - t0
                        times[k].append(t_tot / inner)

            modes = {}
            for k, ns in times.items():
                med_us = statistics.median(ns) / 1e3
                modes[k] = dict(
                    samples_ns=[round(x, 1) for x in ns],
                    median_us=med_us,
                    range_us=[min(ns) / 1e3, max(ns) / 1e3],
                    throughput_mtasks_s=(n / med_us) if med_us > 0 else 0.0,
                )
            row = dict(bits=bits, program=pname, pattern=pat, n=n, seed=hseed, all_match=True, modes=modes)
            results.append(row)
            print(f'{bits}b {pname:11s} {pat:5s} n={n:5d}', {k: round(v['median_us'], 2) for k, v in modes.items()}, flush=True)
    finally:
        clib.close()
        wlib.close()
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', action='store_true')
    p.add_argument('--seed', type=int, default=1107)
    p.add_argument('--budget', type=int, default=24)
    p.add_argument('--reps', type=int, default=7)
    p.add_argument('--out', default='results.json')
    p.add_argument('--csv', default=None)
    a = p.parse_args()
    if not __debug__ or a.reps < 3 or not 8 <= a.budget <= 84:
        p.error('assertions required, reps >= 3, budget in 8..84')

    tests = [check_suite(b, a.seed) for b in (32, 64)]
    print(json.dumps(tests), flush=True)
    if a.test:
        return

    out = Path(a.out)
    if out.exists():
        p.error('output exists')

    progs = workloads_catalog()
    gpu_env = check_gpu_environment()
    warp_counters = []
    search_summary = {}
    benches = []

    for bits in (32, 64):
        warp_counters.extend(measure_warp_counters(bits, progs['unseen_xadd'], a.seed))
        selected, rec = run_multiscale_vs_singlescale_search(bits, progs['train_xadd'], a.budget, a.seed)
        search_summary[str(bits)] = rec
        benches.extend(benchmark_multiscale_holdouts(bits, progs, selected, a.seed, a.reps))

    root = Path(__file__).resolve().parent
    gcc_ver = subprocess.check_output(['gcc', '--version'], text=True).splitlines()[0] if shutil.which('gcc') else None
    env = dict(
        cpu=next((x.split(':', 1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')), None) if Path('/proc/cpuinfo').exists() else None,
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        gcc=gcc_ver,
        gpu=gpu_env,
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        clock='unfixed; perf_counter_ns wall time',
        threads={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        source_sha256={
            str(f.relative_to(root.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (
                root / 'gpu_codegen.py',
                root / 'experiment.py',
                root.parent / 'v06' / 'compiler.py',
                root.parent / 'v04' / 'transactions.py',
            )
        },
    )
    report = dict(
        status='PASS',
        environment=env,
        seed=a.seed,
        budget=a.budget,
        reps=a.reps,
        tests=tests,
        warp_counters=warp_counters,
        search=search_summary,
        benchmarks=benches,
    )
    with out.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')

    if a.csv:
        with Path(a.csv).open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['run_seed', 'bits', 'program', 'pattern', 'n', 'mode'] + [f't{i+1}_ns' for i in range(a.reps)] + ['median_us', 'throughput_mtasks_s'])
            for b in benches:
                for mode, m in b['modes'].items():
                    w.writerow([a.seed, b['bits'], b['program'], b['pattern'], b['n'], mode] + m['samples_ns'] + [round(m['median_us'], 3), round(m['throughput_mtasks_s'], 3)])


if __name__ == '__main__':
    main()
