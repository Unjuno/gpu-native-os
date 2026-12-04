"""v06: Formal affine-basis proofs, native C11 layout/fusion/scan benchmarks, and 3-way equal-budget search."""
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v04'))

from transactions import Task, REGS, reference, scan_add
from compiler import (
    CompilePlan,
    CompiledLibrary,
    VALID_LAYOUTS,
    VALID_TILES,
    VALID_FUSIONS,
    VALID_UNROLLS,
    affine_runs_v04,
    verify_affine_basis,
    pack_buffers,
    unpack_result,
)


def ins(op, a, b, c=0):
    return (op, a, b, c)


def make_task(owner, regs, code):
    return Task(owner, tuple(regs) + (0,) * (REGS - len(regs)), tuple(code))


def workloads_catalog():
    """Training and unseen holdout transaction programs."""
    # Training program: deep affine prefix + bitwise + hot XADD + affine suffix
    prog_train_xadd = (
        ins('ADDI', 1, 3),
        ins('MULI', 1, 5),
        ins('ADD', 1, 2),
        ins('ADDI', 2, 11),
        ins('SUB', 3, 1),
        ins('ADD', 1, 3),
        ins('XOR', 1, 4),
        ins('XADD', 0, 1),
        ins('ADDI', 1, 7),
        ins('MULI', 1, 3),
        ins('ADD', 2, 1),
        ins('SUB', 4, 2),
    )
    # Unseen holdout 1: different deeper affine chain + XADD + suffix
    prog_unseen_xadd = (
        ins('MULI', 1, 7),
        ins('ADDI', 1, 13),
        ins('ADD', 2, 1),
        ins('SUB', 1, 3),
        ins('MULI', 2, 3),
        ins('ADD', 1, 2),
        ins('ADDI', 3, 19),
        ins('XOR', 1, 3),
        ins('ANDI', 1, 65535),
        ins('XADD', 0, 1),
        ins('ADDI', 1, 29),
        ins('ADD', 3, 1),
        ins('MULI', 3, 5),
        ins('SUB', 2, 3),
    )
    # Unseen holdout 2: multi-op transactional LOAD + affine + STORE + CAS (cannot use single-XADD scan!)
    prog_unseen_tx = (
        ins('ADDI', 1, 17),
        ins('MULI', 1, 9),
        ins('ADD', 2, 1),
        ins('LOAD', 4, 0),
        ins('ADD', 4, 2),
        ins('ADDI', 4, 5),
        ins('STORE', 0, 4),
        ins('ADDI', 5, 1),
        ins('CAS', 0, 4, 5),
        ins('XOR', 2, 4),
    )
    return dict(
        train_xadd=prog_train_xadd,
        unseen_xadd=prog_unseen_xadd,
        unseen_tx=prog_unseen_tx,
    )


def gen_tasks(bits, n, code, pattern, seed):
    rng = random.Random(seed)
    mask = (1 << bits) - 1
    mem = [rng.randrange(0, 1024) for _ in range(64)]
    rights = [[3] * 64, [3] * 64, [3] * 64, [3] * 48 + [1] * 16]
    tasks = []
    for i in range(n):
        owner = i % 4
        if pattern == 'hot':
            addr = 0
        elif pattern == 'mixed':
            addr = (i % 4) if (i % 2 == 0) else (i % 64)
        else:
            addr = i % 64
        regs = [addr] + [rng.randrange(mask + 1) for _ in range(REGS - 1)]
        tasks.append(make_task(owner, regs, code))
    return mem, rights, tasks


def check_suite(bits, seed=1006):
    """Verify mathematical affine-basis proofs and bit-for-bit C11 vs. Python oracle equivalence."""
    progs = workloads_catalog()
    basis_blocks = 0
    for code in progs.values():
        for s, e in affine_runs_v04(code):
            ok, ce = verify_affine_basis(code[s:e], bits)
            if not ok:
                raise AssertionError(f'affine basis proof failed: {ce}')
            basis_blocks += 1

    # Additional randomized affine basis proofs
    rng = random.Random(seed + bits)
    mask = (1 << bits) - 1
    for _ in range(30):
        ops = []
        for _ in range(rng.randrange(1, 16)):
            op = rng.choice(('SET', 'MOV', 'ADD', 'SUB', 'ADDI', 'MULI'))
            a = rng.randrange(REGS)
            b = rng.choice([rng.randrange(32), mask]) if op in ('SET', 'ADDI', 'MULI') else rng.randrange(REGS)
            ops.append(ins(op, a, b))
        ok, ce = verify_affine_basis(tuple(ops), bits)
        if not ok:
            raise AssertionError(f'random affine basis proof failed: {ce}')
        basis_blocks += 1

    native_comparisons = 0
    if shutil.which('gcc'):
        test_plans = [
            CompilePlan('aos', 64, 'none', False, False),
            CompilePlan('soa', 64, 'none', False, False),
            CompilePlan('aos', 64, 'full', False, True),
            CompilePlan('soa', 64, 'full', False, True),
            CompilePlan('aos', 64, 'full', True, True),
            CompilePlan('soa', 64, 'full', True, True),
            CompilePlan('soa', 32, 'half', True, True),
        ]
        specs = []
        for pname, code in progs.items():
            for idx, pl in enumerate(test_plans):
                specs.append((f'k_{pname}_{idx}', code, bits, pl))
        clib = CompiledLibrary(specs)
        try:
            for pname, code in progs.items():
                for pat in ('hot', 'mixed', 'disjoint'):
                    mem, rights, tasks = gen_tasks(bits, 97, code, pat, seed + len(pname))
                    gold = reference(bits, mem, rights, tasks)
                    for idx, pl in enumerate(test_plans):
                        kname = f'k_{pname}_{idx}'
                        rb, ob, okb, mb, aclb = pack_buffers(bits, mem, rights, tasks, pl.layout)
                        clib.run(kname, rb, ob, okb, mb, aclb)
                        got = unpack_result(rb, okb, mb, pl.layout)
                        if got != gold:
                            raise AssertionError(f'C kernel mismatch: bits={bits} {pname} {pat} {pl}')
                        native_comparisons += 1
        finally:
            clib.close()

    return dict(
        bits=bits,
        affine_basis_blocks_proved=basis_blocks,
        native_comparisons=native_comparisons,
        gcc_available=bool(shutil.which('gcc')),
    )


def all_candidate_plans():
    plans = []
    for layout in VALID_LAYOUTS:
        for tile in VALID_TILES:
            for fusion in VALID_FUSIONS:
                for split_scan in (False, True):
                    for live_io in (False, True):
                        plans.append(CompilePlan(layout, tile, fusion, split_scan, live_io))
    return plans


def mutate_plan(pl, rng):
    field = rng.randrange(5)
    if field == 0:
        return CompilePlan('soa' if pl.layout == 'aos' else 'aos', pl.tile_size, pl.fusion, pl.split_scan, pl.live_io)
    if field == 1:
        return CompilePlan(pl.layout, rng.choice(VALID_TILES), pl.fusion, pl.split_scan, pl.live_io)
    if field == 2:
        return CompilePlan(pl.layout, pl.tile_size, rng.choice(VALID_FUSIONS), pl.split_scan, pl.live_io)
    if field == 3:
        return CompilePlan(pl.layout, pl.tile_size, pl.fusion, not pl.split_scan, pl.live_io)
    return CompilePlan(pl.layout, pl.tile_size, pl.fusion, pl.split_scan, not pl.live_io)


def crossover_plan(a, b, rng):
    return CompilePlan(
        a.layout if rng.random() < 0.5 else b.layout,
        a.tile_size if rng.random() < 0.5 else b.tile_size,
        a.fusion if rng.random() < 0.5 else b.fusion,
        a.split_scan if rng.random() < 0.5 else b.split_scan,
        a.live_io if rng.random() < 0.5 else b.live_io,
    )


def time_compiled_kernel(clib, kname, rb0, ob, okb, mb0, aclb, reps, inner=10):
    """Measure pure kernel execution time (ns per call) with fresh copies of regs/mem."""
    samples = []
    for _ in range(reps):
        t_tot = 0
        for _ in range(inner):
            rb = rb0.copy()
            mb = mb0.copy()
            t0 = time.perf_counter_ns()
            clib.run(kname, rb, ob, okb, mb, aclb)
            t_tot += time.perf_counter_ns() - t0
        samples.append(t_tot / inner)
    return samples


def run_three_way_search(bits, code, budget, seed):
    """Equal-budget search (random vs. evolution+crossover vs. UCB factored surrogate) on training workload."""
    pool = all_candidate_plans()
    specs = [(f'p_{i}', code, bits, pl) for i, pl in enumerate(pool)]
    plan_to_kname = {pl: f'p_{i}' for i, pl in enumerate(pool)}

    mem, rights, tasks = gen_tasks(bits, 4096, code, 'hot', seed + bits)
    gold = reference(bits, mem, rights, tasks)
    bufs = {
        lay: pack_buffers(bits, mem, rights, tasks, lay)
        for lay in VALID_LAYOUTS
    }

    clib = CompiledLibrary(specs)
    try:
        winners = {}
        records = {}
        seed_plans = [
            CompilePlan('aos', 256, 'none', False, False),
            CompilePlan('soa', 256, 'full', True, True),
        ]

        for strategy in ('random', 'evolution', 'ucb_surrogate'):
            rng = random.Random(seed + {'random': 0, 'evolution': 1000, 'ucb_surrogate': 2000}[strategy])
            cache = {}
            queue = list(seed_plans)
            trace = []

            def eval_plan(pl):
                kname = plan_to_kname[pl]
                rb0, ob, okb, mb0, aclb = bufs[pl.layout]
                # Exact verification against independent Python scalar oracle before timing
                rb_v, mb_v = rb0.copy(), mb0.copy()
                clib.run(kname, rb_v, ob, okb, mb_v, aclb)
                assert unpack_result(rb_v, okb, mb_v, pl.layout) == gold, f'search candidate mismatch: {pl}'
                ns = time_compiled_kernel(clib, kname, rb0, ob, okb, mb0, aclb, reps=3, inner=5)
                med_us = statistics.median(ns) / 1e3
                cache[pl] = dict(median_us=med_us, samples_ns=ns)
                trace.append(min(v['median_us'] for v in cache.values()))

            while len(cache) < budget:
                if queue:
                    pl = queue.pop(0)
                elif strategy == 'random':
                    unseen = [p for p in pool if p not in cache]
                    pl = rng.choice(unseen)
                elif strategy == 'evolution':
                    elites = sorted(cache, key=lambda p: cache[p]['median_us'])[:4]
                    pl = None
                    for attempt in range(200):
                        if attempt % 5 == 4:
                            # Diversity restart to avoid v05's local-optimum trap
                            cand = rng.choice(pool)
                        elif len(elites) >= 2 and rng.random() < 0.4:
                            cand = mutate_plan(crossover_plan(rng.choice(elites), rng.choice(elites), rng), rng)
                        else:
                            cand = mutate_plan(rng.choice(elites), rng)
                        if cand not in cache:
                            pl = cand
                            break
                    if pl is None:
                        pl = rng.choice([p for p in pool if p not in cache])
                else:
                    # UCB1 factored surrogate over (layout, tile_size, fusion, split_scan)
                    unseen = [p for p in pool if p not in cache]
                    total_n = len(cache)
                    feat_sum = {}
                    feat_cnt = {}
                    for p, v in cache.items():
                        # Higher reward = faster (negative log us)
                        rew = -math.log(max(v['median_us'], 1e-3))
                        for key in (('L', p.layout), ('T', p.tile_size), ('F', p.fusion), ('S', p.split_scan), ('IO', p.live_io)):
                            feat_sum[key] = feat_sum.get(key, 0.0) + rew
                            feat_cnt[key] = feat_cnt.get(key, 0) + 1
                    best_ucb = -1e18
                    best_p = unseen[0]
                    for cand in unseen:
                        score = 0.0
                        for key in (('L', cand.layout), ('T', cand.tile_size), ('F', cand.fusion), ('S', cand.split_scan), ('IO', cand.live_io)):
                            cnt = feat_cnt.get(key, 0)
                            if cnt == 0:
                                score += 10.0  # explore unseen factor value
                            else:
                                score += (feat_sum[key] / cnt) + 0.35 * math.sqrt(math.log(total_n + 1) / cnt)
                        if score > best_ucb:
                            best_ucb = score
                            best_p = cand
                    pl = best_p
                eval_plan(pl)

            # Retime top 3 finalists (5 reps) to mitigate winner's curse
            finalists = sorted(cache, key=lambda p: cache[p]['median_us'])[:3]
            retimed = {}
            for pl in finalists:
                kname = plan_to_kname[pl]
                rb0, ob, okb, mb0, aclb = bufs[pl.layout]
                ns = time_compiled_kernel(clib, kname, rb0, ob, okb, mb0, aclb, reps=5, inner=5)
                retimed[pl] = statistics.median(ns) / 1e3
            winner = min(retimed, key=lambda p: retimed[p])
            winners[strategy] = winner
            records[strategy] = dict(
                evaluated=len(cache),
                trace_best_us=trace,
                winner=vars(winner),
                winner_train_us=retimed[winner],
            )
        return winners, records
    finally:
        clib.close()


def benchmark_holdouts(bits, progs, winners, seed, reps):
    """Evaluate all controls + search winners on unseen holdout programs up to 16,384 tasks."""
    plans = {
        'c_direct_aos': CompilePlan('aos', 256, 'none', False, False),
        'c_direct_soa': CompilePlan('soa', 256, 'none', False, False),
        'c_fused_aos': CompilePlan('aos', 256, 'full', False, True),
        'c_fused_soa': CompilePlan('soa', 256, 'full', False, True),
        'c_scan_soa256': CompilePlan('soa', 256, 'full', True, True),
        'search_random': winners['random'],
        'search_evolution': winners['evolution'],
        'search_ucb': winners['ucb_surrogate'],
    }

    holdout_cases = [
        ('unseen_xadd', 'hot', 1024),
        ('unseen_xadd', 'hot', 16384),
        ('unseen_xadd', 'disjoint', 16384),
        ('unseen_tx', 'mixed', 16384),
    ]

    specs = []
    for pname in ('unseen_xadd', 'unseen_tx'):
        for mname, pl in plans.items():
            specs.append((f'h_{pname}_{mname}', progs[pname], bits, pl))
    clib = CompiledLibrary(specs)

    results = []
    try:
        for idx, (pname, pat, n) in enumerate(holdout_cases):
            code = progs[pname]
            hseed = seed + 20000 + bits * 100 + idx
            mem, rights, tasks = gen_tasks(bits, n, code, pat, hseed)
            gold = reference(bits, mem, rights, tasks)

            bufs = {lay: pack_buffers(bits, mem, rights, tasks, lay) for lay in VALID_LAYOUTS}
            # Verify every compiled kernel bit-for-bit against independent Python oracle
            for mname, pl in plans.items():
                rb0, ob, okb, mb0, aclb = bufs[pl.layout]
                rb_v, mb_v = rb0.copy(), mb0.copy()
                clib.run(f'h_{pname}_{mname}', rb_v, ob, okb, mb_v, aclb)
                assert unpack_result(rb_v, okb, mb_v, pl.layout) == gold, f'holdout mismatch: {pname} {mname}'

            # Interleaved timing across all C modes + Python baselines (for n=1024)
            c_names = list(plans.keys())
            times = {k: [] for k in c_names}
            py_names = ['py_serial', 'py_scan'] if (n == 1024 and pname == 'unseen_xadd') else (['py_serial'] if n == 1024 else [])
            for k in py_names:
                times[k] = []

            all_keys = c_names + py_names
            rng = random.Random(hseed)
            inner = 5 if n == 16384 else 20

            for _ in range(reps):
                rng.shuffle(all_keys)
                for k in all_keys:
                    if k == 'py_serial':
                        t0 = time.perf_counter_ns()
                        reference(bits, mem, rights, tasks)
                        times[k].append(time.perf_counter_ns() - t0)
                    elif k == 'py_scan':
                        t0 = time.perf_counter_ns()
                        scan_add(bits, mem, rights, tasks, batch=n, mode='fused')
                        times[k].append(time.perf_counter_ns() - t0)
                    else:
                        pl = plans[k]
                        rb0, ob, okb, mb0, aclb = bufs[pl.layout]
                        t_tot = 0
                        for _ in range(inner):
                            rb = rb0.copy()
                            mb = mb0.copy()
                            t0 = time.perf_counter_ns()
                            clib.run(f'h_{pname}_{k}', rb, ob, okb, mb, aclb)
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
                    plan=vars(plans[k]) if k in plans else None,
                )
            row = dict(bits=bits, program=pname, pattern=pat, n=n, seed=hseed, all_match=True, modes=modes)
            results.append(row)
            print(
                f'{bits}b {pname:11s} {pat:8s} n={n:5d}',
                {k: round(v['median_us'], 2) for k, v in modes.items()},
                flush=True,
            )
    finally:
        clib.close()
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', action='store_true')
    p.add_argument('--seed', type=int, default=1006)
    p.add_argument('--budget', type=int, default=24)
    p.add_argument('--reps', type=int, default=7)
    p.add_argument('--out', default='results.json')
    p.add_argument('--csv', default=None)
    a = p.parse_args()
    if not __debug__ or a.reps < 3 or not 4 <= a.budget <= 84:
        p.error('assertions required, reps >= 3, budget in 4..84')

    tests = [check_suite(b, a.seed) for b in (32, 64)]
    print(json.dumps(tests), flush=True)
    if a.test:
        return

    out = Path(a.out)
    if out.exists():
        p.error('output exists')

    progs = workloads_catalog()
    search_summary = {}
    benches = []
    for bits in (32, 64):
        winners, records = run_three_way_search(bits, progs['train_xadd'], a.budget, a.seed)
        search_summary[str(bits)] = records
        benches.extend(benchmark_holdouts(bits, progs, winners, a.seed, a.reps))

    root = Path(__file__).resolve().parent
    gcc_ver = subprocess.check_output(['gcc', '--version'], text=True).splitlines()[0] if shutil.which('gcc') else None
    env = dict(
        cpu=next((x.split(':', 1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')), None) if Path('/proc/cpuinfo').exists() else None,
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        gcc=gcc_ver,
        gcc_flags=['-O3', '-march=native', '-fPIC', '-shared', '-std=c11'],
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        clock='unfixed; perf_counter_ns wall time',
        threads={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        source_sha256={
            str(f.relative_to(root.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (
                root / 'compiler.py',
                root / 'experiment.py',
                root.parent / 'v04' / 'transactions.py',
                root.parent / 'v03' / 'machine.py',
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
