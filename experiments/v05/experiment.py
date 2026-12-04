"""v05: Differential verification, equal-budget policy search, and mixed-load latency/fairness benchmarks."""
import argparse
import csv
import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v04'))

from transactions import Task, REGS, reference
from scheduler import (
    ScheduledTask,
    Policy,
    run_stream,
    verify_against_reference,
    VALID_AFFINE,
    VALID_FALLBACK,
)


def ins(op, a, b, c=0):
    return (op, a, b, c)


def make_task(owner, regs, code):
    return Task(owner, tuple(regs) + (0,) * (REGS - len(regs)), tuple(code))


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def jain_fairness(owner_waits):
    means = [sum(v) / len(v) + 1.0 for v in owner_waits.values() if v]
    if not means:
        return 1.0
    num = sum(means) ** 2
    den = len(means) * sum(x * x for x in means)
    return num / den if den else 1.0


def build_workload(bits, n, regime, seed):
    """Build deterministic heterogeneous arrival-time workloads with urgent interrupts."""
    rng = random.Random(seed)
    mask = (1 << bits) - 1
    mem = [rng.randrange(0, 1024) for _ in range(64)]
    # 4 owners with distinct ACLs; owner 3 has read-only on upper half to induce realistic faults
    rights = [
        [3] * 64,
        [3] * 64,
        [3] * 64,
        [3] * 48 + [1] * 16,
    ]

    code_xadd = (
        ins('ADDI', 1, 3),
        ins('MULI', 1, 5),
        ins('ADD', 1, 2),
        ins('XOR', 1, 3),
        ins('XADD', 0, 1),
        ins('ADDI', 1, 7),
        ins('ADD', 2, 1),
    )
    code_rw = (
        ins('ADDI', 1, 11),
        ins('MULI', 1, 3),
        ins('LOAD', 2, 0),
        ins('ADD', 2, 1),
        ins('STORE', 0, 2),
    )
    code_cas = (
        ins('LOAD', 2, 0),
        ins('ADDI', 3, 1),
        ins('ADD', 3, 2),
        ins('CAS', 0, 2, 3),
    )
    code_computed = (
        ins('ADDI', 0, 1),
        ins('ANDI', 0, 63),
        ins('LOAD', 2, 0),
        ins('ADDI', 2, 5),
        ins('STORE', 0, 2),
    )
    code_urgent = (
        ins('LOAD', 2, 0),
        ins('ADDI', 2, 1),
        ins('STORE', 0, 2),
    )

    stream = []
    arrival = 0
    for i in range(n):
        # Bursty arrivals: every 64 tasks advance arrival tick by 1
        if i > 0 and i % 64 == 0:
            arrival += 1
        owner = i % 4
        # Inject ~3% urgent/interrupt tasks
        is_urgent = (i % 37 == 19)
        if is_urgent:
            addr = (i % 8)
            t = make_task(0, [addr, rng.randrange(mask + 1)], code_urgent)
            stream.append(ScheduledTask(i, arrival, 1, t))
            continue

        if regime == 'mixed_burst':
            phase = (i // 128) % 4
            if phase == 0:  # hot XADD burst
                t = make_task(owner, [0, rng.randrange(mask + 1), rng.randrange(mask + 1), rng.randrange(mask + 1)], code_xadd)
            elif phase == 1:  # disjoint LOAD/STORE burst
                t = make_task(owner, [i % 64, rng.randrange(mask + 1)], code_rw)
            elif phase == 2:  # mixed CAS + contended XADD
                if i % 8 == 0:
                    t = make_task(owner, [i % 4, rng.randrange(mask + 1)], code_cas)
                else:
                    t = make_task(owner, [i % 4, rng.randrange(mask + 1), rng.randrange(mask + 1), rng.randrange(mask + 1)], code_xadd)
            else:  # disjoint XADD burst
                t = make_task(owner, [i % 64, rng.randrange(mask + 1), rng.randrange(mask + 1), rng.randrange(mask + 1)], code_xadd)
        elif regime == 'contended_heavy':
            phase = (i // 64) % 3
            if phase == 0:
                t = make_task(owner, [i % 2, rng.randrange(mask + 1), rng.randrange(mask + 1), rng.randrange(mask + 1)], code_xadd)
            elif phase == 1:
                t = make_task(owner, [i % 4, rng.randrange(mask + 1)], code_cas)
            else:
                t = make_task(owner, [i % 16, rng.randrange(mask + 1)], code_computed)
        elif regime == 'disjoint_burst':
            phase = (i // 128) % 2
            if phase == 0:
                t = make_task(owner, [i % 64, rng.randrange(mask + 1)], code_rw)
            else:
                t = make_task(owner, [i % 64, rng.randrange(mask + 1), rng.randrange(mask + 1), rng.randrange(mask + 1)], code_xadd)
        else:
            raise ValueError(regime)

        stream.append(ScheduledTask(i, arrival, 0, t))
    return mem, rights, stream


def check_suite(bits, seed=905):
    """Differential, starvation, interrupt-response, rollback, and negative-control checks."""
    rng = random.Random(seed + bits)
    mask = (1 << bits) - 1
    cases = comparisons = total_tasks = total_replays = total_aborts = 0

    policies = [
        Policy(backend='serial', batch_cap=1, adaptive_batch=False, urgent_preempt=False),
        Policy(backend='optimistic', batch_cap=8, affine_mode='direct', adaptive_batch=False, urgent_preempt=False),
        Policy(backend='optimistic', batch_cap=16, affine_mode='fused', adaptive_batch=True, urgent_preempt=False),
        Policy(backend='dependency', batch_cap=16, affine_mode='fused', adaptive_batch=False, urgent_preempt=False),
        Policy(backend='scan', batch_cap=16, affine_mode='fused', adaptive_batch=False, urgent_preempt=False),
        Policy(backend='hybrid', batch_cap=32, serial_cutoff=4, scan_min_len=4, contention_thresh=0.5, high_contention_fallback='serial', adaptive_batch=True, urgent_preempt=False),
        Policy(backend='hybrid', batch_cap=16, serial_cutoff=4, scan_min_len=4, contention_thresh=0.5, high_contention_fallback='dependency', adaptive_batch=True, urgent_preempt=True, max_age=2),
    ]

    def verify_case(mem, rights, stream, injected_aborts=()):
        nonlocal cases, comparisons, total_tasks, total_replays, total_aborts
        fifo_gold = reference(bits, mem, rights, [s.task for s in stream])
        for pol in policies:
            res, order, st = run_stream(bits, mem, rights, stream, pol, abort=injected_aborts)
            ok, err = verify_against_reference(bits, mem, rights, stream, res, order)
            if not ok:
                raise AssertionError(f'bits={bits} pol={pol} err={err}')
            if not pol.urgent_preempt:
                assert order == tuple(range(len(stream))), 'FIFO order violated'
                assert res == fifo_gold, 'FIFO result mismatch'
            else:
                # Starvation bound: no task waits more than max_age + total_waves_cap
                if st['wait_waves']:
                    # With max_age, a normal task at queue head cannot be bypassed indefinitely
                    assert max(st['wait_waves']) <= len(stream) + pol.max_age
            comparisons += 1
            total_replays += st['replays']
            total_aborts += st['aborts']
        cases += 1
        total_tasks += len(stream)

    # 1. Empty stream
    verify_case([0, 0], [[3, 3]], [])

    # 2. All three workload regimes (medium size) with and without aborts
    for regime in ('mixed_burst', 'contended_heavy', 'disjoint_burst'):
        mem, rights, stream = build_workload(bits, 96, regime, seed)
        verify_case(mem, rights, stream)
        aborts = tuple(i for i in range(0, len(stream), 13))
        verify_case(mem, rights, stream, injected_aborts=aborts)

    # 3. Randomized heterogeneous streams with mixed faults, ACLs, CAS, XADD, computed addresses
    for _ in range(40):
        mem = [rng.randrange(0, 16) for _ in range(8)]
        rights = [[rng.randrange(4) for _ in mem] for _ in range(3)]
        n_tasks = rng.randrange(1, 28)
        stream = []
        arr = 0
        for tid in range(n_tasks):
            if rng.random() < 0.3:
                arr += 1
            code = []
            for _ in range(rng.randrange(1, 10)):
                op = rng.choice(('SET', 'MOV', 'ADD', 'SUB', 'ADDI', 'MULI', 'ANDI', 'XOR', 'LOAD', 'STORE', 'XADD', 'CAS'))
                a = rng.randrange(REGS)
                b = rng.choice([rng.randrange(16), mask]) if op in ('SET', 'ADDI', 'MULI', 'ANDI') else rng.randrange(REGS)
                code.append(ins(op, a, b, rng.randrange(REGS) if op == 'CAS' else 0))
            t = make_task(rng.randrange(3), [rng.choice([rng.randrange(10), mask]) for _ in range(REGS)], code)
            stream.append(ScheduledTask(tid, arr, 1 if rng.random() < 0.15 else 0, t))
        aborts = tuple(tid for tid in range(n_tasks) if tid % 9 == 0)
        verify_case(mem, rights, stream, injected_aborts=aborts)

    # 4. Starvation-bound explicit check: continuous urgent stream must not starve normal task 0
    mem = [0] * 4
    rights = [[3] * 4]
    code_inc = (ins('XADD', 0, 1),)
    starve_stream = [ScheduledTask(0, 0, 0, make_task(0, [0, 1], code_inc))] + [
        ScheduledTask(i, 0, 1, make_task(0, [1, 1], code_inc)) for i in range(1, 12)
    ]
    pol_starve = Policy(backend='hybrid', batch_cap=2, urgent_preempt=True, max_age=2)
    res, order, st = run_stream(bits, mem, rights, starve_stream, pol_starve)
    ok, err = verify_against_reference(bits, mem, rights, starve_stream, res, order)
    assert ok, err
    assert st['wait_waves'][0] <= pol_starve.max_age, f"starvation violated: wait={st['wait_waves'][0]}"
    assert st['urgent_wait_waves'][0] == 0, 'first urgent task must dispatch immediately'

    # 5. Negative controls: malformed streams and policies must be rejected
    bad_count = 0
    bad_streams = [
        [ScheduledTask(1, 0, 0, make_task(0, [0], [ins('LOAD', 0, 0)]))],  # non-zero start tid
        [ScheduledTask(0, 2, 0, make_task(0, [0], [ins('LOAD', 0, 0)])), ScheduledTask(1, 1, 0, make_task(0, [0], [ins('LOAD', 0, 0)]))],  # non-monotonic arrival
        [ScheduledTask(0, 0, 2, make_task(0, [0], [ins('LOAD', 0, 0)]))],  # invalid priority
    ]
    for bs in bad_streams:
        try:
            run_stream(bits, [0], [[3]], bs, policies[0])
        except ValueError:
            bad_count += 1
        else:
            raise AssertionError('invalid stream accepted')

    return dict(
        bits=bits,
        cases=cases,
        tasks=total_tasks,
        comparisons=comparisons,
        replays=total_replays,
        aborts=total_aborts,
        invalid_streams_rejected=bad_count,
        starvation_bound_verified=True,
    )


# --- Equal-Budget Policy Search (Random vs. Elitist Evolution) ---

BATCH_CAPS = (8, 16, 32, 64, 128, 256)
SERIAL_CUTOFFS = (0, 2, 4, 8, 16, 32)
SCAN_MINS = (2, 4, 8, 16, 32)
CONTENTION_THRESHS = (0.25, 0.5, 0.75, 0.9)


def random_policy(rng):
    return Policy(
        backend='hybrid',
        batch_cap=rng.choice(BATCH_CAPS),
        serial_cutoff=rng.choice(SERIAL_CUTOFFS),
        scan_min_len=rng.choice(SCAN_MINS),
        contention_thresh=rng.choice(CONTENTION_THRESHS),
        affine_mode=rng.choice(VALID_AFFINE),
        high_contention_fallback=rng.choice(VALID_FALLBACK),
        adaptive_batch=rng.choice((False, True)),
        urgent_preempt=False,  # keep FIFO order for exact apples-to-apples throughput/latency comparison
        max_age=4,
    )


def mutate_policy(pol, rng):
    field = rng.randrange(7)
    kwargs = dict(
        backend='hybrid',
        batch_cap=pol.batch_cap,
        serial_cutoff=pol.serial_cutoff,
        scan_min_len=pol.scan_min_len,
        contention_thresh=pol.contention_thresh,
        affine_mode=pol.affine_mode,
        high_contention_fallback=pol.high_contention_fallback,
        adaptive_batch=pol.adaptive_batch,
        urgent_preempt=False,
        max_age=4,
    )
    if field == 0:
        kwargs['batch_cap'] = rng.choice(BATCH_CAPS)
    elif field == 1:
        kwargs['serial_cutoff'] = rng.choice(SERIAL_CUTOFFS)
    elif field == 2:
        kwargs['scan_min_len'] = rng.choice(SCAN_MINS)
    elif field == 3:
        kwargs['contention_thresh'] = rng.choice(CONTENTION_THRESHS)
    elif field == 4:
        kwargs['affine_mode'] = 'direct' if pol.affine_mode == 'fused' else 'fused'
    elif field == 5:
        kwargs['high_contention_fallback'] = rng.choice(VALID_FALLBACK)
    else:
        kwargs['adaptive_batch'] = not pol.adaptive_batch
    return Policy(**kwargs)


def time_policy(bits, mem, rights, stream, pol, reps):
    samples = []
    last_st = None
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        res, order, st = run_stream(bits, mem, rights, stream, pol)
        samples.append(time.perf_counter_ns() - t0)
        last_st = st
    return samples, last_st


def run_search(bits, train_data, budget, seed):
    mem, rights, stream = train_data
    gold = reference(bits, mem, rights, [s.task for s in stream])
    seed_policies = [
        Policy(backend='hybrid', batch_cap=64, serial_cutoff=8, scan_min_len=8, contention_thresh=0.5, affine_mode='fused', high_contention_fallback='serial', adaptive_batch=True, urgent_preempt=False),
        Policy(backend='hybrid', batch_cap=32, serial_cutoff=4, scan_min_len=8, contention_thresh=0.5, affine_mode='fused', high_contention_fallback='dependency', adaptive_batch=False, urgent_preempt=False),
    ]

    winners = {}
    records = {}

    for strategy in ('random', 'evolution'):
        rng = random.Random(seed + (1000 if strategy == 'evolution' else 0))
        cache = {}
        queue = list(seed_policies)
        trace = []

        while len(cache) < budget:
            if queue:
                pol = queue.pop(0)
            else:
                for attempt in range(500):
                    if strategy == 'random' or attempt >= 100:
                        pol = random_policy(rng)
                    else:
                        elites = sorted(cache, key=lambda p: cache[p]['median_ms'])[:4]
                        pol = mutate_policy(rng.choice(elites), rng)
                    if pol not in cache:
                        break
                else:
                    break
            res, order, st = run_stream(bits, mem, rights, stream, pol)
            assert order == tuple(range(len(stream))) and res == gold, f'search candidate failed reference: {pol}'
            samples, _ = time_policy(bits, mem, rights, stream, pol, reps=3)
            cache[pol] = dict(
                median_ms=statistics.median(samples) / 1e6,
                samples_ns=samples,
                replays=st['replays'],
                batches=st['batches'],
            )
            trace.append(min(v['median_ms'] for v in cache.values()))

        # Retime top 3 finalists on training set (5 reps) to reduce winner's curse
        finalists = sorted(cache, key=lambda p: cache[p]['median_ms'])[:3]
        retimed = {}
        for pol in finalists:
            samples, st = time_policy(bits, mem, rights, stream, pol, reps=5)
            retimed[pol] = dict(
                median_ms=statistics.median(samples) / 1e6,
                samples_ns=samples,
                replays=st['replays'],
                batches=st['batches'],
            )
        winner = min(retimed, key=lambda p: retimed[p]['median_ms'])
        winners[strategy] = winner
        records[strategy] = dict(
            evaluated=len(cache),
            trace_best_ms=trace,
            winner=vars(winner),
            winner_train_ms=retimed[winner]['median_ms'],
        )

    return winners, records


def benchmark_holdout(bits, n, regime, seed, reps, policies):
    mem, rights, stream = build_workload(bits, n, regime, seed)
    # Verify every policy bit-for-bit against independent scalar reference before timing
    verified_stats = {}
    for name, pol in policies.items():
        res, order, st = run_stream(bits, mem, rights, stream, pol)
        ok, err = verify_against_reference(bits, mem, rights, stream, res, order)
        if not ok:
            raise AssertionError(f'holdout verification failed for {name}: {err}')
        verified_stats[name] = st

    times = {k: [] for k in policies}
    order_keys = list(policies)
    rng = random.Random(seed + n)
    for _ in range(reps):
        rng.shuffle(order_keys)
        for name in order_keys:
            t0 = time.perf_counter_ns()
            run_stream(bits, mem, rights, stream, policies[name])
            times[name].append(time.perf_counter_ns() - t0)

    modes = {}
    for name, pol in policies.items():
        tracemalloc.start()
        run_stream(bits, mem, rights, stream, pol)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        ns = times[name]
        med_ms = statistics.median(ns) / 1e6
        st = verified_stats[name]
        modes[name] = dict(
            samples_ns=ns,
            median_ms=med_ms,
            range_ms=[min(ns) / 1e6, max(ns) / 1e6],
            p50_ms=percentile(ns, 50) / 1e6,
            p95_ms=percentile(ns, 95) / 1e6,
            p99_ms=percentile(ns, 99) / 1e6,
            throughput_tasks_per_s=(n / (med_ms / 1000.0)) if med_ms > 0 else 0.0,
            replays=st['replays'],
            replay_rate=st['replay_rate'],
            faults=st['faults'],
            waves=st['waves'],
            batches=st['batches'],
            wait_p50=percentile(st['wait_waves'], 50),
            wait_p95=percentile(st['wait_waves'], 95),
            wait_p99=percentile(st['wait_waves'], 99),
            wait_max=max(st['wait_waves']) if st['wait_waves'] else 0,
            urgent_wait_max=max(st['urgent_wait_waves']) if st['urgent_wait_waves'] else 0,
            jain_fairness=jain_fairness(st['owner_wait_waves']),
            segment_counts=st['segment_counts'],
            peak_traced_bytes=peak,
            policy=vars(pol),
        )
    return dict(bits=bits, n=n, regime=regime, seed=seed, all_match=True, modes=modes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test', action='store_true')
    p.add_argument('--seed', type=int, default=905)
    p.add_argument('--budget', type=int, default=24)
    p.add_argument('--reps', type=int, default=7)
    p.add_argument('--out', default='results.json')
    p.add_argument('--csv', default=None)
    a = p.parse_args()
    if not __debug__ or a.reps < 3 or not 4 <= a.budget <= 128:
        p.error('assertions required, reps >= 3, budget in 4..128')

    tests = [check_suite(b, a.seed) for b in (32, 64)]
    print(json.dumps(tests), flush=True)
    if a.test:
        return

    out = Path(a.out)
    if out.exists():
        p.error('output exists')

    search_summary = {}
    benches = []
    for bits in (32, 64):
        train_data = build_workload(bits, 512, 'mixed_burst', a.seed + bits)
        winners, records = run_search(bits, train_data, a.budget, a.seed + bits)
        search_summary[str(bits)] = records

        controls = {
            'serial_fifo': Policy(backend='serial', batch_cap=1, adaptive_batch=False, urgent_preempt=False),
            'opt_fused32': Policy(backend='optimistic', batch_cap=32, affine_mode='fused', adaptive_batch=False, urgent_preempt=False),
            'opt_adapt32': Policy(backend='optimistic', batch_cap=32, affine_mode='fused', adaptive_batch=True, urgent_preempt=False),
            'dep32': Policy(backend='dependency', batch_cap=32, affine_mode='fused', adaptive_batch=False, urgent_preempt=False),
            'scan32': Policy(backend='scan', batch_cap=32, affine_mode='fused', adaptive_batch=False, urgent_preempt=False),
            'hybrid_fifo32': Policy(backend='hybrid', batch_cap=32, serial_cutoff=8, scan_min_len=8, contention_thresh=0.5, affine_mode='fused', high_contention_fallback='serial', adaptive_batch=False, urgent_preempt=False),
            'hybrid_preempt32': Policy(backend='hybrid', batch_cap=32, serial_cutoff=8, scan_min_len=8, contention_thresh=0.5, affine_mode='fused', high_contention_fallback='serial', adaptive_batch=False, urgent_preempt=True, max_age=4),
            'search_random': winners['random'],
            'search_evolution': winners['evolution'],
        }

        for regime_idx, regime in enumerate(('mixed_burst', 'contended_heavy', 'disjoint_burst')):
            holdout_seed = a.seed + 10000 + bits * 100 + regime_idx
            row = benchmark_holdout(bits, 1024, regime, holdout_seed, a.reps, controls)
            benches.append(row)
            print(
                bits,
                regime,
                {k: round(v['median_ms'], 3) for k, v in row['modes'].items()},
                flush=True,
            )

    root = Path(__file__).resolve().parent
    env = dict(
        cpu=next((x.split(':', 1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')), None) if Path('/proc/cpuinfo').exists() else None,
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        clock='unfixed; perf_counter_ns wall time',
        threads={k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')},
        source_sha256={
            str(f.relative_to(root.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (
                root / 'scheduler.py',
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
        csv_path = Path(a.csv)
        with csv_path.open('w', newline='') as f:
            writer = csv.writer(f)
            header = ['seed', 'bits', 'regime', 'mode'] + [f't{i+1}_ns' for i in range(a.reps)] + ['median_ms', 'replays', 'batches', 'wait_p95', 'urgent_wait_max', 'jain_fairness', 'peak_traced_bytes']
            writer.writerow(header)
            for b in benches:
                for mode, m in b['modes'].items():
                    writer.writerow(
                        [b['seed'], b['bits'], b['regime'], mode]
                        + m['samples_ns']
                        + [round(m['median_ms'], 4), m['replays'], m['batches'], m['wait_p95'], m['urgent_wait_max'], round(m['jain_fairness'], 4), m['peak_traced_bytes']]
                    )


if __name__ == '__main__':
    main()
