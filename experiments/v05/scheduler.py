"""v05: Dynamic batching, hybrid legal backend selection, and starvation-bounded scheduling (CPU-only)."""
from dataclasses import dataclass
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v04'))
from transactions import (
    Task,
    REGS,
    READ,
    WRITE,
    validate,
    reference,
    optimistic,
    dependency_batch,
    scan_add,
    footprint,
)


@dataclass(frozen=True)
class ScheduledTask:
    tid: int
    arrival: int
    priority: int  # 0 = normal, 1 = urgent/interrupt
    task: Task


@dataclass(frozen=True)
class Policy:
    backend: str = 'hybrid'  # 'serial', 'optimistic', 'dependency', 'scan', 'hybrid'
    batch_cap: int = 32
    serial_cutoff: int = 8
    scan_min_len: int = 8
    contention_thresh: float = 0.5
    affine_mode: str = 'fused'  # 'direct', 'fused'
    high_contention_fallback: str = 'serial'  # 'serial', 'dependency', 'optimistic'
    adaptive_batch: bool = True
    urgent_preempt: bool = False
    max_age: int = 4  # hard starvation cap in dispatch waves for normal tasks


VALID_BACKENDS = ('serial', 'optimistic', 'dependency', 'scan', 'hybrid')
VALID_AFFINE = ('direct', 'fused')
VALID_FALLBACK = ('serial', 'dependency', 'optimistic')


def validate_stream(bits, memory, rights, stream):
    validate(bits, memory, rights, [s.task for s in stream])
    prev_arrival = -1
    seen = set()
    for s in stream:
        if (
            type(s.tid) is not int
            or s.tid in seen
            or type(s.arrival) is not int
            or s.arrival < 0
            or s.arrival < prev_arrival
            or s.priority not in (0, 1)
        ):
            raise ValueError('invalid scheduled task stream')
        seen.add(s.tid)
        prev_arrival = s.arrival
    if seen != set(range(len(stream))):
        raise ValueError('task tids must be 0..N-1')


def validate_policy(policy):
    if (
        policy.backend not in VALID_BACKENDS
        or type(policy.batch_cap) is not int
        or policy.batch_cap < 1
        or type(policy.serial_cutoff) is not int
        or policy.serial_cutoff < 0
        or type(policy.scan_min_len) is not int
        or policy.scan_min_len < 1
        or not (0.0 <= policy.contention_thresh <= 1.0)
        or policy.affine_mode not in VALID_AFFINE
        or policy.high_contention_fallback not in VALID_FALLBACK
        or type(policy.adaptive_batch) is not bool
        or type(policy.urgent_preempt) is not bool
        or type(policy.max_age) is not int
        or policy.max_age < 1
    ):
        raise ValueError('invalid policy')


def _serial_exec_validated(bits, mem, rights, tasks):
    """Exact scalar execution on already-validated memory/rights/tasks without redundant full-table re-validation."""
    mask = (1 << bits) - 1
    outcomes = []
    faults = 0
    for t in tasks:
        r = list(t.regs)
        shadow = {}
        good = True
        owner_rights = rights[t.owner]
        mem_len = len(mem)
        for op, a, b, c in t.code:
            if op == 'SET':
                r[a] = b
            elif op == 'MOV':
                r[a] = r[b]
            elif op == 'ADD':
                r[a] = (r[a] + r[b]) & mask
            elif op == 'SUB':
                r[a] = (r[a] - r[b]) & mask
            elif op == 'ADDI':
                r[a] = (r[a] + b) & mask
            elif op == 'MULI':
                r[a] = (r[a] * b) & mask
            elif op == 'XOR':
                r[a] ^= r[b]
            elif op == 'ANDI':
                r[a] &= b
            else:
                address = r[b] if op == 'LOAD' else r[a]
                need = READ if op == 'LOAD' else WRITE if op == 'STORE' else READ | WRITE
                if address >= mem_len or (owner_rights[address] & need) != need:
                    good = False
                    break
                old = shadow.get(address, mem[address])
                if op == 'LOAD':
                    r[a] = old
                elif op == 'STORE':
                    shadow[address] = r[b]
                elif op == 'XADD':
                    shadow[address] = (old + r[b]) & mask
                    r[b] = old
                elif op == 'CAS':
                    if old == r[b]:
                        shadow[address] = r[c]
                    r[b] = old
        if good:
            for addr, val in shadow.items():
                mem[addr] = val
        else:
            faults += 1
        outcomes.append((good, tuple(r) if good else t.regs))
    return mem, tuple(outcomes), faults


def _is_single_xadd(code):
    memops = [op for op, *_ in code if op in ('LOAD', 'STORE', 'XADD', 'CAS')]
    return len(memops) == 1 and memops[0] == 'XADD'


def _execute_segment(bits, mem, rights, tasks, abort_local, policy, seg_counts):
    """Execute one contiguous segment in exact order using a legal backend."""
    n = len(tasks)
    if n == 0:
        return mem, (), dict(replays=0, aborts=0, faults=0, batches=0)

    if policy.backend == 'serial':
        seg_counts['serial'] += 1
        mem, outcomes, faults = _serial_exec_validated(bits, mem, rights, tasks)
        return mem, outcomes, dict(replays=0, aborts=len(abort_local), faults=faults, batches=1)

    if policy.backend == 'optimistic':
        seg_counts['optimistic'] += 1
        (out_mem, outcomes), st = optimistic(
            bits, mem, rights, tasks, batch=n, mode=policy.affine_mode, abort=abort_local, adaptive=False
        )
        return list(out_mem), outcomes, st

    if policy.backend == 'dependency':
        seg_counts['dependency'] += 1
        (out_mem, outcomes), st = dependency_batch(
            bits, mem, rights, tasks, batch=n, mode=policy.affine_mode, abort=abort_local
        )
        return list(out_mem), outcomes, st

    if policy.backend == 'scan':
        seg_counts['scan'] += 1
        (out_mem, outcomes), st = scan_add(
            bits, mem, rights, tasks, batch=n, mode=policy.affine_mode, abort=abort_local
        )
        return list(out_mem), outcomes, st

    # Hybrid legal partitioner: splits window into maximal contiguous order-preserving segments.
    cur_mem = mem
    all_outcomes = []
    tot = dict(replays=0, aborts=0, faults=0, batches=0)
    abort_set = set(abort_local)

    i = 0
    while i < n:
        if i not in abort_set and _is_single_xadd(tasks[i].code):
            code0 = tasks[i].code
            j = i + 1
            while j < n and j not in abort_set and tasks[j].code == code0:
                j += 1
            run_len = j - i
            if run_len >= policy.scan_min_len:
                seg_counts['scan'] += 1
                (out_mem, outcomes), st = scan_add(
                    bits, cur_mem, rights, tasks[i:j], batch=run_len, mode=policy.affine_mode, abort=()
                )
                cur_mem = list(out_mem)
                all_outcomes.extend(outcomes)
                tot['replays'] += st['replays']
                tot['aborts'] += st['aborts']
                tot['faults'] += st['faults']
                tot['batches'] += st['batches']
                i = j
                continue

        j = i + 1
        while j < n:
            if j not in abort_set and _is_single_xadd(tasks[j].code):
                code0 = tasks[j].code
                k = j + 1
                while k < n and k not in abort_set and tasks[k].code == code0:
                    k += 1
                if k - j >= policy.scan_min_len:
                    break
            j += 1

        seg = tasks[i:j]
        seg_abort = tuple(idx - i for idx in abort_local if i <= idx < j)
        seg_len = len(seg)

        if seg_len <= policy.serial_cutoff and not seg_abort:
            seg_counts['serial'] += 1
            cur_mem, outcomes, faults = _serial_exec_validated(bits, cur_mem, rights, seg)
            all_outcomes.extend(outcomes)
            tot['faults'] += faults
            tot['batches'] += 1
        else:
            fps = [footprint(t) for t in seg]
            has_dynamic = any(f is None for f in fps)
            if has_dynamic:
                unique_ratio = 0.0
            else:
                addrs = set()
                for rset, wset in fps:
                    addrs.update(rset)
                    addrs.update(wset)
                unique_ratio = len(addrs) / seg_len if seg_len else 1.0

            if unique_ratio < policy.contention_thresh:
                choice = policy.high_contention_fallback
                if choice == 'serial' and not seg_abort:
                    seg_counts['serial'] += 1
                    cur_mem, outcomes, faults = _serial_exec_validated(bits, cur_mem, rights, seg)
                    all_outcomes.extend(outcomes)
                    tot['faults'] += faults
                    tot['batches'] += 1
                elif choice == 'dependency' and not has_dynamic:
                    seg_counts['dependency'] += 1
                    (out_mem, outcomes), st = dependency_batch(
                        bits, cur_mem, rights, seg, batch=seg_len, mode=policy.affine_mode, abort=seg_abort
                    )
                    cur_mem = list(out_mem)
                    all_outcomes.extend(outcomes)
                    tot['replays'] += st['replays']
                    tot['aborts'] += st['aborts']
                    tot['faults'] += st['faults']
                    tot['batches'] += st['batches']
                else:
                    seg_counts['optimistic'] += 1
                    (out_mem, outcomes), st = optimistic(
                        bits, cur_mem, rights, seg, batch=seg_len, mode=policy.affine_mode, abort=seg_abort, adaptive=False
                    )
                    cur_mem = list(out_mem)
                    all_outcomes.extend(outcomes)
                    tot['replays'] += st['replays']
                    tot['aborts'] += st['aborts']
                    tot['faults'] += st['faults']
                    tot['batches'] += st['batches']
            else:
                seg_counts['optimistic'] += 1
                (out_mem, outcomes), st = optimistic(
                    bits, cur_mem, rights, seg, batch=seg_len, mode=policy.affine_mode, abort=seg_abort, adaptive=False
                )
                cur_mem = list(out_mem)
                all_outcomes.extend(outcomes)
                tot['replays'] += st['replays']
                tot['aborts'] += st['aborts']
                tot['faults'] += st['faults']
                tot['batches'] += st['batches']
        i = j

    return cur_mem, tuple(all_outcomes), tot


def run_stream(bits, memory, rights, stream, policy, abort=()):
    """Execute an arrival-time task stream under a dynamic batching and backend policy.

    Returns ((final_memory, outcomes_by_tid), commit_order, stats).
    Every committed state is verifiable against v04.transactions.reference(bits, memory, rights, committed_tasks).
    """
    validate_stream(bits, memory, rights, stream)
    validate_policy(policy)
    abort_set = set(abort)
    if any(type(i) is not int or not 0 <= i < len(stream) for i in abort_set):
        raise ValueError('invalid abort tid')

    n = len(stream)
    if n == 0:
        return (tuple(memory), ()), (), dict(
            replays=0,
            replay_rate=0.0,
            aborts=0,
            faults=0,
            waves=0,
            batches=0,
            batch_sizes=[],
            segment_counts=dict(serial=0, optimistic=0, dependency=0, scan=0),
            wait_waves=[],
            urgent_wait_waves=[],
            owner_wait_waves={},
        )

    mem = list(memory)
    outcomes_by_tid = [None] * n
    commit_order = []
    ready_normal = []
    ready_urgent = []
    next_idx = 0
    wave = 0
    clock = stream[0].arrival
    eff_cap = policy.batch_cap

    replays = aborts = faults = batches = 0
    batch_sizes = []
    seg_counts = dict(serial=0, optimistic=0, dependency=0, scan=0)
    wait_waves = [0] * n
    urgent_wait_waves = []
    owner_waits = {o: [] for o in range(len(rights))}

    while next_idx < n or ready_normal or ready_urgent:
        if not ready_normal and not ready_urgent:
            clock = max(clock, stream[next_idx].arrival)
        while next_idx < n and stream[next_idx].arrival <= clock:
            st = stream[next_idx]
            if policy.urgent_preempt and st.priority == 1:
                ready_urgent.append((wave, st))
            else:
                ready_normal.append((wave, st))
            next_idx += 1

        cap = eff_cap
        chosen = []
        if policy.urgent_preempt:
            # Reserve at least 1 slot for starving normal tasks (age >= max_age), then admit urgent tasks
            # immediately for bounded interrupt latency, then fill remaining slots with aged/normal tasks.
            has_starving = bool(ready_normal and (wave - ready_normal[0][0]) >= policy.max_age)
            urgent_limit = max(0, cap - 1) if (has_starving and cap > 1) else cap
            while ready_urgent and len(chosen) < urgent_limit:
                chosen.append(ready_urgent.pop(0))
            while ready_normal and len(chosen) < cap and (wave - ready_normal[0][0]) >= policy.max_age:
                chosen.append(ready_normal.pop(0))
            while ready_urgent and len(chosen) < cap:
                chosen.append(ready_urgent.pop(0))
            while ready_normal and len(chosen) < cap:
                chosen.append(ready_normal.pop(0))
        else:
            while ready_normal and len(chosen) < cap:
                chosen.append(ready_normal.pop(0))

        batch_tasks = [st.task for _, st in chosen]
        batch_tids = [st.tid for _, st in chosen]
        abort_local = tuple(idx for idx, tid in enumerate(batch_tids) if tid in abort_set)

        mem, batch_outcomes, st_stats = _execute_segment(
            bits, mem, rights, batch_tasks, abort_local, policy, seg_counts
        )

        for (enq_wave, st), outcome in zip(chosen, batch_outcomes):
            outcomes_by_tid[st.tid] = outcome
            commit_order.append(st.tid)
            w = wave - enq_wave
            wait_waves[st.tid] = w
            owner_waits[st.task.owner].append(w)
            if st.priority == 1:
                urgent_wait_waves.append(w)

        replays += st_stats['replays']
        aborts += st_stats['aborts']
        faults += st_stats['faults']
        batches += st_stats['batches']
        batch_sizes.append(len(chosen))

        if policy.adaptive_batch and policy.backend in ('optimistic', 'hybrid'):
            if st_stats['replays'] * 4 > len(chosen):
                eff_cap = max(1, eff_cap // 2)
            elif st_stats['replays'] == 0:
                eff_cap = min(policy.batch_cap, eff_cap * 2)

        wave += 1
        clock += 1

    stats = dict(
        replays=replays,
        replay_rate=(replays / n) if n else 0.0,
        aborts=aborts,
        faults=faults,
        waves=wave,
        batches=batches,
        batch_sizes=batch_sizes,
        segment_counts=seg_counts,
        wait_waves=wait_waves,
        urgent_wait_waves=urgent_wait_waves,
        owner_wait_waves=owner_waits,
    )
    return (tuple(mem), tuple(outcomes_by_tid)), tuple(commit_order), stats


def verify_against_reference(bits, memory, rights, stream, result, commit_order):
    """Verify exact bit-for-bit equivalence against v04 independent scalar reference."""
    if sorted(commit_order) != list(range(len(stream))):
        return False, 'commit_order is not a permutation of 0..N-1'
    ordered_tasks = [stream[tid].task for tid in commit_order]
    ref_mem, ref_outcomes = reference(bits, memory, rights, ordered_tasks)
    got_mem, got_outcomes_by_tid = result
    if got_mem != ref_mem:
        return False, 'final memory mismatch'
    got_ordered = tuple(got_outcomes_by_tid[tid] for tid in commit_order)
    if got_ordered != ref_outcomes:
        return False, 'task outcome mismatch'
    return True, None
