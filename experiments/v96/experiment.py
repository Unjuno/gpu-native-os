"""GPU-Native OS v9.6 (`GNO-V96-PERSISTENT-WORKQUEUE-QOS-OS`):
1. Part A (6 Multi-Tenant OS Regimes — `fifo_nonpreempt_baseline` vs
   `strict_prio_q1024` vs `aging_qos_q1024_a4` vs `aging_qos_q256_a4`):
   - interactive_tx_under_64k_bulk_scan (classic HoL blocking: 64 HI TXs + 65k LO scan)
   - bursty_mixed_4tenant_qos (4 interleaved tenants with TX + IPC + snapshots)
   - heavy_131k_bulk_with_periodic_tx (131k LO bulk + 96 periodic HI TXs)
   - high_load_collision_bulk_plus_tx (~75% occupancy collision table + interactive TXs)
   - starvation_hi_flood_negctrl (honest negative control: 90% HI flood testing STRICT_PRIO
     starvation vs AGING_QOS bounded starvation gap)
   - tiny_quantum_overhead_negctrl (honest negative control: pure LO 65k bulk with
     quantum=256 measuring preemption/ring-dispatch tax vs FIFO)
2. Part B: 80 adversarial multi-tenant TX/abort/crash/IPC holdouts verified bit-exact
   (0/N mismatches) against Pure-Python `eval_v76_flat_vm_oracle` on the realized
   committed instruction trace + ring primitive check + zero heap allocs + ASan/UBSan.
3. Part C: 4-Algorithm OOD Meta-Search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`, 5 seeds,
   disjoint Train vs OOD) over 12 `(quantum_ops, aging_limit, simd_mode)` policies
   minimizing composite QoS objective (`hi_p99_us + 0.15 * total_exec_p50_us`).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from experiments.v73.dag_compiler import FlatInst
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v86.experiment import _gp_ei_select, _oracle_matches
from experiments.v92.runtime import (
    SIMD_MODE_NAMES,
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)
from experiments.v96.runtime import (
    GNO_V96_PRIO_HI,
    GNO_V96_PRIO_LO,
    V96_SCHED_AGING_QOS_PREEMPT,
    V96_SCHED_FIFO_NONPREEMPT,
    V96_SCHED_STRICT_PRIO_PREEMPT,
    TaskSpec,
    run_v96_asan_ubsan_check,
    run_v96_workqueue_bench,
    test_v96_ring_primitives,
)


def _sha256_prefix(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:12]


def _make_hi_tx(
    rng: random.Random,
    tx_idx: int,
    ops_per_tx: int,
    key_base: int,
    key_span: int,
    tenant_id: int,
    abort_prob: float = 0.0,
    include_ipc: bool = True,
) -> List[FlatInst]:
    insts: List[FlatInst] = [(6, 0, 0, 0, 0, 0, 0)]  # TX_BEGIN
    for j in range(ops_per_tx):
        k = key_base + rng.randrange(key_span)
        r = (tx_idx + j) & 7
        if r < 4:
            insts.append((0, 0, 0, 0, k, rng.randint(1, 1_000_000), 0))  # PUT
        elif r < 6:
            insts.append((2, 0, 0, 0, k, rng.randint(1, 128), 0))        # ADD
        elif r == 6:
            insts.append((1, 0, 0, 0, k, 0, 0))                          # GET
        else:
            insts.append((4, 0, 0, 0, k, 0, 0))                          # DEL
    if include_ipc:
        insts.append((5, tenant_id & 0xFF, (tx_idx & 0xFF), 0, 0, rng.randint(1, 1_000_000), 0))
    if abort_prob > 0.0 and rng.random() < abort_prob:
        insts.append((8, 0, 0, 0, 0, 0, 0))  # TX_ABORT
    else:
        insts.append((7, 0, 0, 0, 0, 0, 0))  # TX_COMMIT
    return insts


def _make_lo_bulk(
    rng: random.Random,
    n_ops: int,
    key_base: int,
    key_span: int,
    with_tx_blocks: bool = False,
    with_snapshots: bool = False,
) -> List[FlatInst]:
    insts: List[FlatInst] = []
    if with_tx_blocks:
        # Chunks of 64-op TXs to exercise TX-safe micro-quantum boundary extension
        rem = n_ops
        blk = 0
        while rem > 0:
            body = min(62, max(1, rem - 2))
            insts.append((6, 0, 0, 0, 0, 0, 0))
            for j in range(body):
                k = key_base + ((blk * 64 + j) % key_span)
                if (j & 3) < 2:
                    insts.append((0, 0, 0, 0, k, rng.randint(1, 1_000_000), 0))
                elif (j & 3) == 2:
                    insts.append((2, 0, 0, 0, k, 3, 0))
                else:
                    insts.append((1, 0, 0, 0, k, 0, 0))
            insts.append((7, 0, 0, 0, 0, 0, 0))
            if with_snapshots and (blk % 16 == 15):
                insts.append((9, 0, 0, 0, 0, 0, 0))  # OP_SNAPSHOT
            rem -= (body + 2)
            blk += 1
        return insts

    for j in range(n_ops):
        k = key_base + (j % key_span)
        m = j & 7
        if m < 4:
            insts.append((0, 0, 0, 0, k, rng.randint(1, 1_000_000), 0))
        elif m < 6:
            insts.append((2, 0, 0, 0, k, 7, 0))
        elif m == 6:
            insts.append((1, 0, 0, 0, k, 0, 0))
        else:
            insts.append((4, 0, 0, 0, k, 0, 0))
        if with_snapshots and (j > 0) and (j % 4096 == 0):
            insts.append((9, 0, 0, 0, 0, 0, 0))
    return insts


def gen_multitenant_workload(
    regime: str,
    seed: int = 9601,
) -> Tuple[List[FlatInst], List[TaskSpec], int, int]:
    """Generates deterministic multi-tenant (all_ops, tasks, init_cap, max_cap) workloads."""
    rng = random.Random(seed)
    all_ops: List[FlatInst] = []
    tasks: List[TaskSpec] = []
    next_tid = 0

    def add_task(tenant_id: int, prio: int, ops: List[FlatInst], arrival_tick: int) -> None:
        nonlocal next_tid
        off = len(all_ops)
        all_ops.extend(ops)
        tasks.append((next_tid, tenant_id, prio, off, len(ops), arrival_tick))
        next_tid += 1

    if regime == "interactive_tx_under_64k_bulk_scan":
        lo_ops = _make_lo_bulk(rng, 65536, key_base=100000, key_span=16384)
        add_task(0, GNO_V96_PRIO_LO, lo_ops, 0)
        for i in range(64):
            hi_ops = _make_hi_tx(rng, i, ops_per_tx=32, key_base=1000, key_span=2048, tenant_id=1)
            tick = 512 + i * 960
            add_task(1, GNO_V96_PRIO_HI, hi_ops, tick)
        icap, mcap = 16384, 131072

    elif regime == "bursty_mixed_4tenant_qos":
        # Tenant 0: LO bulk scan with snapshots (24k ops)
        # Tenant 1: LO transactional bulk (16k ops, TX blocks)
        # Tenant 2 & 3: Bursty HI interactive TXs with IPC + occasional aborts
        lo0 = _make_lo_bulk(rng, 24576, key_base=200000, key_span=8192, with_snapshots=True)
        lo1 = _make_lo_bulk(rng, 16384, key_base=300000, key_span=8192, with_tx_blocks=True)
        add_task(0, GNO_V96_PRIO_LO, lo0, 0)
        add_task(1, GNO_V96_PRIO_LO, lo1, 512)
        for burst in range(16):
            base_tick = 768 + burst * 2048
            for k in range(4):
                ten = 2 if (k % 2 == 0) else 3
                hi_ops = _make_hi_tx(
                    rng, burst * 4 + k, ops_per_tx=28, key_base=5000 + ten * 1000,
                    key_span=1024, tenant_id=ten, abort_prob=0.10, include_ipc=True,
                )
                add_task(ten, GNO_V96_PRIO_HI, hi_ops, base_tick + k * 64)
        icap, mcap = 16384, 131072

    elif regime == "heavy_131k_bulk_with_periodic_tx":
        lo_ops = _make_lo_bulk(rng, 131072, key_base=400000, key_span=32768)
        add_task(0, GNO_V96_PRIO_LO, lo_ops, 0)
        for i in range(96):
            hi_ops = _make_hi_tx(rng, i, ops_per_tx=32, key_base=2000, key_span=4096, tenant_id=1)
            tick = 1024 + i * 1280
            add_task(1, GNO_V96_PRIO_HI, hi_ops, tick)
        icap, mcap = 32768, 262144

    elif regime == "high_load_collision_bulk_plus_tx":
        # ~75% occupancy: 4 shards * 4096 = 16384 fixed cap, ~12000 unique keys (~73% fill)
        lo_ops: List[FlatInst] = []
        for j in range(12000):
            lo_ops.append((0, 0, 0, 0, 500000 + j, rng.randint(1, 1_000_000), 0))
        for j in range(36000):
            k = 500000 + rng.randrange(12000)
            if (j & 3) == 0:
                lo_ops.append((2, 0, 0, 0, k, 5, 0))
            else:
                lo_ops.append((1, 0, 0, 0, k, 0, 0))
        add_task(0, GNO_V96_PRIO_LO, lo_ops, 0)
        for i in range(48):
            hi_ops = _make_hi_tx(rng, i, ops_per_tx=32, key_base=500000, key_span=12000, tenant_id=1)
            tick = 12288 + i * 700
            add_task(1, GNO_V96_PRIO_HI, hi_ops, tick)
        icap, mcap = 16384, 16384

    elif regime == "starvation_hi_flood_negctrl":
        # Honest negative control: 90% HI-PRIO flood arriving continuously while LO waits!
        lo_ops = _make_lo_bulk(rng, 4096, key_base=600000, key_span=2048)
        add_task(0, GNO_V96_PRIO_LO, lo_ops, 0)
        # 180 HI TXs (~11,520 HI ops, arriving every 48 ops -> queue stays flooded)
        for i in range(180):
            hi_ops = _make_hi_tx(rng, i, ops_per_tx=60, key_base=6000, key_span=2048, tenant_id=1 + (i % 3))
            tick = 0 if i < 12 else (i - 11) * 48
            add_task(1 + (i % 3), GNO_V96_PRIO_HI, hi_ops, tick)
        icap, mcap = 8192, 65536

    elif regime == "tiny_quantum_overhead_negctrl":
        # Honest negative control: pure LO bulk stream (0 HI tasks), measuring preemption/ring-dispatch tax
        lo_ops = _make_lo_bulk(rng, 65536, key_base=700000, key_span=16384)
        add_task(0, GNO_V96_PRIO_LO, lo_ops, 0)
        icap, mcap = 16384, 131072

    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Sort tasks deterministically by (arrival_op_tick, task_id)
    tasks.sort(key=lambda t: (t[5], t[0]))
    return all_ops, tasks, icap, mcap


def gen_adversarial_multitenant_holdout(seed: int) -> Tuple[List[FlatInst], List[TaskSpec], int]:
    """Generates an adversarial multi-tenant holdout with TX, ABORT, SNAPSHOT,
    CRASH_RECOVER, IPC_PUSH, MAT, and BRIDGE ops across 4 tenants."""
    rng = random.Random(seed)
    reg_dim = rng.choice([8, 16])
    all_ops: List[FlatInst] = []
    tasks: List[TaskSpec] = []
    next_tid = 0

    def add_task(tenant_id: int, prio: int, ops: List[FlatInst], arrival_tick: int) -> None:
        nonlocal next_tid
        off = len(all_ops)
        all_ops.extend(ops)
        tasks.append((next_tid, tenant_id, prio, off, len(ops), arrival_tick))
        next_tid += 1

    # Tenant 0 (LO): bulk with TX blocks, snapshots, MAT, BRIDGE, and a crash recovery
    lo_ops: List[FlatInst] = [(9, 0, 0, 0, 0, 0, 0)]  # initial SNAPSHOT
    for blk in range(12):
        lo_ops.append((6, 0, 0, 0, 0, 0, 0))  # TX_BEGIN
        for j in range(24):
            k = 1 + rng.randrange(64)
            oc = rng.choice([0, 1, 2, 3, 4])
            if oc == 3:  # CAS
                lo_ops.append((3, 0, 0, 0, k, rng.randint(1, 50), rng.randint(1, 50)))
            else:
                lo_ops.append((oc, 0, 0, 0, k, rng.randint(1, 500), 0))
        lo_ops.append((16 + (blk % 4), blk % reg_dim, (blk + 1) % reg_dim, 0, 3, rng.randint(1, 99), 0))
        lo_ops.append((5, 0, blk & 0xFF, 0, 0, rng.randint(1, 99999), 0))
        if blk % 4 == 3:
            lo_ops.append((8, 0, 0, 0, 0, 0, 0))  # TX_ABORT
        else:
            lo_ops.append((7, 0, 0, 0, 0, 0, 0))  # TX_COMMIT
        if blk == 5:
            lo_ops.append((21, 0, 0, 0, 0, 0, 0))  # BRIDGE_H2R
            lo_ops.append((22, 1, 0, 0, 0, 0, 0))  # BRIDGE_R2K
            lo_ops.append((9, 0, 0, 0, 0, 0, 0))   # SNAPSHOT
        elif blk == 9:
            lo_ops.append((10, 0, 0, 0, 0, 0, 0))  # CRASH_RECOVER
    add_task(0, GNO_V96_PRIO_LO, lo_ops, 0)

    # Tenants 1..3 (HI): 16 interactive TXs arriving in bursts overlapping keys 1..64
    for i in range(16):
        ten = 1 + (i % 3)
        hi_ops = _make_hi_tx(
            rng, i, ops_per_tx=16, key_base=1, key_span=64,
            tenant_id=ten, abort_prob=0.25, include_ipc=True,
        )
        tick = 16 + (i // 3) * 48
        add_task(ten, GNO_V96_PRIO_HI, hi_ops, tick)

    tasks.sort(key=lambda t: (t[5], t[0]))
    return all_ops, tasks, reg_dim


def run_part_a_multitenant_regimes() -> Tuple[Dict[str, Any], int, int]:
    regime_names = [
        "interactive_tx_under_64k_bulk_scan",
        "bursty_mixed_4tenant_qos",
        "heavy_131k_bulk_with_periodic_tx",
        "high_load_collision_bulk_plus_tx",
        "starvation_hi_flood_negctrl",
        "tiny_quantum_overhead_negctrl",
    ]
    variants = [
        ("fifo_nonpreempt_baseline", V96_SCHED_FIFO_NONPREEMPT, 0, 4, SIMD_MODE_SSE2_128),
        ("strict_prio_q1024", V96_SCHED_STRICT_PRIO_PREEMPT, 1024, 4, SIMD_MODE_SSE2_128),
        ("aging_qos_q1024_a4", V96_SCHED_AGING_QOS_PREEMPT, 1024, 4, SIMD_MODE_SSE2_128),
        ("aging_qos_q256_a4", V96_SCHED_AGING_QOS_PREEMPT, 256, 4, SIMD_MODE_SSE2_128),
    ]

    out: Dict[str, Any] = {}
    checks = 0
    mismatches = 0
    all_zero_heap = True

    for r_idx, rname in enumerate(regime_names):
        all_ops, tasks, icap, mcap = gen_multitenant_workload(rname, seed=9610 + r_idx)
        n_hi = sum(1 for t in tasks if t[2] == GNO_V96_PRIO_HI)
        n_lo = sum(1 for t in tasks if t[2] == GNO_V96_PRIO_LO)
        rres: Dict[str, Any] = {
            "n_ops": len(all_ops),
            "n_tasks": len(tasks),
            "n_hi_tasks": n_hi,
            "n_lo_tasks": n_lo,
            "init_total_cap": icap,
            "max_total_cap": mcap,
            "variants": {},
        }
        e_trials = 7 if len(all_ops) > 80000 else 11
        for vname, pol, qops, alim, sm in variants:
            r = run_v96_workqueue_bench(
                all_ops,
                tasks,
                reg_dim=16,
                n_shards=4,
                init_total_cap=icap,
                max_total_cap=mcap,
                sched_policy=pol,
                quantum_ops=qops,
                aging_limit=alim,
                simd_mode=sm,
                n_exec_trials=e_trials,
                return_committed_trace=True,
            )
            oracle = eval_v76_flat_vm_oracle(r["committed_trace"], reg_dim=16)
            exact = _oracle_matches(r, oracle) and (r["total_committed_ops"] == len(all_ops))
            checks += 1
            if not exact:
                mismatches += 1
            if r["heap_allocs_during_exec"] != 0:
                all_zero_heap = False

            rres["variants"][vname] = {
                "sched_policy_name": r["sched_policy_name"],
                "quantum_ops": r["quantum_ops"],
                "aging_limit": r["aging_limit"],
                "simd_backend_name": r["simd_backend_name"],
                "hi_tasks_completed": r["hi_tasks_completed"],
                "lo_tasks_completed": r["lo_tasks_completed"],
                "preemptions": r["preemptions"],
                "aging_forced_lo_grants": r["aging_forced_lo_grants"],
                "max_lo_starvation_gap": r["max_lo_starvation_gap"],
                "heap_allocs_during_exec": r["heap_allocs_during_exec"],
                "hi_p50_us": round(r["hi_p50_us"], 2),
                "hi_p95_us": round(r["hi_p95_us"], 2),
                "hi_p99_us": round(r["hi_p99_us"], 2),
                "lo_p50_us": round(r["lo_p50_us"], 2),
                "lo_max_us": round(r["lo_max_us"], 2),
                "total_exec_p50_us": round(r["total_exec_p50_us"], 2),
                "throughput_mops": round(r["throughput_mops"], 3),
                "oracle_exact": exact,
            }

        fifo_v = rres["variants"]["fifo_nonpreempt_baseline"]
        if n_hi > 0 and fifo_v["hi_p99_us"] > 0.0:
            rres["hi_p99_reduction_vs_fifo"] = {
                vname: round(fifo_v["hi_p99_us"] / max(1e-3, rres["variants"][vname]["hi_p99_us"]), 2)
                for vname, _, _, _, _ in variants
            }
        rres["total_exec_ratio_vs_fifo"] = {
            vname: round(rres["variants"][vname]["total_exec_p50_us"] / max(1e-3, fifo_v["total_exec_p50_us"]), 3)
            for vname, _, _, _, _ in variants
        }
        out[rname] = rres

    return {"regimes": out, "all_zero_heap_allocs": all_zero_heap}, checks, mismatches


def run_part_b_verification() -> Tuple[Dict[str, Any], int, int]:
    checks = 0
    mismatches = 0
    heap_allocs_total = 0

    for idx in range(10):
        all_ops, tasks, rdim = gen_adversarial_multitenant_holdout(seed=96000 + idx)
        for n_sh in (1, 4):
            for pol, qops, alim, sm in (
                (V96_SCHED_FIFO_NONPREEMPT, 0, 4, SIMD_MODE_SCALAR),
                (V96_SCHED_STRICT_PRIO_PREEMPT, 64, 4, SIMD_MODE_SWAR64),
                (V96_SCHED_AGING_QOS_PREEMPT, 64, 2, SIMD_MODE_SSE2_128),
                (V96_SCHED_AGING_QOS_PREEMPT, 256, 4, SIMD_MODE_SSE2_128),
            ):
                r = run_v96_workqueue_bench(
                    all_ops,
                    tasks,
                    reg_dim=rdim,
                    n_shards=n_sh,
                    init_total_cap=512,
                    max_total_cap=8192,
                    sched_policy=pol,
                    quantum_ops=qops,
                    aging_limit=alim,
                    simd_mode=sm,
                    n_exec_trials=1,
                    return_committed_trace=True,
                )
                oracle = eval_v76_flat_vm_oracle(r["committed_trace"], reg_dim=rdim)
                checks += 1
                heap_allocs_total += r["heap_allocs_during_exec"]
                ok = _oracle_matches(r, oracle) and (r["total_committed_ops"] == len(all_ops))
                if pol == V96_SCHED_AGING_QOS_PREEMPT and r["max_lo_starvation_gap"] > alim:
                    ok = False
                if not ok:
                    mismatches += 1

    ring_ok = test_v96_ring_primitives()
    asan_ops, asan_tasks, asan_rdim = gen_adversarial_multitenant_holdout(seed=96999)
    asan = run_v96_asan_ubsan_check(asan_ops, asan_tasks, reg_dim=asan_rdim, n_shards=4)

    return {
        "multitenant_holdout_checks": checks,
        "multitenant_holdout_mismatches": mismatches,
        "ring_primitives_pass": bool(ring_ok),
        "heap_allocs_during_exec_total": heap_allocs_total,
        "asan_ubsan_pass": bool(asan["pass"]),
        "asan_stdout": asan.get("stdout", ""),
    }, checks, mismatches


def run_part_c_ood_meta_search() -> Tuple[Dict[str, Any], int, int]:
    # 12 policies: (quantum_ops, aging_limit, simd_mode)
    quantum_choices = [256, 1024, 4096]
    aging_choices = [2, 8]
    simd_choices = [SIMD_MODE_SCALAR, SIMD_MODE_SSE2_128]
    policies: List[Tuple[int, int, int]] = []
    for qops in quantum_choices:
        for alim in aging_choices:
            for sm in simd_choices:
                policies.append((qops, alim, sm))

    features = [(math.log2(qops) / 12.0, alim / 8.0, sm / 2.0) for (qops, alim, sm) in policies]

    train_suite = [
        ("train_interactive_bulk", *gen_multitenant_workload("interactive_tx_under_64k_bulk_scan", seed=96301)),
        ("train_bursty_4tenant", *gen_multitenant_workload("bursty_mixed_4tenant_qos", seed=96302)),
        ("train_starvation_flood", *gen_multitenant_workload("starvation_hi_flood_negctrl", seed=96303)),
    ]
    ood_suite = [
        ("ood_interactive_bulk", *gen_multitenant_workload("interactive_tx_under_64k_bulk_scan", seed=96401)),
        ("ood_bursty_4tenant", *gen_multitenant_workload("bursty_mixed_4tenant_qos", seed=96402)),
        ("ood_high_load_collision", *gen_multitenant_workload("high_load_collision_bulk_plus_tx", seed=96403)),
        ("ood_starvation_flood", *gen_multitenant_workload("starvation_hi_flood_negctrl", seed=96404)),
    ]

    checks = 0
    mismatches = 0

    def eval_suite(
        suite: List[Tuple[str, List[FlatInst], List[TaskSpec], int, int]],
        policy_list: List[Tuple[int, int, int, int]],
    ) -> List[Tuple[float, float, float]]:
        nonlocal checks, mismatches
        totals: List[Tuple[float, float, float]] = []
        for (pol, qops, alim, sm) in policy_list:
            tot_cost = 0.0
            tot_hi_p99 = 0.0
            tot_exec = 0.0
            for _, all_ops, tasks, icap, mcap in suite:
                r = run_v96_workqueue_bench(
                    all_ops,
                    tasks,
                    reg_dim=16,
                    n_shards=4,
                    init_total_cap=icap,
                    max_total_cap=mcap,
                    sched_policy=pol,
                    quantum_ops=qops,
                    aging_limit=alim,
                    simd_mode=sm,
                    n_exec_trials=5,
                    return_committed_trace=False,
                )
                checks += 1
                if r["total_committed_ops"] != len(all_ops) or r["heap_allocs_during_exec"] != 0:
                    mismatches += 1
                cost = r["hi_p99_us"] + 0.15 * r["total_exec_p50_us"]
                tot_cost += cost
                tot_hi_p99 += r["hi_p99_us"]
                tot_exec += r["total_exec_p50_us"]
            totals.append((tot_cost, tot_hi_p99, tot_exec))
        return totals

    aging_pol_list = [(V96_SCHED_AGING_QOS_PREEMPT, q, a, s) for (q, a, s) in policies]
    train_tot = eval_suite(train_suite, aging_pol_list)
    ood_tot = eval_suite(ood_suite, aging_pol_list)
    fifo_ood = eval_suite(ood_suite, [(V96_SCHED_FIFO_NONPREEMPT, 0, 4, SIMD_MODE_SSE2_128)])[0]

    best_ood_idx = min(range(len(policies)), key=lambda i: ood_tot[i][0])
    ood_oracle_cost = ood_tot[best_ood_idx][0]
    fifo_ood_cost = fifo_ood[0]

    budget = 8
    seeds = [101, 202, 303, 404, 505]
    algos = ["random_search", "evolutionary_es", "bayesian_gp_ei", "ucb1_bandit"]
    algo_results: Dict[str, Any] = {}

    for algo in algos:
        seed_costs = []
        seed_hi_p99s = []
        for sd in seeds:
            rng = random.Random(sd)
            if algo == "random_search":
                picks = rng.sample(range(len(policies)), min(budget, len(policies)))
                best_i = min(picks, key=lambda i: train_tot[i][0])
            elif algo == "evolutionary_es":
                pop = rng.sample(range(len(policies)), 4)
                evaluated = list(pop)
                for _ in range(2):
                    pop.sort(key=lambda i: train_tot[i][0])
                    elites = pop[:2]
                    new_pop = list(elites)
                    while len(new_pop) < 4:
                        p = rng.choice(elites)
                        qops, alim, sm = policies[p]
                        mut = rng.randrange(3)
                        if mut == 0:
                            qops = rng.choice(quantum_choices)
                        elif mut == 1:
                            alim = 8 if alim == 2 else 2
                        else:
                            sm = rng.choice(simd_choices)
                        cand = policies.index((qops, alim, sm))
                        new_pop.append(cand)
                        evaluated.append(cand)
                    pop = new_pop
                best_i = min(evaluated, key=lambda i: train_tot[i][0])
            elif algo == "bayesian_gp_ei":
                init_idxs = rng.sample(range(len(policies)), 3)
                ev = [(i, train_tot[i][0]) for i in init_idxs]
                for _ in range(budget - len(ev)):
                    nxt = _gp_ei_select(ev, features, rng)
                    ev.append((nxt, train_tot[nxt][0]))
                best_i = min(ev, key=lambda t: t[1])[0]
            else:
                counts = [0] * len(policies)
                sums = [0.0] * len(policies)
                order = list(range(len(policies)))
                rng.shuffle(order)
                init_k = min(6, len(policies))
                for step in range(budget):
                    if step < init_k:
                        arm = order[step]
                    else:
                        seen = [i for i in range(len(policies)) if counts[i] > 0]
                        scale = max(1.0, min(sums[i] / counts[i] for i in seen))
                        arm = max(
                            seen,
                            key=lambda i: -(sums[i] / counts[i]) / scale + 0.35 * math.sqrt(math.log(step + 1) / counts[i]),
                        )
                    counts[arm] += 1
                    sums[arm] += train_tot[arm][0]
                seen = [i for i in range(len(policies)) if counts[i] > 0]
                best_i = min(seen, key=lambda i: sums[i] / counts[i])
            seed_costs.append(ood_tot[best_i][0])
            seed_hi_p99s.append(ood_tot[best_i][1])

        med_cost = statistics.median(seed_costs)
        med_hi_p99 = statistics.median(seed_hi_p99s)
        regret_pct = 100.0 * (med_cost - ood_oracle_cost) / max(1e-6, ood_oracle_cost)
        algo_results[algo] = {
            "ood_qos_cost": round(med_cost, 2),
            "ood_hi_p99_sum_us": round(med_hi_p99, 2),
            "ood_regret_pct": round(regret_pct, 2),
            "qos_improvement_vs_fifo": round(fifo_ood_cost / max(1e-6, med_cost), 3),
            "per_seed_ood_qos_cost": [round(x, 2) for x in seed_costs],
        }

    bq, ba, bs = policies[best_ood_idx]
    return {
        "n_policies": len(policies),
        "budget": budget,
        "seeds": seeds,
        "objective": "hi_p99_us + 0.15 * total_exec_p50_us",
        "fifo_sse2_ood_qos_cost": round(fifo_ood_cost, 2),
        "fifo_sse2_ood_hi_p99_sum_us": round(fifo_ood[1], 2),
        "ood_best_policy": {
            "quantum_ops": bq,
            "aging_limit": ba,
            "simd_mode": SIMD_MODE_NAMES[bs],
            "ood_qos_cost": round(ood_oracle_cost, 2),
            "ood_hi_p99_sum_us": round(ood_tot[best_ood_idx][1], 2),
            "qos_improvement_vs_fifo": round(fifo_ood_cost / max(1e-6, ood_oracle_cost), 3),
        },
        "algorithms": algo_results,
    }, checks, mismatches


def main() -> None:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    gxx_ver = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]

    part_a, c1, m1 = run_part_a_multitenant_regimes()
    part_b, c2, m2 = run_part_b_verification()
    part_c, c3, m3 = run_part_c_ood_meta_search()

    total_checks = c1 + c2 + c3
    total_mismatches = m1 + m2 + m3

    summary = {
        "experiment_id": "GNO-V96-PERSISTENT-WORKQUEUE-QOS-OS",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "platform": platform.platform(),
            "compiler": gxx_ver,
            "python": sys.version.split()[0],
            "cpu_cores": os.cpu_count(),
            "execution_domain": "cpu_emulated_x86_64",
            "physical_gpu_ready": False,
            "notes": "NO_NVCC, NO_Z3; 2-vCPU x86_64 container with SSE2; physical SM80/SM90 persistent work-queue kernel measurements require NVIDIA GPU via `make sm80` / `make sm90`.",
        },
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
            **part_b,
        },
        "part_a_multitenant_regimes": part_a,
        "part_c_ood_meta_search": part_c,
        "htdcu": {
            "H": "Multiplexing concurrent HI_PRIO interactive TX/IPC tenants and LO_PRIO bulk tenants through a zero-malloc lock-free power-of-2 persistent syscall ring queue (`GnoV96WorkQueue`) with TX-safe micro-quantum preemption (`quantum_ops in {256, 1024, 4096}`), bounded aging anti-starvation (`max_lo_starvation_gap <= aging_limit`), and v9.2 16-lane hardware SIMD execution eliminates head-of-line (HoL) blocking on interactive TX P99 latency while preventing LO starvation under HI floods and preserving 0/N bit-exact equivalence to Pure-Python `eval_v76_flat_vm_oracle` on the realized committed trace.",
            "T": "Compared FIFO_NONPREEMPT vs STRICT_PRIO_PREEMPT vs AGING_QOS_PREEMPT (q=1024 and q=256) across 6 multi-tenant OS regimes (64k bulk+interactive TX, 4-tenant bursty TX+IPC+snapshots, 131k bulk+periodic TX, ~75% load collision table+TX, 90% HI-flood starvation negative control, and pure-LO q=256 overhead negative control); verified 80 adversarial multi-tenant TX/abort/crash/IPC holdouts bit-exact against `eval_v76_flat_vm_oracle` + ring primitives + zero heap allocations + ASan/UBSan (-Wall -Wextra -Werror); ran 4-algorithm OOD meta-search (RS, ES, BO-GP-EI, UCB1, 5 seeds) over 12 (quantum_ops, aging_limit, simd_mode) policies minimizing `hi_p99_us + 0.15 * total_exec_p50_us`.",
            "D": "PASS if 0/N oracle mismatches on realized committed traces, ring_primitives_pass == true, heap_allocs_during_exec == 0, ASan/UBSan PASS, interactive HI P99 drops sharply vs FIFO on HoL regimes, AGING_QOS strictly bounds max_lo_starvation_gap <= aging_limit on the HI-flood negative control while STRICT_PRIO starves LO, and tiny_quantum_overhead_negctrl honestly reports preemption/ring-dispatch overhead.",
            "C": "Reported empirically from measured Part A/B/C runs in this summary.",
            "U": "Measured on 2 vCPUs (`execution_domain=cpu_emulated_x86_64`, `physical_gpu_ready=false`, `NO_NVCC`, `NO_Z3`); physical CUDA SM80/SM90 persistent kernel latency requires NVIDIA GPU hardware (`make sm80` / `make sm90`).",
        },
        "artifact_sha256_prefix12": {
            "experiments/v96/gno_v96_persistent_workqueue_os.cuh": _sha256_prefix(os.path.join(exp_dir, "gno_v96_persistent_workqueue_os.cuh")),
            "experiments/v96/gno_v96_bridge.cpp": _sha256_prefix(os.path.join(exp_dir, "gno_v96_bridge.cpp")),
            "experiments/v96/runtime.py": _sha256_prefix(os.path.join(exp_dir, "runtime.py")),
            "experiments/v96/experiment.py": _sha256_prefix(os.path.join(exp_dir, "experiment.py")),
            "experiments/v96/Makefile": _sha256_prefix(os.path.join(exp_dir, "Makefile")),
        },
    }

    out_path = os.path.join(exp_dir, "summary-v96.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    summary["artifact_sha256_prefix12"]["experiments/v96/summary-v96.json"] = _sha256_prefix(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "verification": summary["verification"],
        "part_a_regimes": {
            k: {
                "hi_p99_us": {vn: vv["hi_p99_us"] for vn, vv in v["variants"].items()},
                "lo_max_us": {vn: vv["lo_max_us"] for vn, vv in v["variants"].items()},
                "max_lo_starvation_gap": {vn: vv["max_lo_starvation_gap"] for vn, vv in v["variants"].items()},
                "total_exec_p50_us": {vn: vv["total_exec_p50_us"] for vn, vv in v["variants"].items()},
                "hi_p99_reduction_vs_fifo": v.get("hi_p99_reduction_vs_fifo", {}),
            }
            for k, v in part_a["regimes"].items()
        },
        "part_c": {
            "fifo_sse2_ood_qos_cost": part_c["fifo_sse2_ood_qos_cost"],
            "ood_best_policy": part_c["ood_best_policy"],
            "algorithms": part_c["algorithms"],
        },
    }, indent=2))

    if (
        total_mismatches != 0
        or not part_b["asan_ubsan_pass"]
        or not part_b["ring_primitives_pass"]
        or part_b["heap_allocs_during_exec_total"] != 0
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
