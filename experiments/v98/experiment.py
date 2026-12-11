"""GPU-Native OS v9.8 (`GNO-V98-EPOCH-MVCC-SNAPSHOT-OS`):
1. Part A (6 MVCC Snapshot OS Regimes — `stop_the_world_full_copy_baseline` vs
   `mvcc_no_gc_always_log` vs `mvcc_ebr_gc` vs `mvcc_ebr_gc_fastpath`):
   - oltp_plus_frequent_snapshots_64k (64k writes + 32 O(1) snapshots + 8k point-in-time reads)
   - hot_key_update_with_rolling_readers (256 hot keys mutated 100x while rolling readers advance epochs)
   - tx_abort_isolation_mvcc_stress (30% TX aborts + mid-TX & between-TX snapshot reads)
   - mixed_htap_analytical_scan (32k OLTP writes + 4 bulk 4k-key analytical scans at pinned snapshots)
   - long_stalled_reader_gc_pin_negctrl (HONEST NEGATIVE CONTROL: reader pinned at epoch=1 blocks EBR GC)
   - write_heavy_no_readers_negctrl (HONEST NEGATIVE CONTROL: 64k pure writes with 0 readers measuring
     MVCC logging tax vs v9.2 live baseline and fast-path bypass recovery)
2. Part B: 80 adversarial MVCC + TX/abort/crash/snapshot/EBR holdouts verified bit-exact (0/N mismatches)
   against BOTH `eval_v98_mvcc_oracle` (every snapshot read) and `eval_v76_flat_vm_oracle` (final live state)
   + `ebr_primitives_pass == true` + `heap_allocs_during_exec_total == 0` + ASan/UBSan PASS.
3. Part C: 4-Algorithm OOD Meta-Search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`, 5 seeds, disjoint Train vs OOD)
   over 12 `(gc_interval_ops, fastpath_bypass, simd_mode)` policies minimizing `exec_p50_us + 0.05 * peak_version_nodes`.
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
from experiments.v98.runtime import (
    V98_EV_SNAP_BEGIN,
    V98_EV_SNAP_END,
    V98_EV_SNAP_READ,
    V98_MODE_MVCC_EBR_GC,
    V98_MODE_MVCC_EBR_GC_FASTPATH,
    V98_MODE_MVCC_NO_GC,
    V98_MODE_STW_FULL_COPY,
    MvccEvent,
    eval_v98_mvcc_oracle,
    run_v98_asan_ubsan_check,
    run_v98_mvcc_bench,
    test_v98_ebr_primitives,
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


def gen_mvcc_workload(
    regime: str,
    seed: int = 9801,
) -> Tuple[List[FlatInst], List[MvccEvent], int, int]:
    """Generates deterministic `(all_ops, events, init_cap, max_cap)` MVCC workloads."""
    rng = random.Random(seed)
    ops: List[FlatInst] = []
    events: List[MvccEvent] = []
    next_ridx = 0

    if regime == "oltp_plus_frequent_snapshots_64k":
        # 65,536 OLTP writes across 65,536 keys + 32 O(1) snapshots + 8,192 point-in-time reads
        n_keys = 65536
        n_writes = 65536
        snap_every = n_writes // 32  # 2048 ops
        active_snaps: List[int] = []
        next_sid = 0
        for i in range(n_writes):
            if i > 0 and i % snap_every == 0 and next_sid < 32:
                sid = next_sid
                next_sid += 1
                events.append((i, V98_EV_SNAP_BEGIN, sid, 0, 0))
                active_snaps.append(sid)
                if len(active_snaps) > 4:
                    old_sid = active_snaps.pop(0)
                    events.append((i, V98_EV_SNAP_END, old_sid, 0, 0))
            k = 1000 + (i % n_keys if i < n_keys else rng.randrange(n_keys))
            m = i & 7
            if m < 5:
                ops.append((0, 0, 0, 0, k, rng.randint(1, 1_000_000), 0))  # PUT
            elif m < 7:
                ops.append((2, 0, 0, 0, k, rng.randint(1, 64), 0))         # ADD
            else:
                ops.append((4, 0, 0, 0, k, 0, 0))                          # DEL
            if active_snaps and (i % 8 == 7) and next_ridx < 8192:
                sid = active_snaps[next_ridx % len(active_snaps)]
                rk = 1000 + rng.randrange(n_keys)
                events.append((i + 1, V98_EV_SNAP_READ, sid, next_ridx, rk))
                next_ridx += 1
        # Ensure we hit 32 snapshots and 8192 reads
        if next_sid < 32:
            sid = next_sid
            next_sid += 1
            events.append((len(ops), V98_EV_SNAP_BEGIN, sid, 0, 0))
            active_snaps.append(sid)
        while next_ridx < 8192 and active_snaps:
            sid = active_snaps[next_ridx % len(active_snaps)]
            rk = 1000 + rng.randrange(n_keys)
            events.append((len(ops), V98_EV_SNAP_READ, sid, next_ridx, rk))
            next_ridx += 1
        for sid in active_snaps:
            events.append((len(ops), V98_EV_SNAP_END, sid, 0, 0))
        icap, mcap = 262144, 262144

    elif regime == "hot_key_update_with_rolling_readers":
        # 256 hot keys mutated ~100x each (25,600 writes) while 64 rolling readers advance epochs
        n_hot = 256
        n_rounds = 100
        active_snaps = []
        next_sid = 0
        # Seed all 256 hot keys
        for k in range(n_hot):
            ops.append((0, 0, 0, 0, 5000 + k, k + 1, 0))
        for rd in range(n_rounds):
            # Open a rolling snapshot on 64 of the 100 rounds (max 2 concurrent readers)
            if rd < 64:
                sid = next_sid
                next_sid += 1
                events.append((len(ops), V98_EV_SNAP_BEGIN, sid, 0, 0))
                active_snaps.append(sid)
                if len(active_snaps) > 2:
                    old_sid = active_snaps.pop(0)
                    events.append((len(ops), V98_EV_SNAP_END, old_sid, 0, 0))
            for k in range(n_hot):
                ops.append((0, 0, 0, 0, 5000 + k, (rd + 2) * 1000 + k, 0))
            if active_snaps:
                for j in range(32):
                    sid = active_snaps[j % len(active_snaps)]
                    rk = 5000 + rng.randrange(n_hot)
                    events.append((len(ops), V98_EV_SNAP_READ, sid, next_ridx, rk))
                    next_ridx += 1
        for sid in active_snaps:
            events.append((len(ops), V98_EV_SNAP_END, sid, 0, 0))
        icap, mcap = 2048, 8192

    elif regime == "tx_abort_isolation_mvcc_stress":
        # 500 TXs (32 ops each, 30% aborts) + 32 snapshots (half mid-TX, half between-TX) + 4096 reads
        n_keys = 1024
        for k in range(n_keys):
            ops.append((0, 0, 0, 0, 20000 + k, k * 10 + 1, 0))
        active_snaps = []
        next_sid = 0
        for tx in range(500):
            if tx % 16 == 0 and next_sid < 32:
                sid = next_sid
                next_sid += 1
                events.append((len(ops), V98_EV_SNAP_BEGIN, sid, 0, 0))
                active_snaps.append(sid)
                if len(active_snaps) > 4:
                    events.append((len(ops), V98_EV_SNAP_END, active_snaps.pop(0), 0, 0))
            ops.append((6, 0, 0, 0, 0, 0, 0))  # TX_BEGIN
            for j in range(32):
                k = 20000 + rng.randrange(n_keys)
                m = (tx + j) & 7
                if m < 5:
                    ops.append((0, 0, 0, 0, k, rng.randint(1, 500_000), 0))
                elif m < 7:
                    ops.append((2, 0, 0, 0, k, rng.randint(1, 32), 0))
                else:
                    ops.append((4, 0, 0, 0, k, 0, 0))
                # Mid-TX snapshot & reads (must see ZERO dirty tentative writes!)
                if j == 15 and tx % 32 == 8 and next_sid < 32:
                    sid = next_sid
                    next_sid += 1
                    events.append((len(ops), V98_EV_SNAP_BEGIN, sid, 0, 0))
                    active_snaps.append(sid)
                    if len(active_snaps) > 4:
                        events.append((len(ops), V98_EV_SNAP_END, active_snaps.pop(0), 0, 0))
                if j == 20 and active_snaps and next_ridx < 4096:
                    for _ in range(4):
                        if next_ridx >= 4096:
                            break
                        sid = active_snaps[next_ridx % len(active_snaps)]
                        events.append((len(ops), V98_EV_SNAP_READ, sid, next_ridx, 20000 + rng.randrange(n_keys)))
                        next_ridx += 1
            if rng.random() < 0.30:
                ops.append((8, 0, 0, 0, 0, 0, 0))  # TX_ABORT (30%)
            else:
                ops.append((7, 0, 0, 0, 0, 0, 0))  # TX_COMMIT
            if active_snaps and next_ridx < 4096:
                for _ in range(4):
                    if next_ridx >= 4096:
                        break
                    sid = active_snaps[next_ridx % len(active_snaps)]
                    events.append((len(ops), V98_EV_SNAP_READ, sid, next_ridx, 20000 + rng.randrange(n_keys)))
                    next_ridx += 1
        while next_ridx < 4096 and active_snaps:
            sid = active_snaps[next_ridx % len(active_snaps)]
            events.append((len(ops), V98_EV_SNAP_READ, sid, next_ridx, 20000 + rng.randrange(n_keys)))
            next_ridx += 1
        for sid in active_snaps:
            events.append((len(ops), V98_EV_SNAP_END, sid, 0, 0))
        icap, mcap = 4096, 16384

    elif regime == "mixed_htap_analytical_scan":
        # 32k OLTP writes interleaved with 4 bulk analytical scans (4,096 keys each = 16,384 reads)
        n_keys = 4096
        for k in range(n_keys):
            ops.append((0, 0, 0, 0, 30000 + k, k * 7 + 3, 0))
        for scan_id in range(4):
            events.append((len(ops), V98_EV_SNAP_BEGIN, scan_id, 0, 0))
            # Interleave 4096 analytical reads with 8192 concurrent OLTP mutations
            for step in range(8192):
                k = 30000 + rng.randrange(n_keys)
                if step & 1:
                    ops.append((0, 0, 0, 0, k, rng.randint(1, 999_999), 0))
                else:
                    ops.append((2, 0, 0, 0, k, rng.randint(1, 16), 0))
                if (step & 1) == 0:
                    rk = 30000 + (step >> 1)
                    events.append((len(ops), V98_EV_SNAP_READ, scan_id, next_ridx, rk))
                    next_ridx += 1
            events.append((len(ops), V98_EV_SNAP_END, scan_id, 0, 0))
        icap, mcap = 8192, 32768

    elif regime == "long_stalled_reader_gc_pin_negctrl":
        # HONEST NEGATIVE CONTROL: Reader 0 stays pinned at epoch=1 while 16,384 hot-key
        # updates + 64 rolling snapshots advance current_epoch -> EBR GC is blocked!
        n_hot = 256
        for k in range(n_hot):
            ops.append((0, 0, 0, 0, 40000 + k, k + 100, 0))
        # Stalled reader 0 pins at epoch=1 for the entire run!
        events.append((len(ops), V98_EV_SNAP_BEGIN, 0, 0, 0))
        for rd in range(64):
            sid = 1 + rd
            events.append((len(ops), V98_EV_SNAP_BEGIN, sid, 0, 0))
            for k in range(n_hot):
                ops.append((0, 0, 0, 0, 40000 + k, (rd + 2) * 10000 + k, 0))
            # Both stalled reader 0 (must walk ENTIRE chain!) and rolling reader `sid` read
            for j in range(32):
                rk = 40000 + rng.randrange(n_hot)
                events.append((len(ops), V98_EV_SNAP_READ, 0, next_ridx, rk))
                next_ridx += 1
                events.append((len(ops), V98_EV_SNAP_READ, sid, next_ridx, rk))
                next_ridx += 1
            events.append((len(ops), V98_EV_SNAP_END, sid, 0, 0))
        events.append((len(ops), V98_EV_SNAP_END, 0, 0, 0))
        icap, mcap = 2048, 8192

    elif regime == "write_heavy_no_readers_negctrl":
        # HONEST NEGATIVE CONTROL: 65,536 pure writes with 0 readers / 0 snapshots!
        n_keys = 16384
        for i in range(65536):
            k = 50000 + (i % n_keys if i < n_keys else rng.randrange(n_keys))
            if (i & 3) < 3:
                ops.append((0, 0, 0, 0, k, rng.randint(1, 1_000_000), 0))
            else:
                ops.append((2, 0, 0, 0, k, 5, 0))
        icap, mcap = 32768, 65536

    else:
        raise ValueError(f"Unknown MVCC regime: {regime}")

    # Events are already appended in non-decreasing at_op order; preserve exact insertion order per at_op
    return ops, events, icap, mcap


def gen_adversarial_mvcc_holdout(seed: int) -> Tuple[List[FlatInst], List[MvccEvent], int]:
    """Generates an adversarial MVCC holdout exercising PUT/GET/ADD/CAS/DEL, TX_BEGIN/COMMIT/ABORT,
    OP_SNAPSHOT, OP_CRASH_RECOVER, IPC_PUSH, MAT, BRIDGE_H2R/R2K, mid-TX snapshots, pre/post-crash
    snapshots, and EBR drain + fast-path re-entry."""
    rng = random.Random(seed)
    reg_dim = rng.choice([8, 16])
    ops: List[FlatInst] = []
    events: List[MvccEvent] = []
    next_ridx = 0
    active_snaps: List[int] = []
    next_sid = 0

    # Fast-path initial writes before any reader pins
    for k in range(1, 49):
        ops.append((0, 0, 0, 0, k, rng.randint(1, 500), 0))
    ops.append((9, 0, 0, 0, 0, 0, 0))  # OP_SNAPSHOT durability checkpoint

    for blk in range(12):
        # Pin a snapshot on even blocks
        if blk % 2 == 0 and next_sid < 20:
            sid = next_sid
            next_sid += 1
            events.append((len(ops), V98_EV_SNAP_BEGIN, sid, 0, 0))
            active_snaps.append(sid)
            if len(active_snaps) > 3:
                events.append((len(ops), V98_EV_SNAP_END, active_snaps.pop(0), 0, 0))

        ops.append((6, 0, 0, 0, 0, 0, 0))  # TX_BEGIN
        for j in range(20):
            k = 1 + rng.randrange(64)
            oc = rng.choice([0, 1, 2, 3, 4])
            if oc == 3:
                ops.append((3, 0, 0, 0, k, rng.randint(1, 50), rng.randint(1, 50)))
            else:
                ops.append((oc, 0, 0, 0, k, rng.randint(1, 500), 0))
            if j == 10 and blk % 3 == 1 and next_sid < 20:
                # Mid-TX snapshot (must not see tentative writes!)
                sid = next_sid
                next_sid += 1
                events.append((len(ops), V98_EV_SNAP_BEGIN, sid, 0, 0))
                active_snaps.append(sid)
                for _ in range(4):
                    events.append((len(ops), V98_EV_SNAP_READ, sid, next_ridx, 1 + rng.randrange(64)))
                    next_ridx += 1
        ops.append((16 + (blk % 4), blk % reg_dim, (blk + 1) % reg_dim, 0, 3, rng.randint(1, 99), 0))
        ops.append((5, blk & 0xFF, 1, 0, 0, rng.randint(1, 99999), 0))  # IPC_PUSH

        if blk % 3 == 2:
            ops.append((8, 0, 0, 0, 0, 0, 0))  # TX_ABORT
        else:
            ops.append((7, 0, 0, 0, 0, 0, 0))  # TX_COMMIT

        if blk == 4:
            ops.append((21, 0, 0, 0, 0, 0, 0))  # BRIDGE_H2R
            ops.append((22, 1, 0, 0, 0, 0, 0))  # BRIDGE_R2K
            # Read bridge keys in a fresh snapshot
            sid = next_sid
            next_sid += 1
            events.append((len(ops), V98_EV_SNAP_BEGIN, sid, 0, 0))
            active_snaps.append(sid)
            for r in range(reg_dim):
                bk = (1 << 48) | (2 << 16) | r
                events.append((len(ops), V98_EV_SNAP_READ, sid, next_ridx, bk))
                next_ridx += 1
            ops.append((9, 0, 0, 0, 0, 0, 0))  # OP_SNAPSHOT
        elif blk == 8:
            # Close all readers briefly to test full EBR drain + fast-path re-entry
            while active_snaps:
                events.append((len(ops), V98_EV_SNAP_END, active_snaps.pop(0), 0, 0))
            for k in range(1, 17):
                ops.append((0, 0, 0, 0, k, 7777 + k, 0))
            # Pin pre-crash snapshot, then CRASH_RECOVER, then pin post-crash snapshot!
            pre_sid = next_sid
            next_sid += 1
            events.append((len(ops), V98_EV_SNAP_BEGIN, pre_sid, 0, 0))
            active_snaps.append(pre_sid)
            ops.append((10, 0, 0, 0, 0, 0, 0))  # CRASH_RECOVER
            post_sid = next_sid
            next_sid += 1
            events.append((len(ops), V98_EV_SNAP_BEGIN, post_sid, 0, 0))
            active_snaps.append(post_sid)
            for k in range(1, 25):
                events.append((len(ops), V98_EV_SNAP_READ, pre_sid, next_ridx, k))
                next_ridx += 1
                events.append((len(ops), V98_EV_SNAP_READ, post_sid, next_ridx, k))
                next_ridx += 1

        # Read across all currently active snapshots
        for sid in active_snaps:
            for _ in range(3):
                events.append((len(ops), V98_EV_SNAP_READ, sid, next_ridx, 1 + rng.randrange(64)))
                next_ridx += 1

    while active_snaps:
        events.append((len(ops), V98_EV_SNAP_END, active_snaps.pop(0), 0, 0))

    return ops, events, reg_dim


def _verify_against_oracles(
    res: Dict[str, Any],
    ops: List[FlatInst],
    events: List[MvccEvent],
    reg_dim: int,
    mvcc_oracle: Dict[str, Any] | None = None,
    v76_oracle: Dict[str, int] | None = None,
) -> Tuple[bool, bool, int]:
    if mvcc_oracle is None:
        mvcc_oracle = eval_v98_mvcc_oracle(ops, events, reg_dim=reg_dim)
    if v76_oracle is None:
        v76_oracle = eval_v76_flat_vm_oracle(ops, reg_dim=reg_dim)

    live_ok = _oracle_matches(res, v76_oracle) and _oracle_matches(res, mvcc_oracle["live"])
    got_reads = res.get("snapshot_read_results", [])
    exp_reads = mvcc_oracle["snapshot_reads"]
    snap_mismatches = 0
    if len(got_reads) != len(exp_reads):
        snap_mismatches = abs(len(got_reads) - len(exp_reads)) + 1
    else:
        for g, e in zip(got_reads, exp_reads):
            if g != e:
                snap_mismatches += 1
    snap_ok = snap_mismatches == 0
    return live_ok, snap_ok, snap_mismatches


def run_part_a_mvcc_regimes() -> Tuple[Dict[str, Any], int, int]:
    regime_names = [
        "oltp_plus_frequent_snapshots_64k",
        "hot_key_update_with_rolling_readers",
        "tx_abort_isolation_mvcc_stress",
        "mixed_htap_analytical_scan",
        "long_stalled_reader_gc_pin_negctrl",
        "write_heavy_no_readers_negctrl",
    ]
    variants = [
        ("stop_the_world_full_copy_baseline", V98_MODE_STW_FULL_COPY, 0, 0, SIMD_MODE_SSE2_128),
        ("mvcc_no_gc_always_log", V98_MODE_MVCC_NO_GC, 0, 0, SIMD_MODE_SSE2_128),
        ("mvcc_ebr_gc", V98_MODE_MVCC_EBR_GC, 1024, 0, SIMD_MODE_SSE2_128),
        ("mvcc_ebr_gc_fastpath", V98_MODE_MVCC_EBR_GC_FASTPATH, 1024, 1, SIMD_MODE_SSE2_128),
    ]

    out: Dict[str, Any] = {}
    checks = 0
    mismatches = 0
    all_zero_heap = True

    for r_idx, rname in enumerate(regime_names):
        ops, events, icap, mcap = gen_mvcc_workload(rname, seed=9810 + r_idx)
        n_snaps = sum(1 for ev in events if ev[1] == V98_EV_SNAP_BEGIN)
        n_reads = sum(1 for ev in events if ev[1] == V98_EV_SNAP_READ)

        mvcc_oracle = eval_v98_mvcc_oracle(ops, events, reg_dim=16)
        v76_oracle = eval_v76_flat_vm_oracle(ops, reg_dim=16)

        rres: Dict[str, Any] = {
            "n_ops": len(ops),
            "n_snapshots": n_snaps,
            "n_snapshot_reads": n_reads,
            "init_total_cap": icap,
            "max_total_cap": mcap,
            "variants": {},
        }
        e_trials = 7 if len(ops) >= 60000 else 11
        for vname, mode, gci, fp, sm in variants:
            r = run_v98_mvcc_bench(
                ops,
                events,
                reg_dim=16,
                n_shards=4,
                init_total_cap=icap,
                max_total_cap=mcap,
                mvcc_mode=mode,
                gc_interval_ops=gci,
                fastpath_bypass=fp,
                simd_mode=sm,
                n_exec_trials=e_trials,
                return_snapshot_reads=True,
            )
            live_ok, snap_ok, snap_mm = _verify_against_oracles(r, ops, events, 16, mvcc_oracle, v76_oracle)
            checks += 1
            if not (live_ok and snap_ok and r["slab_overflows"] == 0):
                mismatches += 1
            if r["heap_allocs_during_exec"] != 0:
                all_zero_heap = False

            rres["variants"][vname] = {
                "mvcc_mode_name": r["mvcc_mode_name"],
                "gc_interval_ops": r["gc_interval_ops"],
                "fastpath_bypass": bool(r["fastpath_bypass"]),
                "simd_backend_name": r["simd_backend_name"],
                "exec_p50_us": round(r["exec_p50_us"], 2),
                "exec_p95_us": round(r["exec_p95_us"], 2),
                "snap_begin_us": round(r["snap_begin_us"], 2),
                "snap_read_us": round(r["snap_read_us"], 2),
                "throughput_mops": round(r["throughput_mops"], 3),
                "peak_version_nodes": r["peak_version_nodes"],
                "live_version_nodes_end": r["live_version_nodes_end"],
                "total_nodes_allocated": r["total_nodes_allocated"],
                "total_nodes_reclaimed": r["total_nodes_reclaimed"],
                "ebr_runs": r["ebr_runs"],
                "fastpath_writes": r["fastpath_writes"],
                "mvcc_logged_writes": r["mvcc_logged_writes"],
                "avg_chain_steps": r["avg_chain_steps"],
                "max_chain_steps": r["max_chain_steps"],
                "heap_allocs_during_exec": r["heap_allocs_during_exec"],
                "live_oracle_exact": live_ok,
                "snap_oracle_exact": snap_ok,
                "snap_read_mismatches": snap_mm,
            }

        stw_p50 = rres["variants"]["stop_the_world_full_copy_baseline"]["exec_p50_us"]
        rres["speedup_vs_stw_baseline"] = {
            vname: round(stw_p50 / max(1e-3, rres["variants"][vname]["exec_p50_us"]), 3)
            for vname, _, _, _, _ in variants
        }
        out[rname] = rres

    return {"regimes": out, "all_zero_heap_allocs": all_zero_heap}, checks, mismatches


def run_part_b_verification() -> Tuple[Dict[str, Any], int, int]:
    checks = 0
    mismatches = 0
    snap_reads_verified_total = 0
    snap_read_mismatches_total = 0
    heap_allocs_total = 0

    for idx in range(10):
        ops, events, rdim = gen_adversarial_mvcc_holdout(seed=98000 + idx)
        mvcc_oracle = eval_v98_mvcc_oracle(ops, events, reg_dim=rdim)
        v76_oracle = eval_v76_flat_vm_oracle(ops, reg_dim=rdim)
        for n_sh in (1, 4):
            for mode, gci, fp, sm in (
                (V98_MODE_STW_FULL_COPY, 0, 0, SIMD_MODE_SCALAR),
                (V98_MODE_MVCC_NO_GC, 0, 0, SIMD_MODE_SWAR64),
                (V98_MODE_MVCC_EBR_GC, 64, 0, SIMD_MODE_SSE2_128),
                (V98_MODE_MVCC_EBR_GC_FASTPATH, 64, 1, SIMD_MODE_SSE2_128),
            ):
                r = run_v98_mvcc_bench(
                    ops,
                    events,
                    reg_dim=rdim,
                    n_shards=n_sh,
                    init_total_cap=512,
                    max_total_cap=8192,
                    mvcc_mode=mode,
                    gc_interval_ops=gci,
                    fastpath_bypass=fp,
                    simd_mode=sm,
                    n_exec_trials=1,
                    return_snapshot_reads=True,
                )
                live_ok, snap_ok, snap_mm = _verify_against_oracles(r, ops, events, rdim, mvcc_oracle, v76_oracle)
                checks += 1
                snap_reads_verified_total += len(mvcc_oracle["snapshot_reads"])
                snap_read_mismatches_total += snap_mm
                heap_allocs_total += r["heap_allocs_during_exec"]
                if not (live_ok and snap_ok and r["slab_overflows"] == 0):
                    mismatches += 1

    ebr_ok = test_v98_ebr_primitives()
    asan_ops, asan_events, asan_rdim = gen_adversarial_mvcc_holdout(seed=98999)
    asan = run_v98_asan_ubsan_check(asan_ops, asan_events, reg_dim=asan_rdim, n_shards=4)

    return {
        "mvcc_holdout_checks": checks,
        "mvcc_holdout_mismatches": mismatches,
        "snapshot_reads_verified_total": snap_reads_verified_total,
        "snapshot_read_mismatches_total": snap_read_mismatches_total,
        "ebr_primitives_pass": bool(ebr_ok),
        "heap_allocs_during_exec_total": heap_allocs_total,
        "asan_ubsan_pass": bool(asan["pass"]),
        "asan_stdout": asan.get("stdout", ""),
    }, checks, mismatches


def run_part_c_ood_meta_search() -> Tuple[Dict[str, Any], int, int]:
    # 12 policies: (gc_interval_ops, fastpath_bypass, simd_mode)
    gc_choices = [256, 1024, 4096]
    fp_choices = [0, 1]
    simd_choices = [SIMD_MODE_SCALAR, SIMD_MODE_SSE2_128]
    policies: List[Tuple[int, int, int]] = []
    for gci in gc_choices:
        for fp in fp_choices:
            for sm in simd_choices:
                policies.append((gci, fp, sm))

    features = [(math.log2(gci) / 12.0, float(fp), sm / 2.0) for (gci, fp, sm) in policies]

    train_suite = [
        ("train_oltp_snaps", *gen_mvcc_workload("oltp_plus_frequent_snapshots_64k", seed=98301)),
        ("train_hot_rolling", *gen_mvcc_workload("hot_key_update_with_rolling_readers", seed=98302)),
        ("train_write_no_readers", *gen_mvcc_workload("write_heavy_no_readers_negctrl", seed=98303)),
    ]
    ood_suite = [
        ("ood_oltp_snaps", *gen_mvcc_workload("oltp_plus_frequent_snapshots_64k", seed=98401)),
        ("ood_hot_rolling", *gen_mvcc_workload("hot_key_update_with_rolling_readers", seed=98402)),
        ("ood_htap_scan", *gen_mvcc_workload("mixed_htap_analytical_scan", seed=98403)),
        ("ood_write_no_readers", *gen_mvcc_workload("write_heavy_no_readers_negctrl", seed=98404)),
    ]

    checks = 0
    mismatches = 0

    def eval_suite(
        suite: List[Tuple[str, List[FlatInst], List[MvccEvent], int, int]],
        policy_list: List[Tuple[int, int, int, int]],
    ) -> List[Tuple[float, float, float]]:
        nonlocal checks, mismatches
        totals: List[Tuple[float, float, float]] = []
        for (mode, gci, fp, sm) in policy_list:
            tot_obj = 0.0
            tot_exec = 0.0
            tot_peak = 0.0
            for _, ops, events, icap, mcap in suite:
                r = run_v98_mvcc_bench(
                    ops,
                    events,
                    reg_dim=16,
                    n_shards=4,
                    init_total_cap=icap,
                    max_total_cap=mcap,
                    mvcc_mode=mode,
                    gc_interval_ops=gci,
                    fastpath_bypass=fp,
                    simd_mode=sm,
                    n_exec_trials=5,
                    return_snapshot_reads=False,
                )
                checks += 1
                if r["heap_allocs_during_exec"] != 0 or r["slab_overflows"] != 0:
                    mismatches += 1
                obj = r["exec_p50_us"] + 0.05 * r["peak_version_nodes"]
                tot_obj += obj
                tot_exec += r["exec_p50_us"]
                tot_peak += r["peak_version_nodes"]
            totals.append((tot_obj, tot_exec, tot_peak))
        return totals

    mvcc_pol_list = [
        (V98_MODE_MVCC_EBR_GC_FASTPATH if fp else V98_MODE_MVCC_EBR_GC, gci, fp, sm)
        for (gci, fp, sm) in policies
    ]
    train_tot = eval_suite(train_suite, mvcc_pol_list)
    ood_tot = eval_suite(ood_suite, mvcc_pol_list)
    stw_ood = eval_suite(ood_suite, [(V98_MODE_STW_FULL_COPY, 0, 0, SIMD_MODE_SSE2_128)])[0]
    nogc_ood = eval_suite(ood_suite, [(V98_MODE_MVCC_NO_GC, 0, 0, SIMD_MODE_SSE2_128)])[0]

    best_ood_idx = min(range(len(policies)), key=lambda i: ood_tot[i][0])
    ood_oracle_obj = ood_tot[best_ood_idx][0]

    budget = 8
    seeds = [101, 202, 303, 404, 505]
    algos = ["random_search", "evolutionary_es", "bayesian_gp_ei", "ucb1_bandit"]
    algo_results: Dict[str, Any] = {}

    for algo in algos:
        seed_objs = []
        seed_execs = []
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
                        gci, fp, sm = policies[p]
                        mut = rng.randrange(3)
                        if mut == 0:
                            gci = rng.choice(gc_choices)
                        elif mut == 1:
                            fp = 1 - fp
                        else:
                            sm = rng.choice(simd_choices)
                        cand = policies.index((gci, fp, sm))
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
            seed_objs.append(ood_tot[best_i][0])
            seed_execs.append(ood_tot[best_i][1])

        med_obj = statistics.median(seed_objs)
        med_exec = statistics.median(seed_execs)
        regret_pct = 100.0 * (med_obj - ood_oracle_obj) / max(1e-6, ood_oracle_obj)
        algo_results[algo] = {
            "ood_composite_obj": round(med_obj, 2),
            "ood_exec_p50_sum_us": round(med_exec, 2),
            "ood_regret_pct": round(regret_pct, 2),
            "improvement_vs_stw": round(stw_ood[0] / max(1e-6, med_obj), 3),
            "improvement_vs_nogc": round(nogc_ood[0] / max(1e-6, med_obj), 3),
            "per_seed_ood_obj": [round(x, 2) for x in seed_objs],
        }

    bg, bf, bs = policies[best_ood_idx]
    return {
        "n_policies": len(policies),
        "budget": budget,
        "seeds": seeds,
        "objective": "exec_p50_us + 0.05 * peak_version_nodes",
        "stw_sse2_ood_obj": round(stw_ood[0], 2),
        "stw_sse2_ood_exec_sum_us": round(stw_ood[1], 2),
        "mvcc_nogc_sse2_ood_obj": round(nogc_ood[0], 2),
        "mvcc_nogc_sse2_ood_peak_nodes_sum": round(nogc_ood[2], 1),
        "ood_best_policy": {
            "gc_interval_ops": bg,
            "fastpath_bypass": bool(bf),
            "simd_mode": SIMD_MODE_NAMES[bs],
            "ood_composite_obj": round(ood_oracle_obj, 2),
            "ood_exec_p50_sum_us": round(ood_tot[best_ood_idx][1], 2),
            "ood_peak_nodes_sum": round(ood_tot[best_ood_idx][2], 1),
            "improvement_vs_stw": round(stw_ood[0] / max(1e-6, ood_oracle_obj), 3),
            "improvement_vs_nogc": round(nogc_ood[0] / max(1e-6, ood_oracle_obj), 3),
        },
        "algorithms": algo_results,
    }, checks, mismatches


def main() -> None:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    gxx_ver = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]

    part_a, c1, m1 = run_part_a_mvcc_regimes()
    part_b, c2, m2 = run_part_b_verification()
    part_c, c3, m3 = run_part_c_ood_meta_search()

    total_checks = c1 + c2 + c3
    total_mismatches = m1 + m2 + m3

    summary = {
        "experiment_id": "GNO-V98-EPOCH-MVCC-SNAPSHOT-OS",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "platform": platform.platform(),
            "compiler": gxx_ver,
            "python": sys.version.split()[0],
            "cpu_cores": os.cpu_count(),
            "execution_domain": "cpu_emulated_x86_64",
            "physical_gpu_ready": False,
            "notes": "NO_NVCC, NO_Z3; 2-vCPU x86_64 container with SSE2; physical SM80/SM90 MVCC snapshot-reader + writer kernel measurements require NVIDIA GPU via `make sm80` / `make sm90`.",
        },
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
            **part_b,
        },
        "part_a_mvcc_regimes": part_a,
        "part_c_ood_meta_search": part_c,
        "htdcu": {
            "H": "Layering a zero-malloc pre-allocated Epoch-Based MVCC version slab (`GnoV98MvccSlab`) with O(1) snapshot pinning, Epoch-Based Reclamation (`gno_v98_ebr_reclaim`), and fast-path no-reader bypass cleanly on top of v9.2's 16-lane hardware SIMD SwissTable delivers major speedups over O(N) stop-the-world full-copy snapshots, keeps version chains & slab usage bounded under rolling readers, preserves 0/N bit-exact equivalence to both `eval_v98_mvcc_oracle` and `eval_v76_flat_vm_oracle` under TX aborts and crash recovery, and eliminates most MVCC write overhead when no readers are active.",
            "T": "Compared `stop_the_world_full_copy_baseline`, `mvcc_no_gc_always_log`, `mvcc_ebr_gc`, and `mvcc_ebr_gc_fastpath` across 6 MVCC regimes (64k OLTP+32 snapshots, hot-key rolling readers, 30% TX-abort isolation stress, mixed HTAP analytical scan, stalled-reader GC-pin negative control, and write-heavy 0-reader negative control); verified 80 adversarial MVCC+TX+abort+crash+EBR holdouts against both Pure-Python oracles + EBR/wrap-around/dirty-read primitives + 0 heap allocs + ASan/UBSan (-Wall -Wextra -Werror); ran 4-algorithm OOD meta-search (RS, ES, BO-GP-EI, UCB1, 5 seeds) over 12 (gc_interval_ops, fastpath_bypass, simd_mode) policies minimizing `exec_p50_us + 0.05 * peak_version_nodes`.",
            "D": "PASS if 0/N mismatches on both live and MVCC snapshot oracles, ebr_primitives_pass == true, heap_allocs_during_exec_total == 0, ASan/UBSan PASS, major speedup on `oltp_plus_frequent_snapshots_64k`, bounded slab/chains on `hot_key_update_with_rolling_readers`, honest GC-pin amplification reported on `long_stalled_reader_gc_pin_negctrl`, and honest logging tax + fast-path recovery reported on `write_heavy_no_readers_negctrl`.",
            "C": "Reported empirically from measured Part A/B/C runs in this summary.",
            "U": "Measured on 2 vCPUs (`execution_domain=cpu_emulated_x86_64`, `physical_gpu_ready=false`, `NO_NVCC`, `NO_Z3`); physical CUDA SM80/SM90 parallel snapshot-reader + writer kernel latency requires NVIDIA GPU hardware (`make sm80` / `make sm90`).",
        },
        "artifact_sha256_prefix12": {
            "experiments/v98/gno_v98_epoch_mvcc_os.cuh": _sha256_prefix(os.path.join(exp_dir, "gno_v98_epoch_mvcc_os.cuh")),
            "experiments/v98/gno_v98_bridge.cpp": _sha256_prefix(os.path.join(exp_dir, "gno_v98_bridge.cpp")),
            "experiments/v98/runtime.py": _sha256_prefix(os.path.join(exp_dir, "runtime.py")),
            "experiments/v98/experiment.py": _sha256_prefix(os.path.join(exp_dir, "experiment.py")),
            "experiments/v98/Makefile": _sha256_prefix(os.path.join(exp_dir, "Makefile")),
        },
    }

    out_path = os.path.join(exp_dir, "summary-v98.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    summary["artifact_sha256_prefix12"]["experiments/v98/summary-v98.json"] = _sha256_prefix(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "verification": summary["verification"],
        "part_a_regimes": {
            k: {
                "exec_p50_us": {vn: vv["exec_p50_us"] for vn, vv in v["variants"].items()},
                "snap_begin_us": {vn: vv["snap_begin_us"] for vn, vv in v["variants"].items()},
                "peak_version_nodes": {vn: vv["peak_version_nodes"] for vn, vv in v["variants"].items()},
                "avg_chain_steps": {vn: vv["avg_chain_steps"] for vn, vv in v["variants"].items()},
                "max_chain_steps": {vn: vv["max_chain_steps"] for vn, vv in v["variants"].items()},
                "speedup_vs_stw_baseline": v["speedup_vs_stw_baseline"],
            }
            for k, v in part_a["regimes"].items()
        },
        "part_c": {
            "stw_sse2_ood_obj": part_c["stw_sse2_ood_obj"],
            "mvcc_nogc_sse2_ood_obj": part_c["mvcc_nogc_sse2_ood_obj"],
            "ood_best_policy": part_c["ood_best_policy"],
            "algorithms": part_c["algorithms"],
        },
    }, indent=2))

    if (
        total_mismatches != 0
        or not part_b["asan_ubsan_pass"]
        or not part_b["ebr_primitives_pass"]
        or part_b["heap_allocs_during_exec_total"] != 0
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
