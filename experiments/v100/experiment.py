"""GPU-Native OS v10.0 (`GNO-V100-PERSISTENT-WAL-CHECKPOINT-OS`):
1. Part A (6 WAL & Checkpoint Regimes — `unlogged_v92_baseline` vs `wal_sync_k1` vs
   `wal_group_commit_k16` vs `wal_group_commit_k64_ckpt`):
   - oltp_tx_group_commit_64k (2,000 TXs = 64k ops; throughput speedup & per-TX latency)
   - crash_recovery_after_long_history (64k ops + crash; full WAL replay vs ckpt+truncation)
   - hot_key_updates_with_periodic_ckpt (256 hot keys x 100 updates + periodic ckpt)
   - mixed_tx_commit_abort_durability (30% TX aborts + commits + crash; zero abort leakage)
   - sync_k1_every_op_fence_negctrl (HONEST NEGATIVE CONTROL: per-TX K=1 fence collapse)
   - corrupted_torn_wal_fault_injection_negctrl (HONEST NEGATIVE CONTROL: 64 crash/fault scenarios)
2. Part B: 80 adversarial durability + crash + torn-write + bit-flip + TX/abort holdouts
   verified 0/N bit-exact against `eval_v100_wal_durability_oracle` (and `eval_v76_flat_vm_oracle`
   for clean non-crash runs) + `wal_primitives_pass == true` + `corruptions_detected == corruptions_injected`
   + `heap_allocs_during_exec_total == 0` + ASan/UBSan PASS.
3. Part C: 4-Algorithm OOD Meta-Search (`RS`, `ES`, `BO-GP-EI`, `UCB1-Bandit`, 5 seeds, disjoint
   Train vs OOD) over 12 `(group_commit_k, ckpt_interval_tx, simd_mode)` policies minimizing
   `exec_p50_us + 2.0 * recovery_p50_us + 0.002 * peak_wal_bytes`.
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

from experiments.v60.oracle_v60 import (
    OP_ADD,
    OP_CAS,
    OP_DEL,
    OP_GET,
    OP_IPC_PUSH,
    OP_PUT,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
)
from experiments.v73.dag_compiler import (
    OP_BRIDGE_HASH_TO_REGS,
    OP_BRIDGE_REGS_TO_KV,
    OP_MAT_BASE,
    FlatInst,
)
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v86.experiment import _gp_ei_select
from experiments.v92.runtime import (
    SIMD_MODE_NAMES,
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)
from experiments.v100.runtime import (
    V100_FAULT_BITFLIP_HEADER,
    V100_FAULT_BITFLIP_PAYLOAD,
    V100_FAULT_NAMES,
    V100_FAULT_NONE,
    V100_FAULT_TORN_WRITE,
    V100_FAULT_UNCOMMITTED_TAIL,
    V100_MODE_NAMES,
    V100_MODE_UNLOGGED,
    V100_MODE_WAL_GC_K16,
    V100_MODE_WAL_GC_K64_CKPT,
    V100_MODE_WAL_SYNC_K1,
    eval_v100_wal_durability_oracle,
    run_v100_asan_ubsan_check,
    run_v100_wal_bench,
    test_v100_wal_primitives,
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


def _wal_oracle_matches(res: Dict[str, Any], ora: Dict[str, Any], check_recovery: bool = True) -> bool:
    live_ok = (
        res["live_kv_hash"] == ora["live_kv_hash"]
        and res["live_reg_hash"] == ora["live_reg_hash"]
        and res["live_vm_digest"] == ora["live_vm_digest"]
        and res["live_ipc_xor"] == ora["live_ipc_xor"]
        and res["tx_commits"] == ora["tx_commits"]
        and res["tx_aborts"] == ora["tx_aborts"]
    )
    if not live_ok:
        return False
    if not check_recovery:
        return True
    return (
        res["rec_kv_hash"] == ora["rec_kv_hash"]
        and res["rec_reg_hash"] == ora["rec_reg_hash"]
        and res["rec_vm_digest"] == ora["rec_vm_digest"]
        and res["rec_ipc_xor"] == ora["rec_ipc_xor"]
        and res["fault_injected"] == ora["fault_injected"]
        and res["corruption_detected"] == ora["corruption_detected"]
        and res["frames_recovered"] == ora["frames_recovered"]
        and res["records_replayed"] == ora["records_replayed"]
    )


def _v76_oracle_matches(res: Dict[str, Any], ora76: Dict[str, int]) -> bool:
    return (
        res["live_kv_hash"] == ora76["kv_hash"]
        and res["live_reg_hash"] == ora76["reg_hash"]
        and res["live_vm_digest"] == ora76["vm_digest"]
        and res["live_ipc_xor"] == ora76["ipc_xor"]
        and res["tx_commits"] == ora76["tx_commits"]
        and res["tx_aborts"] == ora76["tx_aborts"]
    )


def gen_wal_workload(regime: str, seed: int = 10001) -> Tuple[List[FlatInst], int, int]:
    """Generates deterministic `(ops, init_cap, max_cap)` workloads for v10.0 regimes."""
    rng = random.Random(seed)
    ops: List[FlatInst] = []

    if regime == "oltp_tx_group_commit_64k":
        # 2,000 committed TXs x 32 ops = 64,000 KV ops across 16,384 keys
        n_keys = 16384
        for tx in range(2000):
            ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
            for j in range(32):
                k = 1000 + rng.randrange(n_keys)
                m = j & 7
                if m < 5:
                    ops.append((OP_PUT, 0, 0, 0, k, rng.randint(1, 1_000_000), 0))
                elif m < 7:
                    ops.append((OP_ADD, 0, 0, 0, k, rng.randint(1, 64), 0))
                else:
                    ops.append((OP_DEL, 0, 0, 0, k, 0, 0))
            ops.append((OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))
        return ops, 65536, 131072

    if regime == "crash_recovery_after_long_history":
        # 2,000 committed TXs x 32 ops = 64,000 KV ops across 4,096 keys + crash at end
        n_keys = 4096
        for tx in range(2000):
            ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
            for j in range(32):
                k = 2000 + rng.randrange(n_keys)
                ops.append((OP_PUT if (j & 3) != 3 else OP_ADD, 0, 0, 0, k, rng.randint(1, 500_000), 0))
            ops.append((OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))
        return ops, 32768, 65536

    if regime == "hot_key_updates_with_periodic_ckpt":
        # 256 hot keys updated 100x each (800 TXs x 32 ops = 25,600 updates)
        n_hot = 256
        for tx in range(800):
            ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
            for j in range(32):
                k = 5000 + ((tx * 32 + j) % n_hot)
                ops.append((OP_PUT if (tx & 1) == 0 else OP_ADD, 0, 0, 0, k, (tx + 1) * 17 + j, 0))
            ops.append((OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))
        return ops, 4096, 8192

    if regime == "mixed_tx_commit_abort_durability":
        # 1,000 TXs x 32 ops = 32,000 KV ops with 30% TX aborts + 70% commits
        n_keys = 4096
        for tx in range(1000):
            ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
            for j in range(32):
                k = 8000 + rng.randrange(n_keys)
                m = j % 5
                if m < 3:
                    ops.append((OP_PUT, 0, 0, 0, k, rng.randint(1, 999_999), 0))
                elif m == 3:
                    ops.append((OP_ADD, 0, 0, 0, k, rng.randint(1, 32), 0))
                else:
                    ops.append((OP_DEL, 0, 0, 0, k, 0, 0))
            if (tx % 10) < 3:
                ops.append((OP_TX_ABORT, 0, 0, 0, 0, 0, 0))
            else:
                ops.append((OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))
        return ops, 32768, 65536

    if regime == "sync_k1_every_op_fence_negctrl":
        # 4,000 short 4-op TXs = 16,000 ops exposing K=1 per-TX durability fence collapse
        n_keys = 4096
        for tx in range(4000):
            ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
            for j in range(4):
                k = 12000 + rng.randrange(n_keys)
                ops.append((OP_PUT, 0, 0, 0, k, tx * 10 + j, 0))
            ops.append((OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))
        return ops, 32768, 65536

    if regime == "corrupted_torn_wal_fault_injection_negctrl":
        # Compact 48-TX x 8-op = 384-op workload for 64 adversarial fault scenarios
        n_keys = 256
        for tx in range(48):
            ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
            for j in range(8):
                k = 20000 + rng.randrange(n_keys)
                ops.append((OP_PUT if (j & 1) == 0 else OP_ADD, 0, 0, 0, k, rng.randint(1, 100_000), 0))
            if tx % 6 == 5:
                ops.append((OP_TX_ABORT, 0, 0, 0, 0, 0, 0))
            else:
                ops.append((OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))
        return ops, 4096, 8192

    raise ValueError(f"Unknown regime: {regime}")


def run_part_a(n_exec_trials: int = 5) -> Dict[str, Any]:
    regimes_out: Dict[str, Any] = {}
    total_checks = 0
    total_mismatches = 0

    regime_specs = [
        # (name, fence_cycles, ckpt_interval_for_k64, simulate_crash)
        ("oltp_tx_group_commit_64k", 1024, 512, True),
        ("crash_recovery_after_long_history", 64, 256, True),
        ("hot_key_updates_with_periodic_ckpt", 64, 100, True),
        ("mixed_tx_commit_abort_durability", 64, 200, True),
        ("sync_k1_every_op_fence_negctrl", 512, 512, True),
    ]

    for idx, (rname, fence_cyc, ckpt_int, sim_crash) in enumerate(regime_specs):
        ops, icap, mcap = gen_wal_workload(rname, seed=10010 + idx)
        variant_specs = [
            ("unlogged_v92_baseline", V100_MODE_UNLOGGED, 1, 0, False),
            ("wal_sync_k1", V100_MODE_WAL_SYNC_K1, 1, 0, sim_crash),
            ("wal_group_commit_k16", V100_MODE_WAL_GC_K16, 16, 0, sim_crash),
            ("wal_group_commit_k64_ckpt", V100_MODE_WAL_GC_K64_CKPT, 64, ckpt_int, sim_crash),
        ]
        variants_out: Dict[str, Any] = {}
        ora_v76 = eval_v76_flat_vm_oracle(ops, reg_dim=16)

        for vname, wmode, gck, cint, scrash in variant_specs:
            res = run_v100_wal_bench(
                ops,
                reg_dim=16,
                n_shards=8,
                init_total_cap=icap,
                max_total_cap=mcap,
                wal_mode=wmode,
                group_commit_k=gck,
                flush_bytes=1 << 20,
                ckpt_interval_tx=cint,
                commit_fence_cycles=fence_cyc,
                simd_mode=SIMD_MODE_SSE2_128,
                simulate_crash=scrash,
                fault_mode=V100_FAULT_NONE,
                n_exec_trials=n_exec_trials,
            )
            ora = eval_v100_wal_durability_oracle(
                ops,
                reg_dim=16,
                wal_mode=wmode,
                group_commit_k=gck,
                flush_bytes=1 << 20,
                ckpt_interval_tx=cint,
                simulate_crash=scrash,
                fault_mode=V100_FAULT_NONE,
            )
            ok = _wal_oracle_matches(res, ora, check_recovery=scrash) and _v76_oracle_matches(res, ora_v76)
            total_checks += 1
            if not ok:
                total_mismatches += 1
            variants_out[vname] = {
                "exec_p50_us": round(res["exec_p50_us"], 3),
                "exec_p95_us": round(res["exec_p95_us"], 3),
                "recovery_p50_us": round(res["recovery_p50_us"], 3),
                "throughput_mops": round(res["throughput_mops"], 3),
                "tx_commit_latency_us": round(res["tx_commit_latency_us"], 3),
                "frames_written": res["frames_written"],
                "records_logged": res["records_logged"],
                "peak_wal_bytes": res["peak_wal_bytes"],
                "wal_bytes_at_crash": res["wal_bytes_at_crash"],
                "fence_count": res["fence_count"],
                "checkpoints_taken": res["checkpoints_taken"],
                "truncations": res["truncations"],
                "ckpt_kv_restored": res["ckpt_kv_restored"],
                "records_replayed": res["records_replayed"],
                "heap_allocs_during_exec": res["heap_allocs_during_exec"],
                "durable": wmode != V100_MODE_UNLOGGED,
                "oracle_match": ok,
            }

        k1_exec = max(variants_out["wal_sync_k1"]["exec_p50_us"], 1e-6)
        unlog_exec = max(variants_out["unlogged_v92_baseline"]["exec_p50_us"], 1e-6)
        k1_rec = max(variants_out["wal_sync_k1"]["recovery_p50_us"], 1e-6)
        k64_rec = max(variants_out["wal_group_commit_k64_ckpt"]["recovery_p50_us"], 1e-6)

        regimes_out[rname] = {
            "n_insts": len(ops),
            "commit_fence_cycles": fence_cyc,
            "variants": variants_out,
            "group_commit_k16_speedup_vs_k1": round(k1_exec / max(variants_out["wal_group_commit_k16"]["exec_p50_us"], 1e-6), 3),
            "group_commit_k64_ckpt_speedup_vs_k1": round(k1_exec / max(variants_out["wal_group_commit_k64_ckpt"]["exec_p50_us"], 1e-6), 3),
            "k1_slowdown_vs_unlogged": round(k1_exec / unlog_exec, 3),
            "k64_ckpt_recovery_speedup_vs_full_wal": round(k1_rec / k64_rec, 3),
            "k64_ckpt_peak_wal_reduction_ratio": round(
                variants_out["wal_sync_k1"]["peak_wal_bytes"]
                / max(1, variants_out["wal_group_commit_k64_ckpt"]["peak_wal_bytes"]),
                3,
            ),
        }

    # Regime 6: Honest Negative Control — 64 Fault-Injection Crash Scenarios
    fault_ops, ficap, fmcap = gen_wal_workload("corrupted_torn_wal_fault_injection_negctrl", seed=10099)
    fault_modes_cycle = [
        V100_FAULT_TORN_WRITE,
        V100_FAULT_BITFLIP_HEADER,
        V100_FAULT_BITFLIP_PAYLOAD,
        V100_FAULT_UNCOMMITTED_TAIL,
    ]
    fi_injected = 0
    fi_detected = 0
    fi_silent_accepted = 0
    fi_mismatches = 0
    fi_by_type: Dict[str, Dict[str, int]] = {
        V100_FAULT_NAMES[m]: {"injected": 0, "detected": 0, "oracle_mismatches": 0}
        for m in fault_modes_cycle
    }
    fi_rec_times: List[float] = []

    for sidx in range(64):
        fmode = fault_modes_cycle[sidx % 4]
        gck = 1 if (sidx % 3 == 0) else (4 if sidx % 3 == 1 else 8)
        cint = 0 if (sidx % 2 == 0) else 12
        wmode = V100_MODE_WAL_GC_K64_CKPT if cint > 0 else (V100_MODE_WAL_SYNC_K1 if gck == 1 else V100_MODE_WAL_GC_K16)
        fframe = (sidx // 4) % 5
        foff = (sidx * 19 + 7) % 127
        fmask = 1 << (sidx % 8)

        res = run_v100_wal_bench(
            fault_ops,
            reg_dim=16,
            n_shards=4,
            init_total_cap=ficap,
            max_total_cap=fmcap,
            wal_mode=wmode,
            group_commit_k=gck,
            flush_bytes=1 << 20,
            ckpt_interval_tx=cint,
            commit_fence_cycles=0,
            simd_mode=SIMD_MODE_SSE2_128,
            simulate_crash=True,
            fault_mode=fmode,
            fault_frame_idx=fframe,
            fault_byte_offset=foff,
            fault_bit_mask=fmask,
            n_exec_trials=1,
        )
        ora = eval_v100_wal_durability_oracle(
            fault_ops,
            reg_dim=16,
            wal_mode=wmode,
            group_commit_k=gck,
            flush_bytes=1 << 20,
            ckpt_interval_tx=cint,
            simulate_crash=True,
            fault_mode=fmode,
            fault_frame_idx=fframe,
            fault_byte_offset=foff,
            fault_bit_mask=fmask,
        )
        ok = _wal_oracle_matches(res, ora, check_recovery=True)
        total_checks += 1
        if not ok:
            total_mismatches += 1
            fi_mismatches += 1
        fname = V100_FAULT_NAMES[fmode]
        fi_injected += res["fault_injected"]
        fi_detected += res["corruption_detected"]
        fi_by_type[fname]["injected"] += res["fault_injected"]
        fi_by_type[fname]["detected"] += res["corruption_detected"]
        if not ok:
            fi_by_type[fname]["oracle_mismatches"] += 1
        if res["fault_injected"] == 1 and res["corruption_detected"] == 0:
            fi_silent_accepted += 1
        fi_rec_times.append(res["recovery_p50_us"])

    regimes_out["corrupted_torn_wal_fault_injection_negctrl"] = {
        "n_scenarios": 64,
        "corruptions_injected": fi_injected,
        "corruptions_detected": fi_detected,
        "detection_rate": round(fi_detected / max(1, fi_injected), 6),
        "silent_corruptions_accepted": fi_silent_accepted,
        "oracle_mismatches": fi_mismatches,
        "recovery_p50_us": round(statistics.median(fi_rec_times), 3),
        "by_fault_type": fi_by_type,
    }

    return {
        "regimes": regimes_out,
        "part_a_oracle_checks": total_checks,
        "part_a_oracle_mismatches": total_mismatches,
    }


def run_part_b_holdouts() -> Dict[str, Any]:
    """80 adversarial durability + crash + torn-write + bit-flip + TX/abort holdouts."""
    prim = test_v100_wal_primitives()
    n_holdouts = 80
    mismatches = 0
    v76_checks = 0
    v76_mismatches = 0
    heap_allocs_total = 0
    corruptions_injected = 0
    corruptions_detected = 0

    for h in range(n_holdouts):
        rng = random.Random(101000 + h)
        ops: List[FlatInst] = []
        n_keys = 64 + (h % 5) * 64
        n_tx = 8 + (h % 12)
        leave_open_tx = (h % 10 == 9)

        # Mix of auto-commit ops, TXs with aborts, CAS, DEL, IPC, MAT, BRIDGE
        for pre in range(4):
            ops.append((OP_PUT, 0, 0, 0, 1 + pre, rng.randint(1, 5000), 0))
        if h % 4 == 0:
            ops.append((OP_MAT_BASE + 0, 0, 0, 0, 0, rng.randint(1, 999), 0))
            ops.append((OP_MAT_BASE + 1, 1, 0, 0, 0, rng.randint(1, 999), 0))
            ops.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
            ops.append((OP_BRIDGE_REGS_TO_KV, h & 0x7F, 0, 0, 0, 0, 0))

        for tx in range(n_tx):
            ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
            for j in range(6 + (tx % 5)):
                k = 1 + rng.randrange(n_keys)
                r = rng.randrange(10)
                if r < 4:
                    ops.append((OP_PUT, 0, 0, 0, k, rng.randint(1, 100000), 0))
                elif r < 6:
                    ops.append((OP_ADD, 0, 0, 0, k, rng.randint(1, 50), 0))
                elif r == 6:
                    ops.append((OP_CAS, 0, 0, 0, k, rng.randint(1, 1000), rng.randint(1, 1000)))
                elif r == 7:
                    ops.append((OP_DEL, 0, 0, 0, k, 0, 0))
                elif r == 8:
                    ops.append((OP_GET, 0, 0, 0, k, 0, 0))
                else:
                    ops.append((OP_IPC_PUSH, j & 7, tx & 7, 0, 0, rng.randint(1, 99999), 0))
            if tx % 4 == 3:
                ops.append((OP_TX_ABORT, 0, 0, 0, 0, 0, 0))
            else:
                ops.append((OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))

        if leave_open_tx:
            # Uncommitted TX tail at crash!
            ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
            for j in range(5):
                ops.append((OP_PUT, 0, 0, 0, 50000 + j, 777000 + j, 0))

        # Select fault mode (50% clean crash, 50% injected fault)
        if h < 20:
            fmode = V100_FAULT_NONE
        elif h < 35:
            fmode = V100_FAULT_TORN_WRITE
        elif h < 50:
            fmode = V100_FAULT_BITFLIP_HEADER
        elif h < 65:
            fmode = V100_FAULT_BITFLIP_PAYLOAD
        else:
            fmode = V100_FAULT_UNCOMMITTED_TAIL

        gck = [1, 4, 8, 16][h % 4]
        cint = [0, 3, 6, 0][h % 4]
        wmode = V100_MODE_WAL_GC_K64_CKPT if cint > 0 else (V100_MODE_WAL_SYNC_K1 if gck == 1 else V100_MODE_WAL_GC_K16)
        smode = [SIMD_MODE_SCALAR, SIMD_MODE_SWAR64, SIMD_MODE_SSE2_128][h % 3]
        fframe = (h // 3) % 4
        foff = (h * 29 + 3) % 97
        fmask = 1 << (h % 8)

        res = run_v100_wal_bench(
            ops,
            reg_dim=16,
            n_shards=4,
            init_total_cap=4096,
            max_total_cap=8192,
            wal_mode=wmode,
            group_commit_k=gck,
            flush_bytes=1 << 20,
            ckpt_interval_tx=cint,
            commit_fence_cycles=0,
            simd_mode=smode,
            simulate_crash=True,
            fault_mode=fmode,
            fault_frame_idx=fframe,
            fault_byte_offset=foff,
            fault_bit_mask=fmask,
            n_exec_trials=1,
        )
        ora = eval_v100_wal_durability_oracle(
            ops,
            reg_dim=16,
            wal_mode=wmode,
            group_commit_k=gck,
            flush_bytes=1 << 20,
            ckpt_interval_tx=cint,
            simulate_crash=True,
            fault_mode=fmode,
            fault_frame_idx=fframe,
            fault_byte_offset=foff,
            fault_bit_mask=fmask,
        )
        heap_allocs_total += res["heap_allocs_during_exec"]
        corruptions_injected += res["fault_injected"]
        corruptions_detected += res["corruption_detected"]

        if not _wal_oracle_matches(res, ora, check_recovery=True):
            mismatches += 1

        if fmode == V100_FAULT_NONE and not leave_open_tx:
            ora76 = eval_v76_flat_vm_oracle(ops, reg_dim=16)
            v76_checks += 1
            if not _v76_oracle_matches(res, ora76) or res["rec_vm_digest"] != ora76["vm_digest"]:
                v76_mismatches += 1

    # ASan + UBSan check on a rich mixed workload
    asan_ops, _, _ = gen_wal_workload("corrupted_torn_wal_fault_injection_negctrl", seed=10077)
    asan_res = run_v100_asan_ubsan_check(asan_ops, reg_dim=16, n_shards=4)

    return {
        "wal_primitives_pass": bool(prim["pass"]),
        "wal_primitives_rc": int(prim["rc"]),
        "holdout_count": n_holdouts,
        "holdout_mismatches": mismatches,
        "clean_v76_cross_checks": v76_checks,
        "clean_v76_mismatches": v76_mismatches,
        "corruptions_injected": corruptions_injected,
        "corruptions_detected": corruptions_detected,
        "heap_allocs_during_exec_total": heap_allocs_total,
        "asan_ubsan_pass": bool(asan_res["pass"]),
        "asan_ubsan_stdout": asan_res.get("stdout", ""),
    }


def run_part_c_ood_meta_search() -> Dict[str, Any]:
    """4-Algorithm OOD Meta-Search (RS, ES, BO-GP-EI, UCB1-Bandit, 5 seeds, disjoint Train vs OOD)
    over 12 `(group_commit_k, ckpt_interval_tx, simd_mode)` policies minimizing:
        exec_p50_us + 2.0 * recovery_p50_us + 0.002 * peak_wal_bytes
    """
    policies: List[Tuple[int, int, int]] = [
        (1, 0, SIMD_MODE_SCALAR),
        (1, 0, SIMD_MODE_SSE2_128),
        (1, 256, SIMD_MODE_SSE2_128),
        (16, 0, SIMD_MODE_SCALAR),
        (16, 0, SIMD_MODE_SWAR64),
        (16, 0, SIMD_MODE_SSE2_128),
        (16, 128, SIMD_MODE_SSE2_128),
        (16, 512, SIMD_MODE_SSE2_128),
        (64, 0, SIMD_MODE_SSE2_128),
        (64, 128, SIMD_MODE_SWAR64),
        (64, 128, SIMD_MODE_SSE2_128),
        (64, 512, SIMD_MODE_SSE2_128),
    ]
    assert len(policies) == 12

    train_regimes = [
        ("oltp_tx_group_commit_64k", 10201, 256),
        ("hot_key_updates_with_periodic_ckpt", 10202, 64),
        ("mixed_tx_commit_abort_durability", 10203, 64),
    ]
    ood_regimes = [
        ("crash_recovery_after_long_history", 10301, 128),
        ("sync_k1_every_op_fence_negctrl", 10302, 256),
    ]

    def _eval_split(split_specs: List[Tuple[str, int, int]]) -> Dict[int, Dict[str, float]]:
        workloads = [(rname, fence, gen_wal_workload(rname, seed=sd)) for rname, sd, fence in split_specs]
        scores: Dict[int, Dict[str, float]] = {}
        for pid, (gck, cint, smode) in enumerate(policies):
            wmode = (
                V100_MODE_WAL_GC_K64_CKPT
                if cint > 0
                else (V100_MODE_WAL_SYNC_K1 if gck == 1 else V100_MODE_WAL_GC_K16)
            )
            objs: List[float] = []
            execs: List[float] = []
            recs: List[float] = []
            wals: List[float] = []
            for _rname, fence, (ops, icap, mcap) in workloads:
                res = run_v100_wal_bench(
                    ops,
                    reg_dim=16,
                    n_shards=8,
                    init_total_cap=icap,
                    max_total_cap=mcap,
                    wal_mode=wmode,
                    group_commit_k=gck,
                    flush_bytes=1 << 20,
                    ckpt_interval_tx=cint,
                    commit_fence_cycles=fence,
                    simd_mode=smode,
                    simulate_crash=True,
                    fault_mode=V100_FAULT_NONE,
                    n_exec_trials=3,
                )
                obj = res["exec_p50_us"] + 2.0 * res["recovery_p50_us"] + 0.002 * float(res["peak_wal_bytes"])
                objs.append(obj)
                execs.append(res["exec_p50_us"])
                recs.append(res["recovery_p50_us"])
                wals.append(float(res["peak_wal_bytes"]))
            scores[pid] = {
                "obj": round(statistics.mean(objs), 3),
                "exec_p50_us": round(statistics.mean(execs), 3),
                "recovery_p50_us": round(statistics.mean(recs), 3),
                "peak_wal_bytes": round(statistics.mean(wals), 1),
            }
        return scores

    train_tbl = _eval_split(train_regimes)
    ood_tbl = _eval_split(ood_regimes)

    feats: List[List[float]] = [
        [math.log2(gck) / 6.0, (1.0 if cint > 0 else 0.0), cint / 512.0, smode / 2.0]
        for gck, cint, smode in policies
    ]

    budget = 6
    n_seeds = 5
    alg_results: Dict[str, Dict[str, Any]] = {}

    for alg in ("RS", "ES", "BO-GP-EI", "UCB1-Bandit"):
        ood_vals: List[float] = []
        chosen_pids: List[int] = []
        for s in range(n_seeds):
            rng = random.Random(10500 + s * 31 + hash(alg) % 997)
            seen: List[int] = []
            seen_y: List[float] = []

            if alg == "RS":
                cands = list(range(len(policies)))
                rng.shuffle(cands)
                seen = cands[:budget]
                seen_y = [train_tbl[p]["obj"] for p in seen]
            elif alg == "ES":
                cur = rng.randrange(len(policies))
                seen.append(cur)
                seen_y.append(train_tbl[cur]["obj"])
                while len(seen) < budget:
                    # Mutate one axis to nearest unseen neighbor
                    rem = [p for p in range(len(policies)) if p not in seen]
                    rem.sort(key=lambda p: sum(abs(a - b) for a, b in zip(feats[p], feats[cur])))
                    nxt = rem[rng.randrange(min(3, len(rem)))]
                    seen.append(nxt)
                    seen_y.append(train_tbl[nxt]["obj"])
                    if train_tbl[nxt]["obj"] < train_tbl[cur]["obj"]:
                        cur = nxt
            elif alg == "BO-GP-EI":
                p0 = rng.randrange(len(policies))
                seen.append(p0)
                seen_y.append(train_tbl[p0]["obj"])
                ev = [(p0, train_tbl[p0]["obj"])]
                while len(seen) < budget:
                    nxt = _gp_ei_select(ev, feats, rng)
                    seen.append(nxt)
                    seen_y.append(train_tbl[nxt]["obj"])
                    ev.append((nxt, train_tbl[nxt]["obj"]))
            elif alg == "UCB1-Bandit":
                counts = [0] * len(policies)
                sums = [0.0] * len(policies)
                # Normalize rewards to [0, 1] for UCB1 exploration
                max_obj = max(v["obj"] for v in train_tbl.values())
                min_obj = min(v["obj"] for v in train_tbl.values())
                span = max(1e-6, max_obj - min_obj)
                order = list(range(len(policies)))
                rng.shuffle(order)
                for step in range(budget):
                    if step < 3:
                        arm = order[step]
                    else:
                        best_arm = -1
                        best_ucb = -1e18
                        for arm_i in range(len(policies)):
                            if counts[arm_i] == 0:
                                ucb = 1e9 + rng.random()
                            else:
                                mean_r = sums[arm_i] / counts[arm_i]
                                ucb = mean_r + math.sqrt(2.0 * math.log(step + 1) / counts[arm_i])
                            if ucb > best_ucb:
                                best_ucb = ucb
                                best_arm = arm_i
                        arm = best_arm
                    y = train_tbl[arm]["obj"]
                    r = (max_obj - y) / span
                    counts[arm] += 1
                    sums[arm] += r
                    seen.append(arm)
                    seen_y.append(y)

            best_pid = seen[seen_y.index(min(seen_y))]
            chosen_pids.append(best_pid)
            ood_vals.append(ood_tbl[best_pid]["obj"])

        alg_results[alg] = {
            "ood_obj_mean": round(statistics.mean(ood_vals), 3),
            "ood_obj_median": round(statistics.median(ood_vals), 3),
            "ood_obj_best": round(min(ood_vals), 3),
            "chosen_policy_ids": chosen_pids,
        }

    best_ood_pid = min(ood_tbl, key=lambda pid: ood_tbl[pid]["obj"])
    best_gck, best_cint, best_sm = policies[best_ood_pid]
    sync_k1_sse2_pid = 1  # (1, 0, SSE2_128)

    return {
        "objective_formula": "exec_p50_us + 2.0 * recovery_p50_us + 0.002 * peak_wal_bytes",
        "n_policies": len(policies),
        "budget": budget,
        "n_seeds": n_seeds,
        "policies": [
            {
                "policy_id": pid,
                "group_commit_k": gck,
                "ckpt_interval_tx": cint,
                "simd_mode": SIMD_MODE_NAMES[smode],
                "train": train_tbl[pid],
                "ood": ood_tbl[pid],
            }
            for pid, (gck, cint, smode) in enumerate(policies)
        ],
        "sync_k1_sse2_ood_obj": ood_tbl[sync_k1_sse2_pid]["obj"],
        "ood_best_policy": {
            "policy_id": best_ood_pid,
            "group_commit_k": best_gck,
            "ckpt_interval_tx": best_cint,
            "simd_mode": SIMD_MODE_NAMES[best_sm],
            "ood_obj": ood_tbl[best_ood_pid]["obj"],
        },
        "algorithms": alg_results,
    }


def main() -> None:
    exp_dir = os.path.dirname(os.path.abspath(__file__))
    gxx_ver = subprocess.run(["g++", "--version"], capture_output=True, text=True, check=False).stdout.splitlines()[0]

    part_a = run_part_a(n_exec_trials=5)
    part_b = run_part_b_holdouts()
    part_c = run_part_c_ood_meta_search()

    total_checks = part_a["part_a_oracle_checks"] + part_b["holdout_count"] + part_b["clean_v76_cross_checks"]
    total_mismatches = part_a["part_a_oracle_mismatches"] + part_b["holdout_mismatches"] + part_b["clean_v76_mismatches"]

    summary: Dict[str, Any] = {
        "milestone": "GNO-V100-PERSISTENT-WAL-CHECKPOINT-OS",
        "version": "v10.0",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware": {
            "platform": platform.platform(),
            "compiler": gxx_ver,
            "python": sys.version.split()[0],
            "cpu_cores": os.cpu_count(),
            "execution_domain": "cpu_emulated_x86_64",
            "physical_gpu_ready": False,
            "notes": "NO_NVCC, NO_Z3; x86_64 container with SSE2 + CLOCK_THREAD_CPUTIME_ID; physical SM80/SM90 CRC64 frame verification & WAL staging kernels require NVIDIA GPU via `make sm80` / `make sm90`.",
        },
        "verification": {
            "total_oracle_checks": total_checks,
            "total_oracle_mismatches": total_mismatches,
            **part_b,
        },
        "part_a_wal_regimes": part_a,
        "part_c_ood_meta_search": part_c,
        "htdcu": {
            "H": "Layering a zero-malloc binary WAL (`GnoV100WalArena`) with CRC64-ECMA-182 integrity, group-commit batching (`group_commit_k`), and incremental checkpoint + WAL truncation (`GnoV100CheckpointArena`) cleanly on top of v9.2's 16-lane hardware SIMD SwissTable amortizes durability fence & frame overhead for major throughput gains over K=1 sync WAL, bounds WAL size and crash recovery time to O(ops_since_ckpt), detects 100% of torn writes, silent bit-flips, and uncommitted TX tails, and matches an independent Pure-Python WAL durability oracle (`eval_v100_wal_durability_oracle`) with 0/N mismatches.",
            "T": "Compared `unlogged_v92_baseline`, `wal_sync_k1`, `wal_group_commit_k16`, and `wal_group_commit_k64_ckpt` across 6 regimes (64k OLTP group commit, long-history crash recovery, hot-key periodic checkpointing, 30% TX-abort durability, K=1 fence negative control, and 64-scenario torn/bit-flip fault-injection negative control); verified 80 adversarial durability/crash/fault/TX holdouts + WAL primitives + 0 heap allocs + ASan/UBSan (-Wall -Wextra -Werror); ran 4-algorithm OOD meta-search (RS, ES, BO-GP-EI, UCB1-Bandit, 5 seeds) over 12 (group_commit_k, ckpt_interval_tx, simd_mode) policies minimizing `exec_p50_us + 2.0 * recovery_p50_us + 0.002 * peak_wal_bytes`.",
            "D": "PASS if 0/N oracle mismatches across Part A & B, wal_primitives_pass == true, corruptions_detected == corruptions_injected (0 silent corruptions accepted), heap_allocs_during_exec_total == 0, ASan/UBSan PASS, strong group-commit speedup over K=1 on OLTP & fence negative control, and major recovery speedup + WAL bound from checkpoint truncation.",
            "C": "Reported empirically from measured Part A/B/C runs in this summary.",
            "U": "Measured on CPU container (`execution_domain=cpu_emulated_x86_64`, `physical_gpu_ready=false`, `NO_NVCC`, `NO_Z3`) with simulated durability fence spin/barrier; physical NVMe/GPUDirect storage persistence and CUDA SM80/SM90 parallel CRC64 kernel latencies require NVIDIA GPU hardware (`make sm80` / `make sm90`).",
        },
        "artifact_sha256_prefix12": {
            "experiments/v100/gno_v100_wal_checkpoint_os.cuh": _sha256_prefix(os.path.join(exp_dir, "gno_v100_wal_checkpoint_os.cuh")),
            "experiments/v100/gno_v100_bridge.cpp": _sha256_prefix(os.path.join(exp_dir, "gno_v100_bridge.cpp")),
            "experiments/v100/runtime.py": _sha256_prefix(os.path.join(exp_dir, "runtime.py")),
            "experiments/v100/experiment.py": _sha256_prefix(os.path.join(exp_dir, "experiment.py")),
            "experiments/v100/Makefile": _sha256_prefix(os.path.join(exp_dir, "Makefile")),
        },
    }

    out_path = os.path.join(exp_dir, "summary-v100.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    summary["artifact_sha256_prefix12"]["experiments/v100/summary-v100.json"] = _sha256_prefix(out_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "verification": summary["verification"],
        "part_a_summary": {
            k: (
                {
                    "exec_p50_us": {vn: vv["exec_p50_us"] for vn, vv in v["variants"].items()},
                    "recovery_p50_us": {vn: vv["recovery_p50_us"] for vn, vv in v["variants"].items()},
                    "peak_wal_bytes": {vn: vv["peak_wal_bytes"] for vn, vv in v["variants"].items()},
                    "gc_k16_speedup_vs_k1": v["group_commit_k16_speedup_vs_k1"],
                    "gc_k64_ckpt_speedup_vs_k1": v["group_commit_k64_ckpt_speedup_vs_k1"],
                    "k1_slowdown_vs_unlogged": v["k1_slowdown_vs_unlogged"],
                    "k64_recovery_speedup_vs_full_wal": v["k64_ckpt_recovery_speedup_vs_full_wal"],
                }
                if "variants" in v
                else v
            )
            for k, v in part_a["regimes"].items()
        },
        "part_c": {
            "sync_k1_sse2_ood_obj": part_c["sync_k1_sse2_ood_obj"],
            "ood_best_policy": part_c["ood_best_policy"],
            "algorithms": part_c["algorithms"],
        },
    }, indent=2))

    if (
        total_mismatches != 0
        or not part_b["asan_ubsan_pass"]
        or not part_b["wal_primitives_pass"]
        or part_b["heap_allocs_during_exec_total"] != 0
        or part_b["corruptions_detected"] != part_b["corruptions_injected"]
    ):
        sys.exit(1)


if __name__ == "__main__":
    main()
