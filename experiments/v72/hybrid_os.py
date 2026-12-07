"""GPU-Native OS v7.2 (`GNO-HYBRID-OS-72`): Unified Hybrid Execution Engine & Independent Reference Oracle.

Integrates:
  - Non-linear 11-opcode OS subgraphs (KV, CAS, TX, IPC, SNAPSHOT, CRASH_RECOVER) -> v6.8 Zero-Barrier Async Multi-Shard Kernel
  - Affine state-transition subgraphs (scheduler credit/priority accounting loops) -> v7.1 Hierarchical Exact-uint64 Matrix-ISA (Auto-Select)
  - Causal State Bridge: Stage 1 live OS state feeds Stage 2 affine state; Stage 2 final state commits back to Stage 3 OS KV state.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

from experiments.v60.oracle_v60 import (
    MASK64,
    OP_PUT,
    OpTuple,
    generate_v60_trace,
    pack_ops,
    rotl64,
    splitmix64,
)
from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v67.oracle_v67 import eval_v67_uni_xor_oracle
from experiments.v67.runtime import compile_v67_epochs
from experiments.v68.runtime import GnoV68NativeKernel
from experiments.v71.runtime import (
    MODE_AUTO_SELECT,
    MODE_SPARSE_DELTA,
    GnoV71MatrixKernel,
    eval_v71_matrix_oracle,
    generate_v71_matrix_trace,
)


def _derive_scheduler_init(stage1_kv_hash: int, dim: int) -> List[int]:
    """Deterministically seeds the affine scheduler register bank from Stage 1's live OS KV hash."""
    return [splitmix64((stage1_kv_hash ^ ((i + 1) * 0x9E3779B97F4A7C15)) & MASK64) for i in range(dim)]


def _build_stage3_commit_ops(sched_state: Sequence[int]) -> List[OpTuple]:
    """Commits the final affine scheduler register bank back into ASID 0 OS KV storage."""
    return [
        (OP_PUT, 0, 0, 0, (1 << 48) | (0xF000 + i), val & MASK64, 0)
        for i, val in enumerate(sched_state)
    ]


def generate_v72_hybrid_workload(
    n_os_ops: int = 92_160,
    sched_dim: int = 16,
    sched_ops_per_tick: int = 256,
    sched_ticks: int = 4_096,
    seed: int = 7201,
) -> Dict[str, Any]:
    """Builds a 3-stage causal Hybrid GPU-Native OS workload."""
    train_os, _, _ = generate_v60_trace("burst_ipc_crash_rec", n_ops=8_192, seed=42, ood=False)
    stage1_ops, stage1_packed, est_u = generate_v60_trace("burst_ipc_crash_rec", n_ops=n_os_ops, seed=seed, ood=True)
    sched_ops, sched_packed, _ = generate_v71_matrix_trace(state_dim=sched_dim, n_ops=sched_ops_per_tick, seed=seed + 17)
    return {
        "train_os": train_os,
        "stage1_ops": stage1_ops,
        "stage1_packed": stage1_packed,
        "est_u": est_u,
        "sched_dim": sched_dim,
        "sched_ops": sched_ops,
        "sched_packed": sched_packed,
        "sched_ops_per_tick": sched_ops_per_tick,
        "sched_ticks": sched_ticks,
    }


def eval_v72_hybrid_oracle(wl: Dict[str, Any], verify_full_sched_python: bool = True) -> Dict[str, Any]:
    """Independent Pure-Python Hybrid OS reference oracle across all 3 causal stages."""
    s1 = eval_v67_uni_xor_oracle(wl["stage1_ops"])
    init_sched = _derive_scheduler_init(s1["kv_hash"], wl["sched_dim"])
    if verify_full_sched_python:
        sched_state, sched_hash = eval_v71_matrix_oracle(wl["sched_ops"], init_sched, repeat_batches=wl["sched_ticks"])
    else:
        k71 = GnoV71MatrixKernel()
        r2 = k71.run(wl["sched_packed"], wl["sched_ops_per_tick"], init_sched, mode=MODE_SPARSE_DELTA, repeat_batches=wl["sched_ticks"])
        sched_state, sched_hash = r2["state"], r2["state_hash"]
    s3_ops = _build_stage3_commit_ops(sched_state)
    s3 = eval_v67_uni_xor_oracle(s3_ops)
    hybrid_digest = splitmix64(s1["kv_hash"] ^ rotl64(sched_hash, 19) ^ rotl64(s3["kv_hash"], 37))
    return {
        "stage1_kv_hash": s1["kv_hash"],
        "sched_hash": sched_hash,
        "stage3_kv_hash": s3["kv_hash"],
        "hybrid_digest": hybrid_digest,
    }


class GnoV72HybridOS:
    """Unified Hybrid GPU-Native OS Dispatcher (v6.8 Zero-Barrier Multi-Shard + v7.1 Exact Matrix-ISA)."""

    def __init__(self) -> None:
        self.k60 = GnoV60NativeKernel()
        self.k68 = GnoV68NativeKernel()
        self.k71 = GnoV71MatrixKernel()

    def run_baseline_posix_scalar(self, wl: Dict[str, Any]) -> Dict[str, Any]:
        """Fair baseline: POSIX KV/IPC/CRIU + sequential scalar affine scheduler loop."""
        t0 = time.perf_counter()
        r1 = self.k60.run_trace(
            wl["stage1_packed"], len(wl["stage1_ops"]), wl["est_u"],
            mode="posix_pipe_criu", config={"load_factor_pct": 70},
        )
        init_sched = _derive_scheduler_init(r1["kv_hash"], wl["sched_dim"])
        r2 = self.k71.run(
            wl["sched_packed"], wl["sched_ops_per_tick"], init_sched,
            mode=MODE_SPARSE_DELTA, repeat_batches=wl["sched_ticks"],
        )
        s3_ops = _build_stage3_commit_ops(r2["state"])
        r3 = self.k60.run_trace(pack_ops(s3_ops), len(s3_ops), 64, mode="posix_pipe_criu", config={"load_factor_pct": 70})
        wall_us = (time.perf_counter() - t0) * 1e6
        kernel_us = r1["elapsed_us"] + r2["elapsed_us"] + r3["elapsed_us"]
        hybrid_digest = splitmix64(r1["kv_hash"] ^ rotl64(r2["state_hash"], 19) ^ rotl64(r3["kv_hash"], 37))
        return {
            "stage1_us": r1["elapsed_us"],
            "stage2_us": r2["elapsed_us"],
            "stage3_us": r3["elapsed_us"],
            "kernel_us": kernel_us,
            "wall_us": wall_us,
            "stage1_kv_hash": r1["kv_hash"],
            "sched_hash": r2["state_hash"],
            "stage3_kv_hash": r3["kv_hash"],
            "hybrid_digest": hybrid_digest,
        }

    def run_hybrid_gno(
        self,
        wl: Dict[str, Any],
        comp_s1: Dict[str, Any],
        n_shards: int = 2,
    ) -> Dict[str, Any]:
        """Hybrid GPU-Native OS: v6.8 Zero-Barrier Async Multi-Shard + v7.1 Auto-Select Algebraic Matrix Fusion."""
        t0 = time.perf_counter()
        r1 = self.k68.run_compiled(comp_s1, wl["est_u"])
        init_sched = _derive_scheduler_init(r1["kv_hash"], wl["sched_dim"])
        r2 = self.k71.run(
            wl["sched_packed"], wl["sched_ops_per_tick"], init_sched,
            mode=MODE_AUTO_SELECT, repeat_batches=wl["sched_ticks"],
        )
        s3_ops = _build_stage3_commit_ops(r2["state"])
        comp_s3 = compile_v67_epochs(s3_ops, n_shards=1, routing_mode="asid_lpt")
        r3 = self.k68.run_compiled(comp_s3, 64)
        wall_us = (time.perf_counter() - t0) * 1e6
        kernel_us = r1["elapsed_us"] + r2["elapsed_us"] + r3["elapsed_us"]
        hybrid_digest = splitmix64(r1["kv_hash"] ^ rotl64(r2["state_hash"], 19) ^ rotl64(r3["kv_hash"], 37))
        return {
            "stage1_us": r1["elapsed_us"],
            "stage2_us": r2["elapsed_us"],
            "stage3_us": r3["elapsed_us"],
            "kernel_us": kernel_us,
            "wall_us": wall_us,
            "stage2_mode_selected": r2["mode_selected"],
            "stage1_kv_hash": r1["kv_hash"],
            "sched_hash": r2["state_hash"],
            "stage3_kv_hash": r3["kv_hash"],
            "hybrid_digest": hybrid_digest,
        }
