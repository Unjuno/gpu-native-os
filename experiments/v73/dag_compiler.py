"""GPU-Native OS v7.3 (`GNO-DAG-FUSION-73`): Automatic Dependency-Graph IR, Loop-Period Fusion Compiler & Flat-Bytecode VM Oracle."""
from __future__ import annotations

import random
import time
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v60.oracle_v60 import (
    MASK64,
    OP_ADD,
    OP_CAS,
    OP_CRASH_RECOVER,
    OP_DEL,
    OP_GET,
    OP_IPC_PUSH,
    OP_PUT,
    OP_SNAPSHOT,
    OpTuple,
    pack_ops,
    rotl64,
    splitmix64,
)
from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v67.runtime import compile_v67_epochs
from experiments.v68.runtime import GnoV68NativeKernel
from experiments.v71.runtime import (
    MODE_AUTO_SELECT,
    MODE_SPARSE_DELTA,
    GnoV71MatrixKernel,
    MatOpTuple,
    pack_mat_ops,
)

OP_MAT_BASE = 16
OP_MAT_END = 20
OP_BRIDGE_HASH_TO_REGS = 21
OP_BRIDGE_REGS_TO_KV = 22

FlatInst = Tuple[int, int, int, int, int, int, int]


def generate_v73_mixed_bytecode(
    n_os_per_phase: int = 8_192,
    sched_dim: int = 16,
    loop_body_len: int = 32,
    loop_repeats: int = 512,
    n_mixed_phases: int = 2,
    seed: int = 7301,
) -> Tuple[List[FlatInst], int, int]:
    """Generates a single flat mixed bytecode stream alternating OS KV/IPC/TX/Crash-Rec bursts,
    causal state bridges, and periodic affine scheduler loops."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []

    for phase in range(n_mixed_phases):
        for i in range(n_os_per_phase):
            if i == n_os_per_phase // 2:
                insts.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 0))
                continue
            if i == (3 * n_os_per_phase) // 4:
                insts.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, 0))
                continue
            asid = rng.randrange(8)
            k = ((asid + 1) << 48) | (rng.randrange(256) + 1)
            r = rng.randrange(10)
            if r < 4:
                insts.append((OP_PUT, asid, 0, 0, k, rng.getrandbits(64), 0))
            elif r < 6:
                insts.append((OP_ADD, asid, 0, 0, k, rng.randint(1, 1000), 0))
            elif r < 8:
                insts.append((OP_GET, asid, 0, 0, k, 0, 0))
            else:
                insts.append((OP_IPC_PUSH, asid, rng.randrange(8), 0, 0, rng.getrandbits(64), 0))

        insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))

        body: List[FlatInst] = []
        for _ in range(loop_body_len):
            moc = OP_MAT_BASE + rng.randrange(5)
            dst = rng.randrange(sched_dim)
            src = rng.randrange(sched_dim)
            coeff = rng.getrandbits(64)
            imm = rng.getrandbits(64)
            body.append((moc, dst, src, 0, coeff, imm, 0))
        for _ in range(loop_repeats):
            insts.extend(body)

        insts.append((OP_BRIDGE_REGS_TO_KV, phase, 0, 0, 0, 0, 0))

    return insts, sched_dim, 4096


def eval_v73_flat_vm_oracle(insts: Sequence[FlatInst], reg_dim: int) -> Dict[str, int]:
    """Completely independent instruction-by-instruction Pure-Python reference VM for raw flat bytecode."""
    kv: Dict[int, int] = {}
    snap_kv: Dict[int, int] = {}
    regs = [0] * reg_dim
    ipc_xor = 0
    snap_ipc_xor = 0

    def _cur_kv_hash() -> int:
        kh = 0
        for k, v in kv.items():
            kh ^= splitmix64(k ^ rotl64(v, 17))
        return kh

    for idx, (oc, a, b, _c, kc, vi, aux) in enumerate(insts):
        if oc == OP_PUT:
            kv[kc] = vi & MASK64
        elif oc == OP_GET:
            _ = kv.get(kc, 0)
        elif oc == OP_ADD:
            kv[kc] = (kv.get(kc, 0) + (vi & MASK64)) & MASK64
        elif oc == OP_CAS:
            if kc in kv and kv[kc] == (aux & MASK64):
                kv[kc] = vi & MASK64
        elif oc == OP_DEL:
            kv.pop(kc, None)
        elif oc == OP_IPC_PUSH:
            term = splitmix64((((idx << 16) | ((a & 0xFF) << 8) | (b & 0xFF)) & MASK64)) ^ rotl64(vi & MASK64, 23)
            ipc_xor ^= term
        elif oc == OP_SNAPSHOT:
            snap_kv = dict(kv)
            snap_ipc_xor = ipc_xor
        elif oc == OP_CRASH_RECOVER:
            kv = dict(snap_kv)
            ipc_xor = snap_ipc_xor
        elif OP_MAT_BASE <= oc <= OP_MAT_END:
            moc = oc - OP_MAT_BASE
            dst = a % reg_dim
            src = b % reg_dim
            coeff = kc & MASK64
            imm = vi & MASK64
            if moc == 0:
                regs[dst] = imm
            elif moc == 1:
                regs[dst] = (regs[dst] + imm) & MASK64
            elif moc == 2:
                regs[dst] = (regs[dst] + coeff * regs[src]) & MASK64
            elif moc == 3:
                regs[dst] = (regs[src] + imm) & MASK64
            elif moc == 4:
                regs[dst] = (coeff * regs[dst] + imm) & MASK64
        elif oc == OP_BRIDGE_HASH_TO_REGS:
            kh = _cur_kv_hash()
            for i in range(reg_dim):
                regs[i] = splitmix64((kh ^ ((i + 1) * 0x9E3779B97F4A7C15)) & MASK64)
        elif oc == OP_BRIDGE_REGS_TO_KV:
            phase_tag = a & 0xFF
            for i, val in enumerate(regs):
                kv[(1 << 48) | ((phase_tag + 1) << 16) | i] = val & MASK64

    final_kv_hash = _cur_kv_hash()
    reg_h = 0x9E3779B97F4A7C15
    for i, val in enumerate(regs):
        reg_h ^= splitmix64(((i << 32) ^ rotl64(val, (i & 31) + 1)) & MASK64)
    final_reg_hash = splitmix64(reg_h & MASK64)
    vm_digest = splitmix64(final_kv_hash ^ rotl64(final_reg_hash, 23))
    return {
        "kv_hash": final_kv_hash,
        "reg_hash": final_reg_hash,
        "vm_digest": vm_digest,
    }


def _detect_periodic_loop(mat_ops: List[MatOpTuple]) -> Tuple[List[MatOpTuple], int]:
    """Automatically detects exact periodic repetition `body * R` in a flat affine basic block."""
    n = len(mat_ops)
    if n < 16:
        return mat_ops, 1
    first = mat_ops[0]
    max_p = min(512, n // 2)
    for p in range(1, max_p + 1):
        if n % p != 0:
            continue
        if mat_ops[p] != first:
            continue
        body = mat_ops[:p]
        reps = n // p
        if all(mat_ops[r * p : (r + 1) * p] == body for r in range(1, reps)):
            return body, reps
    return mat_ops, 1


class GnoV73DAGCompiler:
    """Automatic Dependency-Graph IR Partitioner, Periodic Affine Loop Detector, and Multi-Backend Executor."""

    def __init__(self) -> None:
        self.k60 = GnoV60NativeKernel()
        self.k68 = GnoV68NativeKernel()
        self.k71 = GnoV71MatrixKernel()

    def compile_flat_stream(self, insts: Sequence[FlatInst], reg_dim: int) -> Dict[str, Any]:
        """Partitions a flat mixed bytecode stream into a causal DAG of OS_BLOCK, AFFINE_BLOCK, and BRIDGE nodes."""
        nodes: List[Dict[str, Any]] = []
        os_buf: List[OpTuple] = []
        mat_buf: List[MatOpTuple] = []
        detected_loops = 0
        total_affine_raw = 0
        total_affine_folded = 0

        def _flush_os() -> None:
            if os_buf:
                nodes.append({"kind": "OS_BLOCK", "ops": list(os_buf), "packed": pack_ops(os_buf)})
                os_buf.clear()

        def _flush_mat() -> None:
            nonlocal detected_loops, total_affine_raw, total_affine_folded
            if mat_buf:
                total_affine_raw += len(mat_buf)
                body, reps = _detect_periodic_loop(mat_buf)
                if reps > 1:
                    detected_loops += 1
                total_affine_folded += len(body)
                nodes.append({
                    "kind": "AFFINE_BLOCK",
                    "body": body,
                    "packed_body": pack_mat_ops(body),
                    "body_len": len(body),
                    "repeats": reps,
                    "raw_ops": list(mat_buf),
                    "packed_raw": pack_mat_ops(mat_buf),
                })
                mat_buf.clear()

        for oc, a, b, c, kc, vi, aux in insts:
            if oc <= OP_CRASH_RECOVER:
                _flush_mat()
                os_buf.append((oc, a, b, c, kc, vi, aux))
            elif OP_MAT_BASE <= oc <= OP_MAT_END:
                _flush_os()
                mat_buf.append((oc - OP_MAT_BASE, a, b, kc, vi))
            elif oc in (OP_BRIDGE_HASH_TO_REGS, OP_BRIDGE_REGS_TO_KV):
                _flush_os()
                _flush_mat()
                nodes.append({"kind": "BRIDGE", "opcode": oc, "arg": a})

        _flush_os()
        _flush_mat()
        return {
            "nodes": nodes,
            "reg_dim": reg_dim,
            "n_nodes": len(nodes),
            "detected_loops": detected_loops,
            "total_affine_raw": total_affine_raw,
            "total_affine_folded": total_affine_folded,
        }

    def execute_dag(
        self,
        dag: Dict[str, Any],
        est_unique_keys: int,
        use_optimized: bool = True,
        n_shards: int = 2,
    ) -> Dict[str, Any]:
        reg_dim = dag["reg_dim"]
        regs = [0] * reg_dim
        kv_history: List[OpTuple] = []
        os_us = 0.0
        affine_us = 0.0
        last_kv_hash = 0

        t_wall0 = time.perf_counter()
        for node in dag["nodes"]:
            kind = node["kind"]
            if kind == "OS_BLOCK":
                kv_history.extend(node["ops"])
                if use_optimized:
                    comp = compile_v67_epochs(kv_history, n_shards=n_shards, routing_mode="asid_lpt")
                    r = self.k68.run_compiled(comp, est_unique_keys)
                else:
                    r = self.k60.run_trace(
                        pack_ops(kv_history), len(kv_history), est_unique_keys,
                        mode="posix_pipe_criu", config={"load_factor_pct": 70},
                    )
                os_us += r["elapsed_us"]
                last_kv_hash = r["kv_hash"]
            elif kind == "AFFINE_BLOCK":
                if use_optimized:
                    r = self.k71.run(
                        node["packed_body"], node["body_len"], regs,
                        mode=MODE_AUTO_SELECT, repeat_batches=node["repeats"],
                    )
                else:
                    r = self.k71.run(
                        node["packed_raw"], len(node["raw_ops"]), regs,
                        mode=MODE_SPARSE_DELTA, repeat_batches=1,
                    )
                affine_us += r["elapsed_us"]
                regs = r["state"]
            elif kind == "BRIDGE":
                if node["opcode"] == OP_BRIDGE_HASH_TO_REGS:
                    regs = [splitmix64((last_kv_hash ^ ((i + 1) * 0x9E3779B97F4A7C15)) & MASK64) for i in range(reg_dim)]
                elif node["opcode"] == OP_BRIDGE_REGS_TO_KV:
                    phase_tag = node["arg"] & 0xFF
                    commit_ops = [
                        (OP_PUT, 0, 0, 0, (1 << 48) | ((phase_tag + 1) << 16) | i, val & MASK64, 0)
                        for i, val in enumerate(regs)
                    ]
                    kv_history.extend(commit_ops)
                    if use_optimized:
                        comp = compile_v67_epochs(kv_history, n_shards=n_shards, routing_mode="asid_lpt")
                        r = self.k68.run_compiled(comp, est_unique_keys)
                    else:
                        r = self.k60.run_trace(
                            pack_ops(kv_history), len(kv_history), est_unique_keys,
                            mode="posix_pipe_criu", config={"load_factor_pct": 70},
                        )
                    os_us += r["elapsed_us"]
                    last_kv_hash = r["kv_hash"]

        wall_us = (time.perf_counter() - t_wall0) * 1e6
        reg_h = 0x9E3779B97F4A7C15
        for i, val in enumerate(regs):
            reg_h ^= splitmix64(((i << 32) ^ rotl64(val, (i & 31) + 1)) & MASK64)
        final_reg_hash = splitmix64(reg_h & MASK64)
        vm_digest = splitmix64(last_kv_hash ^ rotl64(final_reg_hash, 23))
        return {
            "os_us": os_us,
            "affine_us": affine_us,
            "kernel_us": os_us + affine_us,
            "wall_us": wall_us,
            "kv_hash": last_kv_hash,
            "reg_hash": final_reg_hash,
            "vm_digest": vm_digest,
        }
