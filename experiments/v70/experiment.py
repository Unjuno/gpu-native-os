"""GPU-Native OS v7.0 Formal Invariant & Property-Based Differential Verification Suite."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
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
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    OpTuple,
    rotl64,
    splitmix64,
)
from experiments.v67.oracle_v67 import eval_v67_uni_xor_oracle
from experiments.v67.runtime import (
    GnoV67NativeKernel,
    calibrate_asid_lpt_map,
    compile_v67_epochs,
)
from experiments.v68.runtime import GnoV68NativeKernel
from experiments.v69.runtime import GnoV69NativeKernel, compile_v69_adaptive_epochs

EDGE_VALS = (
    0,
    1,
    2,
    0x7FFFFFFFFFFFFFFF,
    0x8000000000000000,
    0xFFFFFFFFFFFFFFFE,
    0xFFFFFFFFFFFFFFFF,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_property_os_trace(
    seed: int,
    n_ops: int = 1_024,
    n_asids: int = 8,
    keys_per_asid: int = 16,
    allow_tx: bool = True,
    allow_barriers: bool = True,
) -> Tuple[List[OpTuple], int]:
    """Generates randomized 11-opcode traces covering 64-bit wraparound, CAS-absent/tombstone,
    TX_ABORT with IPC_PUSH, and multi-epoch SNAPSHOT/CRASH_RECOVER sequences."""
    rng = random.Random(seed)
    ops: List[OpTuple] = []
    in_tx_asid: int = -1
    tx_counter = 1

    while len(ops) < n_ops:
        if in_tx_asid >= 0:
            rem = n_ops - len(ops)
            if rem <= 1 or rng.random() < 0.35:
                oc = OP_TX_ABORT if rng.random() < 0.5 else OP_TX_COMMIT
                ops.append((oc, in_tx_asid, 0, tx_counter, 0, 0, 0))
                in_tx_asid = -1
                tx_counter += 1
                continue
            asid = in_tx_asid
            k = ((asid + 1) << 48) | rng.randint(1, keys_per_asid)
            v = rng.choice(EDGE_VALS) if rng.random() < 0.4 else rng.getrandbits(64)
            aux = rng.choice(EDGE_VALS) if rng.random() < 0.5 else rng.getrandbits(64)
            oc = rng.choice((OP_PUT, OP_GET, OP_ADD, OP_CAS, OP_DEL, OP_IPC_PUSH))
            flags = rng.randrange(n_asids) if oc == OP_IPC_PUSH else 0
            ops.append((oc, asid, flags, tx_counter, 0 if oc == OP_IPC_PUSH else k, v, aux))
            continue

        r = rng.random()
        if allow_barriers and r < 0.03:
            oc = OP_SNAPSHOT if rng.random() < 0.6 else OP_CRASH_RECOVER
            ops.append((oc, 0, 0, 0, 0, 0, 0))
            continue
        if allow_tx and r < 0.12 and (n_ops - len(ops)) >= 3:
            in_tx_asid = rng.randrange(n_asids)
            ops.append((OP_TX_BEGIN, in_tx_asid, 0, tx_counter, 0, 0, 0))
            continue

        asid = rng.randrange(n_asids)
        k = ((asid + 1) << 48) | rng.randint(1, keys_per_asid)
        v = rng.choice(EDGE_VALS) if rng.random() < 0.4 else rng.getrandbits(64)
        aux = rng.choice(EDGE_VALS) if rng.random() < 0.5 else rng.getrandbits(64)
        oc = rng.choice((OP_PUT, OP_GET, OP_ADD, OP_CAS, OP_DEL, OP_IPC_PUSH))
        flags = rng.randrange(n_asids) if oc == OP_IPC_PUSH else 0
        ops.append((oc, asid, flags, 0, 0 if oc == OP_IPC_PUSH else k, v, aux))

    return ops, n_asids * keys_per_asid


def verify_algebraic_laws() -> Dict[str, bool]:
    """Verify exact 64-bit algebraic laws underlying zero-merge XOR digests and zero-barrier async epochs."""
    rng = random.Random(7001)
    comm_assoc_ok = True
    for _ in range(200):
        terms = [splitmix64(rng.getrandbits(64)) ^ rotl64(rng.getrandbits(64), 13) for _ in range(8)]
        acc1 = 0
        for t in terms:
            acc1 ^= t
        perm = list(terms)
        rng.shuffle(perm)
        acc2 = 0
        for t in perm:
            acc2 ^= t
        if acc1 != acc2:
            comm_assoc_ok = False
            break

    rollback_ok = True
    for _ in range(200):
        base = rng.getrandbits(64)
        delta = [rng.getrandbits(64) for _ in range(5)]
        cur = base
        for d in delta:
            cur ^= d
        for d in reversed(delta):
            cur ^= d
        if cur != base:
            rollback_ok = False
            break

    wrap_ok = ((0xFFFFFFFFFFFFFFFF + 1) & MASK64) == 0 and ((0xFFFFFFFFFFFFFFFE + 5) & MASK64) == 3

    return {
        "xor_commutativity_associativity": comm_assoc_ok,
        "xor_self_inverse_rollback": rollback_ok,
        "u64_wraparound_exactness": wrap_ok,
    }


def _save_counterexample(out_dir: str, tag: str, ops: Sequence[OpTuple], expected: Dict[str, int], got: Dict[str, Any]) -> str:
    ce_dir = os.path.join(out_dir, "counterexamples")
    os.makedirs(ce_dir, exist_ok=True)
    path = os.path.join(ce_dir, f"ce_{tag}.json")
    with open(path, "w") as f:
        json.dump({"tag": tag, "expected": expected, "got": got, "ops": [list(op) for op in ops[:64]]}, f, indent=2)
    return path


def run_v70_verification(
    out_dir: str | None = None,
    n_seeds: int = 40,
    n_ops_per_seed: int = 1_024,
) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    k67 = GnoV67NativeKernel()
    k68 = GnoV68NativeKernel()
    k69 = GnoV69NativeKernel()

    laws = verify_algebraic_laws()
    total_cases = 0
    mismatches = 0
    counterexamples: List[str] = []

    t0 = time.perf_counter()

    for seed in range(7000, 7000 + n_seeds):
        ops, est_u = generate_property_os_trace(
            seed=seed,
            n_ops=n_ops_per_seed,
            n_asids=8,
            keys_per_asid=16,
            allow_tx=True,
            allow_barriers=True,
        )
        oracle = eval_v67_uni_xor_oracle(ops)
        for nw in (1, 2, 4):
            amap = calibrate_asid_lpt_map(ops[:256], n_shards=nw)
            comp = compile_v67_epochs(ops, n_shards=nw, routing_mode="asid_lpt", asid_map=amap)
            for name, kern in (("v67_barrier", k67), ("v68_zero_barrier", k68)):
                res = kern.run_compiled(comp, est_u)
                total_cases += 1
                ok = (
                    res["kv_hash"] == oracle["kv_hash"]
                    and res["out_xor"] == oracle["out_xor"]
                    and res["ipc_xor"] == oracle["ipc_xor"]
                    and res["final_uni_hash"] == oracle["final_uni_hash"]
                )
                if not ok:
                    mismatches += 1
                    counterexamples.append(_save_counterexample(out_dir, f"{name}_s{seed}_w{nw}", ops, oracle, res))

    for seed in range(7500, 7500 + (n_seeds // 2)):
        ops, est_u = generate_property_os_trace(
            seed=seed,
            n_ops=n_ops_per_seed,
            n_asids=1,
            keys_per_asid=64,
            allow_tx=False,
            allow_barriers=False,
        )
        kv_ops = [op for op in ops if op[0] <= OP_DEL]
        oracle = eval_v67_uni_xor_oracle(kv_ops)
        for nw in (1, 2, 4):
            comp = compile_v69_adaptive_epochs(kv_ops, n_shards=nw, epoch_size=256, probe_window=64, top_h=16, adaptive=(nw > 1))
            res = k69.run_compiled(comp, est_u)
            total_cases += 1
            ok = (
                res["kv_hash"] == oracle["kv_hash"]
                and res["out_xor"] == oracle["out_xor"]
                and res["final_uni_hash"] == oracle["final_uni_hash"]
            )
            if not ok:
                mismatches += 1
                counterexamples.append(_save_counterexample(out_dir, f"v69_mig_s{seed}_w{nw}", kv_ops, oracle, res))

    elapsed_s = time.perf_counter() - t0
    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]

    cu_path = os.path.join(out_dir, "gno_v70_unified_sm90_bench.cu")
    cu_sha = _sha256_file(cu_path)[:12] if os.path.exists(cu_path) else "pending"

    summary = {
        "version": "v7.0-GNO-FORMAL-AND-SM90",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "algebraic_laws": laws,
        "differential_verification": {
            "seeds_11op": n_seeds,
            "seeds_migration": n_seeds // 2,
            "total_differential_cases": total_cases,
            "mismatches": mismatches,
            "counterexamples": counterexamples,
            "elapsed_sec": round(elapsed_s, 3),
        },
        "artifacts_sha256": {
            "experiment.py": _sha256_file(os.path.abspath(__file__))[:12],
            "gno_v70_unified_sm90_bench.cu": cu_sha,
        },
    }
    with open(os.path.join(out_dir, "summary-v70.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v70_verification(), indent=2))
