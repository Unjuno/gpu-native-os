"""GPU-Native OS v7.6 (`GNO-PROLOGUE-LOOP-EPILOGUE-76`): Interior Loop-Splitting JIT & Transactional OS Benchmark."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import subprocess
import time
from typing import Any, Dict, List, Tuple

from experiments.v60.oracle_v60 import (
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
)
from experiments.v62.experiment import _stats
from experiments.v73.dag_compiler import (
    OP_BRIDGE_HASH_TO_REGS,
    OP_BRIDGE_REGS_TO_KV,
    OP_MAT_BASE,
    FlatInst,
)
from experiments.v75.runtime import (
    MODE_SIMD_JIT as V75_MODE_JIT,
    GnoV75SimdJitSession,
)
from experiments.v76.runtime import (
    MODE_INTERIOR_JIT,
    MODE_SCALAR_FLAT,
    GnoV76InteriorJitSession,
    eval_v76_flat_vm_oracle,
    pack_flat_insts,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_v76_realistic_stream(
    n_os_per_phase: int = 16_384,
    sched_dim: int = 16,
    prologue_len: int = 7,
    loop_body_len: int = 64,
    loop_repeats: int = 2_048,
    epilogue_len: int = 5,
    n_phases: int = 2,
    include_tx: bool = False,
    seed: int = 7601,
) -> Tuple[List[FlatInst], int, int]:
    """Generates a realistic mixed stream with `[Prologue + Periodic Hot Core + Epilogue]` affine blocks
    (where total affine length is NOT divisible by period p) and optional speculative TX bursts."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []

    for phase in range(n_phases):
        in_tx = False
        for i in range(n_os_per_phase):
            if i == n_os_per_phase // 2:
                insts.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 0))
                in_tx = False
                continue
            if i == (3 * n_os_per_phase) // 4:
                insts.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, 0))
                in_tx = False
                continue
            if include_tx and (i % 256 == 10) and not in_tx:
                insts.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
                in_tx = True
                continue
            if include_tx and (i % 256 == 25) and in_tx:
                insts.append((OP_TX_ABORT if (i // 256) % 2 == 0 else OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))
                in_tx = False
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

        for _ in range(prologue_len):
            insts.append((
                OP_MAT_BASE + rng.randrange(5), rng.randrange(sched_dim), rng.randrange(sched_dim), 0,
                rng.getrandbits(64), rng.getrandbits(64), 0
            ))
        body = [
            (OP_MAT_BASE + rng.randrange(5), rng.randrange(sched_dim), rng.randrange(sched_dim), 0,
             rng.getrandbits(64), rng.getrandbits(64), 0)
            for _ in range(loop_body_len)
        ]
        for _ in range(loop_repeats):
            insts.extend(body)
        for _ in range(epilogue_len):
            insts.append((
                OP_MAT_BASE + rng.randrange(5), rng.randrange(sched_dim), rng.randrange(sched_dim), 0,
                rng.getrandbits(64), rng.getrandbits(64), 0
            ))

        insts.append((OP_BRIDGE_REGS_TO_KV, phase, 0, 0, 0, 0, 0))

    return insts, sched_dim, 4096


def generate_v76_tx_holdout(seed: int) -> Tuple[List[FlatInst], int]:
    """Generates adversarial 18-opcode transactional holdout streams testing TX_BEGIN/COMMIT/ABORT + SNAPSHOT/CRASH_RECOVER
    and prime-period asymmetric prologue/epilogue affine blocks."""
    rng = random.Random(seed)
    reg_dim = rng.choice([8, 16])
    keys = [((1 << 48) | (i + 1)) for i in range(64)]
    insts: List[FlatInst] = []

    for k in keys[:32]:
        insts.append((OP_PUT, 0, 0, 0, k, rng.getrandbits(64), 0))
    insts.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 0))

    insts.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
    for _ in range(40):
        k = rng.choice(keys)
        oc = rng.choice([OP_PUT, OP_ADD, OP_DEL, OP_CAS, OP_IPC_PUSH])
        insts.append((oc, 0, 1, 0, k, rng.getrandbits(64), rng.getrandbits(64)))
    insts.append((OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))

    insts.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
    for _ in range(40):
        k = rng.choice(keys)
        oc = rng.choice([OP_PUT, OP_ADD, OP_DEL, OP_IPC_PUSH])
        insts.append((oc, 0, 2, 0, k, rng.getrandbits(64), 0))
    insts.append((OP_TX_ABORT, 0, 0, 0, 0, 0, 0))

    insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
    for _ in range(11):
        insts.append((OP_MAT_BASE + rng.randrange(5), rng.randrange(reg_dim), rng.randrange(reg_dim), 0,
                      rng.getrandbits(64), rng.getrandbits(64), 0))
    body = [
        (OP_MAT_BASE + rng.randrange(5), rng.randrange(reg_dim), rng.randrange(reg_dim), 0,
         rng.getrandbits(64), rng.getrandbits(64), 0)
        for _ in range(37)
    ]
    for _ in range(32):
        insts.extend(body)
    for _ in range(19):
        insts.append((OP_MAT_BASE + rng.randrange(5), rng.randrange(reg_dim), rng.randrange(reg_dim), 0,
                      rng.getrandbits(64), rng.getrandbits(64), 0))
    insts.append((OP_BRIDGE_REGS_TO_KV, 0, 0, 0, 0, 0, 0))

    insts.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
    for _ in range(20):
        insts.append((OP_PUT, 0, 0, 0, rng.choice(keys), rng.getrandbits(64), 0))
    if seed % 2 == 0:
        insts.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, 0))
    else:
        insts.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 0))
        insts.append((OP_PUT, 0, 0, 0, keys[0], rng.getrandbits(64), 0))
        insts.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, 0))
    return insts, reg_dim


def run_v76_experiment(out_dir: str | None = None, n_trials: int = 15) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))

    insts, reg_dim, est_u = generate_v76_realistic_stream(
        n_os_per_phase=16_384,
        sched_dim=16,
        prologue_len=7,
        loop_body_len=64,
        loop_repeats=2_048,
        epilogue_len=5,
        n_phases=2,
        include_tx=False,
        seed=7601,
    )
    packed = pack_flat_insts(insts)
    n_insts = len(insts)
    oracle = eval_v76_flat_vm_oracle(insts, reg_dim)

    s75_1w = GnoV75SimdJitSession(1, est_u, n_insts)
    s76_1w = GnoV76InteriorJitSession(1, est_u, n_insts)
    s76_2w = GnoV76InteriorJitSession(2, est_u, n_insts)

    variants = [
        "c11_scalar_flat_vm",
        "v75_full_period_only_1w",
        "v76_interior_jit_cold_1w",
        "v76_interior_jit_warm_1w",
        "v76_interior_jit_warm_2w",
    ]

    v75_meta = s75_1w.compile_only(packed, n_insts, reg_dim)
    v76_meta = s76_1w.compile_only(packed, n_insts, reg_dim)
    s76_2w.compile_only(packed, n_insts, reg_dim)

    def _run_var(v: str) -> Dict[str, Any]:
        if v == "c11_scalar_flat_vm":
            return s76_1w.run_stream(packed, n_insts, reg_dim, mode=MODE_SCALAR_FLAT)
        if v == "v75_full_period_only_1w":
            return s75_1w.run_stream(packed, n_insts, reg_dim, mode=V75_MODE_JIT)
        if v == "v76_interior_jit_cold_1w":
            return s76_1w.run_stream(packed, n_insts, reg_dim, mode=MODE_INTERIOR_JIT)
        if v == "v76_interior_jit_warm_1w":
            return s76_1w.execute_compiled(packed, n_insts, reg_dim)
        return s76_2w.execute_compiled(packed, n_insts, reg_dim)

    for v in variants:
        _run_var(v)
    s76_1w.compile_only(packed, n_insts, reg_dim)
    s76_2w.compile_only(packed, n_insts, reg_dim)

    e2e_times: Dict[str, List[float]] = {v: [] for v in variants}
    comp_times: Dict[str, List[float]] = {v: [] for v in variants}
    exec_times: Dict[str, List[float]] = {v: [] for v in variants}
    raw_rows: List[Dict[str, Any]] = []
    checks = 0
    mismatches = 0

    for trial in range(n_trials):
        shift = trial % len(variants)
        order = variants[shift:] + variants[:shift]
        for v in order:
            res = _run_var(v)
            checks += 1
            match = (
                res["kv_hash"] == oracle["kv_hash"]
                and res["reg_hash"] == oracle["reg_hash"]
                and res["vm_digest"] == oracle["vm_digest"]
            )
            if not match:
                mismatches += 1
            e2e_times[v].append(res["e2e_total_us"])
            comp_times[v].append(res["compile_us"])
            exec_times[v].append(res["exec_total_us"])
            raw_rows.append({
                "variant": v,
                "trial": trial,
                "compile_us": round(res["compile_us"], 3),
                "exec_total_us": round(res["exec_total_us"], 3),
                "e2e_total_us": round(res["e2e_total_us"], 3),
                "oracle_match": int(match),
            })

    s75_1w.close()
    s76_1w.close()
    s76_2w.close()

    tx_checks = 0
    tx_mismatches = 0
    tx_total_commits = 0
    tx_total_aborts = 0
    for idx in range(20):
        h_insts, h_dim = generate_v76_tx_holdout(seed=76500 + idx)
        h_pack = pack_flat_insts(h_insts)
        h_oracle = eval_v76_flat_vm_oracle(h_insts, h_dim)
        with GnoV76InteriorJitSession(1, 256, len(h_insts)) as hs1, \
             GnoV76InteriorJitSession(2, 256, len(h_insts)) as hs2:
            r_sc = hs1.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_SCALAR_FLAT)
            r_1w = hs1.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_INTERIOR_JIT)
            r_2w = hs2.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_INTERIOR_JIT)
            tx_total_commits += r_2w["tx_commits"]
            tx_total_aborts += r_2w["tx_aborts"]
            for r in (r_sc, r_1w, r_2w):
                tx_checks += 1
                checks += 1
                if (
                    r["vm_digest"] != h_oracle["vm_digest"]
                    or r["kv_hash"] != h_oracle["kv_hash"]
                    or r["ipc_xor"] != h_oracle["ipc_xor"]
                    or r["tx_commits"] != h_oracle["tx_commits"]
                    or r["tx_aborts"] != h_oracle["tx_aborts"]
                ):
                    tx_mismatches += 1
                    mismatches += 1

    scalar_med = _stats(e2e_times["c11_scalar_flat_vm"])["median"]
    v75_med = _stats(e2e_times["v75_full_period_only_1w"])["median"]
    v_sum: Dict[str, Any] = {}
    for v in variants:
        st_e2e = _stats(e2e_times[v])
        v_sum[v] = {
            "compile_median_us": round(_stats(comp_times[v])["median"], 2),
            "exec_median_us": round(_stats(exec_times[v])["median"], 2),
            "e2e_median_us": round(st_e2e["median"], 2),
            "e2e_iqr_us": round(st_e2e["iqr"], 2),
            "e2e_min_us": round(min(e2e_times[v]), 2),
            "logical_m_ops_per_sec": round(n_insts / max(st_e2e["median"], 1e-6), 2),
            "speedup_vs_c11_scalar": round(scalar_med / max(st_e2e["median"], 1e-6), 2),
            "speedup_vs_v75": round(v75_med / max(st_e2e["median"], 1e-6), 2),
        }

    meas_csv = os.path.join(out_dir, "measurements-v76.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v7.6-GNO-PROLOGUE-LOOP-EPILOGUE-76",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "interior_loop_comparison": {
            "total_flat_instructions": n_insts,
            "v75_detected_loops": v75_meta["detected_loops"],
            "v76_detected_loops": v76_meta["detected_loops"],
            "v76_interior_splits": v76_meta["interior_splits"],
            "v76_dag_nodes": v76_meta["dag_nodes"],
            "v76_affine_compression_ratio": round(
                v76_meta["total_affine_raw"] / max(v76_meta["total_affine_folded"], 1), 1
            ),
        },
        "verification": {
            "total_oracle_checks": checks,
            "total_oracle_mismatches": mismatches,
            "tx_holdout_checks": tx_checks,
            "tx_holdout_mismatches": tx_mismatches,
            "tx_holdout_commits_verified": tx_total_commits,
            "tx_holdout_aborts_verified": tx_total_aborts,
        },
        "variants": v_sum,
        "artifacts_sha256": {
            "v76_interior_jit.c": _sha256_file(os.path.join(out_dir, "v76_interior_jit.c"))[:12],
            "measurements-v76.csv": _sha256_file(meas_csv)[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v76.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v76_experiment(), indent=2))
