"""GPU-Native OS v7.7 (`GNO-RECURSIVE-MULTI-LOOP-FUSION-77`): Multi-Loop Super-Matrix Collapse Benchmark."""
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
    OP_CRASH_RECOVER,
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
from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import (
    GnoV76InteriorJitSession,
    eval_v76_flat_vm_oracle,
)
from experiments.v77.runtime import (
    MODE_SCALAR_FLAT,
    MODE_SUPER_JIT,
    GnoV77SuperMatrixSession,
    pack_flat_insts,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_v77_multi_loop_stream(
    n_os_per_phase: int = 16_384,
    sched_dim: int = 16,
    loop_specs: Tuple[Tuple[int, int], ...] = ((32, 1500), (48, 1500), (64, 1500)),
    glue_lens: Tuple[int, ...] = (7, 9, 11, 5),
    n_phases: int = 2,
    seed: int = 7701,
) -> Tuple[List[FlatInst], int, int]:
    """Generates a multi-phase stream with 18-op transactional OS bursts and a single contiguous
    multi-loop affine block `[Setup + Loop A + Glue1 + Loop B + Glue2 + Loop C + Epilogue]`."""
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
            if (i % 512 == 10) and not in_tx:
                insts.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
                in_tx = True
                continue
            if (i % 512 == 25) and in_tx:
                insts.append((OP_TX_ABORT if (i // 512) % 2 == 0 else OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))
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

        for idx_l, (blen, reps) in enumerate(loop_specs):
            for _ in range(glue_lens[idx_l]):
                insts.append((
                    OP_MAT_BASE + rng.randrange(5), rng.randrange(sched_dim), rng.randrange(sched_dim), 0,
                    rng.getrandbits(64), rng.getrandbits(64), 0
                ))
            body = [
                (OP_MAT_BASE + rng.randrange(5), rng.randrange(sched_dim), rng.randrange(sched_dim), 0,
                 rng.getrandbits(64), rng.getrandbits(64), 0)
                for _ in range(blen)
            ]
            for _ in range(reps):
                insts.extend(body)
        for _ in range(glue_lens[-1]):
            insts.append((
                OP_MAT_BASE + rng.randrange(5), rng.randrange(sched_dim), rng.randrange(sched_dim), 0,
                rng.getrandbits(64), rng.getrandbits(64), 0
            ))

        insts.append((OP_BRIDGE_REGS_TO_KV, phase, 0, 0, 0, 0, 0))

    return insts, sched_dim, 4096


def run_v77_experiment(out_dir: str | None = None, n_trials: int = 15) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))

    insts, reg_dim, est_u = generate_v77_multi_loop_stream(
        n_os_per_phase=16_384,
        sched_dim=16,
        loop_specs=((32, 1500), (48, 1500), (64, 1500)),
        glue_lens=(7, 9, 11, 5),
        n_phases=2,
        seed=7701,
    )
    packed = pack_flat_insts(insts)
    n_insts = len(insts)
    oracle = eval_v76_flat_vm_oracle(insts, reg_dim)

    s76_1w = GnoV76InteriorJitSession(1, est_u, n_insts)
    s77_1w = GnoV77SuperMatrixSession(1, est_u, n_insts)

    v76_meta = s76_1w.compile_only(packed, n_insts, reg_dim)
    v77_meta = s77_1w.compile_only(packed, n_insts, reg_dim)

    variants = [
        "c11_scalar_flat_vm",
        "v76_single_split_warm_1w",
        "v77_super_matrix_cold_1w",
        "v77_super_matrix_warm_1w",
    ]

    def _run_var(v: str) -> Dict[str, Any]:
        if v == "c11_scalar_flat_vm":
            return s77_1w.run_stream(packed, n_insts, reg_dim, mode=MODE_SCALAR_FLAT)
        if v == "v76_single_split_warm_1w":
            return s76_1w.execute_compiled(packed, n_insts, reg_dim)
        if v == "v77_super_matrix_cold_1w":
            return s77_1w.run_stream(packed, n_insts, reg_dim, mode=MODE_SUPER_JIT)
        return s77_1w.execute_compiled(packed, n_insts, reg_dim)

    for v in variants:
        _run_var(v)
    s76_1w.compile_only(packed, n_insts, reg_dim)
    s77_1w.compile_only(packed, n_insts, reg_dim)

    e2e_times: Dict[str, List[float]] = {v: [] for v in variants}
    comp_times: Dict[str, List[float]] = {v: [] for v in variants}
    exec_times: Dict[str, List[float]] = {v: [] for v in variants}
    af_times: Dict[str, List[float]] = {v: [] for v in variants}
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
                and res["ipc_xor"] == oracle["ipc_xor"]
            )
            if not match:
                mismatches += 1
            e2e_times[v].append(res["e2e_total_us"])
            comp_times[v].append(res["compile_us"])
            exec_times[v].append(res["exec_total_us"])
            af_times[v].append(res["exec_affine_us"])
            raw_rows.append({
                "variant": v,
                "trial": trial,
                "compile_us": round(res["compile_us"], 3),
                "exec_affine_us": round(res["exec_affine_us"], 3),
                "exec_total_us": round(res["exec_total_us"], 3),
                "e2e_total_us": round(res["e2e_total_us"], 3),
                "oracle_match": int(match),
            })

    s76_1w.close()
    s77_1w.close()

    holdout_checks = 0
    holdout_mismatches = 0
    for idx in range(20):
        h_insts, h_dim = generate_v76_tx_holdout(seed=77500 + idx)
        h_pack = pack_flat_insts(h_insts)
        h_oracle = eval_v76_flat_vm_oracle(h_insts, h_dim)
        with GnoV77SuperMatrixSession(2, 256, len(h_insts)) as hs2:
            r_sc = hs2.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_SCALAR_FLAT)
            r_jit = hs2.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_SUPER_JIT)
            for r in (r_sc, r_jit):
                holdout_checks += 1
                checks += 1
                if r["vm_digest"] != h_oracle["vm_digest"] or r["kv_hash"] != h_oracle["kv_hash"] or r["ipc_xor"] != h_oracle["ipc_xor"]:
                    holdout_mismatches += 1
                    mismatches += 1

    scalar_med = _stats(e2e_times["c11_scalar_flat_vm"])["median"]
    v76_med = _stats(e2e_times["v76_single_split_warm_1w"])["median"]
    v_sum: Dict[str, Any] = {}
    for v in variants:
        st_e2e = _stats(e2e_times[v])
        v_sum[v] = {
            "compile_median_us": round(_stats(comp_times[v])["median"], 2),
            "exec_affine_median_us": round(_stats(af_times[v])["median"], 3),
            "exec_median_us": round(_stats(exec_times[v])["median"], 2),
            "e2e_median_us": round(st_e2e["median"], 2),
            "e2e_min_us": round(min(e2e_times[v]), 2),
            "logical_m_ops_per_sec": round(n_insts / max(st_e2e["median"], 1e-6), 2),
            "speedup_vs_c11_scalar": round(scalar_med / max(st_e2e["median"], 1e-6), 2),
            "speedup_vs_v76_warm": round(v76_med / max(st_e2e["median"], 1e-6), 2),
        }

    meas_csv = os.path.join(out_dir, "measurements-v77.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v7.7-GNO-RECURSIVE-MULTI-LOOP-FUSION-77",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "multi_loop_collapse": {
            "total_flat_instructions": n_insts,
            "total_affine_instructions": v77_meta["total_affine_raw"],
            "v76_detected_loops": v76_meta["detected_loops"],
            "v77_detected_loops": v77_meta["detected_loops"],
            "v77_super_matrices_built": v77_meta["super_matrices_built"],
            "v77_dag_nodes": v77_meta["dag_nodes"],
            "v77_affine_compression_ratio": round(
                v77_meta["total_affine_raw"] / max(v77_meta["total_affine_folded"], 1), 1
            ),
        },
        "verification": {
            "total_oracle_checks": checks,
            "total_oracle_mismatches": mismatches,
            "holdout_checks": holdout_checks,
            "holdout_mismatches": holdout_mismatches,
        },
        "variants": v_sum,
        "artifacts_sha256": {
            "v77_super_matrix_jit.c": _sha256_file(os.path.join(out_dir, "v77_super_matrix_jit.c"))[:12],
            "measurements-v77.csv": _sha256_file(meas_csv)[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v77.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v77_experiment(), indent=2))
