"""GPU-Native OS v7.4 (`GNO-C11-JIT-PERSISTENT-74`): C11 KMP-JIT & Persistent Multi-Shard OS Benchmark."""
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
    MASK64,
    OP_ADD,
    OP_CAS,
    OP_CRASH_RECOVER,
    OP_DEL,
    OP_GET,
    OP_IPC_PUSH,
    OP_PUT,
    OP_SNAPSHOT,
)
from experiments.v62.experiment import _stats
from experiments.v73.dag_compiler import (
    OP_BRIDGE_HASH_TO_REGS,
    OP_BRIDGE_REGS_TO_KV,
    OP_MAT_BASE,
    FlatInst,
    GnoV73DAGCompiler,
    eval_v73_flat_vm_oracle,
    generate_v73_mixed_bytecode,
)
from experiments.v74.runtime import (
    MODE_JIT_PERSIST,
    MODE_SCALAR_FLAT,
    GnoV74JitSession,
    pack_flat_insts,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_holdout_adversarial_stream(seed: int, kind: str) -> Tuple[List[FlatInst], int]:
    """Generates disjoint holdout streams testing edge cases not seen in the primary benchmark."""
    rng = random.Random(seed)
    insts: List[FlatInst] = []
    reg_dim = rng.choice([4, 8, 16, 24])

    if kind == "cross_phase_snapshot_bridge_recover":
        keys = [((1 << 48) | (i + 1)) for i in range(64)]
        for k in keys:
            insts.append((OP_PUT, 0, 0, 0, k, rng.getrandbits(64), 0))
        insts.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 0))
        for _ in range(128):
            k = rng.choice(keys)
            oc = rng.choice([OP_PUT, OP_ADD, OP_DEL, OP_CAS, OP_GET])
            insts.append((oc, 0, 0, 0, k, rng.getrandbits(64), rng.getrandbits(64)))
        insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
        body = [
            (OP_MAT_BASE + rng.randrange(5), rng.randrange(reg_dim), rng.randrange(reg_dim), 0,
             rng.getrandbits(64), rng.getrandbits(64), 0)
            for _ in range(12)
        ]
        for _ in range(32):
            insts.extend(body)
        insts.append((OP_BRIDGE_REGS_TO_KV, 0, 0, 0, 0, 0, 0))
        insts.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, 0))
        insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
        insts.append((OP_BRIDGE_REGS_TO_KV, 1, 0, 0, 0, 0, 0))
    elif kind == "non_periodic_affine_and_wrap64":
        k1 = (1 << 48) | 7
        insts.append((OP_PUT, 0, 0, 0, k1, MASK64, 0))
        insts.append((OP_ADD, 0, 0, 0, k1, 5, 0))
        insts.append((OP_CAS, 0, 0, 0, k1, 42, 4))
        insts.append((OP_CAS, 0, 0, 0, k1, 99, 4))
        insts.append((OP_IPC_PUSH, 1, 2, 0, 0, MASK64, 0))
        insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
        for _ in range(97):
            insts.append((
                OP_MAT_BASE + rng.randrange(5), rng.randrange(reg_dim), rng.randrange(reg_dim), 0,
                rng.getrandbits(64), rng.getrandbits(64), 0
            ))
        insts.append((OP_BRIDGE_REGS_TO_KV, 0, 0, 0, 0, 0, 0))
    elif kind == "large_period_1024":
        insts.append((OP_PUT, 0, 0, 0, (1 << 48) | 1, rng.getrandbits(64), 0))
        insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
        body = [
            (OP_MAT_BASE + rng.randrange(5), rng.randrange(reg_dim), rng.randrange(reg_dim), 0,
             rng.getrandbits(64), rng.getrandbits(64), 0)
            for _ in range(1024)
        ]
        for _ in range(8):
            insts.extend(body)
        insts.append((OP_BRIDGE_REGS_TO_KV, 0, 0, 0, 0, 0, 0))
    else:
        keys = [((2 << 48) | (i + 1)) for i in range(48)]
        for ph in range(3):
            for _ in range(150):
                k = rng.choice(keys)
                r = rng.randrange(10)
                if r < 3:
                    insts.append((OP_PUT, ph, 0, 0, k, rng.getrandbits(64), 0))
                elif r < 5:
                    insts.append((OP_ADD, ph, 0, 0, k, rng.getrandbits(64), 0))
                elif r < 7:
                    insts.append((OP_DEL, ph, 0, 0, k, 0, 0))
                elif r < 8:
                    insts.append((OP_IPC_PUSH, ph, rng.randrange(4), 0, 0, rng.getrandbits(64), 0))
                elif r == 8:
                    insts.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 0))
                else:
                    insts.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, 0))
            insts.append((OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0))
            p = rng.choice([8, 16, 24])
            reps = rng.choice([1, 4, 16])
            body = [
                (OP_MAT_BASE + rng.randrange(5), rng.randrange(reg_dim), rng.randrange(reg_dim), 0,
                 rng.getrandbits(64), rng.getrandbits(64), 0)
                for _ in range(p)
            ]
            for _ in range(reps):
                insts.extend(body)
            insts.append((OP_BRIDGE_REGS_TO_KV, ph, 0, 0, 0, 0, 0))

    return insts, reg_dim


def run_v74_experiment(out_dir: str | None = None, n_trials: int = 15) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))

    insts, reg_dim, est_u = generate_v73_mixed_bytecode(
        n_os_per_phase=16_384,
        sched_dim=16,
        loop_body_len=64,
        loop_repeats=2_048,
        n_mixed_phases=2,
        seed=7301,
    )
    packed = pack_flat_insts(insts)
    n_insts = len(insts)

    oracle = eval_v73_flat_vm_oracle(insts, reg_dim)

    v73_comp = GnoV73DAGCompiler()
    t_py0 = time.perf_counter()
    _ = v73_comp.compile_flat_stream(insts, reg_dim)
    v73_py_compile_us = (time.perf_counter() - t_py0) * 1e6

    sess_1w = GnoV74JitSession(n_shards=1, est_unique_keys=est_u, max_insts=n_insts)
    sess_2w = GnoV74JitSession(n_shards=2, est_unique_keys=est_u, max_insts=n_insts)

    variants = [
        "c11_scalar_flat_vm",
        "gno_v74_jit_cold_1w",
        "gno_v74_jit_cold_2w",
        "gno_v74_jit_warm_1w",
        "gno_v74_jit_warm_2w",
    ]

    sess_1w.compile_only(packed, n_insts, reg_dim)
    comp_meta_2w = sess_2w.compile_only(packed, n_insts, reg_dim)

    def _run_var(v: str) -> Dict[str, Any]:
        if v == "c11_scalar_flat_vm":
            return sess_1w.run_stream(packed, n_insts, reg_dim, mode=MODE_SCALAR_FLAT)
        if v == "gno_v74_jit_cold_1w":
            return sess_1w.run_stream(packed, n_insts, reg_dim, mode=MODE_JIT_PERSIST)
        if v == "gno_v74_jit_cold_2w":
            return sess_2w.run_stream(packed, n_insts, reg_dim, mode=MODE_JIT_PERSIST)
        if v == "gno_v74_jit_warm_1w":
            return sess_1w.execute_compiled(packed, n_insts, reg_dim)
        return sess_2w.execute_compiled(packed, n_insts, reg_dim)

    for v in variants:
        _run_var(v)
    sess_1w.compile_only(packed, n_insts, reg_dim)
    sess_2w.compile_only(packed, n_insts, reg_dim)

    e2e_times: Dict[str, List[float]] = {v: [] for v in variants}
    comp_times: Dict[str, List[float]] = {v: [] for v in variants}
    exec_times: Dict[str, List[float]] = {v: [] for v in variants}
    os_times: Dict[str, List[float]] = {v: [] for v in variants}
    af_times: Dict[str, List[float]] = {v: [] for v in variants}
    br_times: Dict[str, List[float]] = {v: [] for v in variants}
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
            os_times[v].append(res["exec_os_us"])
            af_times[v].append(res["exec_affine_us"])
            br_times[v].append(res["exec_bridge_us"])
            raw_rows.append({
                "variant": v,
                "trial": trial,
                "compile_us": round(res["compile_us"], 3),
                "exec_os_us": round(res["exec_os_us"], 3),
                "exec_affine_us": round(res["exec_affine_us"], 3),
                "exec_bridge_us": round(res["exec_bridge_us"], 3),
                "exec_total_us": round(res["exec_total_us"], 3),
                "e2e_total_us": round(res["e2e_total_us"], 3),
                "oracle_match": int(match),
            })

    sess_1w.close()
    sess_2w.close()

    phase_scaling: Dict[str, Any] = {}
    for n_ph in (2, 4, 8):
        p_insts, p_dim, p_u = generate_v73_mixed_bytecode(
            n_os_per_phase=8_192,
            sched_dim=16,
            loop_body_len=64,
            loop_repeats=1_024,
            n_mixed_phases=n_ph,
            seed=7400 + n_ph,
        )
        p_pack = pack_flat_insts(p_insts)
        p_oracle = eval_v73_flat_vm_oracle(p_insts, p_dim)
        with GnoV74JitSession(n_shards=2, est_unique_keys=p_u, max_insts=len(p_insts)) as ps2, \
             GnoV74JitSession(n_shards=1, est_unique_keys=p_u, max_insts=len(p_insts)) as ps1:
            sc_times, cold_times, warm_times = [], [], []
            ps2.compile_only(p_pack, len(p_insts), p_dim)
            for _ in range(5):
                r_sc = ps1.run_stream(p_pack, len(p_insts), p_dim, mode=MODE_SCALAR_FLAT)
                r_cd = ps2.run_stream(p_pack, len(p_insts), p_dim, mode=MODE_JIT_PERSIST)
                r_wm = ps2.execute_compiled(p_pack, len(p_insts), p_dim)
                for r in (r_sc, r_cd, r_wm):
                    checks += 1
                    if r["vm_digest"] != p_oracle["vm_digest"]:
                        mismatches += 1
                sc_times.append(r_sc["e2e_total_us"])
                cold_times.append(r_cd["e2e_total_us"])
                warm_times.append(r_wm["exec_total_us"])
            sc_med = _stats(sc_times)["median"]
            cd_med = _stats(cold_times)["median"]
            wm_med = _stats(warm_times)["median"]
            phase_scaling[f"P={n_ph}"] = {
                "total_insts": len(p_insts),
                "scalar_flat_us": round(sc_med, 2),
                "v74_cold_2w_us": round(cd_med, 2),
                "v74_warm_2w_us": round(wm_med, 2),
                "warm_us_per_phase": round(wm_med / n_ph, 2),
                "cold_speedup_vs_c11_scalar": round(sc_med / max(cd_med, 1e-6), 2),
                "warm_speedup_vs_c11_scalar": round(sc_med / max(wm_med, 1e-6), 2),
            }

    holdout_kinds = [
        "cross_phase_snapshot_bridge_recover",
        "non_periodic_affine_and_wrap64",
        "large_period_1024",
        "mixed_stress",
    ]
    holdout_checks = 0
    holdout_mismatches = 0
    large_period_detected = False
    for idx in range(20):
        kind = holdout_kinds[idx % len(holdout_kinds)]
        h_insts, h_dim = generate_holdout_adversarial_stream(seed=74500 + idx, kind=kind)
        h_pack = pack_flat_insts(h_insts)
        h_oracle = eval_v73_flat_vm_oracle(h_insts, h_dim)
        with GnoV74JitSession(n_shards=2, est_unique_keys=256, max_insts=len(h_insts)) as hs2:
            r_sc = hs2.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_SCALAR_FLAT)
            r_jit = hs2.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_JIT_PERSIST)
            if kind == "large_period_1024" and r_jit["detected_loops"] >= 1 and r_jit["total_affine_folded"] == 1024:
                large_period_detected = True
            for r in (r_sc, r_jit):
                holdout_checks += 1
                checks += 1
                if r["vm_digest"] != h_oracle["vm_digest"] or r["kv_hash"] != h_oracle["kv_hash"]:
                    holdout_mismatches += 1
                    mismatches += 1

    scalar_med = _stats(e2e_times["c11_scalar_flat_vm"])["median"]
    v_sum: Dict[str, Any] = {}
    for v in variants:
        st_e2e = _stats(e2e_times[v])
        st_comp = _stats(comp_times[v])
        st_exec = _stats(exec_times[v])
        v_sum[v] = {
            "compile_median_us": round(st_comp["median"], 2),
            "exec_median_us": round(st_exec["median"], 2),
            "e2e_median_us": round(st_e2e["median"], 2),
            "e2e_iqr_us": round(st_e2e["iqr"], 2),
            "os_median_us": round(_stats(os_times[v])["median"], 2),
            "affine_median_us": round(_stats(af_times[v])["median"], 2),
            "bridge_median_us": round(_stats(br_times[v])["median"], 2),
            "logical_m_ops_per_sec": round(n_insts / max(st_e2e["median"], 1e-6), 2),
            "speedup_vs_c11_scalar": round(scalar_med / max(st_e2e["median"], 1e-6), 2),
        }

    meas_csv = os.path.join(out_dir, "measurements-v74.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    cold_2w_comp_us = v_sum["gno_v74_jit_cold_2w"]["compile_median_us"]
    summary = {
        "version": "v7.4-GNO-C11-JIT-PERSISTENT-74",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "compiler_comparison": {
            "total_flat_instructions": n_insts,
            "dag_nodes": comp_meta_2w["dag_nodes"],
            "detected_loops": comp_meta_2w["detected_loops"],
            "affine_compression_ratio": round(
                comp_meta_2w["total_affine_raw"] / max(comp_meta_2w["total_affine_folded"], 1), 1
            ),
            "v73_python_compile_us": round(v73_py_compile_us, 2),
            "v74_c11_kmp_compile_us": cold_2w_comp_us,
            "compile_speedup_vs_v73_python": round(v73_py_compile_us / max(cold_2w_comp_us, 1e-6), 2),
            "large_period_1024_detected": large_period_detected,
        },
        "verification": {
            "total_oracle_checks": checks,
            "total_oracle_mismatches": mismatches,
            "holdout_checks": holdout_checks,
            "holdout_mismatches": holdout_mismatches,
        },
        "variants": v_sum,
        "phase_scaling": phase_scaling,
        "artifacts_sha256": {
            "v74_jit_kernel.c": _sha256_file(os.path.join(out_dir, "v74_jit_kernel.c"))[:12],
            "measurements-v74.csv": _sha256_file(meas_csv)[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v74.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v74_experiment(), indent=2))
