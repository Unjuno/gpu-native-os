"""GPU-Native OS v7.5 (`GNO-SUBMS-SIMD-JIT-75`): Cold-Start 1-Shot vs C11 Scalar & v7.4 KMP-JIT Benchmark."""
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

from experiments.v60.oracle_v60 import OP_PUT
from experiments.v62.experiment import _stats
from experiments.v73.dag_compiler import (
    OP_BRIDGE_HASH_TO_REGS,
    OP_BRIDGE_REGS_TO_KV,
    OP_MAT_BASE,
    FlatInst,
    eval_v73_flat_vm_oracle,
    generate_v73_mixed_bytecode,
)
from experiments.v74.experiment import generate_holdout_adversarial_stream
from experiments.v74.runtime import (
    MODE_JIT_PERSIST as V74_MODE_JIT,
    GnoV74JitSession,
    pack_flat_insts,
)
from experiments.v75.runtime import (
    MODE_SCALAR_FLAT,
    MODE_SIMD_JIT,
    GnoV75SimdJitSession,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_non_periodic_stream(n_affine: int = 131_072, reg_dim: int = 16, seed: int = 7502) -> Tuple[List[FlatInst], int]:
    """Generates an adversarial completely non-periodic affine stream to test O(1) divisor rejection."""
    rng = random.Random(seed)
    insts: List[FlatInst] = [
        (OP_PUT, 0, 0, 0, (1 << 48) | 1, rng.getrandbits(64), 0),
        (OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0),
    ]
    for _ in range(n_affine):
        insts.append((
            OP_MAT_BASE + rng.randrange(5),
            rng.randrange(reg_dim),
            rng.randrange(reg_dim),
            0,
            rng.getrandbits(64),
            rng.getrandbits(64),
            0,
        ))
    insts.append((OP_BRIDGE_REGS_TO_KV, 0, 0, 0, 0, 0, 0))
    return insts, reg_dim


def generate_dirty_padding_periodic_stream(seed: int = 7503) -> Tuple[List[FlatInst], int]:
    """Generates a periodic affine stream where unused `c`/`aux` fields differ across repetitions,
    exercising the sound field-wise fallback verifier when raw memcmp rejects."""
    rng = random.Random(seed)
    reg_dim = 16
    insts: List[FlatInst] = [
        (OP_PUT, 0, 0, 0, (1 << 48) | 9, rng.getrandbits(64), 0),
        (OP_BRIDGE_HASH_TO_REGS, 0, 0, 0, 0, 0, 0),
    ]
    body = [
        (OP_MAT_BASE + rng.randrange(5), rng.randrange(reg_dim), rng.randrange(reg_dim), 0,
         rng.getrandbits(64), rng.getrandbits(64), 0)
        for _ in range(32)
    ]
    for rep in range(64):
        for oc, a, b, _c, kc, vi, _aux in body:
            insts.append((oc, a, b, rep, kc, vi, rep * 17))
    insts.append((OP_BRIDGE_REGS_TO_KV, 0, 0, 0, 0, 0, 0))
    return insts, reg_dim


def run_v75_experiment(out_dir: str | None = None, n_trials: int = 15) -> Dict[str, Any]:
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

    s74_1w = GnoV74JitSession(n_shards=1, est_unique_keys=est_u, max_insts=n_insts)
    s75_1w = GnoV75SimdJitSession(n_shards=1, est_unique_keys=est_u, max_insts=n_insts)
    s75_2w = GnoV75SimdJitSession(n_shards=2, est_unique_keys=est_u, max_insts=n_insts)

    variants = [
        "c11_scalar_flat_vm",
        "v74_kmp_jit_cold_1w",
        "v75_simd_jit_cold_1w",
        "v75_simd_jit_cold_2w",
        "v75_simd_jit_warm_1w",
    ]

    def _run_var(v: str) -> Dict[str, Any]:
        if v == "c11_scalar_flat_vm":
            return s75_1w.run_stream(packed, n_insts, reg_dim, mode=MODE_SCALAR_FLAT)
        if v == "v74_kmp_jit_cold_1w":
            return s74_1w.run_stream(packed, n_insts, reg_dim, mode=V74_MODE_JIT)
        if v == "v75_simd_jit_cold_1w":
            return s75_1w.run_stream(packed, n_insts, reg_dim, mode=MODE_SIMD_JIT)
        if v == "v75_simd_jit_cold_2w":
            return s75_2w.run_stream(packed, n_insts, reg_dim, mode=MODE_SIMD_JIT)
        return s75_1w.execute_compiled(packed, n_insts, reg_dim)

    for v in variants:
        _run_var(v)
    comp_meta = s75_1w.compile_only(packed, n_insts, reg_dim)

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

    s74_1w.close()
    s75_1w.close()
    s75_2w.close()

    np_insts, np_dim = generate_non_periodic_stream(n_affine=131_072, reg_dim=16, seed=7502)
    np_pack = pack_flat_insts(np_insts)
    np_oracle = eval_v73_flat_vm_oracle(np_insts, np_dim)
    v74_np_comp, v75_np_comp = [], []
    with GnoV74JitSession(1, 256, len(np_insts)) as ns74, GnoV75SimdJitSession(1, 256, len(np_insts)) as ns75:
        for _ in range(10):
            r74 = ns74.run_stream(np_pack, len(np_insts), np_dim, mode=V74_MODE_JIT)
            r75 = ns75.run_stream(np_pack, len(np_insts), np_dim, mode=MODE_SIMD_JIT)
            for r in (r74, r75):
                checks += 1
                if r["vm_digest"] != np_oracle["vm_digest"] or r["detected_loops"] != 0:
                    mismatches += 1
            v74_np_comp.append(r74["compile_us"])
            v75_np_comp.append(r75["compile_us"])

    holdout_checks = 0
    holdout_mismatches = 0
    fallback_verified = False
    dp_insts, dp_dim = generate_dirty_padding_periodic_stream(seed=7503)
    dp_pack = pack_flat_insts(dp_insts)
    dp_oracle = eval_v73_flat_vm_oracle(dp_insts, dp_dim)
    with GnoV75SimdJitSession(2, 256, len(dp_insts)) as dps:
        r_dp = dps.run_stream(dp_pack, len(dp_insts), dp_dim, mode=MODE_SIMD_JIT)
        holdout_checks += 1
        checks += 1
        if r_dp["vm_digest"] != dp_oracle["vm_digest"] or r_dp["detected_loops"] != 1:
            holdout_mismatches += 1
            mismatches += 1
        fallback_verified = (r_dp["fallback_verified_loops"] == 1 and r_dp["total_affine_folded"] == 32)

    holdout_kinds = [
        "cross_phase_snapshot_bridge_recover",
        "non_periodic_affine_and_wrap64",
        "large_period_1024",
        "mixed_stress",
    ]
    for idx in range(20):
        kind = holdout_kinds[idx % len(holdout_kinds)]
        h_insts, h_dim = generate_holdout_adversarial_stream(seed=75500 + idx, kind=kind)
        h_pack = pack_flat_insts(h_insts)
        h_oracle = eval_v73_flat_vm_oracle(h_insts, h_dim)
        with GnoV75SimdJitSession(2, 256, len(h_insts)) as hs2:
            r_sc = hs2.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_SCALAR_FLAT)
            r_jit = hs2.run_stream(h_pack, len(h_insts), h_dim, mode=MODE_SIMD_JIT)
            for r in (r_sc, r_jit):
                holdout_checks += 1
                checks += 1
                if r["vm_digest"] != h_oracle["vm_digest"] or r["kv_hash"] != h_oracle["kv_hash"]:
                    holdout_mismatches += 1
                    mismatches += 1

    scalar_med = _stats(e2e_times["c11_scalar_flat_vm"])["median"]
    v74_comp_med = _stats(comp_times["v74_kmp_jit_cold_1w"])["median"]
    v75_comp_med = _stats(comp_times["v75_simd_jit_cold_1w"])["median"]

    v_sum: Dict[str, Any] = {}
    for v in variants:
        st_e2e = _stats(e2e_times[v])
        v_sum[v] = {
            "compile_median_us": round(_stats(comp_times[v])["median"], 2),
            "exec_median_us": round(_stats(exec_times[v])["median"], 2),
            "e2e_median_us": round(st_e2e["median"], 2),
            "e2e_iqr_us": round(st_e2e["iqr"], 2),
            "logical_m_ops_per_sec": round(n_insts / max(st_e2e["median"], 1e-6), 2),
            "speedup_vs_c11_scalar": round(scalar_med / max(st_e2e["median"], 1e-6), 2),
        }

    meas_csv = os.path.join(out_dir, "measurements-v75.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    np_v74_med = _stats(v74_np_comp)["median"]
    np_v75_med = _stats(v75_np_comp)["median"]
    summary = {
        "version": "v7.5-GNO-SUBMS-SIMD-JIT-75",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver, "cpu_cores": os.cpu_count()},
        "compiler_breakthrough": {
            "total_flat_instructions": n_insts,
            "memcmp_verified_loops": comp_meta["memcmp_verified_loops"],
            "fallback_dirty_padding_verified": fallback_verified,
            "v74_kmp_compile_us": round(v74_comp_med, 2),
            "v75_simd_compile_us": round(v75_comp_med, 2),
            "compile_speedup_vs_v74_kmp": round(v74_comp_med / max(v75_comp_med, 1e-6), 2),
            "non_periodic_v74_kmp_compile_us": round(np_v74_med, 2),
            "non_periodic_v75_simd_compile_us": round(np_v75_med, 2),
            "non_periodic_compile_speedup": round(np_v74_med / max(np_v75_med, 1e-6), 2),
        },
        "verification": {
            "total_oracle_checks": checks,
            "total_oracle_mismatches": mismatches,
            "holdout_checks": holdout_checks,
            "holdout_mismatches": holdout_mismatches,
        },
        "variants": v_sum,
        "artifacts_sha256": {
            "v75_simd_jit.c": _sha256_file(os.path.join(out_dir, "v75_simd_jit.c"))[:12],
            "measurements-v75.csv": _sha256_file(meas_csv)[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v75.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v75_experiment(), indent=2))
