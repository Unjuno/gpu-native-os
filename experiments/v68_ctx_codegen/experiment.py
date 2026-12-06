"""v6.8 GNO-CTX-CODEGEN: Contextual Dispatch, Multi-Depth Ring Fusion (k=4/8/16), Codegen & Holdout Eval."""

from __future__ import annotations

import csv
import hashlib
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from .codegen import compile_ring_ir, emit_ptx80, emit_wgsl, validate_codegen_artifacts
from .runtime import (
    EXEC_CTX_ADAPT,
    EXEC_FUSED_1T,
    EXEC_FUSED_2T,
    EXEC_SCALAR_1T,
    MUTANT_BAD_CTX_SPLIT,
    MUTANT_BAD_POW_STEP,
    MUTANT_BAD_RLE_HDR,
    GnoV68Runtime,
    MultiAsidWorkload,
    build_asid_workload,
    get_holdout_suite,
    get_train_suite,
    python_asid_oracle,
    run_sympy_power_proofs,
)

_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class CtxPolicy:
    fusion_k: int
    tau_work: int


def verify_all(rt: GnoV68Runtime) -> Dict[str, object]:
    sym_res = run_sympy_power_proofs()
    assert all(sym_res.values()), f"SymPy proof failed: {sym_res}"

    wl = build_asid_workload(
        "verify_ctx", "verify", [64] * 4, [37, 13, 64, 5], [0.50, 0.25, 0.50, 0.25], True, seed=888
    )
    py_out, py_hash = python_asid_oracle(wl)

    oracle_checks = 0
    oracle_mismatches = 0
    for em in (EXEC_SCALAR_1T, EXEC_FUSED_1T, EXEC_FUSED_2T, EXEC_CTX_ADAPT):
        for fk in (4, 8, 16):
            out_s, st = rt.run(wl, em, fusion_k=fk, tau_work=512, use_adaptive_rle=1)
            oracle_checks += 1
            if int(st.state_hash) != py_hash or int(st.roundtrip_ok) != 1 or [int(x) for x in out_s] != py_out:
                oracle_mismatches += 1

    mutants = [
        ("MUTANT_BAD_POW_STEP", MUTANT_BAD_POW_STEP, EXEC_FUSED_1T),
        ("MUTANT_BAD_CTX_SPLIT", MUTANT_BAD_CTX_SPLIT, EXEC_CTX_ADAPT),
        ("MUTANT_BAD_RLE_HDR", MUTANT_BAD_RLE_HDR, EXEC_FUSED_1T),
    ]
    killed = 0
    for _m_name, m_id, em in mutants:
        _, st_m = rt.run(wl, em, fusion_k=16, tau_work=256, use_adaptive_rle=1, mutant_id=m_id)
        if int(st_m.state_hash) != py_hash or int(st_m.roundtrip_ok) != 1:
            killed += 1

    ir16 = compile_ring_ir("gno_v68_asid_fused16", 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 1024, 16)
    cg_ok, cg_hashes = validate_codegen_artifacts(ir16)
    assert cg_ok

    return {
        "sympy_proofs": sym_res,
        "oracle_checks": oracle_checks,
        "oracle_mismatches": oracle_mismatches,
        "mutants_total": len(mutants),
        "mutants_killed": killed,
        "codegen_ok": cg_ok,
        "codegen_hashes": cg_hashes,
        "ir16": ir16,
    }


def _eval_ctx_on_suite(
    rt: GnoV68Runtime, suite: List[MultiAsidWorkload],
    ref_p50: Dict[str, float], ref_hashes: Dict[str, int], pol: CtxPolicy, repeats: int = 3,
) -> float:
    scores = []
    for wl in suite:
        raw_b = float(wl.total_words * 8)
        lats = []
        ck = int(raw_b)
        for _ in range(repeats):
            _, st = rt.run(wl, EXEC_CTX_ADAPT, fusion_k=pol.fusion_k, tau_work=pol.tau_work, use_adaptive_rle=1)
            assert int(st.state_hash) == ref_hashes[wl.name] and int(st.roundtrip_ok) == 1
            lats.append(float(st.total_us))
            ck = int(st.ckpt_bytes)
        p50 = float(np.median(lats))
        scores.append(0.70 * (p50 / ref_p50[wl.name]) + 0.30 * (ck / raw_b))
    return float(np.mean(scores))


def main() -> None:
    rt = GnoV68Runtime(sanitize=False)
    ver = verify_all(rt)
    assert ver["oracle_mismatches"] == 0 and ver["mutants_killed"] == ver["mutants_total"]

    (_DIR / "gno_v68_fused16.ptx").write_text(emit_ptx80(ver["ir16"]))
    (_DIR / "gno_v68_fused16.wgsl").write_text(emit_wgsl(ver["ir16"]))

    train_suite = get_train_suite(seed=301)
    tr_ref_p50: Dict[str, float] = {}
    tr_ref_h: Dict[str, int] = {}
    for wl in train_suite:
        rt.run(wl, EXEC_SCALAR_1T, fusion_k=1, use_adaptive_rle=0)
        lats = []
        for _ in range(5):
            _, st = rt.run(wl, EXEC_SCALAR_1T, fusion_k=1, use_adaptive_rle=0)
            lats.append(float(st.total_us))
            tr_ref_h[wl.name] = int(st.state_hash)
        tr_ref_p50[wl.name] = float(np.median(lats))

    best_pol = CtxPolicy(16, 32768)
    best_sc = float("inf")
    for fk in (4, 8, 16):
        for tw in (2048, 8192, 32768, 131072, 262144):
            p = CtxPolicy(fk, tw)
            sc = _eval_ctx_on_suite(rt, train_suite, tr_ref_p50, tr_ref_h, p, repeats=3)
            if sc < best_sc:
                best_sc = sc
                best_pol = p

    candidates = [
        ("scalar_1t_raw", EXEC_SCALAR_1T, 1, 0, 0),
        ("fused4_1t_rle", EXEC_FUSED_1T, 4, 0, 1),
        ("fused16_1t_rle", EXEC_FUSED_1T, 16, 0, 1),
        ("fused16_2t_rle", EXEC_FUSED_2T, 16, 0, 1),
        ("ctx_adapt_opt", EXEC_CTX_ADAPT, best_pol.fusion_k, best_pol.tau_work, 1),
    ]

    raw_rows = []
    for hs in (1101, 1201):
        for wl in get_holdout_suite(seed=hs):
            _, st_ref = rt.run(wl, EXEC_SCALAR_1T, fusion_k=1, use_adaptive_rle=0)
            ref_h = int(st_ref.state_hash)
            raw_b = float(wl.total_words * 8)
            for cname, em, fk, tw, arle in candidates:
                rt.run(wl, em, fk, tw, arle)
                for _ in range(6):
                    _, st = rt.run(wl, em, fk, tw, arle)
                    assert int(st.state_hash) == ref_h and int(st.roundtrip_ok) == 1
                    raw_rows.append(
                        {
                            "workload": wl.name, "candidate": cname,
                            "total_us": float(st.total_us), "ckpt_bytes": int(st.ckpt_bytes),
                            "comp_ratio": raw_b / float(st.ckpt_bytes),
                            "par_asids": int(st.parallel_asids), "inl_asids": int(st.inline_asids),
                        }
                    )

    summary_rows = []
    for wn in ("holdout_massive_dense", "holdout_extreme_bimodal", "holdout_ultra_sparse_3p", "holdout_short_burst"):
        ref_p50_w = float(np.median([r["total_us"] for r in raw_rows if r["workload"] == wn and r["candidate"] == "scalar_1t_raw"]))
        for cname, *_ in candidates:
            sub = [r for r in raw_rows if r["workload"] == wn and r["candidate"] == cname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50, p95, p99 = [float(x) for x in np.percentile(lats, [50, 95, 99])]
            ck = int(sub[0]["ckpt_bytes"])
            summary_rows.append(
                {
                    "workload": wn, "candidate": cname, "samples": len(sub),
                    "p50_us": round(p50, 2), "p95_us": round(p95, 2), "p99_us": round(p99, 2),
                    "speedup": round(ref_p50_w / p50, 3), "ckpt_bytes": ck,
                    "comp_ratio": round(float(sub[0]["comp_ratio"]), 3),
                    "par_asids": int(sub[0]["par_asids"]), "inl_asids": int(sub[0]["inl_asids"]),
                    "composite_J": round(0.70 * (p50 / ref_p50_w) + 0.30 * (ck / (2048.0 * 8.0)), 4),
                }
            )

    with (_DIR / "measurements_summary-v68.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print(f"Done on {platform.machine()} / {gcc_ver} / Python {platform.python_version()}")


if __name__ == "__main__":
    main()
