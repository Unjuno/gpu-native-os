"""GPU-Native OS v6.9 (`GNO-COMPACT`) Full Experiment:
1. Back-to-Back Paired A/B Ratio Study (`n = 24` pairs at `workers = 1` and `workers = 2`, `N = 184,320`, `E = 8`)
   isolating H1 (`rec_wave8`: branchless clean-block-only 8-wide 512-bit AVX-512DQ recovery wavefront on
   `any_bm == 0ULL` blocks) and H2 (`hot_dense_fast`: single-indirection `emeta[pg].dense_idx_p1` write path
   eliminating the 8 KiB `dense_val_ptr[pg]` load).
2. Full 2x2 Holdout Ablation vs POSIX and unmodified v6.8 (`v68_gate_base`) under single-active-pool,
   POSIX-isolated, rotated-interleaved discipline (`N = 184,320`, `E = 8`, 4 seeds x 5 repeats = `n = 20`/cand),
   saved to `summary-v69.csv` and `paired-ab-v69.csv`.
"""
import csv
import math
import os
import statistics
import time
from typing import Any, Dict, List, Tuple

from experiments.v68.runtime import DEFAULT_CFG_V68, GnoV68NativeKernel
from experiments.v69.runtime import (
    DEFAULT_CFG_V69,
    GnoV69NativeKernel,
    emit_v69_cuda_megakernel,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]


def _pct(vals: List[float], p: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    idx = (len(s) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def run_v69_experiment() -> Dict[str, Any]:
    t_start = time.perf_counter()
    cu_path = os.path.join(OUT_DIR, "gno_v69_compact_megakernel.cu")
    cu_sha = emit_v69_cuda_megakernel(cu_path)

    holdout_n = 184_320
    seeds = [3001, 3002, 3003, 3004]
    repeats = 5

    k69 = GnoV69NativeKernel()
    for r in (1, 2, 0):
        k69.run_compact_bench("v69_compact", 2, 18_432, r, 3001, DEFAULT_CFG_V69)

    # 1. Jitter-immune back-to-back paired A/B ratio study (workers=1 and workers=2, n=24 pairs)
    paired_rows: List[Dict[str, Any]] = []
    ab_specs = [
        ("H1_rec_wave8_clean_rec", {"rec_wave8": 0, "hot_dense_fast": 1}, {"rec_wave8": 1, "hot_dense_fast": 1}, "recover_us"),
        ("H1_rec_wave8_clean_tot", {"rec_wave8": 0, "hot_dense_fast": 1}, {"rec_wave8": 1, "hot_dense_fast": 1}, "elapsed_us"),
        ("H2_hot_dense_fast_exec", {"rec_wave8": 1, "hot_dense_fast": 0}, {"rec_wave8": 1, "hot_dense_fast": 1}, "exec_us"),
        ("H2_hot_dense_fast_tot",  {"rec_wave8": 1, "hot_dense_fast": 0}, {"rec_wave8": 1, "hot_dense_fast": 1}, "elapsed_us"),
    ]
    print(f"=== GPU-Native OS v6.9 (GNO-COMPACT) Paired A/B Ratio Study (N={holdout_n}, n=24 pairs, CUDA sha={cu_sha}) ===")
    for workers in (1, 2):
        print(f"\n--- workers={workers} ---")
        for reg_id, reg_name in HOLDOUT_REGIMES:
            k69.run_compact_bench("v69_compact", workers, holdout_n, reg_id, 3001, DEFAULT_CFG_V69)
            for label, cfg_a, cfg_b, metric in ab_specs:
                ratios: List[float] = []
                a_vals: List[float] = []
                b_vals: List[float] = []
                wins = 0
                for i in range(24):
                    s = seeds[i % len(seeds)]
                    if i % 2 == 0:
                        ra = k69.run_compact_bench("v69_compact", workers, holdout_n, reg_id, s, {**DEFAULT_CFG_V69, **cfg_a})
                        rb = k69.run_compact_bench("v69_compact", workers, holdout_n, reg_id, s, {**DEFAULT_CFG_V69, **cfg_b})
                    else:
                        rb = k69.run_compact_bench("v69_compact", workers, holdout_n, reg_id, s, {**DEFAULT_CFG_V69, **cfg_b})
                        ra = k69.run_compact_bench("v69_compact", workers, holdout_n, reg_id, s, {**DEFAULT_CFG_V69, **cfg_a})
                    va, vb = float(ra[metric]), float(rb[metric])
                    a_vals.append(va); b_vals.append(vb)
                    ratios.append(vb / va)
                    if vb < va:
                        wins += 1
                med_pct = (statistics.median(ratios) - 1.0) * 100.0
                row = {
                    "workers": workers,
                    "regime": reg_name,
                    "ablation": label,
                    "metric": metric,
                    "n_pairs": 24,
                    "median_a_us": round(statistics.median(a_vals), 2),
                    "median_b_us": round(statistics.median(b_vals), 2),
                    "paired_delta_pct": round(med_pct, 2),
                    "wins": wins,
                }
                paired_rows.append(row)
                print(
                    f"  {reg_name:24s} | {label:24s} | A={row['median_a_us']:7.1f}us B={row['median_b_us']:7.1f}us "
                    f"| delta={med_pct:+6.2f}% | wins={wins:2d}/24"
                )

    paired_csv = os.path.join(OUT_DIR, "paired-ab-v69.csv")
    with open(paired_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired_rows[0].keys()))
        w.writeheader()
        w.writerows(paired_rows)

    # 2. Full 2x2 Holdout Ablation vs POSIX & unmodified v6.8 (single-active-pool discipline)
    v69_candidates: List[Tuple[str, str, Dict[str, int]]] = [
        ("v69_w80_hdf0", "v69_compact", {**DEFAULT_CFG_V69, "rec_wave8": 0, "hot_dense_fast": 0}),
        ("v69_w81_hdf0", "v69_compact", {**DEFAULT_CFG_V69, "rec_wave8": 1, "hot_dense_fast": 0}),
        ("v69_w80_hdf1", "v69_compact", {**DEFAULT_CFG_V69, "rec_wave8": 0, "hot_dense_fast": 1}),
        ("v69_w81_hdf1", "v69_compact", {**DEFAULT_CFG_V69, "rec_wave8": 1, "hot_dense_fast": 1}),
    ]
    all_candidate_names = ["posix_pipe_criu", "v68_gate_base"] + [c[0] for c in v69_candidates]
    agg: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        reg_name: {cname: [] for cname in all_candidate_names}
        for _, reg_name in HOLDOUT_REGIMES
    }

    for reg_id, reg_name in HOLDOUT_REGIMES:
        for s in seeds:
            for _ in range(repeats):
                res = k69.run_compact_bench("posix_pipe_criu", 2, holdout_n, reg_id, s, DEFAULT_CFG_V69)
                agg[reg_name]["posix_pipe_criu"].append(res)
        k69.run_compact_bench("v69_compact", 2, holdout_n, reg_id, seeds[0], DEFAULT_CFG_V69)
        for s in seeds:
            for rep in range(repeats):
                order = list(v69_candidates)
                shift = rep % len(order)
                order = order[shift:] + order[:shift]
                for cname, mode, cfg in order:
                    res = k69.run_compact_bench(mode, 2, holdout_n, reg_id, s, cfg)
                    agg[reg_name][cname].append(res)

    k69.close()

    k68 = GnoV68NativeKernel()
    try:
        for r in (1, 2, 0):
            k68.run_gate_bench("v68_gate", 2, 18_432, r, 3001, DEFAULT_CFG_V68)
        for reg_id, reg_name in HOLDOUT_REGIMES:
            for s in seeds:
                for _ in range(repeats):
                    res = k68.run_gate_bench("v68_gate", 2, holdout_n, reg_id, s, DEFAULT_CFG_V68)
                    agg[reg_name]["v68_gate_base"].append(res)
    finally:
        k68.close()

    # Bit-exactness verification
    for _, reg_name in HOLDOUT_REGIMES:
        ref_r = agg[reg_name]["posix_pipe_criu"][0]
        for cname in all_candidate_names:
            c0 = agg[reg_name][cname][0]
            for kxor in ("read_xor_64", "ipc_xor_64", "recovered_xor_64"):
                assert c0[kxor] == ref_r[kxor], f"Bit mismatch {reg_name} {cname} {kxor}"

    summary_rows: List[Dict[str, Any]] = []
    for _, reg_name in HOLDOUT_REGIMES:
        for cname in all_candidate_names:
            rs = agg[reg_name][cname]
            els = [r["elapsed_us"] for r in rs]
            summary_rows.append({
                "regime": reg_name,
                "candidate": cname,
                "n": len(rs),
                "p50_us": round(_pct(els, 0.5), 2),
                "p25_us": round(_pct(els, 0.25), 2),
                "p75_us": round(_pct(els, 0.75), 2),
                "iqr_us": round(_pct(els, 0.75) - _pct(els, 0.25), 2),
                "exec_p50_us": round(_pct([r["exec_us"] for r in rs], 0.5), 1),
                "ipc_p50_us": round(_pct([r["ipc_us"] for r in rs], 0.5), 1),
                "ckpt_p50_us": round(_pct([r["ckpt_us"] for r in rs], 0.5), 1),
                "rec_p50_us": round(_pct([r["recover_us"] for r in rs], 0.5), 1),
                "written_bytes": int(rs[0]["written_bytes"]),
                "rec_wave8_pairs_p50": int(_pct([float(r["rec_wave8_pairs"]) for r in rs], 0.5)),
                "read_xor_64_s3001": f"0x{rs[0]['read_xor_64']:016x}",
                "recovered_xor_64_s3001": f"0x{rs[0]['recovered_xor_64']:016x}",
            })
    summary_csv = os.path.join(OUT_DIR, "summary-v69.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\n=== Holdout 2x2 Summary (N={holdout_n}, E=8, n={len(seeds)*repeats}/cand) ===")
    for _, reg_name in HOLDOUT_REGIMES:
        p_posix = _pct([r["elapsed_us"] for r in agg[reg_name]["posix_pipe_criu"]], 0.5)
        p_v68 = _pct([r["elapsed_us"] for r in agg[reg_name]["v68_gate_base"]], 0.5)
        print(f"\n--- {reg_name} ---")
        for cname in all_candidate_names:
            rs = agg[reg_name][cname]
            els = [r["elapsed_us"] for r in rs]
            p50 = _pct(els, 0.5)
            iqr = _pct(els, 0.75) - _pct(els, 0.25)
            ex = _pct([r["exec_us"] for r in rs], 0.5)
            rec = _pct([r["recover_us"] for r in rs], 0.5)
            w8p = int(_pct([float(r["rec_wave8_pairs"]) for r in rs], 0.5))
            print(
                f"  {cname:20s} P50={p50:8.2f}us (IQR={iqr:6.1f}) "
                f"vsPOSIX={p_posix/p50:5.2f}x vsV68={p_v68/p50:5.2f}x "
                f"exec={ex:7.1f} rec={rec:6.1f} w8p={w8p:5d}"
            )

    print(f"\nTotal experiment wall time: {time.perf_counter() - t_start:.2f}s")
    return {"cu_sha": cu_sha}


if __name__ == "__main__":
    run_v69_experiment()
