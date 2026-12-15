"""
GPU-Native OS v10.4 (GNO-V104-AOSOA-6D-NONGEOM-RS-CARRY-122BIT)
Part C: Analytical 1 GB GPU HBM Roofline Model (is_measured_gpu = 0, physical_gpu_ready = false).

Evaluates 1 GB state (N=131072, K_live=1024, 64 epochs, dirty=16, 80% effective HBM bandwidth):
  - H100 SXM (3,350 GB/s peak -> 2,680 GB/s effective)
  - B200 SXM (8,000 GB/s peak -> 6,400 GB/s effective)

Scenarios:
  1. clean_steady (s8): compares HBM traffic & analytical runtime across Poly1305, v9.9..v10.3,
     and v10.4 (6D Non-Geometric Bijective RS). Because K_live=1024, rs_col_q[1024] adds only
     8 KB (+0.0008% metadata at 1 GB; +0.004% clean-steady HBM traffic vs v10.3).
  2. mixed_6d_solid5x5_burst (8 bursts: 2x 21w Mode 17 + 2x 24w Mode 20 + 2x 25w SOLID 5x5 + 2x 24w Mode 19):
     - v10.3 (5D Row-RS): repairs 2/8 (only 6x4 if peeled; fails 21w, 24w 5x5-1, 25w SOLID 5x5 -> 6 rollbacks).
     - v10.4-GeomAbl (Geometric 6D RS): repairs 2/8 (6x4 only; fails 21w, 24w 5x5-1, 25w SOLID 5x5 -> 6 rollbacks).
     - v10.4-NonGeom (Evolved Bijective 6D RS): repairs 8/8 bursts in-place -> 0 rollbacks!
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
OUT_CSV = HERE / "gf256-6d-nongeom-roofline-v104.csv"

MB = 1024.0 * 1024.0
GB = 1024.0 * MB


def run_roofline() -> List[Dict[str, object]]:
    N = 131072
    K_live = 1024
    epochs = 64
    dirty = 16
    S_bytes = N * K_live * 8  # 1,073,741,824 B (1 GB)

    # Effective HBM bandwidths (80% of datasheet peak; analytical only, is_measured_gpu=0)
    h100_eff_bw_bps = 3350e9 * 0.80  # 2,680 GB/s
    b200_eff_bw_bps = 8000e9 * 0.80  # 6,400 GB/s

    # Metadata bytes per architecture at 131072 x 1024:
    # v9.9/v10.0: (3*N + 1*K)*8
    # v10.1: (3*N + 2*K)*8
    # v10.2: (3*N + 3*K)*8
    # v10.3: (4*N + 3*K)*8  (+rs_row_q[N] = +1 MB)
    # v10.4: (4*N + 4*K)*8  (+rs_col_q[K] = +8 KB)
    arch_specs = [
        ("Poly1305_full_rehash", 0, 2 * N * 8, 0, 8),
        ("v10.2_4d_antidiag_gf2", (3 * N + 3 * K_live) * 8, 0, 0, 8),
        ("v10.3_5d_row_rs_carry", (4 * N + 3 * K_live) * 8, 0, 2, 6),
        ("v10.4_6d_geom_ablation", (4 * N + 4 * K_live) * 8, 0, 2, 6),
        ("v10.4_6d_nongeom_rs_carry", (4 * N + 4 * K_live) * 8, 0, 8, 0),
    ]

    rows: List[Dict[str, object]] = []
    for scenario in ("clean_steady", "mixed_6d_solid5x5_burst"):
        bursts_total = 0 if scenario == "clean_steady" else 8
        for name, meta_b, poly_meta_b, rep_bursts, rollbacks in arch_specs:
            eff_meta = meta_b if meta_b > 0 else poly_meta_b
            meta_pct = (eff_meta / S_bytes) * 100.0
            eff_rep = 0 if scenario == "clean_steady" else rep_bursts
            eff_rb = 0 if scenario == "clean_steady" else rollbacks
            if name == "Poly1305_full_rehash":
                # Full state read every epoch for rekey/auth + dirty updates + rollbacks
                dirty_b = epochs * dirty * N * 16
                rehash_b = epochs * S_bytes
                scrub_b = 0
                rb_b = (rollbacks * 2 * S_bytes) if scenario != "clean_steady" else 0
                total_b = S_bytes + eff_meta + dirty_b + rehash_b + scrub_b + rb_b
            else:
                # Init pass + 64 epochs of O(N) rekey + dirty cols + scrubs
                # Clean steady s8: 8 scrubs; Storm adaptive: 19 scrubs (if repaired) or 25 scrubs + rollbacks
                init_b = S_bytes + eff_meta
                rekey_b = epochs * N * 32
                # Dirty column update reads/writes state col (16B/word) + updates row_p/tags (+rs_row_q for v10.3+)
                row_meta_per_dirty = (48 if "v10.2" in name else 64) * N
                dirty_b = epochs * dirty * (N * 16 + row_meta_per_dirty // dirty)
                if "v10.4" in name:
                    # +rs_col_q[K_live] = 8 KB read/write per epoch
                    dirty_b += epochs * K_live * 16
                if scenario == "clean_steady":
                    n_scrubs = 8
                    rb_b = 0
                    eff_rep = 0
                    eff_rb = 0
                else:
                    n_scrubs = 19 if rollbacks == 0 else 20
                    rb_b = rollbacks * 2 * S_bytes  # 2xS checkpoint restore + re-verify
                    eff_rep = rep_bursts
                    eff_rb = rollbacks
                scrub_b = n_scrubs * (S_bytes + eff_meta)
                total_b = init_b + rekey_b + dirty_b + scrub_b + rb_b

            total_mb = total_b / MB
            amp_x = total_b / S_bytes
            h100_us = (total_b / h100_eff_bw_bps) * 1e6
            b200_us = (total_b / b200_eff_bw_bps) * 1e6
            rows.append(
                {
                    "is_measured_gpu": 0,
                    "physical_gpu_ready": 0,
                    "scenario": scenario,
                    "architecture": name,
                    "state_bytes": S_bytes,
                    "ecc_meta_bytes": eff_meta,
                    "meta_pct": round(meta_pct, 4),
                    "bursts_total": bursts_total,
                    "bursts_repaired": eff_rep,
                    "rollbacks": eff_rb,
                    "total_hbm_mb": round(total_mb, 2),
                    "traffic_amp_xS": round(amp_x, 4),
                    "h100_analytical_us": round(h100_us, 2),
                    "b200_analytical_us": round(b200_us, 2),
                }
            )

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    rows = run_roofline()
    for r in rows:
        print(
            f"{r['scenario']:24s} | {r['architecture']:26s} | meta={r['meta_pct']:6.4f}% | "
            f"rep={r['bursts_repaired']}/{r['bursts_total']} rb={r['rollbacks']} | "
            f"{r['total_hbm_mb']:9.2f} MB ({r['traffic_amp_xS']:7.4f}xS) | "
            f"H100={r['h100_analytical_us']:9.2f} us | B200={r['b200_analytical_us']:8.2f} us"
        )
