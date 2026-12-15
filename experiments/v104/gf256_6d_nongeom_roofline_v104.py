"""Part C: 1 GB Analytical GPU HBM Roofline Projection for v10.4 (GNO-V104-AOSOA-6D-NONGEOM-BIPARTITE-RS-122BIT).

DISCLOSURE:
  physical_gpu_ready = False
  is_measured_gpu    = 0
  All GPU timings in this script are strictly analytical HBM bandwidth roofline projections,
  never physical GPU hardware measurements.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "gf256-6d-nongeom-roofline-v104.csv"

PHYSICAL_GPU_READY = False
IS_MEASURED_GPU = 0

# 1 GB state: N = 131072 rows, K_live = 1024 cols -> 134,217,728 uint64 words = 1,073,741,824 bytes (1024 MB)
N_ROWS = 131072
K_COLS = 1024
STATE_BYTES = N_ROWS * K_COLS * 8  # 1,073,741,824 B (1024 MB)
EPOCHS = 64
DIRTY_PER_EPOCH = 4

# Analytical GPU HBM peak bandwidths (GB/s) and utilization efficiency levels
GPUS = [
    ("H100_SXM5_3350GBs", 3350.0),
    ("B200_8000GBs", 8000.0),
]
EFFICIENCIES = [0.60, 0.80, 0.90]


def meta_bytes(n_arrays: int, k_arrays: int) -> int:
    return (N_ROWS * n_arrays + K_COLS * k_arrays) * 8


def build_rows() -> List[Dict[str, object]]:
    # Mixed 6D Non-Geometric Burst Regime at 1 GB (64 epochs, 8 burst events = 182 corrupted words):
    #   2 x 16w (4x4) + 2 x 20w (5x4) + 2 x 25w (5x5) + 2 x 30w (6x5)
    #   - poly1305:          0/8 repaired -> 8 rollbacks (full checkpoint reload = 2 * S per rollback)
    #   - v99..v102 (<=4D):  0/8 repaired -> 8 rollbacks
    #   - v103 (5D rcol):    2/8 repaired (only 2x 4x4) -> 6 rollbacks
    #   - v104-geom (6D):    4/8 repaired (2x 4x4 + 2x 5x4; fails 5x5 & 6x5!) -> 4 rollbacks
    #   - v104-nongeom (6D): 8/8 repaired (ALL 4x4, 5x4, 5x5, 6x5!) -> 0 rollbacks!
    dirty_bytes_total = EPOCHS * (DIRTY_PER_EPOCH * N_ROWS * 16 + N_ROWS * 32)
    rollback_cost_bytes = 2 * STATE_BYTES  # checkpoint reload + state re-verification

    regimes = [
        ("clean_steady_64ep", 0),
        ("mixed_6d_nongeom_182w_8bursts_64ep", 8),
    ]

    # (arch_name, n_arr, k_arr, scrubs_clean, scrubs_storm, repaired_in_storm)
    archs = [
        ("poly1305_full_state_reauth", 0, 0, 64, 64, 0),
        ("v99_aosoa_single_ecc_rollback", 3, 1, 8, 16, 0),
        ("v100_aosoa_2d_peel_adaptive_rollback", 3, 1, 8, 16, 0),
        ("v101_aosoa_3d_diag_peel_adaptive_rollback", 3, 2, 8, 16, 0),
        ("v102_aosoa_4d_antidiag_gf2_rollback", 3, 3, 8, 16, 0),
        ("v103_aosoa_5d_rcol_rs_adaptive_rollback", 3, 4, 8, 16, 2),
        ("v104_aosoa_6d_geom_rs_adaptive_rollback", 4, 4, 8, 16, 4),
        ("v104_aosoa_6d_nongeom_rs_adaptive_S8_S1", 4, 4, 8, 16, 8),
    ]

    rows: List[Dict[str, object]] = []
    for regime_name, total_bursts in regimes:
        for arch_name, n_arr, k_arr, sc_clean, sc_storm, rep_storm in archs:
            mb = meta_bytes(n_arr, k_arr)
            meta_pct = 100.0 * mb / STATE_BYTES
            scrubs = sc_clean if total_bursts == 0 else sc_storm
            repaired = 0 if total_bursts == 0 else rep_storm
            rollbacks = total_bursts - repaired

            if arch_name == "poly1305_full_state_reauth":
                total_bytes = dirty_bytes_total + scrubs * STATE_BYTES + rollbacks * rollback_cost_bytes
            else:
                total_bytes = dirty_bytes_total + scrubs * (STATE_BYTES + mb) + rollbacks * rollback_cost_bytes

            total_mb = total_bytes / (1024.0 * 1024.0)
            traffic_x_s = total_bytes / STATE_BYTES

            for gpu_name, peak_gbs in GPUS:
                for eff in EFFICIENCIES:
                    eff_bw_gbs = peak_gbs * eff
                    # GB/s = 10^9 B/s -> time in us = (total_bytes / (eff_bw_gbs * 1e9)) * 1e6
                    proj_us = (total_bytes / (eff_bw_gbs * 1e9)) * 1e6
                    rows.append({
                        "regime": regime_name,
                        "architecture": arch_name,
                        "gpu_model": gpu_name,
                        "hbm_efficiency": f"{eff:.2f}",
                        "is_measured_gpu": IS_MEASURED_GPU,
                        "physical_gpu_ready": int(PHYSICAL_GPU_READY),
                        "meta_bytes": mb,
                        "meta_pct": f"{meta_pct:.4f}",
                        "scrubs": scrubs,
                        "bursts_repaired": repaired,
                        "rollbacks": rollbacks,
                        "total_hbm_mb": f"{total_mb:.2f}",
                        "traffic_x_S": f"{traffic_x_s:.4f}",
                        "projected_us": f"{proj_us:.2f}",
                    })
    return rows


def main() -> None:
    rows = build_rows()
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Part C] Wrote {len(rows)} analytical roofline rows to {OUT_CSV.name} (is_measured_gpu={IS_MEASURED_GPU})")
    # Print 80% HBM efficiency summary for mixed storm
    print("\n=== 1 GB Mixed 6D Non-Geometric Burst Regime (8 bursts / 64 epochs, HBM_eff=0.80, is_measured_gpu=0) ===")
    storm_80 = [r for r in rows if r["regime"] == "mixed_6d_nongeom_182w_8bursts_64ep" and r["hbm_efficiency"] == "0.80"]
    by_arch: Dict[str, Dict[str, str]] = {}
    for r in storm_80:
        a = str(r["architecture"])
        by_arch.setdefault(a, {})[str(r["gpu_model"])] = str(r["projected_us"])
        by_arch[a]["meta_pct"] = str(r["meta_pct"])
        by_arch[a]["rep"] = f"{r['bursts_repaired']}/{r['rollbacks']}"
        by_arch[a]["mb"] = str(r["total_hbm_mb"])
        by_arch[a]["xs"] = str(r["traffic_x_S"])
    for a, d in by_arch.items():
        print(
            f"  {a:<44s} meta={d['meta_pct']}% rep/rb={d['rep']} "
            f"HBM={d['mb']:>9s} MB ({d['xs']}xS) "
            f"H100={d['H100_SXM5_3350GBs']:>9s} us B200={d['B200_8000GBs']:>8s} us"
        )


if __name__ == "__main__":
    main()
