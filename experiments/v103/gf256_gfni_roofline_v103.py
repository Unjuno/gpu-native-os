"""
GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GF256-GFNI-STLF-122BIT)
Part C: Analytical 1 GB GPU HBM Roofline Projection (physical_gpu_ready = false, is_measured_gpu = 0).

Compares 6 architectures across Clean Steady and Mixed 5D Dense-Block Burst Regimes at 1 GB
(N=131,072, K_live=1,024, state_bytes=1,073,741,824 B, 64 epochs, dirty=16 cols/epoch):
  - Mixed 5D Dense-Block Burst Regime: 8 burst events / 64 epochs =
      2 x 2D-peelable + 2 x 3D-hex/4D 2-core + 2 x 8-word 4D octagon + 2 x 16-word 4x4 full dense square!
  - v10.2 repairs 4/8 (must roll back on the 2 octagons + 2 full 4x4 dense squares = 4 rollbacks).
  - v10.3 repairs 8/8 (0 rollbacks!) with only +1 MB (+0.0977% state) metadata (total 0.3930% at 1 GB).

All timings are strictly analytical HBM bandwidth roofline projections (is_measured_gpu = 0).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
OUT_CSV = HERE / "gf256-gfni-roofline-v103.csv"

# 1 GB state: N=131,072 rows x K_live=1,024 uint64 cols = 1,073,741,824 B (1024 MiB)
N = 131_072
K_LIVE = 1_024
STATE_BYTES = N * K_LIVE * 8
STATE_MB = STATE_BYTES / (1024.0 * 1024.0)
EPOCHS = 64
DIRTY_COLS = 16
DIRTY_TRAFFIC_MB = EPOCHS * DIRTY_COLS * N * 16 / (1024.0 * 1024.0)  # read + write dirty cols

# GPU HBM3 / HBM3e peak bandwidth (GB/s -> MB/us = GB/s * 1000 / 1e6 / 1.048576)
GPUS = [
    ("H100_SXM", 3350.0),
    ("B200_SXM", 8000.0),
]
EFFS = [0.60, 0.80]


def mb_to_us(mb: float, bw_gbs: float, eff: float) -> float:
    bytes_total = mb * 1024.0 * 1024.0
    bw_bytes_per_us = bw_gbs * 1e9 * eff / 1e6
    return bytes_total / bw_bytes_per_us


def build_roofline() -> List[Dict[str, object]]:
    # Metadata footprints at 1 GB:
    #   v9.9/v10.0: 3*N*8 (row_p, tag_a, tag_b) + K*8 (col_p) = 3,153,920 B (0.2937%)
    #   v10.1:      + K*8 (diag_p)                            = 3,162,112 B (0.2945%)
    #   v10.2:      + K*8 (anti_p)                            = 3,170,304 B (0.2953%)
    #   v10.3:      + N*8 (gf_row_p)                          = 4,218,880 B (0.3929%)
    meta_map = {
        "poly1305_full_state_reauth": 0,
        "v99_aosoa_single_ecc_rollback": (3 * N + K_LIVE) * 8,
        "v100_aosoa_2d_peel_adaptive_rollback": (3 * N + K_LIVE) * 8,
        "v101_aosoa_3d_diag_peel_adaptive_rollback": (3 * N + 2 * K_LIVE) * 8,
        "v102_aosoa_4d_antidiag_gf2_adaptive_rollback": (3 * N + 3 * K_LIVE) * 8,
        "v103_aosoa_5d_gf256_rs_adaptive_S8_S1": (4 * N + 3 * K_LIVE) * 8,
    }

    # Regimes:
    # 1. clean_steady (0 bursts, 8 scrubs under s8)
    # 2. mixed_5d_dense_burst (8 bursts: 2 2D-peel + 2 3D/4D-2core + 2 8-word octagons + 2 16-word 4x4 dense squares)
    #    Each rollback costs 2 * STATE_MB (checkpoint restore + re-execute/re-scrub).
    #    Each in-place repair costs negligible O(touched_rows * K_LIVE * 8) (~0.06 MB for 4..8 rows).
    regimes = [
        (
            "clean_steady",
            [
                ("poly1305_full_state_reauth", 0, 0, EPOCHS, 0.0),
                ("v99_aosoa_single_ecc_rollback", 0, 0, 8, 0.0),
                ("v100_aosoa_2d_peel_adaptive_rollback", 0, 0, 8, 0.0),
                ("v101_aosoa_3d_diag_peel_adaptive_rollback", 0, 0, 8, 0.0),
                ("v102_aosoa_4d_antidiag_gf2_adaptive_rollback", 0, 0, 8, 0.0),
                ("v103_aosoa_5d_gf256_rs_adaptive_S8_S1", 0, 0, 8, 0.0),
            ],
        ),
        (
            "mixed_5d_dense_burst",
            [
                ("poly1305_full_state_reauth", 0, 8, EPOCHS, 0.0),
                ("v99_aosoa_single_ecc_rollback", 0, 8, 19, 0.0),
                ("v100_aosoa_2d_peel_adaptive_rollback", 2, 6, 19, 0.12),
                ("v101_aosoa_3d_diag_peel_adaptive_rollback", 2, 6, 19, 0.12),
                ("v102_aosoa_4d_antidiag_gf2_adaptive_rollback", 4, 4, 19, 0.36),
                ("v103_aosoa_5d_gf256_rs_adaptive_S8_S1", 8, 0, 19, 0.96),
            ],
        ),
    ]

    rows: List[Dict[str, object]] = []
    for regime_name, specs in regimes:
        for arch, repaired, rollbacks, scrubs, repair_verify_mb in specs:
            meta_bytes = meta_map[arch]
            meta_pct = 100.0 * meta_bytes / STATE_BYTES
            # Scrub reads full state + metadata; dirty updates write dirty cols + metadata
            if arch == "poly1305_full_state_reauth":
                # Full-state re-auth every epoch + rollback restore (2x state per rollback)
                total_mb = EPOCHS * (STATE_MB + DIRTY_TRAFFIC_MB / EPOCHS) + rollbacks * 2.0 * STATE_MB
            else:
                scrub_mb = scrubs * (STATE_MB + meta_bytes / (1024.0 * 1024.0))
                rollback_mb = rollbacks * 2.0 * STATE_MB
                total_mb = DIRTY_TRAFFIC_MB + scrub_mb + rollback_mb + repair_verify_mb
            traffic_x = total_mb / STATE_MB

            for gpu_name, bw_gbs in GPUS:
                for eff in EFFS:
                    rows.append(
                        {
                            "regime": regime_name,
                            "architecture": arch,
                            "gpu": gpu_name,
                            "hbm_eff": eff,
                            "is_measured_gpu": 0,
                            "physical_gpu_ready": 0,
                            "state_mb": round(STATE_MB, 2),
                            "meta_bytes": meta_bytes,
                            "meta_pct": round(meta_pct, 4),
                            "bursts_repaired": repaired,
                            "rollbacks": rollbacks,
                            "scrubs": scrubs,
                            "total_hbm_mb": round(total_mb, 2),
                            "traffic_x_state": round(traffic_x, 4),
                            "projected_us": round(mb_to_us(total_mb, bw_gbs, eff), 2),
                        }
                    )

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    rows = build_roofline()
    print(f"Wrote {len(rows)} rows to {OUT_CSV} (is_measured_gpu = 0)")
    print("\n--- Mixed 5D Dense-Block Burst Regime @ 1 GB (HBM_eff = 80%) ---")
    by_arch: Dict[str, Dict[str, object]] = {}
    for r in rows:
        if r["regime"] == "mixed_5d_dense_burst" and r["hbm_eff"] == 0.80:
            arch = str(r["architecture"])
            by_arch.setdefault(arch, dict(r))
            by_arch[arch][str(r["gpu"])] = r["projected_us"]
    for arch, d in by_arch.items():
        print(
            f"  {arch:46s} | rep={d['bursts_repaired']}/8 rb={d['rollbacks']} | "
            f"meta={d['meta_pct']:.4f}% | HBM={d['total_hbm_mb']:9.2f} MB ({d['traffic_x_state']:7.4f}xS) | "
            f"H100={d['H100_SXM']:9.2f} us | B200={d['B200_SXM']:9.2f} us"
        )
    v102_h100 = float(by_arch["v102_aosoa_4d_antidiag_gf2_adaptive_rollback"]["H100_SXM"])
    v103_h100 = float(by_arch["v103_aosoa_5d_gf256_rs_adaptive_S8_S1"]["H100_SXM"])
    poly_h100 = float(by_arch["poly1305_full_state_reauth"]["H100_SXM"])
    print(f"\nProjected Speedup (v10.3 vs v10.2): {v102_h100 / v103_h100:.4f}x")
    print(f"Projected Speedup (v10.3 vs Poly1305): {poly_h100 / v103_h100:.4f}x")


if __name__ == "__main__":
    main()
