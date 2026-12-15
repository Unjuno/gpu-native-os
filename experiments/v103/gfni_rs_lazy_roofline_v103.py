"""
GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GFNI-RS-LAZY-SCRUB-122BIT)
Part C: Analytical 1 GB GPU HBM Roofline Projection (is_measured_gpu = 0).

Compares HBM traffic and projected H100 (3.35 TB/s) / B200 (8.0 TB/s) latency at 80% HBM efficiency
across 3 regimes at 1 GB (131072 x 1024, 64 epochs, dirty=16):
  1. clean_steady (0 bursts, 8 scrubs)
  2. mixed_4d_burst (8 bursts: 2 2D-peelable + 3 2x2 cycles + 3 3D-hex/4D 2-cores)
  3. mixed_5d_solid_block (8 bursts: 1 3D-hex + 2 8-word octagons + 2 4D 2-cores +
                           2 12-word 3-per-row + 1 16-word solid 4x4 tile wipeout)

Honest Hardware Disclosure:
  physical_gpu_ready = false, is_measured_gpu = 0.
  All GPU timings are strictly analytical HBM bandwidth roofline projections.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent

STATE_BYTES = 131072 * 1024 * 8  # 1,073,741,824 B = 1024 MB
STATE_MB = STATE_BYTES / (1024.0 * 1024.0)
EPOCHS = 64
DIRTY_PER_EPOCH = 16
DIRTY_BYTES_PER_EPOCH = DIRTY_PER_EPOCH * 131072 * 16  # read+write dirty cols
REKEY_BYTES_PER_EPOCH = 131072 * 32  # read+write Kpad_a/b & row_tag_a/b
ROLLBACK_COST_BYTES = 2 * STATE_BYTES  # checkpoint restore + re-verify

# GPU HBM peak bandwidths (GB/s -> MB/us = GB/s / 1000 * 1024? No: 1 TB/s = 1e12 B/s)
GPUS = {
    "H100": 3.35e12,  # 3.35 TB/s
    "B200": 8.00e12,  # 8.00 TB/s
}
HBM_EFF = 0.80


def proj_us(total_bytes: float, bw_bps: float) -> float:
    return (total_bytes / (bw_bps * HBM_EFF)) * 1e6


def build_roofline_rows() -> List[Dict[str, object]]:
    # Metadata bytes at 1 GB (N=131072, K_live=1024):
    # v9.9 / v10.0: (3*N + K)*8 = 3,153,920 B (3.0078 MB)
    # v10.1:        (3*N + 2*K)*8 = 3,162,112 B (3.0156 MB)
    # v10.2:        (3*N + 3*K)*8 = 3,170,304 B (3.0234 MB)
    # v10.3:        (4*N + 3*K)*8 = 4,218,880 B (4.0234 MB, 0.3929% of state)
    meta_v99 = (3 * 131072 + 1024) * 8
    meta_v101 = (3 * 131072 + 2 * 1024) * 8
    meta_v102 = (3 * 131072 + 3 * 1024) * 8
    meta_v103 = (4 * 131072 + 3 * 1024) * 8

    # (regime, n_bursts, repaired_by_arch)
    regimes = [
        (
            "clean_steady",
            0,
            {
                "poly1305_full_state_reauth": (0, 0),
                "v99_aosoa_single_ecc": (0, 0),
                "v100_aosoa_2d_peel": (0, 0),
                "v101_aosoa_3d_diag": (0, 0),
                "v102_aosoa_4d_antidiag_gf2": (0, 0),
                "v103_aosoa_5d_rs_eager": (0, 0),
                "v103_aosoa_5d_rs_lazy": (0, 0),
            },
        ),
        (
            "mixed_4d_burst",
            8,
            {
                "poly1305_full_state_reauth": (0, 8),
                "v99_aosoa_single_ecc": (0, 8),
                "v100_aosoa_2d_peel": (2, 6),
                "v101_aosoa_3d_diag": (5, 3),
                "v102_aosoa_4d_antidiag_gf2": (8, 0),
                "v103_aosoa_5d_rs_eager": (8, 0),
                "v103_aosoa_5d_rs_lazy": (8, 0),
            },
        ),
        (
            "mixed_5d_solid_block",
            8,
            {
                "poly1305_full_state_reauth": (0, 8),
                "v99_aosoa_single_ecc": (0, 8),
                "v100_aosoa_2d_peel": (0, 8),
                "v101_aosoa_3d_diag": (0, 8),
                "v102_aosoa_4d_antidiag_gf2": (3, 5),
                "v103_aosoa_5d_rs_eager": (8, 0),
                "v103_aosoa_5d_rs_lazy": (8, 0),
            },
        ),
    ]

    archs = [
        ("poly1305_full_state_reauth", 0, False, True),
        ("v99_aosoa_single_ecc", meta_v99, False, False),
        ("v100_aosoa_2d_peel", meta_v99, False, False),
        ("v101_aosoa_3d_diag", meta_v101, False, False),
        ("v102_aosoa_4d_antidiag_gf2", meta_v102, False, False),
        ("v103_aosoa_5d_rs_eager", meta_v103, False, False),
        ("v103_aosoa_5d_rs_lazy", meta_v103, True, False),
    ]

    rows: List[Dict[str, object]] = []
    for regime, n_bursts, rep_map in regimes:
        scrubs = 8 if n_bursts == 0 else 19
        for arch_name, meta_b, is_lazy, is_poly in archs:
            repaired, rollbacks = rep_map[arch_name]
            if is_poly:
                # Re-authenticates full 1 GB state every epoch + rollback cost
                total_bytes = float(
                    STATE_BYTES * (1 + EPOCHS * 16 + rollbacks * 2)
                )
            else:
                init_bytes = STATE_BYTES + meta_b
                dirty_rekey = EPOCHS * (DIRTY_BYTES_PER_EPOCH + REKEY_BYTES_PER_EPOCH)
                scrub_bytes = scrubs * STATE_BYTES
                # Lazy-Axis does 1 extra parity-only state read per faulted burst
                lazy_extra = (n_bursts * STATE_BYTES) if is_lazy else 0
                # Minor per-burst row-MAC recheck (~16 rows * 8 KB = 128 KB)
                recheck_bytes = repaired * 16 * 1024 * 8
                rb_bytes = rollbacks * ROLLBACK_COST_BYTES
                total_bytes = float(init_bytes + dirty_rekey + scrub_bytes + lazy_extra + recheck_bytes + rb_bytes)

            total_mb = total_bytes / (1024.0 * 1024.0)
            rows.append(
                {
                    "regime": regime,
                    "architecture": arch_name,
                    "is_measured_gpu": 0,
                    "state_mb": round(STATE_MB, 2),
                    "meta_mb": round(meta_b / (1024.0 * 1024.0), 4),
                    "meta_pct": round((meta_b / STATE_BYTES) * 100.0, 4),
                    "scrubs": scrubs,
                    "bursts_total": n_bursts,
                    "bursts_repaired": repaired,
                    "rollbacks": rollbacks,
                    "total_hbm_mb": round(total_mb, 2),
                    "traffic_xS": round(total_bytes / STATE_BYTES, 4),
                    "h100_80pct_us": round(proj_us(total_bytes, GPUS["H100"]), 2),
                    "b200_80pct_us": round(proj_us(total_bytes, GPUS["B200"]), 2),
                }
            )
    return rows


def main() -> None:
    rows = build_roofline_rows()
    out_csv = HERE / "gfni-rs-roofline-v103.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[v10.3] Part C analytical GPU roofline written: {len(rows)} rows -> {out_csv.name}")
    for r in rows:
        if r["regime"] == "mixed_5d_solid_block":
            print(
                f"  {r['architecture']:30s} | rep={r['bursts_repaired']}/{r['bursts_total']} | "
                f"rb={r['rollbacks']} | HBM={r['total_hbm_mb']:10.2f} MB ({r['traffic_xS']:8.4f}xS) | "
                f"H100={r['h100_80pct_us']:9.2f} us | B200={r['b200_80pct_us']:9.2f} us"
            )


if __name__ == "__main__":
    main()
