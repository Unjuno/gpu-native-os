#!/usr/bin/env python3
"""
GPU-Native OS v10.4 (GNO-V104-AOSOA-6D-NONGEOM-GF256-RS-REGCARRY-122BIT)
Part C: Analytical 1 GB GPU HBM Roofline Projection (H100 SXM5 & B200 SXM6).
Hardware Disclosure: Analytical model only (is_measured_gpu = 0, physical_gpu_ready = 0).
"""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    # 1 GB state: N = 4096 rows, K_live = 32768 uint64 words -> 4096 * 32768 * 8 = 1,073,741,824 B (1024 MB)
    N = 4096
    K_live = 32768
    S_bytes = N * K_live * 8
    S_mb = S_bytes / (1024.0 * 1024.0)

    # Workload: 32 epochs, 8 dirty cols/epoch, 10 mixed bursts:
    #   2x 4D octagon (8w), 2x 4x5 (16w), 2x 5x4 (16w), 2x 5x5 dense (25w), 2x 5x6 dense (30w)
    # Repairability per architecture:
    #   Poly1305 full-state reauth: 0/10 repaired (10 rollbacks, full state re-auth every epoch)
    #   v10.2 (4D GF(2)):           0/10 repaired (10 rollbacks)
    #   v10.3 (5D Geom RS):         4/10 repaired (6 rollbacks: fails 5x4, 5x5, 5x6)
    #   v10.4-geom (6D Geom RS):    6/10 repaired (4 rollbacks: fails 5x5, 5x6)
    #   v10.4 (6D Non-Geom RS):    10/10 repaired (0 rollbacks)
    epochs = 32
    dirty_cols = 8
    dirty_traffic_mb = epochs * dirty_cols * N * 16.0 / (1024.0 * 1024.0)
    rekey_traffic_mb = epochs * N * 32.0 / (1024.0 * 1024.0)

    # Effective HBM bandwidths (HBM_eff = 0.80):
    #   H100 SXM5: 3.35 TB/s * 0.80 = 2.68 TB/s = 2,555,847.17 MB/s -> 2.55584717 MB/us
    #   B200 SXM6: 8.00 TB/s * 0.80 = 6.40 TB/s = 6,103,515.625 MB/s -> 6.103515625 MB/us
    h100_mb_per_us = (3.35e12 * 0.80) / (1024.0 * 1024.0) / 1e6
    b200_mb_per_us = (8.00e12 * 0.80) / (1024.0 * 1024.0) / 1e6

    # Metadata sizes at 1 GB:
    meta_v102 = N * 24 + K_live * 24                         # 884,736 B
    meta_v103 = meta_v102 + K_live * 8                       # 1,146,880 B (+256 KB) -> wait: 1 GB has K=32768
    meta_v104 = meta_v103 + N * 8                            # 1,179,648 B (+32 KB over v10.3)

    # Adaptive S8->S1 scrub count across 32 epochs with 10 bursts: 21 scrubs; rollback costs 2*S_mb (checkpoint restore + replay)
    scrubs_adaptive = 21
    models = [
        ("poly1305_full_state_reauth",                   0, 10, 0,         epochs * 2 * S_mb + 10 * 2 * S_mb),
        ("v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1",    0, 10, meta_v102, dirty_traffic_mb + rekey_traffic_mb + scrubs_adaptive * (S_mb + meta_v102 / 1048576.0) + 10 * 2 * S_mb),
        ("v103_aosoa_5d_geom_rs_adaptive_S8_S1",         4,  6, meta_v103, dirty_traffic_mb + rekey_traffic_mb + scrubs_adaptive * (S_mb + meta_v103 / 1048576.0) + 6 * 2 * S_mb),
        ("v104_aosoa_6d_geom_rs_adaptive_S8_S1",         6,  4, meta_v104, dirty_traffic_mb + rekey_traffic_mb + scrubs_adaptive * (S_mb + meta_v104 / 1048576.0) + 4 * 2 * S_mb),
        ("v104_aosoa_6d_nongeom_rs_adaptive_S8_S1",     10,  0, meta_v104, dirty_traffic_mb + rekey_traffic_mb + scrubs_adaptive * (S_mb + meta_v104 / 1048576.0) + 0 * 2 * S_mb),
    ]

    v104_mb = models[-1][4]
    rows = []
    for name, rep, rb, meta_b, total_mb in models:
        h100_us = total_mb / h100_mb_per_us
        b200_us = total_mb / b200_mb_per_us
        ratio = total_mb / v104_mb
        rows.append({
            "model": name,
            "state_mb": round(S_mb, 2),
            "meta_bytes": meta_b,
            "meta_pct": round(100.0 * meta_b / S_bytes, 4),
            "bursts_repaired": rep,
            "rollbacks": rb,
            "total_hbm_mb": round(total_mb, 2),
            "h100_proj_us": round(h100_us, 2),
            "b200_proj_us": round(b200_us, 2),
            "slowdown_vs_v104": round(ratio, 4),
            "is_measured_gpu": 0,
            "physical_gpu_ready": 0,
        })
        print(f"{name:44s} | rep={rep:2d}/10 rb={rb:2d} | meta={100.0*meta_b/S_bytes:6.4f}% | HBM={total_mb:9.2f} MB | H100={h100_us:9.2f} us | B200={b200_us:8.2f} us | {ratio:6.4f}x")

    out_csv = HERE / "gf256-6d-nongeom-roofline-v104.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Part C] Wrote {len(rows)} rows -> {out_csv.name} (analytical only, is_measured_gpu=0)")


if __name__ == "__main__":
    main()
