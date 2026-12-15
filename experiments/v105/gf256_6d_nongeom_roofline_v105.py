"""GPU-Native OS v10.5 Analytical GPU HBM Roofline Projection (Part C).

IMPORTANT GROUNDING NOTE:
  - physical_gpu_ready = 0, is_measured_gpu = 0
  - All GPU times are analytical HBM bandwidth-bound projections (HBM_eff = 0.80)
    derived strictly from exact DRAM traffic equations for H100 SXM5 (3.35 TB/s)
    and B200 (8.0 TB/s). They are NOT physical GPU timings.
"""

import csv
import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(THIS_DIR, "gf256-6d-nongeom-roofline-v105.csv")

HBM_EFF = 0.80
GPUS = [
    ("H100_SXM5", 3.35),   # TB/s
    ("B200_SXM", 8.00),    # TB/s
]


def compute_roofline():
    # 1 GB state (1024 MB), 64 epochs, 4 dirty cols/epoch, 8 dense 2D burst events:
    # 2x 5x5 (25w), 2x 5x6 (30w), 2x 6x5 (30w), 2x 5x7 (35w) = 240 corrupted words across 8 epochs
    S_MB = 1024.0
    epochs = 64
    dirty_frac = 4.0 / 1024.0
    n_bursts = 8

    # Schemes: (name, repairable_bursts, meta_overhead_pct, scrub_mult, rollback_cost_xS)
    schemes = [
        ("v99_v102_4d_gf2_adaptive", 0, 7.03125, 1.0, 2.0),
        ("v103_5d_rcol_adaptive", 0, 8.59375, 1.0, 2.0),
        ("v104_6d_geom_rs_adaptive", 0, 9.375, 1.0, 2.0),
        ("v105_6d_nongeom_rs_adaptive", 8, 9.375, 1.0, 2.0),
        ("poly1305_full_rehash", 0, 0.0, 1.0, 2.0),
    ]

    # Adaptive scrub count under 8 consecutive bursts (ep=7..14):
    # clean intervals (8 epochs each) + 8 storm scrubs = 18 scrubs total
    adaptive_scrubs = 18
    dirty_traffic_MB = epochs * dirty_frac * 2.0 * S_MB

    rows = []
    for gpu_name, bw_tb_s in GPUS:
        eff_bw_mb_us = (bw_tb_s * 1e6) * HBM_EFF / 1e6  # MB/us == TB/s * HBM_EFF
        for s_name, rep_bursts, meta_pct, _, rb_xS in schemes:
            rollbacks = n_bursts - rep_bursts
            if s_name == "poly1305_full_rehash":
                scrub_traffic_MB = epochs * S_MB
                rb_traffic_MB = rollbacks * rb_xS * S_MB
            else:
                scrub_traffic_MB = adaptive_scrubs * S_MB * (1.0 + meta_pct / 100.0)
                rb_traffic_MB = rollbacks * rb_xS * S_MB
            total_MB = dirty_traffic_MB + scrub_traffic_MB + rb_traffic_MB
            proj_us = total_MB / eff_bw_mb_us
            rows.append({
                "gpu": gpu_name,
                "hbm_bw_tb_s": bw_tb_s,
                "hbm_eff": HBM_EFF,
                "state_mb": S_MB,
                "epochs": epochs,
                "scheme": s_name,
                "meta_overhead_pct": meta_pct,
                "bursts_total": n_bursts,
                "bursts_repaired": rep_bursts,
                "rollbacks": rollbacks,
                "total_traffic_mb": round(total_MB, 2),
                "traffic_xS": round(total_MB / S_MB, 4),
                "projected_us": round(proj_us, 2),
                "is_measured_gpu": 0,
                "physical_gpu_ready": 0,
            })

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"[Part C] Wrote {len(rows)} analytical roofline rows to {OUT_CSV}")
    for r in rows:
        print(f"  {r['gpu']:10s} | {r['scheme']:28s} | rep={r['bursts_repaired']}/8 | rb={r['rollbacks']} | "
              f"traffic={r['total_traffic_mb']:9.2f} MB ({r['traffic_xS']:6.4f}xS) | proj={r['projected_us']:9.2f} us")
    return rows


if __name__ == "__main__":
    compute_roofline()
