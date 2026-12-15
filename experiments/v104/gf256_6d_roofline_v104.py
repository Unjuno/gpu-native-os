"""GPU-Native OS v10.4 Analytical 1 GB GPU HBM Roofline Projection (Part C).

IMPORTANT HARDWARE DISCLOSURE:
  physical_gpu_ready = false, is_measured_gpu = 0.
  All H100 (3.35 TB/s) and B200 (8.0 TB/s) timings below are strictly analytical
  HBM bandwidth roofline projections at 60%, 80%, and 100% HBM efficiency, never
  measured physical GPU timings.

Produces:
  - experiments/v104/gf256-6d-roofline-v104.csv
"""

import csv
import os

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_CSV = os.path.join(THIS_DIR, "gf256-6d-roofline-v104.csv")

# 1 GB state: N = 131072 rows, K_live = 1024 words/row (1,073,741,824 B = 1024 MB)
N = 131072
K_LIVE = 1024
STATE_BYTES = N * K_LIVE * 8
EPOCHS = 64
DIRTY_COLS = 4
DIRTY_BYTES_PER_EP = DIRTY_COLS * N * 16  # read + write dirty columns

# Hardware HBM peak bandwidths (bytes / us)
GPUS = [
    ("H100_SXM5", 3.35e12 / 1e6),  # 3.35 TB/s
    ("B200",      8.00e12 / 1e6),  # 8.00 TB/s
]
EFFS = [0.60, 0.80, 1.00]


def meta_bytes(n_n_arrays: int, n_k_arrays: int) -> int:
    return (n_n_arrays * N + n_k_arrays * K_LIVE) * 8


def project():
    # Regimes:
    # 1) clean_steady_0bursts: 0 bursts over 64 epochs (8 scrubs under s8)
    # 2) mixed_6d_bipartite_rs_8bursts: 8 bursts over 64 epochs:
    #      2 x 8-word 4D octagonal kernel (repaired by v10.3+)
    #      2 x 16-word 4x4 full dense tile (repaired by v10.3+)
    #      2 x 20-word 5x4 dense burst (repaired ONLY by v10.4!)
    #      2 x 24-word 6x4 dense burst (repaired ONLY by v10.4!)
    #    Each uncorrectable burst triggers 1 full checkpoint rollback = 2 * STATE_BYTES.
    regimes = [
        ("clean_steady_0bursts", 0),
        ("mixed_6d_bipartite_rs_8bursts", 8),
    ]

    archs = [
        # (name, n_n_arrays, n_k_arrays, repaired_on_8burst, is_poly1305)
        ("poly1305_full_state_reauth",                  0, 0, 0, True),
        ("v99_aosoa_single_ecc_rollback",               3, 1, 0, False),
        ("v100_aosoa_2d_peel_adaptive_rollback",        3, 1, 0, False),
        ("v101_aosoa_3d_diag_peel_adaptive_rollback",   3, 2, 0, False),
        ("v102_aosoa_4d_antidiag_gf2_rollback",         3, 3, 0, False),
        ("v103_aosoa_5d_rcol_rs_adaptive_rollback",     3, 4, 4, False),
        ("v104_aosoa_6d_bipartite_rs_adaptive_S8_S1",   4, 4, 8, False),
    ]

    rows = []
    for reg_name, n_bursts in regimes:
        for arch_name, n_n, n_k, rep_cnt, is_poly in archs:
            repaired = min(rep_cnt, n_bursts)
            rollbacks = n_bursts - repaired
            m_bytes = meta_bytes(n_n, n_k) if not is_poly else 0
            if is_poly:
                scrubs = EPOCHS
                total_bytes = (
                    (EPOCHS + 1) * STATE_BYTES
                    + EPOCHS * DIRTY_BYTES_PER_EP
                    + rollbacks * 2 * STATE_BYTES
                )
            else:
                scrubs = 8 if n_bursts == 0 else (8 + n_bursts)
                # Dirty update also updates rrow_p (N * 16 B per dirty col) when n_n == 4,
                # plus O(N) rekey traffic (N * 32 B/epoch).
                extra_dirty_rrow = (DIRTY_COLS * N * 16) if n_n == 4 else 0
                total_bytes = (
                    (1 + scrubs) * (STATE_BYTES + m_bytes)
                    + EPOCHS * (N * 32 + DIRTY_BYTES_PER_EP + extra_dirty_rrow)
                    + rollbacks * 2 * STATE_BYTES
                )

            total_mb = total_bytes / (1024.0 * 1024.0)
            traffic_x_s = total_bytes / float(STATE_BYTES)
            meta_pct = (m_bytes / float(STATE_BYTES)) * 100.0

            for gpu_name, bw_b_per_us in GPUS:
                for eff in EFFS:
                    proj_us = total_bytes / (bw_b_per_us * eff)
                    rows.append({
                        "is_measured_gpu": 0,
                        "physical_gpu_ready": 0,
                        "regime": reg_name,
                        "architecture": arch_name,
                        "gpu": gpu_name,
                        "hbm_eff": eff,
                        "state_mb": 1024.0,
                        "meta_bytes": m_bytes,
                        "meta_pct": round(meta_pct, 6),
                        "bursts_total": n_bursts,
                        "bursts_repaired": repaired,
                        "rollbacks": rollbacks,
                        "scrubs": scrubs,
                        "total_hbm_mb": round(total_mb, 2),
                        "traffic_x_state": round(traffic_x_s, 4),
                        "projected_us": round(proj_us, 2),
                    })

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"[Part C] Wrote {len(rows)} analytical roofline rows (is_measured_gpu=0) to {OUT_CSV}")
    print("\n1 GB Mixed 6D Bipartite RS Burst Regime (8 bursts, HBM_eff = 0.80, is_measured_gpu = 0):")
    for arch_name, _, _, _, _ in archs:
        h100 = [r for r in rows if r["regime"] == "mixed_6d_bipartite_rs_8bursts" and r["architecture"] == arch_name and r["gpu"] == "H100_SXM5" and r["hbm_eff"] == 0.80][0]
        b200 = [r for r in rows if r["regime"] == "mixed_6d_bipartite_rs_8bursts" and r["architecture"] == arch_name and r["gpu"] == "B200" and r["hbm_eff"] == 0.80][0]
        print(f"  {arch_name:44s} | meta={h100['meta_pct']:.4f}% | rep={h100['bursts_repaired']}/8 | rb={h100['rollbacks']} | "
              f"HBM={h100['total_hbm_mb']:10.2f} MB ({h100['traffic_x_state']:8.4f}xS) | "
              f"H100={h100['projected_us']:9.2f} us | B200={b200['projected_us']:9.2f} us")


if __name__ == "__main__":
    project()
