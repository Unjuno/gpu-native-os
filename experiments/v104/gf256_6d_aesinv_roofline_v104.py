#!/usr/bin/env python3
"""
GPU-Native OS v10.4 (GNO-V104-AOSOA-6D-AESINV-RS-GFNI-122BIT)
Analytical 1 GB HBM3 (H100) / HBM3e (B200) Roofline Model.

IMPORTANT:
  - is_measured_gpu = 0, physical_gpu_ready = false
  - Analytical traffic and latency projection ONLY (not physical GPU measurements).
"""
from __future__ import annotations

import csv
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
OUT_CSV = EXP_DIR / "gf256-6d-aesinv-roofline-v104.csv"

N = 131072
K_LIVE = 1024
WORD_B = 8
S_BYTES = N * K_LIVE * WORD_B  # 1,073,741,824 B = 1024 MB
EPOCHS = 32
DIRTY_PER_EP = 4
HBM_EFF = 0.80
H100_BW_GBS = 3350.0 * HBM_EFF
B200_BW_GBS = 8000.0 * HBM_EFF


def meta_bytes(tier: str) -> int:
    if tier == "v10.2_4D_GF2":
        return (3 * N + 3 * K_LIVE) * WORD_B
    if tier == "v10.3_5D_RS":
        return (3 * N + 4 * K_LIVE) * WORD_B
    if tier in ("v10.4_6D_Geom", "v10.4_6D_AESInv"):
        return (4 * N + 4 * K_LIVE) * WORD_B
    if tier == "Poly1305_AuthOnly":
        return (2 * N) * WORD_B
    raise ValueError(tier)


def project(tier: str, workload: str) -> dict:
    m_bytes = meta_bytes(tier)
    if workload == "clean_steady":
        n_scrubs = EPOCHS // 8
        repaired_bursts = 0
        rollbacks = 0
    elif workload == "mixed_6d_aesinv_tile_burst":
        n_scrubs = 12
        if tier == "v10.4_6D_AESInv":
            repaired_bursts, rollbacks = 8, 0
        elif tier == "v10.4_6D_Geom":
            repaired_bursts, rollbacks = 5, 3
        elif tier == "v10.3_5D_RS":
            repaired_bursts, rollbacks = 3, 5
        elif tier == "v10.2_4D_GF2":
            repaired_bursts, rollbacks = 1, 7
        else:
            repaired_bursts, rollbacks = 0, 8
    else:
        raise ValueError(workload)

    dirty_bytes = EPOCHS * DIRTY_PER_EP * N * WORD_B * 2
    if tier == "v10.4_6D_AESInv" or tier == "v10.4_6D_Geom":
        dirty_meta = EPOCHS * DIRTY_PER_EP * (N * WORD_B * 4)
    else:
        dirty_meta = EPOCHS * DIRTY_PER_EP * (N * WORD_B * 2)

    init_bytes = S_BYTES + m_bytes
    scrub_bytes = n_scrubs * (S_BYTES + m_bytes)
    if tier == "Poly1305_AuthOnly":
        rb_bytes = rollbacks * (4 * S_BYTES)
    else:
        rb_bytes = rollbacks * (2 * S_BYTES + m_bytes)

    total_bytes = init_bytes + dirty_bytes + dirty_meta + scrub_bytes + rb_bytes
    if tier == "Poly1305_AuthOnly" and workload == "mixed_6d_aesinv_tile_burst":
        total_bytes += rollbacks * (10 * S_BYTES)

    total_mb = total_bytes / (1024.0 * 1024.0)
    mult_s = total_bytes / float(S_BYTES)
    h100_us = (total_bytes / (H100_BW_GBS * 1e9)) * 1e6
    b200_us = (total_bytes / (B200_BW_GBS * 1e9)) * 1e6

    return {
        "workload": workload,
        "tier": tier,
        "state_bytes": S_BYTES,
        "meta_bytes": m_bytes,
        "meta_pct": round((m_bytes / S_BYTES) * 100.0, 6),
        "repaired_bursts": repaired_bursts,
        "rollbacks": rollbacks,
        "total_hbm_mb": round(total_mb, 2),
        "traffic_mult_S": round(mult_s, 4),
        "h100_proj_us": round(h100_us, 2),
        "b200_proj_us": round(b200_us, 2),
        "hbm_eff": HBM_EFF,
        "is_measured_gpu": 0,
        "physical_gpu_ready": 0,
    }


def main() -> None:
    tiers = ["v10.4_6D_AESInv", "v10.4_6D_Geom", "v10.3_5D_RS", "v10.2_4D_GF2", "Poly1305_AuthOnly"]
    rows = []
    for wl in ("clean_steady", "mixed_6d_aesinv_tile_burst"):
        for t in tiers:
            rows.append(project(t, wl))
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} analytical roofline rows to {OUT_CSV.name} (is_measured_gpu=0)")
    for r in rows:
        print(
            f"  [{r['workload']:26s}] {r['tier']:18s}: rep={r['repaired_bursts']}/8 rb={r['rollbacks']} "
            f"traffic={r['traffic_mult_S']:7.4f}xS H100={r['h100_proj_us']:9.2f}us B200={r['b200_proj_us']:8.2f}us"
        )


if __name__ == "__main__":
    main()
