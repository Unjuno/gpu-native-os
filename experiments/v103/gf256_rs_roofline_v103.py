"""
GPU-Native OS v10.3 — Part C: Analytical 1 GB GPU HBM Roofline Projection (is_measured_gpu = 0)

Compares Poly1305, v9.9, v10.0, v10.1, v10.2, and v10.3 on 1 GB (131072 x 1024, 64 epochs,
dirty=16) across:
  1) clean_steady (0 bursts, 8 scrubs)
  2) mixed_5d_octagon_burst_regime (10 bursts across 64 epochs:
       - 2 2D-peelable bursts
       - 2 2x2 colliding cycles
       - 2 3D-hex / 4D-2core bursts
       - 4 4D octagonal / nullity-2 bursts [FAILS v10.2 -> REPAIRED by v10.3 Step 6!])

DISCLOSURE: physical_gpu_ready = false, is_measured_gpu = 0. All H100/B200 timings are
analytical HBM-bandwidth roofline projections (80% effective efficiency & 100% peak).
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent

H100_PEAK_GBPS = 3350.0  # H100 SXM5 HBM3
B200_PEAK_GBPS = 8000.0  # B200 HBM3e
EFF_FRAC = 0.80

N = 131072
K_LIVE = 1024
EPOCHS = 64
DIRTY_PER_EPOCH = 16
STATE_BYTES = N * K_LIVE * 8  # 1,073,741,824 B = 1024 MB (1 GiB)
STATE_MB = STATE_BYTES / (1024.0 * 1024.0)


def meta_bytes_for(arch: str) -> int:
    if arch == "poly1305_full_state_reauth":
        return N * 16
    base = N * 24 + K_LIVE * 8  # row_p + tag_a + tag_b + col_p
    if "v101" in arch:
        return base + K_LIVE * 8  # +diag_p
    if "v102" in arch:
        return base + 2 * K_LIVE * 8  # +diag_p + anti_p
    if "v103" in arch:
        return base + 3 * K_LIVE * 8  # +diag_p + anti_p + wcol_p
    return base


def project_row(
    regime: str,
    arch: str,
    bursts_total: int,
    repaired: int,
    scrubs: int,
) -> Dict[str, object]:
    rollbacks = bursts_total - repaired
    meta_b = meta_bytes_for(arch)
    meta_pct = 100.0 * meta_b / STATE_BYTES

    if arch == "poly1305_full_state_reauth":
        # Full-state re-authentication on every epoch + 2x state on rollback
        total_bytes = EPOCHS * (STATE_BYTES + meta_b) + rollbacks * (2 * STATE_BYTES)
    else:
        rekey_bytes = EPOCHS * N * 32
        dirty_bytes = EPOCHS * DIRTY_PER_EPOCH * N * 16
        scrub_bytes = scrubs * (STATE_BYTES + meta_b)
        # On rollback: restore 1x checkpoint + re-execute epoch + verify scrub (~2x state)
        rollback_bytes = rollbacks * (2 * STATE_BYTES)
        # In-place repair touches only O(rows * K_live * 8) for 122-bit row MAC verify
        repair_verify_bytes = repaired * (8 * K_LIVE * 8)
        total_bytes = rekey_bytes + dirty_bytes + scrub_bytes + rollback_bytes + repair_verify_bytes

    total_mb = total_bytes / (1024.0 * 1024.0)
    traffic_x = total_bytes / float(STATE_BYTES)
    h100_peak_us = (total_bytes / (H100_PEAK_GBPS * 1e9)) * 1e6
    h100_eff_us = h100_peak_us / EFF_FRAC
    b200_peak_us = (total_bytes / (B200_PEAK_GBPS * 1e9)) * 1e6
    b200_eff_us = b200_peak_us / EFF_FRAC

    return {
        "regime": regime,
        "architecture": arch,
        "is_measured_gpu": 0,
        "physical_gpu_ready": 0,
        "bursts_total": bursts_total,
        "bursts_repaired": repaired,
        "rollbacks": rollbacks,
        "scrubs": scrubs,
        "meta_bytes": meta_b,
        "meta_pct": round(meta_pct, 4),
        "total_hbm_MB": round(total_mb, 2),
        "traffic_xS": round(traffic_x, 4),
        "h100_80pct_us": round(h100_eff_us, 2),
        "h100_peak_us": round(h100_peak_us, 2),
        "b200_80pct_us": round(b200_eff_us, 2),
        "b200_peak_us": round(b200_peak_us, 2),
    }


def main() -> None:
    rows: List[Dict[str, object]] = []

    # 1. Clean steady (0 bursts, 8 scrubs)
    for arch in [
        "poly1305_full_state_reauth",
        "v99_aosoa_single_ecc_rollback",
        "v100_aosoa_2d_peel_adaptive_rollback",
        "v101_aosoa_3d_diag_peel_adaptive_rollback",
        "v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1",
        "v103_aosoa_5d_gf256_rs_regcarry_adaptive_S8_S1",
    ]:
        rows.append(project_row("clean_steady_1GB", arch, 0, 0, 8))

    # 2. Mixed 5D Octagon/Nullity-2 Burst Regime (10 bursts across 64 epochs, 19 adaptive scrubs)
    burst_specs = [
        ("poly1305_full_state_reauth", 0, 64),
        ("v99_aosoa_single_ecc_rollback", 0, 19),
        ("v100_aosoa_2d_peel_adaptive_rollback", 2, 19),
        ("v101_aosoa_3d_diag_peel_adaptive_rollback", 4, 19),
        ("v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1", 6, 19),
        ("v103_aosoa_5d_gf256_rs_regcarry_adaptive_S8_S1", 10, 19),
    ]
    for arch, rep, scrubs in burst_specs:
        rows.append(project_row("mixed_5d_octagon_burst_1GB", arch, 10, rep, scrubs))

    out_csv = HERE / "gf256-rs-roofline-v103.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("=== Part C: 1 GB Analytical GPU HBM Roofline (is_measured_gpu=0) ===")
    v103_burst = [r for r in rows if r["regime"] == "mixed_5d_octagon_burst_1GB" and "v103" in str(r["architecture"])][0]
    for r in rows:
        if r["regime"] == "mixed_5d_octagon_burst_1GB":
            spd = float(r["h100_80pct_us"]) / float(v103_burst["h100_80pct_us"])
            print(
                f"  {r['architecture']:48s} | rep={r['bursts_repaired']:2d}/10 rb={r['rollbacks']:2d} | "
                f"meta={r['meta_pct']:.4f}% | HBM={r['total_hbm_MB']:10.2f} MB | "
                f"H100={r['h100_80pct_us']:9.2f} us | B200={r['b200_80pct_us']:9.2f} us | v103_speedup={spd:.4f}x"
            )


if __name__ == "__main__":
    main()
