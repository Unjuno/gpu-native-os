"""
GPU-Native OS v9.7 (GNO-AVX512-F61-ADAPTIVE-AUTH)
Analytical HBM3 / HBM3e Roofline Model & Shared-Memory atomicXor Contention Analysis.

IMPORTANT:
  is_measured_gpu = 0
  physical_gpu_ready = false
  All latency projections are analytical HBM bandwidth lower bounds (at 80% effective
  HBM utilization), NOT measured on physical GPU hardware.

Compares 5 protection policies across 5 state sizes (64 KB, 4 MB, 64 MB, 256 MB, 1 GB;
K_live = 1024, epochs = 64, dirty = 16) for H100 SXM5 (3.35 TB/s) and B200 (8.00 TB/s):
  - T3_full_mirror_dmr
  - T2p_static_s1
  - T2a_static_s1
  - T2a_adaptive_S8_S1_clean  (64 epochs clean steady, 8 scrubs)
  - T2a_adaptive_S8_S1_storm  (64 epochs with 8-epoch fault storm, 21 scrubs)

Also computes exact global atomicXor reduction factor (N / gridDim.x) for
gridDim.x = 132 (H100 SMs) at each state size.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "hbm-adaptive-auth-roofline-v97.csv"

K_LIVE = 1024
EPOCHS = 64
DIRTY_PER_EPOCH = 16
WORD_BYTES = 8
H100_GRID_DIM_X = 132
HBM_EFFICIENCY = 0.80
IS_MEASURED_GPU = 0
PHYSICAL_GPU_READY = "false"

# (gpu_label, hbm_peak_tbps, hbm_peak_gbps)
GPUS: List[Tuple[str, float, float]] = [
    ("H100_SXM5_analytical", 3.35, 3350.0),
    ("B200_analytical", 8.00, 8000.0),
]

# (shape_label, state_bytes) with fixed K_live = 1024 (8 KB per row)
STATE_SIZES: List[Tuple[str, int]] = [
    ("64KB", 64 * 1024),
    ("4MB", 4 * 1024 * 1024),
    ("64MB", 64 * 1024 * 1024),
    ("256MB", 256 * 1024 * 1024),
    ("1GB", 1024 * 1024 * 1024),
]

# (policy_name, scrubs_64ep, scrub_read_mult, is_dmr)
POLICIES: List[Tuple[str, int, float, bool]] = [
    ("T3_full_mirror_dmr", 64, 2.0, True),
    ("T2p_static_s1", 64, 1.0, False),
    ("T2a_static_s1", 64, 1.0, False),
    ("T2a_adaptive_S8_S1_clean", 8, 1.0, False),
    ("T2a_adaptive_S8_S1_storm", 21, 1.0, False),
]


def build_roofline_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    row_bytes = K_LIVE * WORD_BYTES

    for gpu_name, hbm_tbps, hbm_gbps in GPUS:
        eff_bytes_per_us = (hbm_gbps * 1e9 * HBM_EFFICIENCY) / 1e6

        for size_label, state_bytes in STATE_SIZES:
            assert state_bytes % row_bytes == 0, f"{size_label} not divisible by row_bytes"
            n_rows = state_bytes // row_bytes
            shape_name = f"{size_label}_{n_rows}x{K_LIVE}"
            exact_n_over_grid = n_rows / float(H100_GRID_DIM_X)
            active_ctas = min(n_rows, H100_GRID_DIM_X)
            effective_atomic_reduction = n_rows / float(active_ctas)

            # Precompute baseline total traffic for speedup ratios
            # Dirty update traffic per epoch: read + write of dirty_per_epoch columns across N rows
            base_dirty_bytes = EPOCHS * DIRTY_PER_EPOCH * n_rows * WORD_BYTES * 2
            t3_total_bytes = int(64 * state_bytes * 2.0) + (base_dirty_bytes * 2)
            t2a_s1_total_bytes = int(64 * state_bytes * 1.0) + base_dirty_bytes

            for pol_name, scrubs, scrub_mult, is_dmr in POLICIES:
                meta_bytes = state_bytes if is_dmr else (2 * n_rows + K_LIVE) * WORD_BYTES
                meta_pct = 100.0 * meta_bytes / float(state_bytes)

                scrub_traffic_bytes = int(scrubs * state_bytes * scrub_mult)
                dirty_traffic_bytes = base_dirty_bytes * 2 if is_dmr else base_dirty_bytes
                total_traffic_bytes = scrub_traffic_bytes + dirty_traffic_bytes

                projected_scrub_us = scrub_traffic_bytes / eff_bytes_per_us
                projected_total_us = total_traffic_bytes / eff_bytes_per_us

                speedup_vs_t3 = t3_total_bytes / float(total_traffic_bytes)
                speedup_vs_t2a_s1 = t2a_s1_total_bytes / float(total_traffic_bytes)

                rows.append(
                    {
                        "gpu_model_analytical": gpu_name,
                        "hbm_peak_tbps": hbm_tbps,
                        "hbm_peak_gbps": hbm_gbps,
                        "state_shape": shape_name,
                        "N_rows": n_rows,
                        "K_live": K_LIVE,
                        "state_bytes": state_bytes,
                        "epochs": EPOCHS,
                        "dirty_per_epoch": DIRTY_PER_EPOCH,
                        "policy": pol_name,
                        "scrubs_64ep": scrubs,
                        "ecc_meta_bytes": meta_bytes,
                        "meta_overhead_pct": round(meta_pct, 4),
                        "scrub_traffic_mb": round(scrub_traffic_bytes / (1024.0 * 1024.0), 4),
                        "dirty_traffic_mb": round(dirty_traffic_bytes / (1024.0 * 1024.0), 4),
                        "total_traffic_mb": round(total_traffic_bytes / (1024.0 * 1024.0), 4),
                        "projected_scrub_us_80pct_hbm": round(projected_scrub_us, 4),
                        "projected_total_us_80pct_hbm": round(projected_total_us, 4),
                        "speedup_vs_t3_dmr": round(speedup_vs_t3, 4),
                        "speedup_vs_t2a_static_s1": round(speedup_vs_t2a_s1, 4),
                        "grid_dim_x_h100": H100_GRID_DIM_X,
                        "atomic_xor_reduction_n_over_grid": round(exact_n_over_grid, 4),
                        "atomic_xor_reduction_effective": round(effective_atomic_reduction, 4),
                        "is_measured_gpu": IS_MEASURED_GPU,
                        "physical_gpu_ready": PHYSICAL_GPU_READY,
                    }
                )
    return rows


def write_csv(path: Path, rows: List[Dict[str, object]]) -> str:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    rows = build_roofline_rows()
    csv_sha = write_csv(OUT_CSV, rows)

    print("=== v9.7 Global atomicXor Reduction Factor (gridDim.x = 132 H100 SMs, K_live = 1024) ===")
    for size_label, state_bytes in STATE_SIZES:
        n_rows = state_bytes // (K_LIVE * WORD_BYTES)
        exact_ratio = n_rows / float(H100_GRID_DIM_X)
        eff_ratio = n_rows / float(min(n_rows, H100_GRID_DIM_X))
        print(
            f"  {size_label:<6} | N={n_rows:>6} | exact N/gridDim.x = {exact_ratio:>8.4f}x "
            f"| effective (active CTAs={min(n_rows, H100_GRID_DIM_X):>3}) = {eff_ratio:>8.4f}x"
        )

    print("\n=== v9.7 Analytical HBM Roofline (is_measured_gpu=0, physical_gpu_ready=false) ===")
    for gpu_name, hbm_tbps, _ in GPUS:
        print(f"\n[{gpu_name} | {hbm_tbps:.2f} TB/s | 80% eff HBM | K_live=1024, epochs=64, dirty=16]")
        for r in rows:
            if r["gpu_model_analytical"] == gpu_name and r["state_shape"] in (
                "4MB_512x1024",
                "64MB_8192x1024",
                "256MB_32768x1024",
                "1GB_131072x1024",
            ):
                print(
                    f"  {str(r['state_shape']):<16} | {str(r['policy']):<25} | "
                    f"scrubs={int(r['scrubs_64ep']):>2} | meta={float(r['meta_overhead_pct']):>7.4f}% | "
                    f"scrub={float(r['projected_scrub_us_80pct_hbm']):>10.2f} us | "
                    f"total={float(r['projected_total_us_80pct_hbm']):>10.2f} us | "
                    f"vs_T3={float(r['speedup_vs_t3_dmr']):>6.2f}x | "
                    f"vs_T2a_s1={float(r['speedup_vs_t2a_static_s1']):>5.2f}x"
                )

    print(f"\nWrote {OUT_CSV.name} ({len(rows)} rows), SHA-256={csv_sha}")


if __name__ == "__main__":
    main()
