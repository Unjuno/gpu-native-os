"""
GPU-Native OS v10.3 (GNO-V103-AOSOA-GF256-WEIGHTED-RS-GFNI-122BIT)
Analytical HBM3 / HBM3e 5D GF(2^8)-Weighted Reed-Solomon ECC & Checkpoint-Rollback
Roofline Model (SymPy-free).

IMPORTANT:
  is_measured_gpu = 0
  physical_gpu_ready = false
  All latency projections are analytical HBM bandwidth lower bounds (at 80%
  effective HBM utilization and 100% peak reference), NOT measured on physical
  GPU hardware.

Compares 6 architectures across 2 regimes and 3 state sizes (4 MB = 512x1024,
64 MB = 8192x1024, 1 GB = 131072x1024; K_live = 1024, epochs = 64, dirty = 16)
on H100 SXM5 (3.35 TB/s) and B200 (8.00 TB/s):

Regime 1 — Mixed 5D Octagon + Dense-Tile Burst Regime (8 bursts / 64 epochs =
           2x 6-word 3D-hexagonal cycles + 2x 10-word 4D 2-cores +
           2x 8-word 4D octagons + 2x 16-word 4x4 dense 128-byte tiles = 80 words):
  1. poly1305_full_state_reauth:
       Non-homomorphic 128-bit row MAC + 19 scrubs + 8 rollbacks (+16*S).
  2. v99_aosoa_single_ecc_rollback:
       32x32 Tiled-AoSoA + 122-bit Auth + O(N) Epoch Rekey + Adaptive_S8_S1 (19 scrubs),
       single-word SEC only -> 0/8 repaired, 8 rollbacks (+16*S).
  3. v100_aosoa_2d_peel_adaptive_rollback:
       2D Peeling ECC -> 0/8 repaired on 3D/4D/5D cores, 8 rollbacks (+16*S).
  4. v101_aosoa_3d_diag_peel_adaptive_rollback:
       3D-Diagonal Peeling ECC (+diag_p = +8 KB) -> 0/8 repaired on 3D-hex/4D/5D cores,
       8 rollbacks (+16*S).
  5. v102_aosoa_4d_antidiag_gf2_adaptive_rollback:
       4D-AntiDiag Peeling + Bounded GF(2) (+anti_p = +8 KB) -> repairs 4/8
       (2x 3D-hex + 2x 4D 2-cores), fails rank_GF2 < V on 2x 8-word octagons
       (rank 7/8) and 2x 16-word 4x4 dense tiles (12-word core rank 11/12) ->
       4 rollbacks (+8*S).
  6. v103_aosoa_5d_gf256_rs_adaptive_S8_S1:
       5D GF(2^8)-Weighted Column Reed-Solomon Parity (+wcol_p = +8,192 B =
       +0.000763% over v10.2; total ECC+MAC metadata = (3*N + 4*K_live)*8 B =
       3,178,496 B = 0.2960% of 1 GB) + Step 6 Bounded 8-Byte-Parallel GF(2^8)
       Gauss-Jordan Solver (V <= 24, E <= 224) + 122-bit Atomic Commit-or-Rollback Gate ->
       repairs 8/8 in-place (0 rollbacks), conservatively accounting for 0.25 MB
       122-bit MAC recheck + 3.0 MB (diag_p+anti_p+wcol_p) dirty R/W +
       0.0625 MB GF(2) + 0.125 MB GF(2^8) fallback traffic = 21.25*S + 3.4375 MB.

Regime 2 — Clean Steady Regime (0 bursts / 64 epochs, 8 scrubs, 0 rollbacks):
  Quantifies steady-state overhead of wcol_p dirty R/W (+1.0 MB = +0.0095% over
  v10.2 at 1 GB).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "gf256-rs-roofline-v103.csv"

K_LIVE = 1024
EPOCHS = 64
DIRTY_PER_EPOCH = 16
WORD_BYTES = 8
HBM_SECTOR_BYTES = 32
HBM_EFFICIENCY = 0.80
HBM_PEAK_EFFICIENCY = 1.00

BURST_EVENTS_4D_GF2_64EP = 4          # 2x 6-word 3D-hex + 2x 10-word 4D 2-cores
BURST_EVENTS_5D_GF256_64EP = 4        # 2x 8-word 4D octagons + 2x 16-word 4x4 dense tiles
BURST_EVENTS_TOTAL_64EP = BURST_EVENTS_4D_GF2_64EP + BURST_EVENTS_5D_GF256_64EP

M_TOUCHED_ROWS_PER_BURST = 4
ROLLBACK_TRAFFIC_MULT_PER_BURST = 2  # 1*S HBM read + 1*S HBM write
PARITY_ARRAY_BYTES = K_LIVE * WORD_BYTES  # +8,192 B per cyclic/weighted parity array
GF2_SOLVE_BYTES_PER_EVENT = 4 * K_LIVE * WORD_BYTES    # 32,768 B
GF256_SOLVE_BYTES_PER_EVENT = 4 * K_LIVE * WORD_BYTES  # 32,768 B (includes e_wcol + 224x24 table)

IS_MEASURED_GPU = 0
PHYSICAL_GPU_READY = "false"

GPUS: List[Tuple[str, float, float]] = [
    ("H100_SXM5_analytical", 3.35, 3350.0),
    ("B200_analytical", 8.00, 8000.0),
]

STATE_SIZES: List[Tuple[str, int]] = [
    ("4MB", 4 * 1024 * 1024),
    ("64MB", 64 * 1024 * 1024),
    ("1GB", 1024 * 1024 * 1024),
]

# (regime_label, scrubs_64ep, b_4d_gf2, b_5d_gf256)
REGIMES: List[Tuple[str, int, int, int]] = [
    ("mixed_5d_octagon_tile_burst", 19, BURST_EVENTS_4D_GF2_64EP, BURST_EVENTS_5D_GF256_64EP),
    ("clean_steady", 8, 0, 0),
]


@dataclass(frozen=True)
class GF256RooflineArch:
    name: str
    layout: str
    single_row_auth_bits: int
    o1_dirty_update: int
    peel_4d_gf2_enabled: int
    rs_5d_gf256_enabled: int
    meta_rows_mult: int
    meta_col_arrays: int
    dirty_read_words_per_mut: int
    dirty_write_words_per_mut: int
    hbm_dirty_write_sector_amp: float
    rekey_meta_words_per_row_epoch: int
    recheck_rows_per_repaired_burst: int
    extra_col_arrays_dirty_rw: int  # 0=none, 1=diag_p, 2=diag_p+anti_p, 3=diag_p+anti_p+wcol_p


ARCHITECTURES: List[GF256RooflineArch] = [
    GF256RooflineArch(
        name="poly1305_full_state_reauth",
        layout="row_major",
        single_row_auth_bits=128,
        o1_dirty_update=0,
        peel_4d_gf2_enabled=0,
        rs_5d_gf256_enabled=0,
        meta_rows_mult=3,
        meta_col_arrays=1,
        dirty_read_words_per_mut=K_LIVE,
        dirty_write_words_per_mut=1,
        hbm_dirty_write_sector_amp=float(HBM_SECTOR_BYTES // WORD_BYTES),
        rekey_meta_words_per_row_epoch=0,
        recheck_rows_per_repaired_burst=0,
        extra_col_arrays_dirty_rw=0,
    ),
    GF256RooflineArch(
        name="v99_aosoa_single_ecc_rollback",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        o1_dirty_update=1,
        peel_4d_gf2_enabled=0,
        rs_5d_gf256_enabled=0,
        meta_rows_mult=3,
        meta_col_arrays=1,
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=0,
        extra_col_arrays_dirty_rw=0,
    ),
    GF256RooflineArch(
        name="v100_aosoa_2d_peel_adaptive_rollback",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        o1_dirty_update=1,
        peel_4d_gf2_enabled=0,
        rs_5d_gf256_enabled=0,
        meta_rows_mult=3,
        meta_col_arrays=1,
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
        extra_col_arrays_dirty_rw=0,
    ),
    GF256RooflineArch(
        name="v101_aosoa_3d_diag_peel_adaptive_rollback",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        o1_dirty_update=1,
        peel_4d_gf2_enabled=0,
        rs_5d_gf256_enabled=0,
        meta_rows_mult=3,
        meta_col_arrays=2,
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
        extra_col_arrays_dirty_rw=1,
    ),
    GF256RooflineArch(
        name="v102_aosoa_4d_antidiag_gf2_adaptive_rollback",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        o1_dirty_update=1,
        peel_4d_gf2_enabled=1,
        rs_5d_gf256_enabled=0,
        meta_rows_mult=3,
        meta_col_arrays=3,
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
        extra_col_arrays_dirty_rw=2,
    ),
    GF256RooflineArch(
        name="v103_aosoa_5d_gf256_rs_adaptive_S8_S1",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        o1_dirty_update=1,
        peel_4d_gf2_enabled=1,
        rs_5d_gf256_enabled=1,
        meta_rows_mult=3,
        meta_col_arrays=4,
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
        extra_col_arrays_dirty_rw=3,
    ),
]


def compute_row(
    arch: GF256RooflineArch,
    gpu_label: str,
    hbm_peak_tbps: float,
    hbm_peak_gbps: float,
    shape_label: str,
    state_bytes: int,
    regime_label: str,
    scrubs_64ep: int,
    b_4d_gf2: int,
    b_5d_gf256: int,
) -> Dict[str, object]:
    n_rows = state_bytes // (K_LIVE * WORD_BYTES)
    meta_bytes = (arch.meta_rows_mult * n_rows + arch.meta_col_arrays * K_LIVE) * WORD_BYTES
    meta_pct = 100.0 * meta_bytes / state_bytes

    total_bursts = b_4d_gf2 + b_5d_gf256
    repaired_4d = b_4d_gf2 if arch.peel_4d_gf2_enabled else 0
    repaired_5d = b_5d_gf256 if arch.rs_5d_gf256_enabled else 0
    repaired_total = repaired_4d + repaired_5d
    rollbacks = total_bursts - repaired_total

    # Dirty traffic across 64 epochs (16 dirty cols/epoch = 1024 dirty col updates = 1.0*S words)
    mut_count = EPOCHS * DIRTY_PER_EPOCH * n_rows
    dirty_read_bytes = mut_count * arch.dirty_read_words_per_mut * WORD_BYTES
    dirty_write_bytes = int(round(mut_count * arch.dirty_write_words_per_mut * WORD_BYTES * arch.hbm_dirty_write_sector_amp))
    dirty_meta_bytes = mut_count * 2 * WORD_BYTES  # row_p + row_tag R/W (amortized in AoSoA)
    extra_parity_dirty_bytes = (
        EPOCHS * DIRTY_PER_EPOCH * arch.extra_col_arrays_dirty_rw * 2 * PARITY_ARRAY_BYTES
    )
    dirty_hbm_bytes = dirty_read_bytes + dirty_write_bytes + dirty_meta_bytes + extra_parity_dirty_bytes

    # Rekey traffic: O(N) per epoch
    rekey_hbm_bytes = EPOCHS * n_rows * arch.rekey_meta_words_per_row_epoch * WORD_BYTES

    # Scrub traffic: 1*S read per scrub pass
    scrub_hbm_bytes = scrubs_64ep * state_bytes

    # Repair traffic: MAC recheck + GF(2) + GF(2^8) solver working set
    mac_recheck_bytes = repaired_total * arch.recheck_rows_per_repaired_burst * K_LIVE * WORD_BYTES
    gf2_solve_bytes = repaired_4d * GF2_SOLVE_BYTES_PER_EVENT
    gf256_solve_bytes = repaired_5d * GF256_SOLVE_BYTES_PER_EVENT
    repair_hbm_bytes = mac_recheck_bytes + gf2_solve_bytes + gf256_solve_bytes

    # Rollback traffic: 2*S per uncorrectable burst
    rollback_hbm_bytes = rollbacks * ROLLBACK_TRAFFIC_MULT_PER_BURST * state_bytes

    total_hbm_bytes = dirty_hbm_bytes + rekey_hbm_bytes + scrub_hbm_bytes + repair_hbm_bytes + rollback_hbm_bytes
    total_hbm_gb = total_hbm_bytes / 1e9
    total_hbm_mult_s = total_hbm_bytes / state_bytes

    eff_bw_bytes_per_us = (hbm_peak_gbps * HBM_EFFICIENCY) * 1e3  # GB/s -> B/us
    peak_bw_bytes_per_us = (hbm_peak_gbps * HBM_PEAK_EFFICIENCY) * 1e3
    est_time_80pct_us = total_hbm_bytes / eff_bw_bytes_per_us
    est_time_100pct_us = total_hbm_bytes / peak_bw_bytes_per_us

    return {
        "gpu_model": gpu_label,
        "hbm_peak_tbps": f"{hbm_peak_tbps:.2f}",
        "is_measured_gpu": IS_MEASURED_GPU,
        "physical_gpu_ready": PHYSICAL_GPU_READY,
        "shape_label": shape_label,
        "state_bytes": state_bytes,
        "N_rows": n_rows,
        "K_live": K_LIVE,
        "regime": regime_label,
        "architecture": arch.name,
        "layout": arch.layout,
        "single_row_auth_bits": arch.single_row_auth_bits,
        "meta_bytes": meta_bytes,
        "meta_pct_state": f"{meta_pct:.6f}",
        "scrubs_64ep": scrubs_64ep,
        "bursts_total": total_bursts,
        "bursts_repaired": repaired_total,
        "rollbacks_64ep": rollbacks,
        "total_hbm_bytes": total_hbm_bytes,
        "total_hbm_gb": f"{total_hbm_gb:.6f}",
        "total_hbm_mult_S": f"{total_hbm_mult_s:.4f}",
        "est_time_80pct_us": f"{est_time_80pct_us:.2f}",
        "est_time_100pct_us": f"{est_time_100pct_us:.2f}",
    }


def main() -> None:
    rows: List[Dict[str, object]] = []
    for gpu_label, tbps, gbps in GPUS:
        for shape_label, state_bytes in STATE_SIZES:
            for regime_label, scrubs, b4, b5 in REGIMES:
                for arch in ARCHITECTURES:
                    rows.append(
                        compute_row(
                            arch, gpu_label, tbps, gbps,
                            shape_label, state_bytes,
                            regime_label, scrubs, b4, b5,
                        )
                    )

    fieldnames = list(rows[0].keys())
    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUT_CSV}")
    print("\n=== 1 GB Analytical Roofline Summary (80% HBM eff, is_measured_gpu=0) ===")
    for gpu_label, _, _ in GPUS:
        for regime_label, _, _, _ in REGIMES:
            print(f"\n[{gpu_label} | {regime_label} | 1 GB]")
            sub = [
                r for r in rows
                if r["gpu_model"] == gpu_label
                and r["shape_label"] == "1GB"
                and r["regime"] == regime_label
            ]
            v103_t = float([r for r in sub if r["architecture"] == "v103_aosoa_5d_gf256_rs_adaptive_S8_S1"][0]["est_time_80pct_us"])
            for r in sub:
                t = float(r["est_time_80pct_us"])
                ratio = t / v103_t
                print(
                    f"  {r['architecture']:46s} | rep={r['bursts_repaired']}/{r['bursts_total']} "
                    f"rb={r['rollbacks_64ep']} | {r['total_hbm_mult_S']:>8s}*S | "
                    f"{t:10.2f} us ({ratio:6.3f}x vs v10.3) | meta={r['meta_pct_state']}%"
                )


if __name__ == "__main__":
    main()
