"""
GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GF256-RS-CARRY-SKEW-122BIT)
Analytical HBM3 / HBM3e 5D GF(2^8) Reed-Solomon + Register-Carry Skewed Tile
& Checkpoint-Rollback Roofline Model (SymPy-free).

IMPORTANT:
  is_measured_gpu = 0
  physical_gpu_ready = false
  All latency projections are analytical HBM bandwidth lower bounds (at 80%
  effective HBM utilization and 100% peak reference), NOT measured on physical
  GPU hardware.

Compares 6 architectures across 2 regimes and 3 state sizes (4 MB = 512x1024,
64 MB = 8192x1024, 1 GB = 131072x1024; K_live = 1024, epochs = 64, dirty = 16)
on H100 SXM5 (3.35 TB/s) and B200 (8.00 TB/s):

Regime 1 — Mixed 5D Octagon + GF(2^8) Burst Regime (8 bursts / 64 epochs =
           4x 8-word 4D octagonal kernels + 4x 15-word 5D GF(2^8) 3-per-row bursts):
  1. poly1305_full_state_reauth:
       Non-homomorphic 128-bit row MAC + 19 scrubs + 8 rollbacks (+16*S).
  2. v99_aosoa_single_ecc_rollback:
       Single-word SEC only -> 0/8 repaired, 8 rollbacks (+16*S).
  3. v100_aosoa_2d_peel_adaptive_rollback:
       2D Peeling -> 0/8 repaired (all 8 bursts are 4D/5D 2-cores), 8 rollbacks (+16*S).
  4. v101_aosoa_3d_diag_peel_adaptive_rollback:
       3D-Diagonal Peeling -> 0/8 repaired, 8 rollbacks (+16*S).
  5. v102_aosoa_4d_antidiag_gf2_adaptive_rollback:
       4D-AntiDiag + Bounded GF(2) -> 0/8 repaired (all 4 octagons have rank_GF2=7<8;
       all 4 15-word bursts have rank_GF2=14<16), 8 rollbacks (+16*S).
  6. v103_aosoa_5d_gf256_rs_carry_adaptive_S8_S1:
       5th-Axis GF(2^8) RS Row-Q Parity (rs_row_q[N] = +N*8 B = +1.00 MB at 1 GB;
       total ECC+MAC metadata = (4*N + 3*K_live)*8 B = 4,218,880 B = 0.3929% of 1 GB)
       + Register-Carry Skewed 8x8 Tile Accumulator + Step 4c O(1) Degree-2 Row-RS
       Vandermonde Peeling + Step 5b Unified 5-Axis GF(2^8) Gauss-Jordan ->
       repairs 8/8 in-place (4 octagons via Step 4c + 4 15-word bursts via Step 5b,
       0 rollbacks), conservatively accounting for rs_row_q[N] dirty R/W (+2*N*8 B per
       dirty pass = +128 MB over 64 epochs at 1 GB? Wait: per epoch dirty updates
       16 columns across N rows, updating rs_row_q[N] once fused with row_p[N] ->
       +16 MB/epoch? No: in fused epoch_rekey_and_dirty_aosoa, each row's rs_row_q[i]
       is loaded ONCE and stored ONCE per epoch alongside row_p[i] (+2*N*8 B/epoch =
       +2 MB/epoch = +128 MB over 64 epochs at 1 GB), plus 19 scrubs reading rs_row_q[N]
       (+19 MB) and 8 bursts MAC recheck + GF(2^8) solver working set!).

Regime 2 — Clean Steady Regime (0 bursts / 64 epochs, 8 scrubs, 0 rollbacks):
  Quantifies exact HBM overhead of the 5th-axis rs_row_q[N] array (+128 MB dirty R/W +
  +8 MB scrub R at 1 GB = +136 MB = +1.30% over v10.2 at 1 GB) vs the massive 16*S
  rollback avoidance in Regime 1.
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

BURSTS_OCTAGON_4D = 4
BURSTS_GF256_5D = 4
BURSTS_TOTAL = BURSTS_OCTAGON_4D + BURSTS_GF256_5D

M_TOUCHED_ROWS_PER_BURST = 5
ROLLBACK_TRAFFIC_MULT_PER_BURST = 2
GF256_SOLVE_BYTES_PER_EVENT = 4 * K_LIVE * WORD_BYTES  # 32 KB conservative working set

IS_MEASURED_GPU = 0
PHYSICAL_GPU_READY = "false"

GPUS: List[Tuple[str, float]] = [
    ("H100_SXM5_analytical", 3350.0),
    ("B200_analytical", 8000.0),
]

STATE_SIZES: List[Tuple[str, int]] = [
    ("4MB", 4 * 1024 * 1024),
    ("64MB", 64 * 1024 * 1024),
    ("1GB", 1024 * 1024 * 1024),
]

REGIMES: List[Tuple[str, int, int, int]] = [
    ("mixed_5d_oct_gf256_burst", 19, BURSTS_OCTAGON_4D, BURSTS_GF256_5D),
    ("clean_steady", 8, 0, 0),
]


@dataclass(frozen=True)
class ArchSpec:
    name: str
    layout: str
    auth_bits: int
    meta_rows_mult: int            # 3 for v9.9..v10.2/Poly1305; 4 for v10.3 (+rs_row_q)
    meta_col_arrays: int           # 1=col, 2=+diag, 3=+anti
    dirty_read_words_per_mut: int
    dirty_write_words_per_mut: int
    hbm_dirty_read_amp: float
    hbm_dirty_write_amp: float
    rekey_meta_words_per_row_ep: int  # 4 for v9.9..v10.2; 6 for v10.3 (+rs_row_q R+W fused per epoch)
    extra_diag_arrays_dirty_rw: int   # 0, 1, or 2
    repairs_5d_bursts: int


ARCHITECTURES: List[ArchSpec] = [
    ArchSpec(
        name="poly1305_full_state_reauth",
        layout="row_major",
        auth_bits=128,
        meta_rows_mult=3,
        meta_col_arrays=1,
        dirty_read_words_per_mut=K_LIVE,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_amp=1.0,
        hbm_dirty_write_amp=4.0,
        rekey_meta_words_per_row_ep=0,
        extra_diag_arrays_dirty_rw=0,
        repairs_5d_bursts=0,
    ),
    ArchSpec(
        name="v99_aosoa_single_ecc_rollback",
        layout="aosoa_32x32",
        auth_bits=122,
        meta_rows_mult=3,
        meta_col_arrays=1,
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_amp=1.0,
        hbm_dirty_write_amp=1.0,
        rekey_meta_words_per_row_ep=4,
        extra_diag_arrays_dirty_rw=0,
        repairs_5d_bursts=0,
    ),
    ArchSpec(
        name="v100_aosoa_2d_peel_adaptive_rollback",
        layout="aosoa_32x32",
        auth_bits=122,
        meta_rows_mult=3,
        meta_col_arrays=1,
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_amp=1.0,
        hbm_dirty_write_amp=1.0,
        rekey_meta_words_per_row_ep=4,
        extra_diag_arrays_dirty_rw=0,
        repairs_5d_bursts=0,
    ),
    ArchSpec(
        name="v101_aosoa_3d_diag_peel_adaptive_rollback",
        layout="aosoa_32x32",
        auth_bits=122,
        meta_rows_mult=3,
        meta_col_arrays=2,
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_amp=1.0,
        hbm_dirty_write_amp=1.0,
        rekey_meta_words_per_row_ep=4,
        extra_diag_arrays_dirty_rw=1,
        repairs_5d_bursts=0,
    ),
    ArchSpec(
        name="v102_aosoa_4d_antidiag_gf2_adaptive_rollback",
        layout="aosoa_32x32",
        auth_bits=122,
        meta_rows_mult=3,
        meta_col_arrays=3,
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_amp=1.0,
        hbm_dirty_write_amp=1.0,
        rekey_meta_words_per_row_ep=4,
        extra_diag_arrays_dirty_rw=2,
        repairs_5d_bursts=0,
    ),
    ArchSpec(
        name="v103_aosoa_5d_gf256_rs_carry_adaptive_S8_S1",
        layout="aosoa_32x32_carry_skew",
        auth_bits=122,
        meta_rows_mult=4,
        meta_col_arrays=3,
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_amp=1.0,
        hbm_dirty_write_amp=1.0,
        rekey_meta_words_per_row_ep=6,  # +2 words/row/epoch for fused rs_row_q R+W
        extra_diag_arrays_dirty_rw=2,
        repairs_5d_bursts=1,
    ),
]


def evaluate_roofline() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for size_label, S in STATE_SIZES:
        N = S // (K_LIVE * WORD_BYTES)
        for regime_label, scrubs, b_oct, b_gf256 in REGIMES:
            b_total = b_oct + b_gf256
            # Compute totals first so we can report speedups vs v10.2 and Poly1305
            arch_totals: Dict[str, float] = {}
            arch_rows_tmp: List[Tuple[ArchSpec, Dict[str, float]]] = []

            for arch in ARCHITECTURES:
                meta_bytes = (arch.meta_rows_mult * N + arch.meta_col_arrays * K_LIVE) * WORD_BYTES
                # Dirty updates over EPOCHS:
                dirty_state_bytes = (
                    EPOCHS
                    * DIRTY_PER_EPOCH
                    * N
                    * WORD_BYTES
                    * (
                        arch.dirty_read_words_per_mut * arch.hbm_dirty_read_amp
                        + arch.dirty_write_words_per_mut * arch.hbm_dirty_write_amp
                    )
                )
                rekey_meta_bytes = EPOCHS * N * arch.rekey_meta_words_per_row_ep * WORD_BYTES
                diag_dirty_bytes = (
                    EPOCHS * DIRTY_PER_EPOCH * arch.extra_diag_arrays_dirty_rw * 2 * K_LIVE * WORD_BYTES
                )
                scrub_bytes = scrubs * (S + meta_bytes)
                repaired = b_total if arch.repairs_5d_bursts else 0
                rollbacks = b_total - repaired
                rollback_bytes = rollbacks * ROLLBACK_TRAFFIC_MULT_PER_BURST * S
                recheck_bytes = repaired * M_TOUCHED_ROWS_PER_BURST * K_LIVE * WORD_BYTES
                solver_bytes = (b_gf256 if arch.repairs_5d_bursts else 0) * GF256_SOLVE_BYTES_PER_EVENT

                total_bytes = (
                    dirty_state_bytes
                    + rekey_meta_bytes
                    + diag_dirty_bytes
                    + scrub_bytes
                    + rollback_bytes
                    + recheck_bytes
                    + solver_bytes
                )
                arch_totals[arch.name] = total_bytes
                arch_rows_tmp.append(
                    (
                        arch,
                        {
                            "meta_bytes": float(meta_bytes),
                            "repaired": float(repaired),
                            "rollbacks": float(rollbacks),
                            "total_bytes": float(total_bytes),
                            "dirty_mb": (dirty_state_bytes + rekey_meta_bytes + diag_dirty_bytes) / (1024.0**2),
                            "scrub_mb": scrub_bytes / (1024.0**2),
                            "rollback_mb": rollback_bytes / (1024.0**2),
                        },
                    )
                )

            v102_total = arch_totals["v102_aosoa_4d_antidiag_gf2_adaptive_rollback"]
            poly_total = arch_totals["poly1305_full_state_reauth"]

            for gpu_label, bw_gbps in GPUS:
                eff_bw_gbps = bw_gbps * HBM_EFFICIENCY
                for arch, m in arch_rows_tmp:
                    tot_b = m["total_bytes"]
                    tot_mb = tot_b / (1024.0**2)
                    tot_mult_s = tot_b / float(S)
                    us_80 = (tot_b / 1e9) / eff_bw_gbps * 1e6
                    us_100 = (tot_b / 1e9) / (bw_gbps * HBM_PEAK_EFFICIENCY) * 1e6
                    rows.append(
                        {
                            "is_measured_gpu": IS_MEASURED_GPU,
                            "physical_gpu_ready": PHYSICAL_GPU_READY,
                            "gpu": gpu_label,
                            "size_label": size_label,
                            "state_bytes": S,
                            "N": N,
                            "K_live": K_LIVE,
                            "regime": regime_label,
                            "architecture": arch.name,
                            "layout": arch.layout,
                            "auth_bits": arch.auth_bits,
                            "meta_bytes": int(m["meta_bytes"]),
                            "meta_overhead_pct": f"{100.0 * m['meta_bytes'] / S:.4f}",
                            "bursts_total": b_total,
                            "bursts_repaired": int(m["repaired"]),
                            "rollbacks": int(m["rollbacks"]),
                            "dirty_mb": f"{m['dirty_mb']:.2f}",
                            "scrub_mb": f"{m['scrub_mb']:.2f}",
                            "rollback_mb": f"{m['rollback_mb']:.2f}",
                            "total_hbm_mb": f"{tot_mb:.2f}",
                            "total_hbm_xS": f"{tot_mult_s:.4f}",
                            "projected_us_80pct": f"{us_80:.2f}",
                            "projected_us_100pct": f"{us_100:.2f}",
                            "speedup_vs_v102": f"{v102_total / tot_b:.4f}",
                            "speedup_vs_poly1305": f"{poly_total / tot_b:.4f}",
                        }
                    )

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    rows = evaluate_roofline()
    print(f"Generated {OUT_CSV.name}: {len(rows)} rows (is_measured_gpu={IS_MEASURED_GPU})")
    for regime in ("mixed_5d_oct_gf256_burst", "clean_steady"):
        print(f"\n=== 1 GB ({regime}) — Analytical H100 & B200 (80% HBM) ===")
        for arch in ARCHITECTURES:
            rh = next(r for r in rows if r["size_label"] == "1GB" and r["regime"] == regime and r["gpu"] == "H100_SXM5_analytical" and r["architecture"] == arch.name)
            rb = next(r for r in rows if r["size_label"] == "1GB" and r["regime"] == regime and r["gpu"] == "B200_analytical" and r["architecture"] == arch.name)
            print(
                f"  {arch.name:46s} | meta={rh['meta_overhead_pct']:>6s}% | "
                f"rep={rh['bursts_repaired']}/{rh['bursts_total']} rb={rh['rollbacks']} | "
                f"HBM={rh['total_hbm_mb']:>10s} MB ({rh['total_hbm_xS']:>8s}xS) | "
                f"H100={rh['projected_us_80pct']:>9s} us | B200={rb['projected_us_80pct']:>8s} us | "
                f"vs_v102={rh['speedup_vs_v102']}x"
            )


if __name__ == "__main__":
    main()
