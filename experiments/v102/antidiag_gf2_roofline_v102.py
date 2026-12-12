"""
GPU-Native OS v10.2 (GNO-V102-AOSOA-4D-ANTIDIAG-GF2-AUTO-OMP-122BIT)
Analytical HBM3 / HBM3e 4D-AntiDiag + Bounded GF(2) ECC & Checkpoint-Rollback
Roofline Model (SymPy-free).

IMPORTANT:
  is_measured_gpu = 0
  physical_gpu_ready = false
  All latency projections are analytical HBM bandwidth lower bounds (at 80%
  effective HBM utilization and 100% peak reference), NOT measured on physical
  GPU hardware.

Compares 5 architectures across 2 regimes and 3 state sizes (4 MB = 512x1024,
64 MB = 8192x1024, 1 GB = 131072x1024; K_live = 1024, epochs = 64, dirty = 16)
on H100 SXM5 (3.35 TB/s) and B200 (8.00 TB/s):

Regime 1 — Mixed 4D Burst Regime (8 bursts / 64 epochs = 2 2D-peelable +
           3 2x2 cycles + 3 3D-hexagonal / full-rank 4D 2-core cycles):
  1. poly1305_full_state_reauth:
       Non-homomorphic 128-bit row MAC (O(K_live) full-row re-read per dirty
       mutation = 1028*S dirty HBM) + 19 scrubs + 8 rollbacks (+16*S rollback
       HBM), 1063.00*S total HBM.
  2. v99_aosoa_single_ecc_rollback:
       32x32 Tiled-AoSoA + 122-bit Dual-F_{2^61-1}^2 Auth + O(N) Epoch Rekey +
       Adaptive_S8_S1 (19 scrubs), single-word SEC only -> 0/8 repaired,
       8 rollbacks (+16*S rollback HBM), 37.25*S total HBM.
  3. v100_aosoa_2d_peel_adaptive_rollback:
       2D Peeling + Row/Col Line-Burst ECC + Adaptive_S8_S1 (19 scrubs) ->
       2/8 repaired (0.0625 MB MAC recheck), 6 rollbacks (+12*S rollback HBM),
       33.25*S + 0.0625 MB total HBM.
  4. v101_aosoa_3d_diag_peel_adaptive_rollback:
       3D-Diagonal Peeling ECC (diag_p[K_live] = +8,192 B) + Adaptive_S8_S1
       (19 scrubs) -> 5/8 repaired (2 2D + 3 2x2 cycles; 0.15625 MB MAC recheck
       + 1.0 MB diag_p dirty R/W), 3 rollbacks on 3D-hexagonal cycles (+6*S
       rollback HBM), 27.25*S + 1.15625 MB total HBM.
  5. v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1:
       4D-AntiDiag Peeling + Bounded GF(2) (V <= 24, strict full-rank check) +
       Adaptive_S8_S1 (19 scrubs) -> adds anti_p[K_live] (+8,192 B = +0.000763%
       over v10.1; total ECC+MAC metadata = (3*N + 3*K_live)*8 B = 3,170,304 B
       = 0.2953% of 1 GB), repairs 8/8 in-place (0 rollbacks), conservatively
       accounting for 0.25 MB 122-bit MAC recheck + 2.0 MB diag_p+anti_p dirty
       R/W + 0.09375 MB GF(2) fallback working-set traffic, totaling
       21.25*S + 2.34375 MB.

Regime 2 — Clean Steady Regime (0 bursts / 64 epochs, 8 scrubs, 0 rollbacks):
  Quantifies steady-state overhead of diag_p + anti_p dirty R/W (+2.0 MB =
  +0.0191% over v9.9 / +0.0095% over v10.1 at 1 GB).
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "antidiag-gf2-roofline-v102.csv"
CUDA_REF = DIR / "gno_v102_cuda_4d_antidiag_gf2.cu"
SELF_PY = Path(__file__).resolve()

K_LIVE = 1024
EPOCHS = 64
DIRTY_PER_EPOCH = 16
WORD_BYTES = 8
HBM_SECTOR_BYTES = 32
L2_LINE_BYTES = 128
HBM_EFFICIENCY = 0.80
HBM_PEAK_EFFICIENCY = 1.00

BURST_EVENTS_2D_PEELABLE_64EP = 2
BURST_EVENTS_2X2_CYCLES_64EP = 3
BURST_EVENTS_3D_HEX_4D_CORE_64EP = 3
BURST_EVENTS_TOTAL_64EP = (
    BURST_EVENTS_2D_PEELABLE_64EP
    + BURST_EVENTS_2X2_CYCLES_64EP
    + BURST_EVENTS_3D_HEX_4D_CORE_64EP
)

M_TOUCHED_ROWS_PER_BURST = 4  # O(M*K_live) 122-bit MAC recheck per repaired burst
ROLLBACK_TRAFFIC_MULT_PER_BURST = 2  # 1*S HBM read + 1*S HBM write per checkpoint reload
DIAG_PARITY_BYTES = K_LIVE * WORD_BYTES  # +8,192 B per cyclic parity array
# Conservative GF(2) fallback HBM traffic per GF(2)-solved burst:
# full read+write of e_diag[K_live] + e_anti[K_live] = 4 * K_live * 8 B = 32,768 B
GF2_SOLVE_BYTES_PER_EVENT = 4 * K_LIVE * WORD_BYTES

IS_MEASURED_GPU = 0
PHYSICAL_GPU_READY = "false"

# (gpu_label, hbm_peak_tbps, hbm_peak_gbps)
GPUS: List[Tuple[str, float, float]] = [
    ("H100_SXM5_analytical", 3.35, 3350.0),
    ("B200_analytical", 8.00, 8000.0),
]

# (shape_label, state_bytes) with fixed K_live = 1024 (8 KB per row)
STATE_SIZES: List[Tuple[str, int]] = [
    ("4MB", 4 * 1024 * 1024),
    ("64MB", 64 * 1024 * 1024),
    ("1GB", 1024 * 1024 * 1024),
]

# (regime_label, scrubs_64ep, b_2d, b_2x2, b_4d_hex)
REGIMES: List[Tuple[str, int, int, int, int]] = [
    (
        "mixed_4d_burst",
        19,
        BURST_EVENTS_2D_PEELABLE_64EP,
        BURST_EVENTS_2X2_CYCLES_64EP,
        BURST_EVENTS_3D_HEX_4D_CORE_64EP,
    ),
    ("clean_steady", 8, 0, 0, 0),
]


@dataclass(frozen=True)
class AntiDiagGf2ArchSpec:
    name: str
    layout: str
    single_row_auth_bits: int
    two_row_auth_bits: int
    o1_dirty_update: int
    epoch_rekey_enabled: int
    replay_resistant: int
    peel_2d_ecc_enabled: int
    peel_3d_diag_ecc_enabled: int
    peel_4d_antidiag_gf2_enabled: int
    scrub_policy: str
    meta_rows_mult: int                  # 3 => row_p + row_tag_a + row_tag_b (or Poly1305 128b)
    meta_col_arrays: int                 # 1=col_p, 2=col_p+diag_p, 3=col_p+diag_p+anti_p
    dirty_read_words_per_mut: int
    dirty_write_words_per_mut: int
    hbm_dirty_read_sector_amp: float     # 32B HBM sector amplification on dirty reads
    hbm_dirty_write_sector_amp: float    # 32B HBM sector amplification on dirty writes
    rekey_meta_words_per_row_epoch: int  # 4 => 4 * N * 8 B metadata R/W per epoch
    recheck_rows_per_repaired_burst: int # M touched rows re-verified under 122-bit MAC
    extra_diag_arrays_dirty_rw: int      # 0=none, 1=diag_p, 2=diag_p+anti_p


ARCHITECTURES: List[AntiDiagGf2ArchSpec] = [
    AntiDiagGf2ArchSpec(
        name="poly1305_full_state_reauth",
        layout="row_major",
        single_row_auth_bits=128,
        two_row_auth_bits=256,
        o1_dirty_update=0,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_2d_ecc_enabled=0,
        peel_3d_diag_ecc_enabled=0,
        peel_4d_antidiag_gf2_enabled=0,
        scrub_policy="Adaptive_S8_S1",
        meta_rows_mult=3,  # row_p + 128-bit Poly1305 tag
        meta_col_arrays=1,  # col_p
        dirty_read_words_per_mut=K_LIVE,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=float(HBM_SECTOR_BYTES // WORD_BYTES),  # 4.00x
        rekey_meta_words_per_row_epoch=0,
        recheck_rows_per_repaired_burst=0,
        extra_diag_arrays_dirty_rw=0,
    ),
    AntiDiagGf2ArchSpec(
        name="v99_aosoa_single_ecc_rollback",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_2d_ecc_enabled=0,
        peel_3d_diag_ecc_enabled=0,
        peel_4d_antidiag_gf2_enabled=0,
        scrub_policy="Adaptive_S8_S1",
        meta_rows_mult=3,  # row_p + row_tag_a + row_tag_b
        meta_col_arrays=1,  # col_p
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=0,
        extra_diag_arrays_dirty_rw=0,
    ),
    AntiDiagGf2ArchSpec(
        name="v100_aosoa_2d_peel_adaptive_rollback",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_2d_ecc_enabled=1,
        peel_3d_diag_ecc_enabled=0,
        peel_4d_antidiag_gf2_enabled=0,
        scrub_policy="Adaptive_S8_S1",
        meta_rows_mult=3,
        meta_col_arrays=1,  # col_p
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
        extra_diag_arrays_dirty_rw=0,
    ),
    AntiDiagGf2ArchSpec(
        name="v101_aosoa_3d_diag_peel_adaptive_rollback",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_2d_ecc_enabled=1,
        peel_3d_diag_ecc_enabled=1,
        peel_4d_antidiag_gf2_enabled=0,
        scrub_policy="Adaptive_S8_S1",
        meta_rows_mult=3,
        meta_col_arrays=2,  # col_p + diag_p (+8,192 B vs v10.0)
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
        extra_diag_arrays_dirty_rw=1,  # diag_p
    ),
    AntiDiagGf2ArchSpec(
        name="v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_2d_ecc_enabled=1,
        peel_3d_diag_ecc_enabled=1,
        peel_4d_antidiag_gf2_enabled=1,
        scrub_policy="Adaptive_S8_S1",
        meta_rows_mult=3,
        meta_col_arrays=3,  # col_p + diag_p + anti_p (+8,192 B vs v10.1; 3,170,304 B at 1 GB)
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
        extra_diag_arrays_dirty_rw=2,  # diag_p + anti_p
    ),
]


def _repair_counts(
    spec: AntiDiagGf2ArchSpec, b_2d: int, b_2x2: int, b_4d_hex: int
) -> Tuple[int, int, int]:
    """Return (bursts_repaired_in_place, rollbacks_64ep, gf2_events_solved)."""
    total = b_2d + b_2x2 + b_4d_hex
    if spec.peel_4d_antidiag_gf2_enabled:
        repaired = total
        gf2_events = b_4d_hex
    elif spec.peel_3d_diag_ecc_enabled:
        repaired = b_2d + b_2x2
        gf2_events = 0
    elif spec.peel_2d_ecc_enabled:
        repaired = b_2d
        gf2_events = 0
    else:
        repaired = 0
        gf2_events = 0
    return repaired, total - repaired, gf2_events


def _compute_traffic(
    spec: AntiDiagGf2ArchSpec,
    n_rows: int,
    state_bytes: int,
    scrubs_64ep: int,
    b_2d: int,
    b_2x2: int,
    b_4d_hex: int,
) -> Dict[str, int]:
    repaired, rollbacks, gf2_events = _repair_counts(spec, b_2d, b_2x2, b_4d_hex)

    meta_bytes = (spec.meta_rows_mult * n_rows + spec.meta_col_arrays * K_LIVE) * WORD_BYTES
    extra_diag_meta_bytes = (spec.meta_col_arrays - 1) * DIAG_PARITY_BYTES
    total_dirty_muts = EPOCHS * DIRTY_PER_EPOCH * n_rows

    scrub_hbm_bytes = scrubs_64ep * state_bytes
    logical_dirty_read_bytes = total_dirty_muts * spec.dirty_read_words_per_mut * WORD_BYTES
    logical_dirty_write_bytes = total_dirty_muts * spec.dirty_write_words_per_mut * WORD_BYTES

    hbm_dirty_read_bytes = int(round(logical_dirty_read_bytes * spec.hbm_dirty_read_sector_amp))
    hbm_dirty_write_bytes = int(round(logical_dirty_write_bytes * spec.hbm_dirty_write_sector_amp))
    hbm_dirty_total_bytes = hbm_dirty_read_bytes + hbm_dirty_write_bytes

    rekey_meta_hbm_bytes_per_epoch = spec.rekey_meta_words_per_row_epoch * n_rows * WORD_BYTES
    rekey_meta_hbm_bytes_64ep = EPOCHS * rekey_meta_hbm_bytes_per_epoch

    rollback_hbm_bytes = rollbacks * ROLLBACK_TRAFFIC_MULT_PER_BURST * state_bytes
    repair_recheck_hbm_bytes = (
        repaired * spec.recheck_rows_per_repaired_burst * K_LIVE * WORD_BYTES
    )
    diag_antidiag_dirty_hbm_bytes = (
        spec.extra_diag_arrays_dirty_rw * EPOCHS * 2 * DIAG_PARITY_BYTES
    )
    gf2_solve_hbm_bytes = gf2_events * GF2_SOLVE_BYTES_PER_EVENT

    total_hbm_bytes = (
        scrub_hbm_bytes
        + hbm_dirty_total_bytes
        + rekey_meta_hbm_bytes_64ep
        + rollback_hbm_bytes
        + repair_recheck_hbm_bytes
        + diag_antidiag_dirty_hbm_bytes
        + gf2_solve_hbm_bytes
    )

    return {
        "repaired": repaired,
        "rollbacks": rollbacks,
        "gf2_events": gf2_events,
        "meta_bytes": meta_bytes,
        "extra_diag_meta_bytes": extra_diag_meta_bytes,
        "scrub_hbm_bytes": scrub_hbm_bytes,
        "hbm_dirty_read_bytes": hbm_dirty_read_bytes,
        "hbm_dirty_write_bytes": hbm_dirty_write_bytes,
        "hbm_dirty_total_bytes": hbm_dirty_total_bytes,
        "rekey_meta_hbm_bytes_64ep": rekey_meta_hbm_bytes_64ep,
        "rollback_hbm_bytes": rollback_hbm_bytes,
        "repair_recheck_hbm_bytes": repair_recheck_hbm_bytes,
        "diag_antidiag_dirty_hbm_bytes": diag_antidiag_dirty_hbm_bytes,
        "gf2_solve_hbm_bytes": gf2_solve_hbm_bytes,
        "total_hbm_bytes": total_hbm_bytes,
    }


def build_roofline_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    row_bytes = K_LIVE * WORD_BYTES

    by_name = {a.name: a for a in ARCHITECTURES}
    poly_spec = by_name["poly1305_full_state_reauth"]
    v99_spec = by_name["v99_aosoa_single_ecc_rollback"]
    v100_spec = by_name["v100_aosoa_2d_peel_adaptive_rollback"]
    v101_spec = by_name["v101_aosoa_3d_diag_peel_adaptive_rollback"]
    v102_spec = by_name["v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1"]

    for regime_name, scrubs_64ep, b_2d, b_2x2, b_4d_hex in REGIMES:
        total_bursts = b_2d + b_2x2 + b_4d_hex
        for gpu_name, hbm_tbps, hbm_gbps in GPUS:
            eff_bytes_per_us = (hbm_gbps * 1e9 * HBM_EFFICIENCY) / 1e6
            peak_bytes_per_us = (hbm_gbps * 1e9 * HBM_PEAK_EFFICIENCY) / 1e6

            for size_label, state_bytes in STATE_SIZES:
                assert state_bytes % row_bytes == 0, f"{size_label} not divisible by row_bytes"
                n_rows = state_bytes // row_bytes
                shape_name = f"{size_label}_{n_rows}x{K_LIVE}"

                poly_t = _compute_traffic(
                    poly_spec, n_rows, state_bytes, scrubs_64ep, b_2d, b_2x2, b_4d_hex
                )
                v99_t = _compute_traffic(
                    v99_spec, n_rows, state_bytes, scrubs_64ep, b_2d, b_2x2, b_4d_hex
                )
                v100_t = _compute_traffic(
                    v100_spec, n_rows, state_bytes, scrubs_64ep, b_2d, b_2x2, b_4d_hex
                )
                v101_t = _compute_traffic(
                    v101_spec, n_rows, state_bytes, scrubs_64ep, b_2d, b_2x2, b_4d_hex
                )
                v102_t = _compute_traffic(
                    v102_spec, n_rows, state_bytes, scrubs_64ep, b_2d, b_2x2, b_4d_hex
                )

                for spec in ARCHITECTURES:
                    t = _compute_traffic(
                        spec, n_rows, state_bytes, scrubs_64ep, b_2d, b_2x2, b_4d_hex
                    )

                    meta_pct = 100.0 * t["meta_bytes"] / float(state_bytes)
                    extra_diag_meta_pct_of_state = (
                        100.0 * t["extra_diag_meta_bytes"] / float(state_bytes)
                    )
                    delta_meta_vs_v101_bytes = t["meta_bytes"] - v101_t["meta_bytes"]
                    delta_meta_vs_v101_pct_of_state = (
                        100.0 * delta_meta_vs_v101_bytes / float(state_bytes)
                    )
                    total_hbm_s_mult = t["total_hbm_bytes"] / float(state_bytes)
                    repair_recheck_pct_of_total = (
                        100.0 * t["repair_recheck_hbm_bytes"] / float(t["total_hbm_bytes"])
                    )
                    diag_antidiag_dirty_pct_of_total = (
                        100.0
                        * t["diag_antidiag_dirty_hbm_bytes"]
                        / float(t["total_hbm_bytes"])
                    )
                    gf2_solve_pct_of_total = (
                        100.0 * t["gf2_solve_hbm_bytes"] / float(t["total_hbm_bytes"])
                    )

                    speedup_vs_poly1305 = poly_t["total_hbm_bytes"] / float(
                        t["total_hbm_bytes"]
                    )
                    speedup_vs_v99 = v99_t["total_hbm_bytes"] / float(t["total_hbm_bytes"])
                    speedup_vs_v100 = v100_t["total_hbm_bytes"] / float(
                        t["total_hbm_bytes"]
                    )
                    speedup_vs_v101 = v101_t["total_hbm_bytes"] / float(
                        t["total_hbm_bytes"]
                    )
                    hbm_ratio_vs_v102 = t["total_hbm_bytes"] / float(
                        v102_t["total_hbm_bytes"]
                    )

                    proj_scrub_us = t["scrub_hbm_bytes"] / eff_bytes_per_us
                    proj_dirty_us = t["hbm_dirty_total_bytes"] / eff_bytes_per_us
                    proj_rekey_us = t["rekey_meta_hbm_bytes_64ep"] / eff_bytes_per_us
                    proj_rollback_us = t["rollback_hbm_bytes"] / eff_bytes_per_us
                    proj_recheck_us = t["repair_recheck_hbm_bytes"] / eff_bytes_per_us
                    proj_diag_anti_us = (
                        t["diag_antidiag_dirty_hbm_bytes"] / eff_bytes_per_us
                    )
                    proj_gf2_us = t["gf2_solve_hbm_bytes"] / eff_bytes_per_us
                    proj_total_us_80 = t["total_hbm_bytes"] / eff_bytes_per_us
                    proj_total_us_100 = t["total_hbm_bytes"] / peak_bytes_per_us

                    rows.append(
                        {
                            "regime": regime_name,
                            "gpu_model_analytical": gpu_name,
                            "hbm_peak_tbps": hbm_tbps,
                            "hbm_peak_gbps": hbm_gbps,
                            "state_shape": shape_name,
                            "N_rows": n_rows,
                            "K_live": K_LIVE,
                            "state_bytes": state_bytes,
                            "epochs": EPOCHS,
                            "dirty_per_epoch": DIRTY_PER_EPOCH,
                            "burst_events_64ep": total_bursts,
                            "burst_events_2d_peelable": b_2d,
                            "burst_events_2x2_cycles": b_2x2,
                            "burst_events_3d_hex_4d_core": b_4d_hex,
                            "architecture": spec.name,
                            "layout": spec.layout,
                            "scrub_policy": spec.scrub_policy,
                            "single_row_auth_bits": spec.single_row_auth_bits,
                            "two_row_auth_bits": spec.two_row_auth_bits,
                            "o1_dirty_update": spec.o1_dirty_update,
                            "epoch_rekey_enabled": spec.epoch_rekey_enabled,
                            "replay_resistant": spec.replay_resistant,
                            "peel_2d_ecc_enabled": spec.peel_2d_ecc_enabled,
                            "peel_3d_diag_ecc_enabled": spec.peel_3d_diag_ecc_enabled,
                            "peel_4d_antidiag_gf2_enabled": spec.peel_4d_antidiag_gf2_enabled,
                            "scrubs_64ep": scrubs_64ep,
                            "bursts_repaired_in_place": t["repaired"],
                            "rollbacks_64ep": t["rollbacks"],
                            "gf2_events_solved": t["gf2_events"],
                            "ecc_meta_bytes": t["meta_bytes"],
                            "extra_diag_meta_bytes": t["extra_diag_meta_bytes"],
                            "delta_meta_vs_v101_bytes": delta_meta_vs_v101_bytes,
                            "meta_overhead_pct": round(meta_pct, 6),
                            "extra_diag_meta_pct_of_state": round(
                                extra_diag_meta_pct_of_state, 6
                            ),
                            "delta_meta_vs_v101_pct_of_state": round(
                                delta_meta_vs_v101_pct_of_state, 6
                            ),
                            "scrub_hbm_mb": round(
                                t["scrub_hbm_bytes"] / (1024.0 * 1024.0), 4
                            ),
                            "dirty_hbm_total_mb": round(
                                t["hbm_dirty_total_bytes"] / (1024.0 * 1024.0), 4
                            ),
                            "rekey_meta_hbm_mb_64ep": round(
                                t["rekey_meta_hbm_bytes_64ep"] / (1024.0 * 1024.0), 4
                            ),
                            "rollback_hbm_mb": round(
                                t["rollback_hbm_bytes"] / (1024.0 * 1024.0), 4
                            ),
                            "repair_recheck_hbm_mb": round(
                                t["repair_recheck_hbm_bytes"] / (1024.0 * 1024.0), 4
                            ),
                            "diag_antidiag_dirty_hbm_mb": round(
                                t["diag_antidiag_dirty_hbm_bytes"] / (1024.0 * 1024.0), 4
                            ),
                            "gf2_solve_hbm_mb": round(
                                t["gf2_solve_hbm_bytes"] / (1024.0 * 1024.0), 4
                            ),
                            "total_hbm_mb": round(
                                t["total_hbm_bytes"] / (1024.0 * 1024.0), 4
                            ),
                            "total_hbm_s_mult": round(total_hbm_s_mult, 6),
                            "repair_recheck_pct_of_total": round(
                                repair_recheck_pct_of_total, 6
                            ),
                            "diag_antidiag_dirty_pct_of_total": round(
                                diag_antidiag_dirty_pct_of_total, 6
                            ),
                            "gf2_solve_pct_of_total": round(gf2_solve_pct_of_total, 6),
                            "speedup_vs_poly1305_reauth": round(speedup_vs_poly1305, 4),
                            "speedup_vs_v99_rollback": round(speedup_vs_v99, 4),
                            "speedup_vs_v100_2d_peel_rollback": round(speedup_vs_v100, 4),
                            "speedup_vs_v101_3d_diag_rollback": round(speedup_vs_v101, 4),
                            "hbm_ratio_vs_v102_4d_gf2": round(hbm_ratio_vs_v102, 4),
                            "projected_scrub_us_80pct_hbm": round(proj_scrub_us, 4),
                            "projected_dirty_us_80pct_hbm": round(proj_dirty_us, 4),
                            "projected_rekey_us_80pct_hbm": round(proj_rekey_us, 4),
                            "projected_rollback_us_80pct_hbm": round(proj_rollback_us, 4),
                            "projected_recheck_us_80pct_hbm": round(proj_recheck_us, 4),
                            "projected_diag_antidiag_dirty_us_80pct_hbm": round(
                                proj_diag_anti_us, 4
                            ),
                            "projected_gf2_solve_us_80pct_hbm": round(proj_gf2_us, 4),
                            "projected_total_us_80pct_hbm": round(proj_total_us_80, 4),
                            "projected_total_us_100pct_peak": round(proj_total_us_100, 4),
                            "is_measured_gpu": IS_MEASURED_GPU,
                            "physical_gpu_ready": PHYSICAL_GPU_READY,
                        }
                    )
    return rows


def verify_identities(rows: List[Dict[str, object]]) -> None:
    expected_rows = len(REGIMES) * len(GPUS) * len(STATE_SIZES) * len(ARCHITECTURES)
    assert len(rows) == expected_rows == 60

    by_name = {a.name: a for a in ARCHITECTURES}

    for r in rows:
        assert r["is_measured_gpu"] == 0
        assert r["physical_gpu_ready"] == "false"

        state_bytes = int(r["state_bytes"])
        n_rows = int(r["N_rows"])
        assert state_bytes == n_rows * K_LIVE * WORD_BYTES

        regime = str(r["regime"])
        scrubs_64ep = int(r["scrubs_64ep"])
        b_2d = int(r["burst_events_2d_peelable"])
        b_2x2 = int(r["burst_events_2x2_cycles"])
        b_4d_hex = int(r["burst_events_3d_hex_4d_core"])
        arch = str(r["architecture"])
        spec = by_name[arch]
        t = _compute_traffic(spec, n_rows, state_bytes, scrubs_64ep, b_2d, b_2x2, b_4d_hex)

        # Exact byte-level additive decomposition
        assert (
            t["total_hbm_bytes"]
            == t["scrub_hbm_bytes"]
            + t["hbm_dirty_total_bytes"]
            + t["rekey_meta_hbm_bytes_64ep"]
            + t["rollback_hbm_bytes"]
            + t["repair_recheck_hbm_bytes"]
            + t["diag_antidiag_dirty_hbm_bytes"]
            + t["gf2_solve_hbm_bytes"]
        )

        # Verify exact byte-level formulas per regime and architecture
        if regime == "mixed_4d_burst":
            assert scrubs_64ep == 19
            if arch == "poly1305_full_state_reauth":
                assert t["repaired"] == 0 and t["rollbacks"] == 8
                assert t["hbm_dirty_read_bytes"] == 1024 * state_bytes
                assert t["hbm_dirty_write_bytes"] == 4 * state_bytes
                assert t["rollback_hbm_bytes"] == 16 * state_bytes
                assert t["total_hbm_bytes"] == 1063 * state_bytes
            elif arch == "v99_aosoa_single_ecc_rollback":
                assert t["repaired"] == 0 and t["rollbacks"] == 8
                assert t["rollback_hbm_bytes"] == 16 * state_bytes
                assert t["total_hbm_bytes"] * 4 == 149 * state_bytes  # 37.25 * S
            elif arch == "v100_aosoa_2d_peel_adaptive_rollback":
                assert t["repaired"] == 2 and t["rollbacks"] == 6
                assert t["rollback_hbm_bytes"] == 12 * state_bytes
                assert t["repair_recheck_hbm_bytes"] == 65536  # 0.0625 MB
                assert (t["total_hbm_bytes"] - 65536) * 4 == 133 * state_bytes  # 33.25 * S
            elif arch == "v101_aosoa_3d_diag_peel_adaptive_rollback":
                assert t["repaired"] == 5 and t["rollbacks"] == 3
                assert t["rollback_hbm_bytes"] == 6 * state_bytes
                assert t["repair_recheck_hbm_bytes"] == 163840  # 0.15625 MB
                assert t["diag_antidiag_dirty_hbm_bytes"] == 1048576  # 1.0 MB
                assert (
                    (t["total_hbm_bytes"] - 163840 - 1048576) * 4 == 109 * state_bytes
                )  # 27.25 * S
            elif arch == "v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1":
                assert t["repaired"] == 8 and t["rollbacks"] == 0 and t["gf2_events"] == 3
                assert t["rollback_hbm_bytes"] == 0
                assert t["repair_recheck_hbm_bytes"] == 262144  # 0.25 MB
                assert t["diag_antidiag_dirty_hbm_bytes"] == 2097152  # 2.0 MB
                assert t["gf2_solve_hbm_bytes"] == 98304  # 0.09375 MB
                assert (
                    (t["total_hbm_bytes"] - 262144 - 2097152 - 98304) * 4
                    == 85 * state_bytes
                )  # 21.25 * S
            else:
                raise AssertionError(f"Unexpected architecture: {arch}")
        elif regime == "clean_steady":
            assert scrubs_64ep == 8
            assert t["repaired"] == 0 and t["rollbacks"] == 0 and t["gf2_events"] == 0
            assert t["rollback_hbm_bytes"] == 0
            assert t["repair_recheck_hbm_bytes"] == 0
            assert t["gf2_solve_hbm_bytes"] == 0
            if arch == "poly1305_full_state_reauth":
                assert t["total_hbm_bytes"] == 1036 * state_bytes
            elif arch in ("v99_aosoa_single_ecc_rollback", "v100_aosoa_2d_peel_adaptive_rollback"):
                assert t["total_hbm_bytes"] * 4 == 41 * state_bytes  # 10.25 * S
            elif arch == "v101_aosoa_3d_diag_peel_adaptive_rollback":
                assert t["diag_antidiag_dirty_hbm_bytes"] == 1048576
                assert (t["total_hbm_bytes"] - 1048576) * 4 == 41 * state_bytes
            elif arch == "v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1":
                assert t["diag_antidiag_dirty_hbm_bytes"] == 2097152
                assert (t["total_hbm_bytes"] - 2097152) * 4 == 41 * state_bytes
            else:
                raise AssertionError(f"Unexpected architecture: {arch}")
        else:
            raise AssertionError(f"Unexpected regime: {regime}")

        # Verify latency consistency at 80% effective and 100% peak HBM bandwidth
        eff_bytes_per_us = (float(r["hbm_peak_gbps"]) * 1e9 * HBM_EFFICIENCY) / 1e6
        peak_bytes_per_us = (float(r["hbm_peak_gbps"]) * 1e9 * HBM_PEAK_EFFICIENCY) / 1e6
        assert abs(float(r["projected_total_us_80pct_hbm"]) - (t["total_hbm_bytes"] / eff_bytes_per_us)) < 1e-3
        assert abs(float(r["projected_total_us_100pct_peak"]) - (t["total_hbm_bytes"] / peak_bytes_per_us)) < 1e-3
        assert abs(float(r["projected_total_us_100pct_peak"]) / float(r["projected_total_us_80pct_hbm"]) - 0.80) < 1e-4

    # Verify strict monotonicity across architectures in Mixed 4D Burst Regime
    for gpu_name, _, _ in GPUS:
        for size_label, state_bytes in STATE_SIZES:
            n_rows = state_bytes // (K_LIVE * WORD_BYTES)
            shape_name = f"{size_label}_{n_rows}x{K_LIVE}"
            slice_rows = {
                str(r["architecture"]): r
                for r in rows
                if r["regime"] == "mixed_4d_burst"
                and r["gpu_model_analytical"] == gpu_name
                and r["state_shape"] == shape_name
            }
            assert (
                float(slice_rows["v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1"]["total_hbm_mb"])
                < float(slice_rows["v101_aosoa_3d_diag_peel_adaptive_rollback"]["total_hbm_mb"])
                < float(slice_rows["v100_aosoa_2d_peel_adaptive_rollback"]["total_hbm_mb"])
                < float(slice_rows["v99_aosoa_single_ecc_rollback"]["total_hbm_mb"])
                < float(slice_rows["poly1305_full_state_reauth"]["total_hbm_mb"])
            )

    # Verify exact 1 GB metadata and speedup identities
    row_1gb_h100 = {
        str(r["architecture"]): r
        for r in rows
        if r["regime"] == "mixed_4d_burst"
        and r["gpu_model_analytical"] == "H100_SXM5_analytical"
        and r["state_shape"] == "1GB_131072x1024"
    }
    v102_1gb = row_1gb_h100["v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1"]
    assert int(v102_1gb["ecc_meta_bytes"]) == (3 * 131072 + 3 * 1024) * 8 == 3170304
    assert int(v102_1gb["delta_meta_vs_v101_bytes"]) == 8192
    assert abs(float(v102_1gb["meta_overhead_pct"]) - (100.0 * 3170304 / (1024**3))) < 1e-6
    assert abs(float(v102_1gb["delta_meta_vs_v101_pct_of_state"]) - (100.0 * 8192 / (1024**3))) < 1e-6
    assert abs(float(v102_1gb["speedup_vs_v101_3d_diag_rollback"]) - (27.251129 / 21.252289)) < 1e-3
    assert abs(float(v102_1gb["speedup_vs_v100_2d_peel_rollback"]) - (33.250061 / 21.252289)) < 1e-3
    assert abs(float(v102_1gb["speedup_vs_v99_rollback"]) - (37.25 / 21.252289)) < 1e-3
    assert abs(float(v102_1gb["speedup_vs_poly1305_reauth"]) - (1063.0 / 21.252289)) < 5e-3


def write_csv(path: Path, rows: List[Dict[str, object]]) -> str:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    rows = build_roofline_rows()
    verify_identities(rows)
    csv_sha = write_csv(OUT_CSV, rows)
    py_sha = sha256_file(SELF_PY)
    cu_sha = sha256_file(CUDA_REF) if CUDA_REF.exists() else "MISSING"

    print(
        "=== v10.2 4D-AntiDiag + Bounded GF(2) ECC & Checkpoint-Rollback HBM Roofline "
        "(is_measured_gpu=0, physical_gpu_ready=false) ==="
    )
    print(
        f"Parameters: K_live={K_LIVE}, epochs={EPOCHS}, dirty={DIRTY_PER_EPOCH}, "
        f"mixed_bursts={BURST_EVENTS_TOTAL_64EP} "
        f"({BURST_EVENTS_2D_PEELABLE_64EP} 2D-peelable + {BURST_EVENTS_2X2_CYCLES_64EP} 2x2 cycles + "
        f"{BURST_EVENTS_3D_HEX_4D_CORE_64EP} 3D-hex/4D-2core), "
        f"M_recheck_rows={M_TOUCHED_ROWS_PER_BURST}, anti_p=+{DIAG_PARITY_BYTES} B, "
        f"gf2_solve_per_event={GF2_SOLVE_BYTES_PER_EVENT} B, HBM_eff={HBM_EFFICIENCY:.0%}"
    )

    for regime_name, _, _, _, _ in REGIMES:
        print(f"\n==================== REGIME: {regime_name} (1 GB = 131072x1024) ====================")
        for gpu_name, hbm_tbps, _ in GPUS:
            print(f"\n[{gpu_name} | {hbm_tbps:.2f} TB/s | 80% eff / 100% peak]")
            for r in rows:
                if (
                    r["regime"] == regime_name
                    and r["gpu_model_analytical"] == gpu_name
                    and r["state_shape"] == "1GB_131072x1024"
                ):
                    print(
                        f"  {str(r['architecture']):<43} | "
                        f"scr={int(r['scrubs_64ep']):>2} | rep={int(r['bursts_repaired_in_place']):>1} | "
                        f"rb={int(r['rollbacks_64ep']):>1} | "
                        f"meta={int(r['ecc_meta_bytes']):>7} B ({float(r['meta_overhead_pct']):.4f}%) | "
                        f"total={float(r['total_hbm_mb']):>10.2f} MB ({float(r['total_hbm_s_mult']):>9.4f}*S) | "
                        f"t80={float(r['projected_total_us_80pct_hbm']):>10.2f} us | "
                        f"t100={float(r['projected_total_us_100pct_peak']):>10.2f} us"
                    )

    sample = {
        str(r["architecture"]): r
        for r in rows
        if r["regime"] == "mixed_4d_burst"
        and r["gpu_model_analytical"] == "H100_SXM5_analytical"
        and r["state_shape"] == "1GB_131072x1024"
    }
    v102 = sample["v102_aosoa_4d_antidiag_gf2_adaptive_S8_S1"]
    print("\nKey Mixed 4D Burst Ratios at 1 GB (131072x1024, 8 bursts / 64 epochs):")
    print(f"  v102 4D-AntiDiag+GF(2) vs v101 3D-Diag Rollback : {float(v102['speedup_vs_v101_3d_diag_rollback']):.4f}x faster")
    print(f"  v102 4D-AntiDiag+GF(2) vs v100 2D-Peel Rollback : {float(v102['speedup_vs_v100_2d_peel_rollback']):.4f}x faster")
    print(f"  v102 4D-AntiDiag+GF(2) vs v99 Single-ECC        : {float(v102['speedup_vs_v99_rollback']):.4f}x faster")
    print(f"  v102 4D-AntiDiag+GF(2) vs Poly1305 Reauth       : {float(v102['speedup_vs_poly1305_reauth']):.4f}x faster")
    print(
        f"  Metadata at 1 GB                                : "
        f"{int(v102['ecc_meta_bytes'])} B ({float(v102['meta_overhead_pct']):.4f}% of 1 GB; "
        f"+{int(v102['delta_meta_vs_v101_bytes'])} B = +{float(v102['delta_meta_vs_v101_pct_of_state']):.6f}% vs v10.1)"
    )
    print(f"\nCSV rows written: {len(rows)} (excluding header)")
    print("\nSHA-256 Checksums:")
    print(f"  {CUDA_REF.name:<40} : {cu_sha}")
    print(f"  {SELF_PY.name:<40} : {py_sha}")
    print(f"  {OUT_CSV.name:<40} : {csv_sha}")


if __name__ == "__main__":
    main()
