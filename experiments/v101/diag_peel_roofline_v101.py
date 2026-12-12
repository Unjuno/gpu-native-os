"""
GPU-Native OS v10.1 (GNO-V101-AOSOA-3D-DIAGONAL-PEEL-AUTO-OMP-122BIT)
Analytical HBM3 / HBM3e 3D-Diagonal Peeling ECC & Checkpoint-Rollback Roofline Model.

IMPORTANT:
  is_measured_gpu = 0
  physical_gpu_ready = false
  All latency projections are analytical HBM bandwidth lower bounds (at 80%
  effective HBM utilization), NOT measured on physical GPU hardware.

Compares 4 architectures across 3 state sizes (4 MB = 512x1024,
64 MB = 8192x1024, 1 GB = 131072x1024; K_live = 1024, epochs = 64, dirty = 16)
under a Mixed 2x2 Cycle + Multi-Word Burst Regime (8 total burst events per
64 epochs = 4 2D-peelable multi-word bursts + 4 2x2 colliding cycles) for
H100 SXM5 (3.35 TB/s) and B200 (8.00 TB/s):
  1. v99_aosoa_single_ecc_rollback:
       32x32 Tiled-AoSoA + 122-bit Dual-F_{2^61-1}^2 Auth + O(N) Epoch Rekey +
       Adaptive_S8_S1 (19 scrubs), single-word SEC only -> 0 in-place burst
       repairs, 8 rollbacks (+16*S rollback HBM), 37.25*S total HBM.
  2. v100_aosoa_2d_peel_adaptive_rollback:
       2D Peeling + Row/Col Line-Burst ECC + Adaptive_S8_S1 (19 scrubs) ->
       repairs the 4 2D-peelable multi-word bursts in-place (0.125 MB MAC
       recheck), but stalls cleanly and triggers 4 rollbacks on the 4 2x2
       colliding cycles (+8*S rollback HBM), 29.25*S + 0.125 MB total HBM.
  3. v101_aosoa_3d_diag_peel_adaptive_S8_S1:
       3D-Diagonal Peeling ECC (GNO-3D-DIAG-PEEL-122BIT) + Adaptive_S8_S1
       (19 scrubs) -> adds ONE cyclic diagonal parity array diag_p[K_live]
       (+K_live * 8 B = +8 KB = +0.00076% of 1 GB), repairs all 8 events
       in-place (4 2D bursts + 4 2x2 colliding cycles; 0 rollbacks), pays
       0.25 MB MAC recheck + exact conservative diag_p dirty R/W traffic
       (1 read + 1 write of diag_p[K_live] per epoch = 64 * 2 * 8 KB = 1.0 MB
       across 64 epochs, zero undercounting), totaling 21.25*S + 1.25 MB
       (21.25*S + 0.25 MB recheck + 1.0 MB diag_p dirty R/W).
  4. Poly1305_row_mac_rollback_ref:
       Non-homomorphic 128-bit row MAC (O(K_live) full-row re-read per dirty
       mutation = 1028*S dirty HBM) + 19 scrubs + 8 rollbacks (+16*S rollback
       HBM), 1063.00*S total HBM.

Honest 3D Scope Boundary:
  6-word hexagonal 3D degree-2 cycles (non_peelable_3d_hexagonal_6word_cycle,
  where every active row, column, and cyclic diagonal has degree >= 2) stall
  cleanly, atomically revert tentative writes, and trigger checkpoint rollback
  with 0 silent corruption.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "diag-peel-roofline-v101.csv"
CUDA_REF = DIR / "gno_v101_cuda_3d_diag_peel.cu"
SELF_PY = Path(__file__).resolve()

K_LIVE = 1024
EPOCHS = 64
DIRTY_PER_EPOCH = 16
WORD_BYTES = 8
HBM_SECTOR_BYTES = 32
L2_LINE_BYTES = 128
HBM_EFFICIENCY = 0.80

BURST_EVENTS_2D_PEELABLE_64EP = 4
BURST_EVENTS_2X2_CYCLES_64EP = 4
BURST_EVENTS_TOTAL_64EP = BURST_EVENTS_2D_PEELABLE_64EP + BURST_EVENTS_2X2_CYCLES_64EP
M_TOUCHED_ROWS_PER_BURST = 4  # O(M*K_live) row MAC recheck per repaired burst event
ROLLBACK_TRAFFIC_MULT_PER_BURST = 2  # 1*S HBM read + 1*S HBM write per checkpoint reload
DIAG_PARITY_BYTES = K_LIVE * WORD_BYTES  # +8 KB (+8192 B)
DIAG_DIRTY_RW_BYTES_64EP = EPOCHS * 2 * DIAG_PARITY_BYTES  # 64 * 2 * 8 KB = 1,048,576 B (1.0 MB)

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


@dataclass(frozen=True)
class DiagPeelArchSpec:
    name: str
    layout: str
    single_row_auth_bits: int
    two_row_auth_bits: int
    o1_dirty_update: int
    epoch_rekey_enabled: int
    replay_resistant: int
    peel_2d_ecc_enabled: int
    peel_3d_diag_ecc_enabled: int
    scrub_policy: str
    scrubs_64ep: int
    burst_events_64ep: int
    bursts_repaired_in_place: int
    rollbacks_64ep: int
    meta_rows_mult: int                  # (meta_rows_mult * N + meta_col_arrays * K_live) * 8 B
    meta_col_arrays: int                 # 1 = col_p; 2 = col_p + diag_p
    dirty_read_words_per_mut: int
    dirty_write_words_per_mut: int
    hbm_dirty_read_sector_amp: float     # 32B HBM sector amplification on dirty reads
    hbm_dirty_write_sector_amp: float    # 32B HBM sector amplification on dirty writes
    rekey_meta_words_per_row_epoch: int  # 4 => 4 * N * 8 B metadata R/W per epoch
    recheck_rows_per_repaired_burst: int # M touched rows re-verified under 122-bit MAC
    diag_dirty_rw_epochs: int            # epochs paying conservative 2*K_live*8 B diag_p R/W


ARCHITECTURES: List[DiagPeelArchSpec] = [
    DiagPeelArchSpec(
        name="v99_aosoa_single_ecc_rollback",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_2d_ecc_enabled=0,
        peel_3d_diag_ecc_enabled=0,
        scrub_policy="Adaptive_S8_S1",
        scrubs_64ep=19,
        burst_events_64ep=BURST_EVENTS_TOTAL_64EP,
        bursts_repaired_in_place=0,
        rollbacks_64ep=BURST_EVENTS_TOTAL_64EP,
        meta_rows_mult=5,  # row_p + row_tag_a + row_tag_b + Kpad_a + Kpad_b
        meta_col_arrays=1,  # col_p
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=0,
        diag_dirty_rw_epochs=0,
    ),
    DiagPeelArchSpec(
        name="v100_aosoa_2d_peel_adaptive_rollback",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_2d_ecc_enabled=1,
        peel_3d_diag_ecc_enabled=0,
        scrub_policy="Adaptive_S8_S1",
        scrubs_64ep=19,
        burst_events_64ep=BURST_EVENTS_TOTAL_64EP,
        bursts_repaired_in_place=BURST_EVENTS_2D_PEELABLE_64EP,
        rollbacks_64ep=BURST_EVENTS_2X2_CYCLES_64EP,
        meta_rows_mult=5,
        meta_col_arrays=1,  # col_p (0.00% extra vs v9.9)
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
        diag_dirty_rw_epochs=0,
    ),
    DiagPeelArchSpec(
        name="v101_aosoa_3d_diag_peel_adaptive_S8_S1",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_2d_ecc_enabled=1,
        peel_3d_diag_ecc_enabled=1,
        scrub_policy="Adaptive_S8_S1",
        scrubs_64ep=19,
        burst_events_64ep=BURST_EVENTS_TOTAL_64EP,
        bursts_repaired_in_place=BURST_EVENTS_TOTAL_64EP,
        rollbacks_64ep=0,
        meta_rows_mult=5,
        meta_col_arrays=2,  # col_p + diag_p (+K_live * 8 B = +8 KB = +0.00076% of 1 GB)
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
        diag_dirty_rw_epochs=EPOCHS,
    ),
    DiagPeelArchSpec(
        name="Poly1305_row_mac_rollback_ref",
        layout="row_major",
        single_row_auth_bits=128,
        two_row_auth_bits=256,
        o1_dirty_update=0,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_2d_ecc_enabled=0,
        peel_3d_diag_ecc_enabled=0,
        scrub_policy="Adaptive_S8_S1",
        scrubs_64ep=19,
        burst_events_64ep=BURST_EVENTS_TOTAL_64EP,
        bursts_repaired_in_place=0,
        rollbacks_64ep=BURST_EVENTS_TOTAL_64EP,
        meta_rows_mult=3,  # row_p + 128-bit Poly1305 tag
        meta_col_arrays=1,  # col_p
        dirty_read_words_per_mut=K_LIVE,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=float(HBM_SECTOR_BYTES // WORD_BYTES),  # 4.00x
        rekey_meta_words_per_row_epoch=0,
        recheck_rows_per_repaired_burst=0,
        diag_dirty_rw_epochs=0,
    ),
]


def _compute_traffic(
    spec: DiagPeelArchSpec, n_rows: int, state_bytes: int
) -> Dict[str, int]:
    meta_bytes = (spec.meta_rows_mult * n_rows + spec.meta_col_arrays * K_LIVE) * WORD_BYTES
    diag_meta_bytes = (spec.meta_col_arrays - 1) * DIAG_PARITY_BYTES
    total_dirty_muts = EPOCHS * DIRTY_PER_EPOCH * n_rows

    scrub_hbm_bytes = spec.scrubs_64ep * state_bytes
    logical_dirty_read_bytes = total_dirty_muts * spec.dirty_read_words_per_mut * WORD_BYTES
    logical_dirty_write_bytes = total_dirty_muts * spec.dirty_write_words_per_mut * WORD_BYTES

    hbm_dirty_read_bytes = int(round(logical_dirty_read_bytes * spec.hbm_dirty_read_sector_amp))
    hbm_dirty_write_bytes = int(round(logical_dirty_write_bytes * spec.hbm_dirty_write_sector_amp))
    hbm_dirty_total_bytes = hbm_dirty_read_bytes + hbm_dirty_write_bytes

    rekey_meta_hbm_bytes_per_epoch = spec.rekey_meta_words_per_row_epoch * n_rows * WORD_BYTES
    rekey_meta_hbm_bytes_64ep = EPOCHS * rekey_meta_hbm_bytes_per_epoch

    rollback_hbm_bytes = (
        spec.rollbacks_64ep * ROLLBACK_TRAFFIC_MULT_PER_BURST * state_bytes
    )
    repair_recheck_hbm_bytes = (
        spec.bursts_repaired_in_place
        * spec.recheck_rows_per_repaired_burst
        * K_LIVE
        * WORD_BYTES
    )
    diag_dirty_hbm_bytes = spec.diag_dirty_rw_epochs * 2 * DIAG_PARITY_BYTES

    total_hbm_bytes = (
        scrub_hbm_bytes
        + hbm_dirty_total_bytes
        + rekey_meta_hbm_bytes_64ep
        + rollback_hbm_bytes
        + repair_recheck_hbm_bytes
        + diag_dirty_hbm_bytes
    )

    return {
        "meta_bytes": meta_bytes,
        "diag_meta_bytes": diag_meta_bytes,
        "scrub_hbm_bytes": scrub_hbm_bytes,
        "hbm_dirty_read_bytes": hbm_dirty_read_bytes,
        "hbm_dirty_write_bytes": hbm_dirty_write_bytes,
        "hbm_dirty_total_bytes": hbm_dirty_total_bytes,
        "rekey_meta_hbm_bytes_64ep": rekey_meta_hbm_bytes_64ep,
        "rollback_hbm_bytes": rollback_hbm_bytes,
        "repair_recheck_hbm_bytes": repair_recheck_hbm_bytes,
        "diag_dirty_hbm_bytes": diag_dirty_hbm_bytes,
        "total_hbm_bytes": total_hbm_bytes,
    }


def build_roofline_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    row_bytes = K_LIVE * WORD_BYTES

    v99_spec = next(a for a in ARCHITECTURES if a.name == "v99_aosoa_single_ecc_rollback")
    v100_spec = next(
        a for a in ARCHITECTURES if a.name == "v100_aosoa_2d_peel_adaptive_rollback"
    )
    v101_spec = next(
        a for a in ARCHITECTURES if a.name == "v101_aosoa_3d_diag_peel_adaptive_S8_S1"
    )
    poly_spec = next(
        a for a in ARCHITECTURES if a.name == "Poly1305_row_mac_rollback_ref"
    )

    for gpu_name, hbm_tbps, hbm_gbps in GPUS:
        eff_bytes_per_us = (hbm_gbps * 1e9 * HBM_EFFICIENCY) / 1e6

        for size_label, state_bytes in STATE_SIZES:
            assert state_bytes % row_bytes == 0, f"{size_label} not divisible by row_bytes"
            n_rows = state_bytes // row_bytes
            shape_name = f"{size_label}_{n_rows}x{K_LIVE}"

            v99_t = _compute_traffic(v99_spec, n_rows, state_bytes)
            v100_t = _compute_traffic(v100_spec, n_rows, state_bytes)
            v101_t = _compute_traffic(v101_spec, n_rows, state_bytes)
            poly_t = _compute_traffic(poly_spec, n_rows, state_bytes)

            for spec in ARCHITECTURES:
                t = _compute_traffic(spec, n_rows, state_bytes)

                meta_pct = 100.0 * t["meta_bytes"] / float(state_bytes)
                diag_meta_pct_of_state = (
                    100.0 * t["diag_meta_bytes"] / float(state_bytes)
                )
                extra_ecc_storage_pct_vs_v99 = (
                    100.0
                    * (t["meta_bytes"] - v99_t["meta_bytes"])
                    / float(v99_t["meta_bytes"])
                )
                total_hbm_s_mult = t["total_hbm_bytes"] / float(state_bytes)
                repair_recheck_pct_of_total = (
                    100.0 * t["repair_recheck_hbm_bytes"] / float(t["total_hbm_bytes"])
                )
                diag_dirty_pct_of_total = (
                    100.0 * t["diag_dirty_hbm_bytes"] / float(t["total_hbm_bytes"])
                )

                speedup_vs_v99 = v99_t["total_hbm_bytes"] / float(t["total_hbm_bytes"])
                speedup_vs_v100 = v100_t["total_hbm_bytes"] / float(
                    t["total_hbm_bytes"]
                )
                speedup_vs_poly1305 = poly_t["total_hbm_bytes"] / float(
                    t["total_hbm_bytes"]
                )
                hbm_ratio_vs_v101 = t["total_hbm_bytes"] / float(
                    v101_t["total_hbm_bytes"]
                )

                proj_scrub_us = t["scrub_hbm_bytes"] / eff_bytes_per_us
                proj_dirty_us = t["hbm_dirty_total_bytes"] / eff_bytes_per_us
                proj_rekey_us = t["rekey_meta_hbm_bytes_64ep"] / eff_bytes_per_us
                proj_rollback_us = t["rollback_hbm_bytes"] / eff_bytes_per_us
                proj_recheck_us = t["repair_recheck_hbm_bytes"] / eff_bytes_per_us
                proj_diag_dirty_us = t["diag_dirty_hbm_bytes"] / eff_bytes_per_us
                proj_total_us = t["total_hbm_bytes"] / eff_bytes_per_us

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
                        "burst_events_64ep": spec.burst_events_64ep,
                        "burst_events_2d_peelable": BURST_EVENTS_2D_PEELABLE_64EP,
                        "burst_events_2x2_cycles": BURST_EVENTS_2X2_CYCLES_64EP,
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
                        "scrubs_64ep": spec.scrubs_64ep,
                        "bursts_repaired_in_place": spec.bursts_repaired_in_place,
                        "rollbacks_64ep": spec.rollbacks_64ep,
                        "ecc_meta_bytes": t["meta_bytes"],
                        "diag_meta_bytes": t["diag_meta_bytes"],
                        "meta_overhead_pct": round(meta_pct, 6),
                        "diag_meta_pct_of_state": round(diag_meta_pct_of_state, 6),
                        "extra_ecc_storage_pct_vs_v99": round(
                            extra_ecc_storage_pct_vs_v99, 6
                        ),
                        "scrub_hbm_mb": round(t["scrub_hbm_bytes"] / (1024.0 * 1024.0), 4),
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
                        "diag_dirty_hbm_mb": round(
                            t["diag_dirty_hbm_bytes"] / (1024.0 * 1024.0), 4
                        ),
                        "total_hbm_mb": round(t["total_hbm_bytes"] / (1024.0 * 1024.0), 4),
                        "total_hbm_s_mult": round(total_hbm_s_mult, 6),
                        "repair_recheck_pct_of_total": round(
                            repair_recheck_pct_of_total, 6
                        ),
                        "diag_dirty_pct_of_total": round(diag_dirty_pct_of_total, 6),
                        "speedup_vs_v99_rollback": round(speedup_vs_v99, 4),
                        "speedup_vs_v100_2d_peel_rollback": round(speedup_vs_v100, 4),
                        "speedup_vs_poly1305_rollback": round(speedup_vs_poly1305, 4),
                        "hbm_ratio_vs_v101_3d_diag_peel": round(hbm_ratio_vs_v101, 4),
                        "projected_scrub_us_80pct_hbm": round(proj_scrub_us, 4),
                        "projected_dirty_us_80pct_hbm": round(proj_dirty_us, 4),
                        "projected_rekey_us_80pct_hbm": round(proj_rekey_us, 4),
                        "projected_rollback_us_80pct_hbm": round(proj_rollback_us, 4),
                        "projected_recheck_us_80pct_hbm": round(proj_recheck_us, 4),
                        "projected_diag_dirty_us_80pct_hbm": round(proj_diag_dirty_us, 4),
                        "projected_total_us_80pct_hbm": round(proj_total_us, 4),
                        "is_measured_gpu": IS_MEASURED_GPU,
                        "physical_gpu_ready": PHYSICAL_GPU_READY,
                    }
                )
    return rows


def verify_identities(rows: List[Dict[str, object]]) -> None:
    assert len(rows) == len(GPUS) * len(STATE_SIZES) * len(ARCHITECTURES) == 24

    for r in rows:
        assert r["is_measured_gpu"] == 0
        assert r["physical_gpu_ready"] == "false"

        state_bytes = int(r["state_bytes"])
        n_rows = int(r["N_rows"])
        assert state_bytes == n_rows * K_LIVE * WORD_BYTES

        arch = str(r["architecture"])
        spec = next(a for a in ARCHITECTURES if a.name == arch)
        t = _compute_traffic(spec, n_rows, state_bytes)

        # Exact byte-level additive decomposition
        assert (
            t["total_hbm_bytes"]
            == t["scrub_hbm_bytes"]
            + t["hbm_dirty_total_bytes"]
            + t["rekey_meta_hbm_bytes_64ep"]
            + t["rollback_hbm_bytes"]
            + t["repair_recheck_hbm_bytes"]
            + t["diag_dirty_hbm_bytes"]
        )

        # Exact byte-level identities per architecture under Mixed 2x2 Cycle + Multi-Word Burst Regime
        if arch == "v99_aosoa_single_ecc_rollback":
            assert t["diag_meta_bytes"] == 0
            assert t["scrub_hbm_bytes"] == 19 * state_bytes
            assert t["hbm_dirty_total_bytes"] == 2 * state_bytes
            assert t["rekey_meta_hbm_bytes_64ep"] == state_bytes // 4
            assert t["rollback_hbm_bytes"] == 16 * state_bytes
            assert t["repair_recheck_hbm_bytes"] == 0
            assert t["diag_dirty_hbm_bytes"] == 0
            assert t["total_hbm_bytes"] * 4 == 149 * state_bytes  # 37.25 * S
            assert float(r["extra_ecc_storage_pct_vs_v99"]) == 0.0
        elif arch == "v100_aosoa_2d_peel_adaptive_rollback":
            assert t["diag_meta_bytes"] == 0
            assert t["scrub_hbm_bytes"] == 19 * state_bytes
            assert t["hbm_dirty_total_bytes"] == 2 * state_bytes
            assert t["rekey_meta_hbm_bytes_64ep"] == state_bytes // 4
            assert t["rollback_hbm_bytes"] == 8 * state_bytes
            assert t["repair_recheck_hbm_bytes"] == 4 * M_TOUCHED_ROWS_PER_BURST * K_LIVE * WORD_BYTES
            assert t["repair_recheck_hbm_bytes"] == 131072  # 0.125 MB
            assert t["diag_dirty_hbm_bytes"] == 0
            assert (t["total_hbm_bytes"] - 131072) * 4 == 117 * state_bytes  # 29.25 * S + 0.125 MB
            assert float(r["extra_ecc_storage_pct_vs_v99"]) == 0.0
        elif arch == "v101_aosoa_3d_diag_peel_adaptive_S8_S1":
            assert t["diag_meta_bytes"] == K_LIVE * WORD_BYTES == 8192  # +8 KB
            assert t["scrub_hbm_bytes"] == 19 * state_bytes
            assert t["hbm_dirty_total_bytes"] == 2 * state_bytes
            assert t["rekey_meta_hbm_bytes_64ep"] == state_bytes // 4
            assert t["rollback_hbm_bytes"] == 0
            assert t["repair_recheck_hbm_bytes"] == 8 * M_TOUCHED_ROWS_PER_BURST * K_LIVE * WORD_BYTES
            assert t["repair_recheck_hbm_bytes"] == 262144  # 0.25 MB
            assert t["diag_dirty_hbm_bytes"] == EPOCHS * 2 * K_LIVE * WORD_BYTES == 1048576  # 1.0 MB
            assert (
                (t["total_hbm_bytes"] - 262144 - 1048576) * 4 == 85 * state_bytes
            )  # 21.25 * S + 0.25 MB + 1.0 MB
        elif arch == "Poly1305_row_mac_rollback_ref":
            assert t["diag_meta_bytes"] == 0
            assert t["scrub_hbm_bytes"] == 19 * state_bytes
            assert t["hbm_dirty_read_bytes"] == 1024 * state_bytes
            assert t["hbm_dirty_write_bytes"] == 4 * state_bytes
            assert t["hbm_dirty_total_bytes"] == 1028 * state_bytes
            assert t["rekey_meta_hbm_bytes_64ep"] == 0
            assert t["rollback_hbm_bytes"] == 16 * state_bytes
            assert t["repair_recheck_hbm_bytes"] == 0
            assert t["diag_dirty_hbm_bytes"] == 0
            assert t["total_hbm_bytes"] == 1063 * state_bytes
        else:
            raise AssertionError(f"Unexpected architecture: {arch}")

        # Verify latency consistency at 80% effective HBM bandwidth
        eff_bytes_per_us = (float(r["hbm_peak_gbps"]) * 1e9 * HBM_EFFICIENCY) / 1e6
        expected_us = t["total_hbm_bytes"] / eff_bytes_per_us
        assert abs(float(r["projected_total_us_80pct_hbm"]) - expected_us) < 1e-3

    # Verify asymptotic speedups & diagonal metadata overhead at 1 GB state size
    row_1gb_h100 = {
        str(r["architecture"]): r
        for r in rows
        if r["gpu_model_analytical"] == "H100_SXM5_analytical"
        and r["state_shape"] == "1GB_131072x1024"
    }
    v101_1gb = row_1gb_h100["v101_aosoa_3d_diag_peel_adaptive_S8_S1"]
    assert abs(float(v101_1gb["diag_meta_pct_of_state"]) - (100.0 * 8192 / (1024**3))) < 1e-6
    assert abs(float(v101_1gb["speedup_vs_v99_rollback"]) - (37.25 / 21.25)) < 1e-3
    assert abs(float(v101_1gb["speedup_vs_v100_2d_peel_rollback"]) - (29.25 / 21.25)) < 1e-3
    assert abs(float(v101_1gb["speedup_vs_poly1305_rollback"]) - (1063.0 / 21.25)) < 5e-3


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
        "=== v10.1 3D-Diagonal Peeling ECC & Checkpoint-Rollback HBM Roofline "
        "(is_measured_gpu=0, physical_gpu_ready=false) ==="
    )
    print(
        f"Parameters: K_live={K_LIVE}, epochs={EPOCHS}, dirty={DIRTY_PER_EPOCH}, "
        f"burst_events={BURST_EVENTS_TOTAL_64EP} "
        f"({BURST_EVENTS_2D_PEELABLE_64EP} 2D-peelable + {BURST_EVENTS_2X2_CYCLES_64EP} 2x2 cycles), "
        f"M_recheck_rows={M_TOUCHED_ROWS_PER_BURST}, diag_p={DIAG_PARITY_BYTES} B, "
        f"diag_dirty_rw_64ep={DIAG_DIRTY_RW_BYTES_64EP} B, HBM_eff={HBM_EFFICIENCY:.0%}"
    )

    for gpu_name, hbm_tbps, _ in GPUS:
        print(f"\n[{gpu_name} | {hbm_tbps:.2f} TB/s | 80% eff HBM]")
        for r in rows:
            if r["gpu_model_analytical"] == gpu_name:
                print(
                    f"  {str(r['state_shape']):<16} | {str(r['architecture']):<39} | "
                    f"scrubs={int(r['scrubs_64ep']):>2} | rep={int(r['bursts_repaired_in_place']):>1} | "
                    f"rb={int(r['rollbacks_64ep']):>1} | "
                    f"diag_meta={int(r['diag_meta_bytes']):>4} B | "
                    f"rb_HBM={float(r['rollback_hbm_mb']):>9.2f} MB | "
                    f"total={float(r['total_hbm_mb']):>10.2f} MB ({float(r['total_hbm_s_mult']):>8.4f}*S) | "
                    f"t_tot={float(r['projected_total_us_80pct_hbm']):>11.2f} us"
                )

    sample = {
        str(r["architecture"]): r
        for r in rows
        if r["gpu_model_analytical"] == "H100_SXM5_analytical"
        and r["state_shape"] == "1GB_131072x1024"
    }
    v101 = sample["v101_aosoa_3d_diag_peel_adaptive_S8_S1"]
    print("\nKey Mixed 2x2 Cycle + Multi-Word Burst Ratios at 1 GB (131072x1024, 8 bursts / 64 epochs):")
    print(
        f"  v101 3D-Diag Peel vs v99 Single-ECC Rollback       : "
        f"{float(v101['speedup_vs_v99_rollback']):.4f}x faster "
        f"(37.25*S -> 21.2512*S; eliminates +16*S rollback traffic)"
    )
    print(
        f"  v101 3D-Diag Peel vs v100 2D-Peel Adaptive Rollback: "
        f"{float(v101['speedup_vs_v100_2d_peel_rollback']):.4f}x faster "
        f"(29.2501*S -> 21.2512*S; eliminates +8*S 2x2-cycle rollback traffic)"
    )
    print(
        f"  v101 3D-Diag Peel vs Poly1305 Rollback Ref         : "
        f"{float(v101['speedup_vs_poly1305_rollback']):.4f}x faster "
        f"(1063.00*S -> 21.2512*S)"
    )
    print(
        f"  Diagonal metadata overhead at 1 GB                 : "
        f"+{int(v101['diag_meta_bytes'])} B (+{float(v101['diag_meta_pct_of_state']):.6f}% of 1 GB state; "
        f"+{float(v101['extra_ecc_storage_pct_vs_v99']):.6f}% vs v9.9 metadata)"
    )
    print(
        f"  MAC recheck + diag_p dirty R/W at 1 GB             : "
        f"{float(v101['repair_recheck_hbm_mb']):.4f} MB ({float(v101['repair_recheck_pct_of_total']):.6f}%) + "
        f"{float(v101['diag_dirty_hbm_mb']):.4f} MB ({float(v101['diag_dirty_pct_of_total']):.6f}%)"
    )
    print(
        "\nHonest 3D Scope Boundary: 6-word hexagonal 3D degree-2 cycles "
        "(non_peelable_3d_hexagonal_6word_cycle) stall cleanly, atomically revert "
        "tentative writes, and fall back to checkpoint rollback with 0 silent corruption."
    )
    print("\nSHA-256 Checksums:")
    print(f"  {CUDA_REF.name:<36} : {cu_sha}")
    print(f"  {SELF_PY.name:<36} : {py_sha}")
    print(f"  {OUT_CSV.name:<36} : {csv_sha}")


if __name__ == "__main__":
    main()
