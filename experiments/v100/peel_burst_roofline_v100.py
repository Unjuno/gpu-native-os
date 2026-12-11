"""
GPU-Native OS v10.0 (GNO-V10-AOSOA-MULTIWORD-BURST-ECC-OMP-122BIT)
Analytical HBM3 / HBM3e Peeling ECC & Checkpoint-Rollback Roofline Model.

IMPORTANT:
  is_measured_gpu = 0
  physical_gpu_ready = false
  All latency projections are analytical HBM bandwidth lower bounds (at 80%
  effective HBM utilization), NOT measured on physical GPU hardware.

Compares 4 architectures across 3 state sizes (4 MB = 512x1024,
64 MB = 8192x1024, 1 GB = 131072x1024; K_live = 1024, epochs = 64, dirty = 16)
under a Multi-Word Burst Fault Regime (8 multi-word burst events per 64 epochs,
e.g., 4-word scattered / 8-word HBM cache-line bursts) for H100 SXM5 (3.35 TB/s)
and B200 (8.00 TB/s):
  1. v99_aosoa_single_ecc_rollback:
       32x32 Tiled-AoSoA + 122-bit Dual-F_{2^61-1}^2 Auth + O(N) Epoch Rekey +
       Adaptive_S8_S1 (19 scrubs), but single-word SEC only -> cannot repair
       multi-word bursts in-place. Each of the 8 burst events triggers a full
       state checkpoint reload (1*S HBM read + 1*S HBM write = 2*S per burst ->
       +16*S rollback HBM traffic; 37.25*S total).
  2. v100_aosoa_peel_burst_static_s1:
       Zero-Extra-Storage Peeling + Row/Col Line-Burst ECC repairs all 8
       multi-word bursts in-place (0 rollbacks, 0.00% extra ECC storage vs v9.9,
       negligible O(M*K_live) row MAC recheck), but pays 64*S static s1 scrub
       traffic (66.25*S + 0.25 MB total).
  3. v100_aosoa_peel_burst_adaptive_S8_S1:
       Zero-Extra-Storage Peeling + Row/Col Line-Burst ECC + Adaptive_S8_S1
       repairs all 8 multi-word bursts in-place (0 rollbacks, 0.00% extra ECC
       storage vs v9.9) with only 19 adaptive scrubs (19*S scrub + 2*S coalesced
       dirty + 0.25*S rekey + negligible O(M*K_live) row MAC recheck = 21.25*S
       + 0.25 MB total).
  4. Poly1305_row_mac_rollback_ref:
       Non-homomorphic 128-bit row MAC (O(K_live) full-row re-read per dirty
       mutation = 1028*S dirty HBM) + full checkpoint rollback on all 8
       multi-word bursts (+16*S rollback HBM; 1063.00*S total).

Honest Scope Boundary:
  Non-peelable 2x2 colliding rectangles (4-cycles where iterative peeling cannot
  uniquely resolve the cycle) stall cleanly, atomically revert tentative writes,
  and still fall back to checkpoint rollback with 0 silent corruption.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "peel-burst-roofline-v100.csv"
CUDA_REF = DIR / "gno_v100_cuda_peel_burst.cu"
SELF_PY = Path(__file__).resolve()

K_LIVE = 1024
EPOCHS = 64
DIRTY_PER_EPOCH = 16
WORD_BYTES = 8
HBM_SECTOR_BYTES = 32
L2_LINE_BYTES = 128
HBM_EFFICIENCY = 0.80

BURST_EVENTS_64EP = 8
M_TOUCHED_ROWS_PER_BURST = 4  # O(M*K_live) row MAC recheck (e.g., 4-word scattered burst)
ROLLBACK_TRAFFIC_MULT_PER_BURST = 2  # 1*S HBM read + 1*S HBM write per checkpoint reload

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
class BurstArchSpec:
    name: str
    layout: str
    single_row_auth_bits: int
    two_row_auth_bits: int
    o1_dirty_update: int
    epoch_rekey_enabled: int
    replay_resistant: int
    peel_burst_ecc_enabled: int
    scrub_policy: str
    scrubs_64ep: int
    burst_events_64ep: int
    bursts_repaired_in_place: int
    rollbacks_64ep: int
    meta_rows_mult: int                  # (meta_rows_mult * N + K_live) * 8 B
    dirty_read_words_per_mut: int
    dirty_write_words_per_mut: int
    hbm_dirty_read_sector_amp: float     # 32B HBM sector amplification on dirty reads
    hbm_dirty_write_sector_amp: float    # 32B HBM sector amplification on dirty writes
    rekey_meta_words_per_row_epoch: int  # 4 => 4 * N * 8 B metadata R/W per epoch
    recheck_rows_per_repaired_burst: int # M touched rows re-verified under 122-bit MAC


ARCHITECTURES: List[BurstArchSpec] = [
    BurstArchSpec(
        name="v99_aosoa_single_ecc_rollback",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_burst_ecc_enabled=0,
        scrub_policy="Adaptive_S8_S1",
        scrubs_64ep=19,
        burst_events_64ep=BURST_EVENTS_64EP,
        bursts_repaired_in_place=0,
        rollbacks_64ep=BURST_EVENTS_64EP,
        meta_rows_mult=5,  # row_p + row_tag_a + row_tag_b + Kpad_a + Kpad_b + col_p
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=0,
    ),
    BurstArchSpec(
        name="v100_aosoa_peel_burst_static_s1",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_burst_ecc_enabled=1,
        scrub_policy="Static_S1",
        scrubs_64ep=EPOCHS,
        burst_events_64ep=BURST_EVENTS_64EP,
        bursts_repaired_in_place=BURST_EVENTS_64EP,
        rollbacks_64ep=0,
        meta_rows_mult=5,  # 0.00% extra ECC storage vs v9.9
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
    ),
    BurstArchSpec(
        name="v100_aosoa_peel_burst_adaptive_S8_S1",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_burst_ecc_enabled=1,
        scrub_policy="Adaptive_S8_S1",
        scrubs_64ep=19,
        burst_events_64ep=BURST_EVENTS_64EP,
        bursts_repaired_in_place=BURST_EVENTS_64EP,
        rollbacks_64ep=0,
        meta_rows_mult=5,  # 0.00% extra ECC storage vs v9.9
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=1.0,
        rekey_meta_words_per_row_epoch=4,
        recheck_rows_per_repaired_burst=M_TOUCHED_ROWS_PER_BURST,
    ),
    BurstArchSpec(
        name="Poly1305_row_mac_rollback_ref",
        layout="row_major",
        single_row_auth_bits=128,
        two_row_auth_bits=256,
        o1_dirty_update=0,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        peel_burst_ecc_enabled=0,
        scrub_policy="Adaptive_S8_S1",
        scrubs_64ep=19,
        burst_events_64ep=BURST_EVENTS_64EP,
        bursts_repaired_in_place=0,
        rollbacks_64ep=BURST_EVENTS_64EP,
        meta_rows_mult=3,  # row_p + 128-bit Poly1305 tag + col_p
        dirty_read_words_per_mut=K_LIVE,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,
        hbm_dirty_write_sector_amp=float(HBM_SECTOR_BYTES // WORD_BYTES),  # 4.00x
        rekey_meta_words_per_row_epoch=0,
        recheck_rows_per_repaired_burst=0,
    ),
]


def _compute_traffic(
    spec: BurstArchSpec, n_rows: int, state_bytes: int
) -> Dict[str, int]:
    meta_bytes = (spec.meta_rows_mult * n_rows + K_LIVE) * WORD_BYTES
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

    total_hbm_bytes = (
        scrub_hbm_bytes
        + hbm_dirty_total_bytes
        + rekey_meta_hbm_bytes_64ep
        + rollback_hbm_bytes
        + repair_recheck_hbm_bytes
    )

    return {
        "meta_bytes": meta_bytes,
        "scrub_hbm_bytes": scrub_hbm_bytes,
        "hbm_dirty_read_bytes": hbm_dirty_read_bytes,
        "hbm_dirty_write_bytes": hbm_dirty_write_bytes,
        "hbm_dirty_total_bytes": hbm_dirty_total_bytes,
        "rekey_meta_hbm_bytes_64ep": rekey_meta_hbm_bytes_64ep,
        "rollback_hbm_bytes": rollback_hbm_bytes,
        "repair_recheck_hbm_bytes": repair_recheck_hbm_bytes,
        "total_hbm_bytes": total_hbm_bytes,
    }


def build_roofline_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    row_bytes = K_LIVE * WORD_BYTES

    v99_spec = next(a for a in ARCHITECTURES if a.name == "v99_aosoa_single_ecc_rollback")
    static_s1_spec = next(
        a for a in ARCHITECTURES if a.name == "v100_aosoa_peel_burst_static_s1"
    )
    adaptive_spec = next(
        a for a in ARCHITECTURES if a.name == "v100_aosoa_peel_burst_adaptive_S8_S1"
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
            s1_t = _compute_traffic(static_s1_spec, n_rows, state_bytes)
            adap_t = _compute_traffic(adaptive_spec, n_rows, state_bytes)
            poly_t = _compute_traffic(poly_spec, n_rows, state_bytes)

            for spec in ARCHITECTURES:
                t = _compute_traffic(spec, n_rows, state_bytes)

                meta_pct = 100.0 * t["meta_bytes"] / float(state_bytes)
                extra_ecc_storage_pct_vs_v99 = (
                    100.0
                    * (t["meta_bytes"] - v99_t["meta_bytes"])
                    / float(v99_t["meta_bytes"])
                )
                total_hbm_s_mult = t["total_hbm_bytes"] / float(state_bytes)
                repair_recheck_pct_of_total = (
                    100.0 * t["repair_recheck_hbm_bytes"] / float(t["total_hbm_bytes"])
                )

                speedup_vs_v99 = v99_t["total_hbm_bytes"] / float(t["total_hbm_bytes"])
                speedup_vs_static_s1 = s1_t["total_hbm_bytes"] / float(
                    t["total_hbm_bytes"]
                )
                speedup_vs_poly1305 = poly_t["total_hbm_bytes"] / float(
                    t["total_hbm_bytes"]
                )
                hbm_ratio_vs_v100_adaptive = t["total_hbm_bytes"] / float(
                    adap_t["total_hbm_bytes"]
                )

                proj_scrub_us = t["scrub_hbm_bytes"] / eff_bytes_per_us
                proj_dirty_us = t["hbm_dirty_total_bytes"] / eff_bytes_per_us
                proj_rekey_us = t["rekey_meta_hbm_bytes_64ep"] / eff_bytes_per_us
                proj_rollback_us = t["rollback_hbm_bytes"] / eff_bytes_per_us
                proj_recheck_us = t["repair_recheck_hbm_bytes"] / eff_bytes_per_us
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
                        "architecture": spec.name,
                        "layout": spec.layout,
                        "scrub_policy": spec.scrub_policy,
                        "single_row_auth_bits": spec.single_row_auth_bits,
                        "two_row_auth_bits": spec.two_row_auth_bits,
                        "o1_dirty_update": spec.o1_dirty_update,
                        "epoch_rekey_enabled": spec.epoch_rekey_enabled,
                        "replay_resistant": spec.replay_resistant,
                        "peel_burst_ecc_enabled": spec.peel_burst_ecc_enabled,
                        "scrubs_64ep": spec.scrubs_64ep,
                        "bursts_repaired_in_place": spec.bursts_repaired_in_place,
                        "rollbacks_64ep": spec.rollbacks_64ep,
                        "ecc_meta_bytes": t["meta_bytes"],
                        "meta_overhead_pct": round(meta_pct, 4),
                        "extra_ecc_storage_pct_vs_v99": round(
                            extra_ecc_storage_pct_vs_v99, 4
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
                        "total_hbm_mb": round(t["total_hbm_bytes"] / (1024.0 * 1024.0), 4),
                        "total_hbm_s_mult": round(total_hbm_s_mult, 6),
                        "repair_recheck_pct_of_total": round(
                            repair_recheck_pct_of_total, 6
                        ),
                        "speedup_vs_v99_rollback": round(speedup_vs_v99, 4),
                        "speedup_vs_v100_static_s1": round(speedup_vs_static_s1, 4),
                        "speedup_vs_poly1305_rollback": round(speedup_vs_poly1305, 4),
                        "hbm_ratio_vs_v100_adaptive": round(
                            hbm_ratio_vs_v100_adaptive, 4
                        ),
                        "projected_scrub_us_80pct_hbm": round(proj_scrub_us, 4),
                        "projected_dirty_us_80pct_hbm": round(proj_dirty_us, 4),
                        "projected_rekey_us_80pct_hbm": round(proj_rekey_us, 4),
                        "projected_rollback_us_80pct_hbm": round(proj_rollback_us, 4),
                        "projected_recheck_us_80pct_hbm": round(proj_recheck_us, 4),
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
        )

        # Verify exact burst-regime identities per architecture
        if arch == "v99_aosoa_single_ecc_rollback":
            assert t["scrub_hbm_bytes"] == 19 * state_bytes
            assert t["hbm_dirty_total_bytes"] == 2 * state_bytes
            assert t["rekey_meta_hbm_bytes_64ep"] == state_bytes // 4
            assert t["rollback_hbm_bytes"] == 16 * state_bytes
            assert t["repair_recheck_hbm_bytes"] == 0
            assert t["total_hbm_bytes"] * 4 == 149 * state_bytes  # 37.25 * S
            assert float(r["extra_ecc_storage_pct_vs_v99"]) == 0.0
        elif arch == "v100_aosoa_peel_burst_static_s1":
            assert t["scrub_hbm_bytes"] == 64 * state_bytes
            assert t["hbm_dirty_total_bytes"] == 2 * state_bytes
            assert t["rekey_meta_hbm_bytes_64ep"] == state_bytes // 4
            assert t["rollback_hbm_bytes"] == 0
            assert t["repair_recheck_hbm_bytes"] == 8 * M_TOUCHED_ROWS_PER_BURST * K_LIVE * WORD_BYTES
            assert t["repair_recheck_hbm_bytes"] == 262144  # 0.25 MB constant O(M*K_live)
            assert (t["total_hbm_bytes"] - 262144) * 4 == 265 * state_bytes  # 66.25 * S
            assert float(r["extra_ecc_storage_pct_vs_v99"]) == 0.0
        elif arch == "v100_aosoa_peel_burst_adaptive_S8_S1":
            assert t["scrub_hbm_bytes"] == 19 * state_bytes
            assert t["hbm_dirty_total_bytes"] == 2 * state_bytes
            assert t["rekey_meta_hbm_bytes_64ep"] == state_bytes // 4
            assert t["rollback_hbm_bytes"] == 0
            assert t["repair_recheck_hbm_bytes"] == 262144  # 0.25 MB constant O(M*K_live)
            assert (t["total_hbm_bytes"] - 262144) * 4 == 85 * state_bytes  # 21.25 * S
            assert float(r["extra_ecc_storage_pct_vs_v99"]) == 0.0
        elif arch == "Poly1305_row_mac_rollback_ref":
            assert t["scrub_hbm_bytes"] == 19 * state_bytes
            assert t["hbm_dirty_read_bytes"] == 1024 * state_bytes
            assert t["hbm_dirty_write_bytes"] == 4 * state_bytes
            assert t["hbm_dirty_total_bytes"] == 1028 * state_bytes
            assert t["rekey_meta_hbm_bytes_64ep"] == 0
            assert t["rollback_hbm_bytes"] == 16 * state_bytes
            assert t["repair_recheck_hbm_bytes"] == 0
            assert t["total_hbm_bytes"] == 1063 * state_bytes
        else:
            raise AssertionError(f"Unexpected architecture: {arch}")

        # Verify latency consistency at 80% effective HBM bandwidth
        eff_bytes_per_us = (float(r["hbm_peak_gbps"]) * 1e9 * HBM_EFFICIENCY) / 1e6
        expected_us = t["total_hbm_bytes"] / eff_bytes_per_us
        assert abs(float(r["projected_total_us_80pct_hbm"]) - expected_us) < 1e-3

    # Verify asymptotic speedups at 1 GB state size
    row_1gb_h100 = {
        str(r["architecture"]): r
        for r in rows
        if r["gpu_model_analytical"] == "H100_SXM5_analytical"
        and r["state_shape"] == "1GB_131072x1024"
    }
    adap_1gb = row_1gb_h100["v100_aosoa_peel_burst_adaptive_S8_S1"]
    assert abs(float(adap_1gb["speedup_vs_v99_rollback"]) - (37.25 / 21.25)) < 1e-3
    assert abs(float(adap_1gb["speedup_vs_v100_static_s1"]) - (66.25 / 21.25)) < 1e-3
    assert abs(float(adap_1gb["speedup_vs_poly1305_rollback"]) - (1063.0 / 21.25)) < 2e-2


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
        "=== v10.0 Peeling ECC & Checkpoint-Rollback HBM Roofline "
        "(is_measured_gpu=0, physical_gpu_ready=false) ==="
    )
    print(
        f"Parameters: K_live={K_LIVE}, epochs={EPOCHS}, dirty={DIRTY_PER_EPOCH}, "
        f"burst_events={BURST_EVENTS_64EP}, M_recheck_rows={M_TOUCHED_ROWS_PER_BURST}, "
        f"HBM_eff={HBM_EFFICIENCY:.0%}"
    )

    for gpu_name, hbm_tbps, _ in GPUS:
        print(f"\n[{gpu_name} | {hbm_tbps:.2f} TB/s | 80% eff HBM]")
        for r in rows:
            if r["gpu_model_analytical"] == gpu_name:
                print(
                    f"  {str(r['state_shape']):<16} | {str(r['architecture']):<37} | "
                    f"scrubs={int(r['scrubs_64ep']):>2} | rb={int(r['rollbacks_64ep']):>1} | "
                    f"extra_ECC={float(r['extra_ecc_storage_pct_vs_v99']):>5.2f}% | "
                    f"rb_HBM={float(r['rollback_hbm_mb']):>9.2f} MB | "
                    f"total={float(r['total_hbm_mb']):>10.2f} MB ({float(r['total_hbm_s_mult']):>7.2f}*S) | "
                    f"t_tot={float(r['projected_total_us_80pct_hbm']):>11.2f} us"
                )

    sample = {
        str(r["architecture"]): r
        for r in rows
        if r["gpu_model_analytical"] == "H100_SXM5_analytical"
        and r["state_shape"] == "1GB_131072x1024"
    }
    adap = sample["v100_aosoa_peel_burst_adaptive_S8_S1"]
    print("\nKey Multi-Word Burst Regime Ratios at 1 GB (131072x1024, 8 bursts / 64 epochs):")
    print(
        f"  v100 Adaptive_S8_S1 vs v99 Single-ECC Rollback : "
        f"{float(adap['speedup_vs_v99_rollback']):.4f}x faster "
        f"(37.25*S -> 21.25*S; eliminates +16*S checkpoint reload traffic)"
    )
    print(
        f"  v100 Adaptive_S8_S1 vs v100 Static_S1          : "
        f"{float(adap['speedup_vs_v100_static_s1']):.4f}x faster "
        f"(66.25*S -> 21.25*S; 19 vs 64 scrubs)"
    )
    print(
        f"  v100 Adaptive_S8_S1 vs Poly1305 Rollback Ref   : "
        f"{float(adap['speedup_vs_poly1305_rollback']):.4f}x faster "
        f"(1063.00*S -> 21.25*S)"
    )
    print(
        f"  Extra ECC storage vs v9.9                      : "
        f"{float(adap['extra_ecc_storage_pct_vs_v99']):.4f}% "
        f"(row MAC recheck = {float(adap['repair_recheck_hbm_mb']):.4f} MB = "
        f"{float(adap['repair_recheck_pct_of_total']):.6f}% of total HBM at 1 GB)"
    )
    print(
        "\nHonest Scope Boundary: Non-peelable 2x2 colliding rectangles (4-cycles where "
        "peeling cannot uniquely resolve the cycle) stall cleanly, atomically revert "
        "tentative writes, and fall back to checkpoint rollback with 0 silent corruption."
    )
    print("\nSHA-256 Checksums:")
    print(f"  {CUDA_REF.name:<36} : {cu_sha}")
    print(f"  {SELF_PY.name:<36} : {py_sha}")
    print(f"  {OUT_CSV.name:<36} : {csv_sha}")


if __name__ == "__main__":
    main()
