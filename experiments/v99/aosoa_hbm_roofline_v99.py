"""
GPU-Native OS v9.9 (GNO-TILED-AOSOA-EPOCH-REKEY-122BIT)
Analytical HBM3 / HBM3e Sector & L2 Cache-Line Coalescing Roofline Model.

IMPORTANT:
  is_measured_gpu = 0
  physical_gpu_ready = false
  All latency projections are analytical HBM bandwidth lower bounds (at 80% effective
  HBM utilization), NOT measured on physical GPU hardware.

Compares 4 layouts/architectures across 3 state sizes (4 MB, 64 MB, 1 GB;
K_live = 1024, epochs = 64, dirty = 16) for H100 SXM5 (3.35 TB/s) and B200 (8.00 TB/s):
  1. T2a122_rowmajor_strided_dirty :
       Row-major state[i*K_live + p]; every 8-byte strided dirty word load/store
       (8 KB stride) wastes a 32-byte HBM sector (4.00x HBM dirty sector amp)
       and a 128-byte L2 cache line (16.00x L2 dirty cache-line amp).
  2. T2a122_aosoa_32x32_coalesced  :
       32x32 warp-aligned Tiled-AoSoA; 1.00x HBM sector efficiency and 1.00x L2
       cache-line efficiency on dirty column updates, 0.00% extra scrub traffic.
  3. T2a122_aosoa_32x32_rekey      :
       32x32 Tiled-AoSoA + O(N) per-epoch zero-state-read homomorphic nonce
       rotation (adds 4 * N * 8 B metadata read/write per epoch = 0.00% extra
       state reads while closing static-pad stale-epoch replay attacks).
  4. Poly1305_row_mac_reference    :
       Non-homomorphic 128-bit reference requiring O(K_live) full-row re-read
       per dirty mutation under a fresh nonce.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "aosoa-hbm-coalescing-v99.csv"

K_LIVE = 1024
EPOCHS = 64
DIRTY_PER_EPOCH = 16
WORD_BYTES = 8
HBM_SECTOR_BYTES = 32
L2_LINE_BYTES = 128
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
    ("4MB", 4 * 1024 * 1024),
    ("64MB", 64 * 1024 * 1024),
    ("1GB", 1024 * 1024 * 1024),
]


@dataclass(frozen=True)
class LayoutArchSpec:
    name: str
    layout: str
    single_row_auth_bits: int
    two_row_auth_bits: int
    o1_dirty_update: int
    epoch_rekey_enabled: int
    replay_resistant: int
    scrubs_64ep: int
    meta_rows_mult: int                 # (meta_rows_mult * N + K_live) * 8 B
    dirty_read_words_per_mut: int
    dirty_write_words_per_mut: int
    hbm_dirty_read_sector_amp: float    # 32B HBM sector amplification on dirty reads
    hbm_dirty_write_sector_amp: float   # 32B HBM sector amplification on dirty writes
    l2_dirty_cacheline_amp: float       # 128B L2 cache-line amplification on dirty updates
    rekey_meta_words_per_row_epoch: int # 4 => 4 * N * 8 B metadata R/W per epoch


ARCHITECTURES: List[LayoutArchSpec] = [
    LayoutArchSpec(
        name="T2a122_rowmajor_strided_dirty",
        layout="row_major",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=0,
        replay_resistant=0,
        scrubs_64ep=8,
        meta_rows_mult=3,  # row_p + row_tag_a + row_tag_b + col_p
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=float(HBM_SECTOR_BYTES // WORD_BYTES),   # 4.00x
        hbm_dirty_write_sector_amp=float(HBM_SECTOR_BYTES // WORD_BYTES),  # 4.00x
        l2_dirty_cacheline_amp=float(L2_LINE_BYTES // WORD_BYTES),         # 16.00x
        rekey_meta_words_per_row_epoch=0,
    ),
    LayoutArchSpec(
        name="T2a122_aosoa_32x32_coalesced",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=0,
        replay_resistant=0,
        scrubs_64ep=8,
        meta_rows_mult=3,  # row_p + row_tag_a + row_tag_b + col_p
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,   # 1.00x coalesced 256B warp load
        hbm_dirty_write_sector_amp=1.0,  # 1.00x coalesced 256B warp store
        l2_dirty_cacheline_amp=1.0,      # 1.00x coalesced 128B L2 lines
        rekey_meta_words_per_row_epoch=0,
    ),
    LayoutArchSpec(
        name="T2a122_aosoa_32x32_rekey",
        layout="tiled_aosoa_32x32",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        scrubs_64ep=8,
        meta_rows_mult=5,  # row_p + row_tag_a + row_tag_b + Kpad_a + Kpad_b + col_p
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,   # 1.00x coalesced 256B warp load
        hbm_dirty_write_sector_amp=1.0,  # 1.00x coalesced 256B warp store
        l2_dirty_cacheline_amp=1.0,      # 1.00x coalesced 128B L2 lines
        rekey_meta_words_per_row_epoch=4,  # 4 * N * 8 B metadata R/W per epoch
    ),
    LayoutArchSpec(
        name="Poly1305_row_mac_reference",
        layout="row_major",
        single_row_auth_bits=128,
        two_row_auth_bits=256,
        o1_dirty_update=0,
        epoch_rekey_enabled=1,
        replay_resistant=1,
        scrubs_64ep=8,
        meta_rows_mult=3,  # row_p + 128-bit Poly1305 tag + col_p
        dirty_read_words_per_mut=K_LIVE,  # O(K_live) full-row re-read per dirty mutation
        dirty_write_words_per_mut=1,
        hbm_dirty_read_sector_amp=1.0,    # contiguous full-row read (8 KB)
        hbm_dirty_write_sector_amp=float(HBM_SECTOR_BYTES // WORD_BYTES),  # 4.00x strided write
        l2_dirty_cacheline_amp=1.0,       # dominated by full-row contiguous reads
        rekey_meta_words_per_row_epoch=0, # fresh per-row nonce folded into full-row MAC
    ),
]


def _compute_traffic(
    spec: LayoutArchSpec, n_rows: int, state_bytes: int
) -> Dict[str, int]:
    meta_bytes = (spec.meta_rows_mult * n_rows + K_LIVE) * WORD_BYTES
    total_dirty_muts = EPOCHS * DIRTY_PER_EPOCH * n_rows

    scrub_hbm_bytes = spec.scrubs_64ep * state_bytes
    logical_dirty_read_bytes = total_dirty_muts * spec.dirty_read_words_per_mut * WORD_BYTES
    logical_dirty_write_bytes = total_dirty_muts * spec.dirty_write_words_per_mut * WORD_BYTES

    hbm_dirty_read_bytes = int(round(logical_dirty_read_bytes * spec.hbm_dirty_read_sector_amp))
    hbm_dirty_write_bytes = int(round(logical_dirty_write_bytes * spec.hbm_dirty_write_sector_amp))
    hbm_dirty_total_bytes = hbm_dirty_read_bytes + hbm_dirty_write_bytes

    l2_dirty_total_bytes = int(
        round(
            (logical_dirty_read_bytes + logical_dirty_write_bytes)
            * spec.l2_dirty_cacheline_amp
        )
    )

    rekey_meta_hbm_bytes_per_epoch = spec.rekey_meta_words_per_row_epoch * n_rows * WORD_BYTES
    rekey_meta_hbm_bytes_64ep = EPOCHS * rekey_meta_hbm_bytes_per_epoch

    state_read_hbm_bytes = scrub_hbm_bytes + hbm_dirty_read_bytes
    total_hbm_bytes = scrub_hbm_bytes + hbm_dirty_total_bytes + rekey_meta_hbm_bytes_64ep

    return {
        "meta_bytes": meta_bytes,
        "scrub_hbm_bytes": scrub_hbm_bytes,
        "logical_dirty_read_bytes": logical_dirty_read_bytes,
        "logical_dirty_write_bytes": logical_dirty_write_bytes,
        "hbm_dirty_read_bytes": hbm_dirty_read_bytes,
        "hbm_dirty_write_bytes": hbm_dirty_write_bytes,
        "hbm_dirty_total_bytes": hbm_dirty_total_bytes,
        "l2_dirty_total_bytes": l2_dirty_total_bytes,
        "rekey_meta_hbm_bytes_per_epoch": rekey_meta_hbm_bytes_per_epoch,
        "rekey_meta_hbm_bytes_64ep": rekey_meta_hbm_bytes_64ep,
        "state_read_hbm_bytes": state_read_hbm_bytes,
        "total_hbm_bytes": total_hbm_bytes,
    }


def build_roofline_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    row_bytes = K_LIVE * WORD_BYTES

    aosoa_base_spec = next(
        a for a in ARCHITECTURES if a.name == "T2a122_aosoa_32x32_coalesced"
    )
    rowmajor_spec = next(
        a for a in ARCHITECTURES if a.name == "T2a122_rowmajor_strided_dirty"
    )

    for gpu_name, hbm_tbps, hbm_gbps in GPUS:
        eff_bytes_per_us = (hbm_gbps * 1e9 * HBM_EFFICIENCY) / 1e6

        for size_label, state_bytes in STATE_SIZES:
            assert state_bytes % row_bytes == 0, f"{size_label} not divisible by row_bytes"
            n_rows = state_bytes // row_bytes
            shape_name = f"{size_label}_{n_rows}x{K_LIVE}"

            base_t = _compute_traffic(aosoa_base_spec, n_rows, state_bytes)
            rowm_t = _compute_traffic(rowmajor_spec, n_rows, state_bytes)

            for spec in ARCHITECTURES:
                t = _compute_traffic(spec, n_rows, state_bytes)

                meta_pct = 100.0 * t["meta_bytes"] / float(state_bytes)
                extra_scrub_pct_vs_rowmajor = (
                    100.0
                    * (t["scrub_hbm_bytes"] - rowm_t["scrub_hbm_bytes"])
                    / float(rowm_t["scrub_hbm_bytes"])
                )
                extra_state_read_pct_vs_aosoa = (
                    100.0
                    * (t["state_read_hbm_bytes"] - base_t["state_read_hbm_bytes"])
                    / float(base_t["state_read_hbm_bytes"])
                )
                rekey_hbm_overhead_pct_vs_aosoa = (
                    100.0
                    * t["rekey_meta_hbm_bytes_64ep"]
                    / float(base_t["total_hbm_bytes"])
                )
                rekey_single_epoch_pct_of_64ep = (
                    100.0
                    * t["rekey_meta_hbm_bytes_per_epoch"]
                    / float(base_t["total_hbm_bytes"])
                )
                dirty_hbm_ratio_vs_aosoa = (
                    t["hbm_dirty_total_bytes"] / float(base_t["hbm_dirty_total_bytes"])
                )
                dirty_l2_ratio_vs_aosoa = (
                    t["l2_dirty_total_bytes"] / float(base_t["l2_dirty_total_bytes"])
                )
                total_hbm_ratio_vs_aosoa = (
                    t["total_hbm_bytes"] / float(base_t["total_hbm_bytes"])
                )
                total_hbm_speedup_vs_rowmajor = (
                    rowm_t["total_hbm_bytes"] / float(t["total_hbm_bytes"])
                )

                proj_scrub_us = t["scrub_hbm_bytes"] / eff_bytes_per_us
                proj_dirty_us = t["hbm_dirty_total_bytes"] / eff_bytes_per_us
                proj_rekey_us = t["rekey_meta_hbm_bytes_64ep"] / eff_bytes_per_us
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
                        "architecture": spec.name,
                        "layout": spec.layout,
                        "single_row_auth_bits": spec.single_row_auth_bits,
                        "two_row_auth_bits": spec.two_row_auth_bits,
                        "o1_dirty_update": spec.o1_dirty_update,
                        "epoch_rekey_enabled": spec.epoch_rekey_enabled,
                        "replay_resistant": spec.replay_resistant,
                        "scrubs_64ep": spec.scrubs_64ep,
                        "ecc_meta_bytes": t["meta_bytes"],
                        "meta_overhead_pct": round(meta_pct, 4),
                        "hbm_dirty_read_sector_amp": round(spec.hbm_dirty_read_sector_amp, 4),
                        "hbm_dirty_write_sector_amp": round(spec.hbm_dirty_write_sector_amp, 4),
                        "l2_dirty_cacheline_amp": round(spec.l2_dirty_cacheline_amp, 4),
                        "scrub_hbm_mb": round(t["scrub_hbm_bytes"] / (1024.0 * 1024.0), 4),
                        "dirty_hbm_read_mb": round(
                            t["hbm_dirty_read_bytes"] / (1024.0 * 1024.0), 4
                        ),
                        "dirty_hbm_write_mb": round(
                            t["hbm_dirty_write_bytes"] / (1024.0 * 1024.0), 4
                        ),
                        "dirty_hbm_total_mb": round(
                            t["hbm_dirty_total_bytes"] / (1024.0 * 1024.0), 4
                        ),
                        "dirty_l2_total_mb": round(
                            t["l2_dirty_total_bytes"] / (1024.0 * 1024.0), 4
                        ),
                        "rekey_meta_hbm_mb_64ep": round(
                            t["rekey_meta_hbm_bytes_64ep"] / (1024.0 * 1024.0), 4
                        ),
                        "total_hbm_mb": round(t["total_hbm_bytes"] / (1024.0 * 1024.0), 4),
                        "extra_scrub_pct_vs_rowmajor": round(extra_scrub_pct_vs_rowmajor, 4),
                        "extra_state_read_pct_vs_aosoa": round(
                            extra_state_read_pct_vs_aosoa, 4
                        ),
                        "rekey_hbm_overhead_pct_vs_aosoa": round(
                            rekey_hbm_overhead_pct_vs_aosoa, 4
                        ),
                        "rekey_single_epoch_pct_of_64ep": round(
                            rekey_single_epoch_pct_of_64ep, 4
                        ),
                        "dirty_hbm_ratio_vs_aosoa": round(dirty_hbm_ratio_vs_aosoa, 4),
                        "dirty_l2_ratio_vs_aosoa": round(dirty_l2_ratio_vs_aosoa, 4),
                        "total_hbm_ratio_vs_aosoa": round(total_hbm_ratio_vs_aosoa, 4),
                        "total_hbm_speedup_vs_rowmajor": round(
                            total_hbm_speedup_vs_rowmajor, 4
                        ),
                        "projected_scrub_us_80pct_hbm": round(proj_scrub_us, 4),
                        "projected_dirty_us_80pct_hbm": round(proj_dirty_us, 4),
                        "projected_rekey_us_80pct_hbm": round(proj_rekey_us, 4),
                        "projected_total_us_80pct_hbm": round(proj_total_us, 4),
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

    print(
        "=== v9.9 Tiled-AoSoA HBM/L2 Sector Coalescing & Epoch-Rekey Roofline "
        "(is_measured_gpu=0, physical_gpu_ready=false) ==="
    )
    print(
        f"Parameters: K_live={K_LIVE}, epochs={EPOCHS}, dirty={DIRTY_PER_EPOCH}, "
        f"HBM_sector={HBM_SECTOR_BYTES}B, L2_line={L2_LINE_BYTES}B, HBM_eff={HBM_EFFICIENCY:.0%}"
    )

    for gpu_name, hbm_tbps, _ in GPUS:
        print(f"\n[{gpu_name} | {hbm_tbps:.2f} TB/s | 80% eff HBM]")
        for r in rows:
            if r["gpu_model_analytical"] == gpu_name:
                print(
                    f"  {str(r['state_shape']):<16} | {str(r['architecture']):<30} | "
                    f"HBM_amp={float(r['hbm_dirty_read_sector_amp']):>4.2f}x/{float(r['hbm_dirty_write_sector_amp']):>4.2f}x | "
                    f"L2_amp={float(r['l2_dirty_cacheline_amp']):>5.2f}x | "
                    f"dirty_HBM={float(r['dirty_hbm_total_mb']):>10.2f} MB ({float(r['dirty_hbm_ratio_vs_aosoa']):>6.2f}x) | "
                    f"rekey={float(r['rekey_meta_hbm_mb_64ep']):>6.2f} MB | "
                    f"total={float(r['total_hbm_mb']):>10.2f} MB ({float(r['total_hbm_ratio_vs_aosoa']):>6.2f}x) | "
                    f"t_tot={float(r['projected_total_us_80pct_hbm']):>10.2f} us"
                )

    sample = {
        str(r["architecture"]): r
        for r in rows
        if r["gpu_model_analytical"] == "H100_SXM5_analytical"
        and r["state_shape"] == "1GB_131072x1024"
    }
    print("\nKey Scale-Invariant Ratios (4MB / 64MB / 1GB, K_live=1024, epochs=64, dirty=16):")
    print(
        f"  Row-major dirty HBM sector blowup vs AoSoA : "
        f"{float(sample['T2a122_rowmajor_strided_dirty']['dirty_hbm_ratio_vs_aosoa']):.2f}x "
        f"(L2 cache-line blowup: {float(sample['T2a122_rowmajor_strided_dirty']['dirty_l2_ratio_vs_aosoa']):.2f}x)"
    )
    print(
        f"  AoSoA coalesced total HBM speedup vs row-major: "
        f"{float(sample['T2a122_aosoa_32x32_coalesced']['total_hbm_speedup_vs_rowmajor']):.4f}x "
        f"(16*S -> 10*S; extra scrub traffic: "
        f"{float(sample['T2a122_aosoa_32x32_coalesced']['extra_scrub_pct_vs_rowmajor']):.4f}%)"
    )
    print(
        f"  AoSoA + Epoch Rekey extra state reads      : "
        f"{float(sample['T2a122_aosoa_32x32_rekey']['extra_state_read_pct_vs_aosoa']):.4f}%"
    )
    print(
        f"  AoSoA + Epoch Rekey 64-ep HBM overhead     : "
        f"{float(sample['T2a122_aosoa_32x32_rekey']['rekey_hbm_overhead_pct_vs_aosoa']):.4f}% "
        f"(64 * 4*N*8 B = 0.25*S over 10*S; single-epoch = "
        f"{float(sample['T2a122_aosoa_32x32_rekey']['rekey_single_epoch_pct_of_64ep']):.4f}%, "
        f"still {float(sample['T2a122_aosoa_32x32_rekey']['total_hbm_speedup_vs_rowmajor']):.4f}x faster than row-major)"
    )
    print(
        f"  Poly1305 total 64-ep HBM blowup vs AoSoA   : "
        f"{float(sample['Poly1305_row_mac_reference']['total_hbm_ratio_vs_aosoa']):.2f}x "
        f"(dirty HBM blowup: {float(sample['Poly1305_row_mac_reference']['dirty_hbm_ratio_vs_aosoa']):.2f}x)"
    )
    print(f"\nWrote {OUT_CSV.name} ({len(rows)} rows), SHA-256={csv_sha}")


if __name__ == "__main__":
    main()
