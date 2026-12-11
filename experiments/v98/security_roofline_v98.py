"""
GPU-Native OS v9.8 (GNO-AVX512-122BIT-DUAL-F61-DIRTY-SIMD)
Comparative Security & Analytical HBM3 / HBM3e Roofline Pareto Model.

IMPORTANT:
  is_measured_gpu = 0
  physical_gpu_ready = false
  All latency projections are analytical HBM bandwidth lower bounds (at 80% effective
  HBM utilization), NOT measured on physical GPU hardware.

Compares 5 protection architectures across 3 state sizes (4 MB, 64 MB, 1 GB;
K_live = 1024, epochs = 64, dirty = 16) for H100 SXM5 (3.35 TB/s) and B200 (8.00 TB/s):
  1. T3_full_mirror_dmr         : 0-bit keyed auth, 100% meta, no O(1) crypto MAC
  2. T2p_mod2_64_unkeyed        : 0-bit keyed auth, vulnerable to 4-corner MSB involution
  3. T2a61_single_m61_adaptive  : 61-bit single-row / 122-bit 2-row Carter-Wegman,
                                  O(1) incremental dirty update, (2N+K)*8 B meta
  4. T2a122_dual_m61_adaptive   : 122-bit single-row / 244-bit 2-row Carter-Wegman,
                                  O(1) incremental dirty update, (3N+K)*8 B meta,
                                  0% extra state HBM read traffic vs T2a61
  5. Poly1305_row_mac_reference : 128-bit single-row, NO O(1) single-word dirty update
                                  (requires full O(K_live) row re-read on every dirty mutation)

Quantifies the exact HBM dirty-update traffic blowup of non-homomorphic
Poly1305_row_mac_reference vs homomorphic T2a122_dual_m61_adaptive.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

DIR = Path(__file__).resolve().parent
OUT_CSV = DIR / "security-pareto-v98.csv"

K_LIVE = 1024
EPOCHS = 64
DIRTY_PER_EPOCH = 16
WORD_BYTES = 8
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
class ArchSpec:
    name: str
    single_row_auth_bits: int
    two_row_auth_bits: int
    o1_dirty_update: int
    vulnerable_4corner_msb: int
    scrubs_64ep: int
    scrub_read_mult: float
    meta_rows_mult: int  # 0 => full 100% mirror (state_bytes)
    dirty_read_words_per_mut: int
    dirty_write_words_per_mut: int


ARCHITECTURES: List[ArchSpec] = [
    ArchSpec(
        name="T3_full_mirror_dmr",
        single_row_auth_bits=0,
        two_row_auth_bits=0,
        o1_dirty_update=0,
        vulnerable_4corner_msb=0,
        scrubs_64ep=64,
        scrub_read_mult=2.0,
        meta_rows_mult=0,
        dirty_read_words_per_mut=2,   # primary + mirror word read
        dirty_write_words_per_mut=2,  # primary + mirror word write
    ),
    ArchSpec(
        name="T2p_mod2_64_unkeyed",
        single_row_auth_bits=0,
        two_row_auth_bits=0,
        o1_dirty_update=1,
        vulnerable_4corner_msb=1,
        scrubs_64ep=8,
        scrub_read_mult=1.0,
        meta_rows_mult=2,             # (2N + K) * 8 B
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
    ),
    ArchSpec(
        name="T2a61_single_m61_adaptive",
        single_row_auth_bits=61,
        two_row_auth_bits=122,
        o1_dirty_update=1,
        vulnerable_4corner_msb=0,
        scrubs_64ep=8,
        scrub_read_mult=1.0,
        meta_rows_mult=2,             # (2N + K) * 8 B
        dirty_read_words_per_mut=1,
        dirty_write_words_per_mut=1,
    ),
    ArchSpec(
        name="T2a122_dual_m61_adaptive",
        single_row_auth_bits=122,
        two_row_auth_bits=244,
        o1_dirty_update=1,
        vulnerable_4corner_msb=0,
        scrubs_64ep=8,
        scrub_read_mult=1.0,
        meta_rows_mult=3,             # (3N + K) * 8 B (row_p + row_tag_a + row_tag_b + col_p)
        dirty_read_words_per_mut=1,   # 0% extra state HBM read traffic vs T2a61
        dirty_write_words_per_mut=1,
    ),
    ArchSpec(
        name="Poly1305_row_mac_reference",
        single_row_auth_bits=128,
        two_row_auth_bits=256,
        o1_dirty_update=0,
        vulnerable_4corner_msb=0,
        scrubs_64ep=8,
        scrub_read_mult=1.0,
        meta_rows_mult=3,             # (3N + K) * 8 B (row_p + 128-bit Poly1305 tag + col_p)
        dirty_read_words_per_mut=K_LIVE,  # full O(K_live) row re-read under fresh nonce
        dirty_write_words_per_mut=1,
    ),
]


def _compute_arch_bytes(spec: ArchSpec, n_rows: int, state_bytes: int) -> Tuple[int, int, int, int, int]:
    """Return (meta_bytes, scrub_read_bytes, dirty_read_bytes, dirty_write_bytes, total_bytes)."""
    if spec.meta_rows_mult == 0:
        meta_bytes = state_bytes
    else:
        meta_bytes = (spec.meta_rows_mult * n_rows + K_LIVE) * WORD_BYTES

    total_dirty_muts = EPOCHS * DIRTY_PER_EPOCH * n_rows
    scrub_read_bytes = int(spec.scrubs_64ep * state_bytes * spec.scrub_read_mult)
    dirty_read_bytes = total_dirty_muts * spec.dirty_read_words_per_mut * WORD_BYTES
    dirty_write_bytes = total_dirty_muts * spec.dirty_write_words_per_mut * WORD_BYTES
    total_bytes = scrub_read_bytes + dirty_read_bytes + dirty_write_bytes
    return meta_bytes, scrub_read_bytes, dirty_read_bytes, dirty_write_bytes, total_bytes


def build_pareto_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    row_bytes = K_LIVE * WORD_BYTES

    t2a61_spec = next(a for a in ARCHITECTURES if a.name == "T2a61_single_m61_adaptive")
    t2a122_spec = next(a for a in ARCHITECTURES if a.name == "T2a122_dual_m61_adaptive")

    for gpu_name, hbm_tbps, hbm_gbps in GPUS:
        eff_bytes_per_us = (hbm_gbps * 1e9 * HBM_EFFICIENCY) / 1e6

        for size_label, state_bytes in STATE_SIZES:
            assert state_bytes % row_bytes == 0, f"{size_label} not divisible by row_bytes"
            n_rows = state_bytes // row_bytes
            shape_name = f"{size_label}_{n_rows}x{K_LIVE}"

            _, t61_scrub_r, t61_dirty_r, _, _ = _compute_arch_bytes(
                t2a61_spec, n_rows, state_bytes
            )
            t61_state_read_bytes = t61_scrub_r + t61_dirty_r

            _, _, t122_dirty_r, t122_dirty_w, t122_total = _compute_arch_bytes(
                t2a122_spec, n_rows, state_bytes
            )
            t122_dirty_total = t122_dirty_r + t122_dirty_w

            for spec in ARCHITECTURES:
                meta_bytes, scrub_r, dirty_r, dirty_w, total_b = _compute_arch_bytes(
                    spec, n_rows, state_bytes
                )
                dirty_total = dirty_r + dirty_w
                state_read_bytes = scrub_r + dirty_r

                meta_pct = 100.0 * meta_bytes / float(state_bytes)
                extra_state_read_pct_vs_t2a61 = (
                    100.0 * (state_read_bytes - t61_state_read_bytes) / float(t61_state_read_bytes)
                )
                dirty_read_blowup_vs_t2a122 = dirty_r / float(t122_dirty_r)
                dirty_traffic_blowup_vs_t2a122 = dirty_total / float(t122_dirty_total)
                total_traffic_blowup_vs_t2a122 = total_b / float(t122_total)

                proj_scrub_us = scrub_r / eff_bytes_per_us
                proj_dirty_us = dirty_total / eff_bytes_per_us
                proj_total_us = total_b / eff_bytes_per_us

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
                        "single_row_auth_bits": spec.single_row_auth_bits,
                        "two_row_auth_bits": spec.two_row_auth_bits,
                        "o1_dirty_update": spec.o1_dirty_update,
                        "vulnerable_4corner_msb": spec.vulnerable_4corner_msb,
                        "scrubs_64ep": spec.scrubs_64ep,
                        "ecc_meta_bytes": meta_bytes,
                        "meta_overhead_pct": round(meta_pct, 4),
                        "scrub_traffic_mb": round(scrub_r / (1024.0 * 1024.0), 4),
                        "dirty_read_traffic_mb": round(dirty_r / (1024.0 * 1024.0), 4),
                        "dirty_write_traffic_mb": round(dirty_w / (1024.0 * 1024.0), 4),
                        "dirty_traffic_mb": round(dirty_total / (1024.0 * 1024.0), 4),
                        "total_traffic_mb": round(total_b / (1024.0 * 1024.0), 4),
                        "extra_state_read_pct_vs_t2a61": round(extra_state_read_pct_vs_t2a61, 4),
                        "dirty_read_blowup_vs_t2a122": round(dirty_read_blowup_vs_t2a122, 4),
                        "dirty_traffic_blowup_vs_t2a122": round(dirty_traffic_blowup_vs_t2a122, 4),
                        "total_traffic_blowup_vs_t2a122": round(total_traffic_blowup_vs_t2a122, 4),
                        "projected_scrub_us_80pct_hbm": round(proj_scrub_us, 4),
                        "projected_dirty_us_80pct_hbm": round(proj_dirty_us, 4),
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
    rows = build_pareto_rows()
    csv_sha = write_csv(OUT_CSV, rows)

    print("=== v9.8 Security & HBM Roofline Pareto Model (is_measured_gpu=0, physical_gpu_ready=false) ===")
    print(f"Parameters: K_live={K_LIVE}, epochs={EPOCHS}, dirty={DIRTY_PER_EPOCH}, HBM_eff={HBM_EFFICIENCY:.0%}")

    for gpu_name, hbm_tbps, _ in GPUS:
        print(f"\n[{gpu_name} | {hbm_tbps:.2f} TB/s | 80% eff HBM]")
        for r in rows:
            if r["gpu_model_analytical"] == gpu_name:
                print(
                    f"  {str(r['state_shape']):<16} | {str(r['architecture']):<27} | "
                    f"auth={int(r['single_row_auth_bits']):>3}b/{int(r['two_row_auth_bits']):>3}b | "
                    f"O1={int(r['o1_dirty_update'])} | meta={float(r['meta_overhead_pct']):>8.4f}% | "
                    f"dirty={float(r['dirty_traffic_mb']):>10.2f} MB ({float(r['dirty_traffic_blowup_vs_t2a122']):>6.2f}x) | "
                    f"total={float(r['total_traffic_mb']):>10.2f} MB ({float(r['total_traffic_blowup_vs_t2a122']):>6.2f}x) | "
                    f"t_tot={float(r['projected_total_us_80pct_hbm']):>10.2f} us"
                )

    print(
        "\nKey Blowup Ratios (Poly1305_row_mac_reference vs T2a122_dual_m61_adaptive, "
        "invariant across 4MB/64MB/1GB at K_live=1024, epochs=64, dirty=16):"
    )
    sample_poly = next(
        r for r in rows
        if r["gpu_model_analytical"] == "H100_SXM5_analytical"
        and r["state_shape"] == "1GB_131072x1024"
        and r["architecture"] == "Poly1305_row_mac_reference"
    )
    sample_t122 = next(
        r for r in rows
        if r["gpu_model_analytical"] == "H100_SXM5_analytical"
        and r["state_shape"] == "1GB_131072x1024"
        and r["architecture"] == "T2a122_dual_m61_adaptive"
    )
    print(f"  Dirty state READ blowup  : {float(sample_poly['dirty_read_blowup_vs_t2a122']):.2f}x (K_live={K_LIVE} vs 1 word)")
    print(f"  Dirty TOTAL HBM blowup   : {float(sample_poly['dirty_traffic_blowup_vs_t2a122']):.2f}x ((K_live+1)/2 = {(K_LIVE+1)/2:.2f}x)")
    print(f"  Total 64-ep HBM blowup   : {float(sample_poly['total_traffic_blowup_vs_t2a122']):.2f}x (1033*S vs 10*S)")
    print(f"  T2a122 extra state reads vs T2a61: {float(sample_t122['extra_state_read_pct_vs_t2a61']):.4f}%")
    print(f"\nWrote {OUT_CSV.name} ({len(rows)} rows), SHA-256={csv_sha}")


if __name__ == "__main__":
    main()
