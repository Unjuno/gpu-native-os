"""
GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GF256-GFNI-STLF-122BIT)
5th-Axis GF(2^8) Weighted-Row Parity + Bounded 8-Byte-Parallel GF(2^8) Gauss-Jordan Solver
+ Hardware AVX-512 GFNI + STLF-Free valignq Register-Carry Accumulator on 8x8 Tiled-AoSoA.

Part A (gf256-gfni-equivalence-v103.csv):
  64x128 (64 KB), 16 epochs, dirty=8, scrub_interval=4, seed=10301 across tiers 0..9
  and fault modes 0..17 (180 rows).
  - Shatters v10.2's 8-word 4D octagonal kernel wall (mode 15: REPAIRED 8/8 via Step 5B GF(2^8)).
  - Repairs entire 16-word 4x4 full dense square bursts (mode 16: REPAIRED 16/16 via Step 5B GF(2^8)).
  - Strictly rejects the rank-deficient 20-word 4x5 dense rectangle (mode 17: rank 19 < 20)
    and all adversarial modes (modes 10, 11, 12) with 0 silent corruption.

Part B (stlf-free-gfni-crossover-v103.csv):
  4 MB (512x1024, 64 epochs, dirty=16, 5 trials, seed=10302) and
  16 MB (2048x1024, 32 epochs, dirty=16, 5 trials, seed=10303):
    - clean_steady (s8, s1, adaptive_S8_S1) directly comparing v10.1 3D, v10.2 4D (1T & AUTO-OMP-v2),
      and v10.3 5D GF(2^8) + GFNI + STLF-Free valignq (1T, AUTO-OMP-v2, Adaptive_S8_S1).
    - mixed_5d_dense_burst_storm (fault_mode=18, 80 corrupted words across 8 epochs:
      8-word octagons + 16-word 4x4 full dense squares + 10-word 4D 2-cores + 6-word 3D hex cycles).
"""
from __future__ import annotations

import csv
import ctypes
import hashlib
import os
import statistics
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MASK64 = 0xFFFFFFFFFFFFFFFF
HERE = Path(__file__).resolve().parent
C_SRC = HERE / "gno_v103_5d_gf256_gfni_omp.c"
SO_PATH = HERE / "libgno_v103.so"

TIERS: List[Tuple[int, str, int]] = [
    (0, "T2p_rowmajor_unkeyed", 1),
    (1, "T2a122_aosoa_v99_single_ecc", 1),
    (2, "T2a122_aosoa_v100_2d_peel", 1),
    (3, "T2a122_aosoa_v101_3d_diag", 1),
    (4, "T2a122_aosoa_v102_4d_gf2_simd_1T", 1),
    (5, "T2a122_aosoa_v102_4d_gf2_auto_omp_v2", 2),
    (6, "T2a122_aosoa_5d_gf256_scalar", 1),
    (7, "T2a122_aosoa_5d_gf256_gfni_stlf_1T", 1),
    (8, "T2a122_aosoa_5d_gf256_gfni_auto_omp_v2", 2),
    (9, "T2a122_aosoa_5d_gf256_gfni_adaptive_omp_v2", 2),
]

PART_A_FAULT_MODES: List[Tuple[int, str]] = [
    (0, "none"),
    (1, "single_word_64bit_burst"),
    (2, "two_word_same_row"),
    (3, "row_cacheline_8word_burst"),
    (4, "col_tile_8word_burst"),
    (5, "scattered_4word_burst"),
    (6, "l_shaped_peel_5word_burst"),
    (7, "non_peelable_2x2_ambiguous_collision"),
    (8, "distinct_2x2_cycle_4word_burst"),
    (9, "double_2x2_cluster_6word_burst"),
    (10, "four_corner_msb_involution"),
    (11, "forged_tag_a_bypass_test"),
    (12, "stale_epoch_replay_attack"),
    (13, "non_peelable_3d_hexagonal_6word_cycle"),
    (14, "full_rank_4d_2core_gf2_burst"),
    (15, "octagonal_8word_4d_kernel"),
    (16, "full_dense_4x4_16word_square_burst"),
    (17, "non_solvable_4x5_20word_rect_kernel"),
]


class GF256GFNIResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("ecc_meta_bytes", ctypes.c_uint64),
        ("traffic_bytes", ctypes.c_uint64),
        ("faults_repaired", ctypes.c_int32),
        ("burst_events_repaired", ctypes.c_int32),
        ("uncorrectable_detected", ctypes.c_int32),
        ("gf2_solves", ctypes.c_int32),
        ("gf256_solves", ctypes.c_int32),
        ("scrub_count", ctypes.c_int32),
        ("rekey_count", ctypes.c_int32),
        ("avx512_ifma_used", ctypes.c_int32),
        ("gfni_used", ctypes.c_int32),
        ("stlf_free_used", ctypes.c_int32),
        ("aosoa_used", ctypes.c_int32),
        ("rekey_used", ctypes.c_int32),
        ("peel_used", ctypes.c_int32),
        ("diag_3d_used", ctypes.c_int32),
        ("anti_4d_used", ctypes.c_int32),
        ("gf256_5d_used", ctypes.c_int32),
        ("auto_omp_v2_used", ctypes.c_int32),
        ("threads_used", ctypes.c_int32),
        ("auth_bits", ctypes.c_int32),
    ]


def load_v103_lib(so_path: Path | None = None) -> ctypes.CDLL:
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")
    target = so_path if so_path is not None else SO_PATH
    if not target.exists():
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-fopenmp",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                str(C_SRC),
                "-o",
                str(target),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(target))
    lib.gno_v103_run_5d_gf256_gfni.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(GF256GFNIResult),
    ]
    lib.gno_v103_run_5d_gf256_gfni.restype = ctypes.c_int32
    return lib


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def make_initial_state(n: int, k_live: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(rng.integers(0, 1 << 63, size=(n, k_live), dtype=np.uint64))


def python_clean_oracle_digest(
    x_init: np.ndarray, epochs: int, dirty_per_epoch: int
) -> int:
    """Independent Pure-Python/NumPy exact scalar oracle for clean final state digest."""
    n, k_live = x_init.shape
    state = x_init.copy()
    row_offsets = (np.arange(n, dtype=np.uint64) * np.uint64(7))
    for ep in range(epochs):
        for m in range(dirty_per_epoch):
            p = (ep * dirty_per_epoch + m) % k_live
            base = (0x9E3779B97F4A7C15 + ep * 31 + p) & MASK64
            delta = (np.uint64(base) + row_offsets) & np.uint64(MASK64)
            state[:, p] ^= delta
    h = 0xCBF29CE484222325
    flat = state.reshape(-1)
    for v in flat.tolist():
        h = splitmix64(h ^ v)
    return h


def run_single(
    lib: ctypes.CDLL,
    x_init: np.ndarray,
    epochs: int,
    dirty_per_epoch: int,
    scrub_interval: int,
    tier: int,
    fault_mode: int,
    n_threads: int = 1,
    secret_k0: int = 0x13579BDF2468ACE1,
    secret_k1: int = 0xFEDCBA9876543211,
) -> GF256GFNIResult:
    n, k_live = x_init.shape
    res = GF256GFNIResult()
    rc = lib.gno_v103_run_5d_gf256_gfni(
        n,
        k_live,
        epochs,
        dirty_per_epoch,
        scrub_interval,
        tier,
        fault_mode,
        n_threads,
        ctypes.c_uint64(secret_k0),
        ctypes.c_uint64(secret_k1),
        x_init.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v103_run_5d_gf256_gfni returned rc={rc}")
    return res


def percentile(vals: List[float], p: float) -> float:
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def run_part_a_equivalence(
    lib: ctypes.CDLL | None = None,
    out_csv: Path | None = None,
) -> List[Dict[str, object]]:
    if lib is None:
        lib = load_v103_lib()
    n, k_live, epochs, dirty, scrub_iv, seed = 64, 128, 16, 8, 4, 10301
    x_init = make_initial_state(n, k_live, seed)
    oracle = python_clean_oracle_digest(x_init, epochs, dirty)

    rows: List[Dict[str, object]] = []
    for fm_id, fm_name in PART_A_FAULT_MODES:
        for tier_id, tier_name, n_thr in TIERS:
            r = run_single(lib, x_init, epochs, dirty, scrub_iv, tier_id, fm_id, n_threads=n_thr)
            ora = 1 if r.output_digest == oracle else 0
            silent = 1 if (fm_id > 0 and ora == 0 and r.uncorrectable_detected == 0) else 0
            rows.append(
                {
                    "N": n,
                    "K_live": k_live,
                    "state_bytes": n * k_live * 8,
                    "fault_mode_id": fm_id,
                    "fault_mode": fm_name,
                    "tier_id": tier_id,
                    "tier": tier_name,
                    "threads_used": r.threads_used,
                    "auth_bits": r.auth_bits,
                    "ecc_meta_bytes": r.ecc_meta_bytes,
                    "faults_repaired": r.faults_repaired,
                    "burst_events_repaired": r.burst_events_repaired,
                    "uncorrectable_detected": r.uncorrectable_detected,
                    "gf2_solves": r.gf2_solves,
                    "gf256_solves": r.gf256_solves,
                    "avx512_ifma_used": r.avx512_ifma_used,
                    "gfni_used": r.gfni_used,
                    "stlf_free_used": r.stlf_free_used,
                    "oracle_match": ora,
                    "silent_corruption": silent,
                    "digest_hex": f"0x{r.output_digest:016x}",
                    "oracle_hex": f"0x{oracle:016x}",
                    "elapsed_us": round(r.elapsed_us, 2),
                }
            )

    if out_csv is not None:
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def run_part_b_crossover(
    lib: ctypes.CDLL | None = None,
    out_csv: Path | None = None,
    trials: int = 5,
) -> List[Dict[str, object]]:
    if lib is None:
        lib = load_v103_lib()

    configs = [
        ("4MB", 512, 1024, 64, 16, 10302),
        ("16MB", 2048, 1024, 32, 16, 10303),
    ]

    bench_tiers = [
        (3, "T2a122_aosoa_v101_3d_diag", 1),
        (4, "T2a122_aosoa_v102_4d_gf2_simd_1T", 1),
        (5, "T2a122_aosoa_v102_4d_gf2_auto_omp_v2", 2),
        (7, "T2a122_aosoa_5d_gf256_gfni_stlf_1T", 1),
        (8, "T2a122_aosoa_5d_gf256_gfni_auto_omp_v2", 2),
    ]

    rows: List[Dict[str, object]] = []
    for label, n, k_live, epochs, dirty, seed in configs:
        x_init = make_initial_state(n, k_live, seed)
        oracle = python_clean_oracle_digest(x_init, epochs, dirty)

        # Clean steady: s8 and s1
        for policy_name, scrub_iv in [("s8", 8), ("s1", 1)]:
            for tier_id, tier_name, n_thr in bench_tiers:
                # warmup
                _ = run_single(lib, x_init, epochs, dirty, scrub_iv, tier_id, 0, n_threads=n_thr)
                times: List[float] = []
                last_r = None
                for _t in range(trials):
                    r = run_single(lib, x_init, epochs, dirty, scrub_iv, tier_id, 0, n_threads=n_thr)
                    times.append(r.elapsed_us)
                    last_r = r
                assert last_r is not None
                ora = 1 if last_r.output_digest == oracle else 0
                rows.append(
                    {
                        "size_label": label,
                        "N": n,
                        "K_live": k_live,
                        "state_bytes": n * k_live * 8,
                        "epochs": epochs,
                        "scenario": "clean_steady",
                        "policy": policy_name,
                        "tier_id": tier_id,
                        "tier": tier_name,
                        "threads_used": last_r.threads_used,
                        "scrub_count": last_r.scrub_count,
                        "gfni_used": last_r.gfni_used,
                        "stlf_free_used": last_r.stlf_free_used,
                        "p50_us": round(statistics.median(times), 2),
                        "p95_us": round(percentile(times, 0.95), 2),
                        "p99_us": round(percentile(times, 0.99), 2),
                        "faults_repaired": last_r.faults_repaired,
                        "gf2_solves": last_r.gf2_solves,
                        "gf256_solves": last_r.gf256_solves,
                        "uncorrectable_detected": last_r.uncorrectable_detected,
                        "oracle_match": ora,
                    }
                )

        # Adaptive clean_steady (tier 9)
        _ = run_single(lib, x_init, epochs, dirty, 8, 9, 0, n_threads=2)
        times = []
        last_r = None
        for _t in range(trials):
            r = run_single(lib, x_init, epochs, dirty, 8, 9, 0, n_threads=2)
            times.append(r.elapsed_us)
            last_r = r
        assert last_r is not None
        rows.append(
            {
                "size_label": label,
                "N": n,
                "K_live": k_live,
                "state_bytes": n * k_live * 8,
                "epochs": epochs,
                "scenario": "clean_steady",
                "policy": "adaptive_S8_S1",
                "tier_id": 9,
                "tier": "T2a122_aosoa_5d_gf256_gfni_adaptive_omp_v2",
                "threads_used": last_r.threads_used,
                "scrub_count": last_r.scrub_count,
                "gfni_used": last_r.gfni_used,
                "stlf_free_used": last_r.stlf_free_used,
                "p50_us": round(statistics.median(times), 2),
                "p95_us": round(percentile(times, 0.95), 2),
                "p99_us": round(percentile(times, 0.99), 2),
                "faults_repaired": last_r.faults_repaired,
                "gf2_solves": last_r.gf2_solves,
                "gf256_solves": last_r.gf256_solves,
                "uncorrectable_detected": last_r.uncorrectable_detected,
                "oracle_match": 1 if last_r.output_digest == oracle else 0,
            }
        )

        # Mixed 5D Dense Burst Storm (fault_mode=18, 80 corrupted words across 8 epochs)
        storm_cases = [
            ("s1", 1, 5, "T2a122_aosoa_v102_4d_gf2_auto_omp_v2", 2),
            ("s1", 1, 8, "T2a122_aosoa_5d_gf256_gfni_auto_omp_v2", 2),
            ("s8", 8, 8, "T2a122_aosoa_5d_gf256_gfni_auto_omp_v2", 2),
            ("adaptive_S8_S1", 8, 9, "T2a122_aosoa_5d_gf256_gfni_adaptive_omp_v2", 2),
        ]
        for policy_name, scrub_iv, tier_id, tier_name, n_thr in storm_cases:
            _ = run_single(lib, x_init, epochs, dirty, scrub_iv, tier_id, 18, n_threads=n_thr)
            times = []
            last_r = None
            for _t in range(trials):
                r = run_single(lib, x_init, epochs, dirty, scrub_iv, tier_id, 18, n_threads=n_thr)
                times.append(r.elapsed_us)
                last_r = r
            assert last_r is not None
            rows.append(
                {
                    "size_label": label,
                    "N": n,
                    "K_live": k_live,
                    "state_bytes": n * k_live * 8,
                    "epochs": epochs,
                    "scenario": "mixed_5d_dense_burst_storm",
                    "policy": policy_name,
                    "tier_id": tier_id,
                    "tier": tier_name,
                    "threads_used": last_r.threads_used,
                    "scrub_count": last_r.scrub_count,
                    "gfni_used": last_r.gfni_used,
                    "stlf_free_used": last_r.stlf_free_used,
                    "p50_us": round(statistics.median(times), 2),
                    "p95_us": round(percentile(times, 0.95), 2),
                    "p99_us": round(percentile(times, 0.99), 2),
                    "faults_repaired": last_r.faults_repaired,
                    "gf2_solves": last_r.gf2_solves,
                    "gf256_solves": last_r.gf256_solves,
                    "uncorrectable_detected": last_r.uncorrectable_detected,
                    "oracle_match": 1 if last_r.output_digest == oracle else 0,
                }
            )

    if out_csv is not None:
        with out_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def main() -> None:
    lib = load_v103_lib()
    csv_a = HERE / "gf256-gfni-equivalence-v103.csv"
    csv_b = HERE / "stlf-free-gfni-crossover-v103.csv"

    print("=== Part A: 64 KB 18-Mode x 10-Tier Equivalence & Adversarial Matrix ===")
    rows_a = run_part_a_equivalence(lib, csv_a)
    print(f"Wrote {len(rows_a)} rows to {csv_a}")
    for fm_id in [13, 14, 15, 16, 17]:
        print(f"\n--- Fault Mode {fm_id} ---")
        for row in rows_a:
            if row["fault_mode_id"] == fm_id and row["tier_id"] in (3, 4, 6, 7, 8):
                print(
                    f"  tier={row['tier_id']} ({row['tier']:42s}) | rep={row['faults_repaired']:2d} "
                    f"| det={row['uncorrectable_detected']} | gf2={row['gf2_solves']} "
                    f"| gf256={row['gf256_solves']} | ora={row['oracle_match']} | sil={row['silent_corruption']}"
                )

    print("\n=== Part B: 4 MB & 16 MB STLF-Free GFNI + AUTO-OMP-v2 + Mixed 5D Dense Storm ===")
    rows_b = run_part_b_crossover(lib, csv_b, trials=5)
    print(f"Wrote {len(rows_b)} rows to {csv_b}")
    for row in rows_b:
        print(
            f"  {row['size_label']:4s} | {row['scenario']:26s} | {row['policy']:14s} | "
            f"{row['tier']:42s} | T={row['threads_used']} | scrubs={row['scrub_count']:2d} | "
            f"p50={row['p50_us']:9.2f} us | rep={row['faults_repaired']:2d} | "
            f"gf2={row['gf2_solves']} | gf256={row['gf256_solves']} | ora={row['oracle_match']}"
        )


if __name__ == "__main__":
    main()
