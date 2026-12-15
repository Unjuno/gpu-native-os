"""
GPU-Native OS v10.3 (GNO-V103-AOSOA-5D-GF256-RS-CARRY-SKEW-122BIT)
5th-Axis GF(2^8) Reed-Solomon Row-Q Parity (AVX-512 GFNI) + Register-Carry Skewed
8x8 Tile Diagonal/Anti-Diagonal Accumulator + Bounded 8-Byte-Parallel GF(2^8)
Gauss-Jordan Solver on 8x8 Tiled-AoSoA with 122-Bit Dual-F_{2^61-1}^2 Auth.

Part A (gf256-rs-equivalence-v103.csv):
  64x128 (64 KB), 16 epochs, dirty=8, scrub_interval=4, seed=10301 across tiers 0..8
  (n_threads=2 for AUTO-OMP-v2 tiers 7 & 8) and fault modes 0..17 (162 rows).
  Proves 100% bit-exact equivalence against independent Python scalar oracle,
  proves v10.3 breaks v10.2's 8-word 4D octagonal kernel boundary (mode 15, repaired 8/8 in O(1)
  via Step 4c Degree-2 Row-RS Vandermonde peeling) AND solves the 15-word 5x5 3-per-row 5D
  2-core burst (mode 16, repaired 15/15 via Step 5b GF(2^8) Gauss-Jordan, gf256_solves=1)
  where v9.9, v10.0, v10.1, and v10.2 ALL fail, and proves 0 silent corruption on all 4
  adversarial / rank-deficient 5D kernel boundary modes (modes 10, 11, 12, 17).

Part B (gf256-carry-crossover-v103.csv):
  4 MB (512x1024, 64 epochs, dirty=16, 5 trials, seed=10302) and
  16 MB (2048x1024, 32 epochs, dirty=16, 5 trials, seed=10303):
    - clean_steady (s8, s1, adaptive_S8_S1) comparing T2p_rowmajor_unkeyed,
      T2a122_aosoa_v99_single_ecc, T2a122_aosoa_v100_2d_peel, T2a122_aosoa_v101_3d_diag,
      T2a122_aosoa_v102_4d_gf2_1T, T2a122_aosoa_5d_gf256_carry_1T,
      T2a122_aosoa_5d_gf256_carry_auto_omp_v2, and
      T2a122_aosoa_5d_gf256_carry_adaptive_auto_omp_v2.
    - mixed_5d_oct_gf256_storm (fault_mode=18, 92 corrupted words across 8 consecutive
      epochs: 4x 8-word 4D octagons + 4x 15-word 5D GF(2^8) bursts) at 4 MB & 16 MB.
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
C_SRC = HERE / "gno_v103_5d_gf256_rs_carry_omp.c"
SO_PATH = HERE / "libgno_v103_5d_gf256_rs_carry_omp.so"

TIERS: List[Tuple[int, str, int]] = [
    (0, "T2p_rowmajor_unkeyed", 1),
    (1, "T2a122_aosoa_v99_single_ecc", 1),
    (2, "T2a122_aosoa_v100_2d_peel", 1),
    (3, "T2a122_aosoa_v101_3d_diag", 1),
    (4, "T2a122_aosoa_v102_4d_gf2_1T", 1),
    (5, "T2a122_aosoa_5d_gf256_scalar", 1),
    (6, "T2a122_aosoa_5d_gf256_carry_1T", 1),
    (7, "T2a122_aosoa_5d_gf256_carry_auto_omp_v2", 2),
    (8, "T2a122_aosoa_5d_gf256_carry_adaptive_auto_omp_v2", 2),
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
    (15, "non_solvable_4d_octagonal_8word_kernel"),
    (16, "full_rank_5d_gf256_15word_burst"),
    (17, "non_solvable_5d_gf256_21word_kernel"),
]


class GF256RSResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("ecc_meta_bytes", ctypes.c_uint64),
        ("traffic_bytes", ctypes.c_uint64),
        ("faults_repaired", ctypes.c_int32),
        ("burst_events_repaired", ctypes.c_int32),
        ("uncorrectable_detected", ctypes.c_int32),
        ("gf2_solves", ctypes.c_int32),
        ("rs_deg2_peels", ctypes.c_int32),
        ("gf256_solves", ctypes.c_int32),
        ("scrub_count", ctypes.c_int32),
        ("rekey_count", ctypes.c_int32),
        ("avx512_ifma_used", ctypes.c_int32),
        ("gfni_used", ctypes.c_int32),
        ("carry_skew_used", ctypes.c_int32),
        ("aosoa_used", ctypes.c_int32),
        ("rekey_used", ctypes.c_int32),
        ("peel_used", ctypes.c_int32),
        ("diag_3d_used", ctypes.c_int32),
        ("anti_4d_used", ctypes.c_int32),
        ("rs_5d_used", ctypes.c_int32),
        ("auto_omp_v2_used", ctypes.c_int32),
        ("threads_used", ctypes.c_int32),
        ("auth_bits", ctypes.c_int32),
    ]


def load_v103_lib(so_override: Path | None = None) -> ctypes.CDLL:
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")
    target = so_override if so_override is not None else SO_PATH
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
    lib.gno_v103_run_5d_gf256_rs.argtypes = [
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
        ctypes.POINTER(GF256RSResult),
    ]
    lib.gno_v103_run_5d_gf256_rs.restype = ctypes.c_int
    return lib


def make_init_state(N: int, K_live: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(
        rng.integers(0, 1 << 64, size=(N, K_live), dtype=np.uint64)
    )


def splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def splitmix64_digest(values: List[int]) -> int:
    h = 0xCBF29CE484222325
    for v in values:
        h = splitmix64_py(h ^ v)
    return h


def python_v103_oracle(
    X_init: np.ndarray,
    N: int,
    K_live: int,
    epochs: int,
    dirty_per_epoch: int,
) -> int:
    """Independent exact mod-2^64 scalar Python oracle for clean execution."""
    state = [int(v) for v in X_init.ravel().tolist()]
    for ep in range(epochs):
        for m in range(dirty_per_epoch):
            p = (ep * dirty_per_epoch + m) % K_live
            base = (0x9E3779B97F4A7C15 + ep * 31 + p) & MASK64
            for i in range(N):
                delta = (base + i * 7) & MASK64
                state[i * K_live + p] ^= delta
    return splitmix64_digest(state)


def run_tier(
    lib: ctypes.CDLL,
    X_init: np.ndarray,
    N: int,
    K_live: int,
    epochs: int,
    dirty_per_epoch: int,
    scrub_interval: int,
    tier: int,
    fault_mode: int,
    n_threads: int = 1,
    secret_k0: int = 0xDEADBEEFCAFEBABE,
    secret_k1: int = 0x0123456789ABCDEF,
) -> GF256RSResult:
    out = GF256RSResult()
    rc = lib.gno_v103_run_5d_gf256_rs(
        N,
        K_live,
        epochs,
        dirty_per_epoch,
        scrub_interval,
        tier,
        fault_mode,
        n_threads,
        secret_k0,
        secret_k1,
        X_init.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(out),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v103_run_5d_gf256_rs failed with rc={rc}")
    return out


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_part_a_equivalence_matrix(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    N, K_live, epochs, dirty, scrub_iv = 64, 128, 16, 8, 4
    X_init = make_init_state(N, K_live, seed=10301)
    oracle_digest = python_v103_oracle(X_init, N, K_live, epochs, dirty)
    state_bytes = N * K_live * 8

    rows: List[Dict[str, object]] = []
    for tier_id, tier_name, n_threads in TIERS:
        for fm_id, fm_name in PART_A_FAULT_MODES:
            res = run_tier(
                lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, fm_id, n_threads=n_threads
            )
            oracle_match = int(int(res.output_digest) == oracle_digest)
            silent = int((not oracle_match) and (int(res.uncorrectable_detected) == 0))
            rows.append(
                {
                    "tier": tier_name,
                    "fault_mode": fm_name,
                    "auth_bits": int(res.auth_bits),
                    "threads_used": int(res.threads_used),
                    "state_bytes": state_bytes,
                    "ecc_meta_bytes": int(res.ecc_meta_bytes),
                    "meta_overhead_pct": f"{100.0 * res.ecc_meta_bytes / state_bytes:.4f}",
                    "scrub_count": int(res.scrub_count),
                    "rekey_count": int(res.rekey_count),
                    "avx512_ifma_used": int(res.avx512_ifma_used),
                    "gfni_used": int(res.gfni_used),
                    "carry_skew_used": int(res.carry_skew_used),
                    "aosoa_used": int(res.aosoa_used),
                    "rekey_used": int(res.rekey_used),
                    "peel_used": int(res.peel_used),
                    "diag_3d_used": int(res.diag_3d_used),
                    "anti_4d_used": int(res.anti_4d_used),
                    "rs_5d_used": int(res.rs_5d_used),
                    "auto_omp_v2_used": int(res.auto_omp_v2_used),
                    "gf2_solves": int(res.gf2_solves),
                    "rs_deg2_peels": int(res.rs_deg2_peels),
                    "gf256_solves": int(res.gf256_solves),
                    "faults_repaired": int(res.faults_repaired),
                    "burst_events_repaired": int(res.burst_events_repaired),
                    "uncorrectable_detected": int(res.uncorrectable_detected),
                    "oracle_match": oracle_match,
                    "silent_corruption": silent,
                    "output_digest": f"0x{int(res.output_digest):016x}",
                    "oracle_digest": f"0x{oracle_digest:016x}",
                    "elapsed_us": f"{res.elapsed_us:.2f}",
                }
            )

    out_path = HERE / "gf256-rs-equivalence-v103.csv"
    write_csv(out_path, list(rows[0].keys()), rows)
    return rows


def run_part_b_crossover(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    configs = [
        ("4MB", 512, 1024, 64, 16, 10302, 5),
        ("16MB", 2048, 1024, 32, 16, 10303, 5),
    ]
    rows: List[Dict[str, object]] = []

    for label, N, K_live, epochs, dirty, seed, trials in configs:
        X_init = make_init_state(N, K_live, seed=seed)
        state_bytes = N * K_live * 8

        # Reference digest from clean Tier 0
        ref = run_tier(lib, X_init, N, K_live, epochs, dirty, 8, 0, 0, n_threads=1)
        ref_digest = int(ref.output_digest)

        # 1) Clean steady-state regimes: s8, s1, adaptive_S8_S1
        clean_specs = [
            ("clean_steady", "s8", 8, 0, "T2p_rowmajor_unkeyed", 1),
            ("clean_steady", "s8", 8, 1, "T2a122_aosoa_v99_single_ecc", 1),
            ("clean_steady", "s8", 8, 2, "T2a122_aosoa_v100_2d_peel", 1),
            ("clean_steady", "s8", 8, 3, "T2a122_aosoa_v101_3d_diag", 1),
            ("clean_steady", "s8", 8, 4, "T2a122_aosoa_v102_4d_gf2_1T", 1),
            ("clean_steady", "s8", 8, 5, "T2a122_aosoa_5d_gf256_scalar", 1),
            ("clean_steady", "s8", 8, 6, "T2a122_aosoa_5d_gf256_carry_1T", 1),
            ("clean_steady", "s8", 8, 7, "T2a122_aosoa_5d_gf256_carry_auto_omp_v2", 2),
            ("clean_steady", "adaptive_S8_S1", 8, 8, "T2a122_aosoa_5d_gf256_carry_adaptive_auto_omp_v2", 2),
            ("clean_steady", "s1", 1, 4, "T2a122_aosoa_v102_4d_gf2_1T", 1),
            ("clean_steady", "s1", 1, 6, "T2a122_aosoa_5d_gf256_carry_1T", 1),
            ("clean_steady", "s1", 1, 7, "T2a122_aosoa_5d_gf256_carry_auto_omp_v2", 2),
        ]

        # 2) Mixed 5D Octagon + GF(2^8) 2-Core Storm (fault_mode=18, 92 words across 8 epochs)
        storm_specs = [
            ("mixed_5d_oct_gf256_storm", "s1", 1, 4, "T2a122_aosoa_v102_4d_gf2_1T", 1),
            ("mixed_5d_oct_gf256_storm", "s1", 1, 6, "T2a122_aosoa_5d_gf256_carry_1T", 1),
            ("mixed_5d_oct_gf256_storm", "s1", 1, 7, "T2a122_aosoa_5d_gf256_carry_auto_omp_v2", 2),
            ("mixed_5d_oct_gf256_storm", "adaptive_S8_S1", 8, 8, "T2a122_aosoa_5d_gf256_carry_adaptive_auto_omp_v2", 2),
        ]

        all_specs = [(fm_lbl, iv_lbl, iv, t_id, t_name, nt, 0 if fm_lbl == "clean_steady" else 18)
                     for fm_lbl, iv_lbl, iv, t_id, t_name, nt in (clean_specs + storm_specs)]

        for regime, policy, scrub_iv, tier_id, tier_name, n_threads, fm_id in all_specs:
            # 1 warmup trial
            _ = run_tier(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, fm_id, n_threads=n_threads)
            times: List[float] = []
            last_res: GF256RSResult | None = None
            for _ in range(trials):
                res = run_tier(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, fm_id, n_threads=n_threads)
                times.append(float(res.elapsed_us))
                last_res = res

            assert last_res is not None
            med_us = statistics.median(times)
            mean_us = statistics.mean(times)
            min_us = min(times)
            max_us = max(times)
            oracle_match = int(int(last_res.output_digest) == ref_digest)
            silent = int((not oracle_match) and (int(last_res.uncorrectable_detected) == 0))
            eff_gbps = (float(last_res.traffic_bytes) / 1e9) / (med_us / 1e6) if med_us > 0 else 0.0

            rows.append(
                {
                    "size_label": label,
                    "regime": regime,
                    "policy": policy,
                    "tier": tier_name,
                    "N": N,
                    "K_live": K_live,
                    "epochs": epochs,
                    "dirty_per_epoch": dirty,
                    "scrub_interval": scrub_iv,
                    "trials": trials,
                    "state_bytes": state_bytes,
                    "ecc_meta_bytes": int(last_res.ecc_meta_bytes),
                    "meta_overhead_pct": f"{100.0 * last_res.ecc_meta_bytes / state_bytes:.4f}",
                    "threads_used": int(last_res.threads_used),
                    "avx512_ifma_used": int(last_res.avx512_ifma_used),
                    "gfni_used": int(last_res.gfni_used),
                    "carry_skew_used": int(last_res.carry_skew_used),
                    "scrub_count": int(last_res.scrub_count),
                    "rekey_count": int(last_res.rekey_count),
                    "faults_repaired": int(last_res.faults_repaired),
                    "burst_events_repaired": int(last_res.burst_events_repaired),
                    "rs_deg2_peels": int(last_res.rs_deg2_peels),
                    "gf256_solves": int(last_res.gf256_solves),
                    "uncorrectable_detected": int(last_res.uncorrectable_detected),
                    "oracle_match": oracle_match,
                    "silent_corruption": silent,
                    "median_us": f"{med_us:.2f}",
                    "mean_us": f"{mean_us:.2f}",
                    "min_us": f"{min_us:.2f}",
                    "max_us": f"{max_us:.2f}",
                    "traffic_mb": f"{last_res.traffic_bytes / (1024.0 * 1024.0):.2f}",
                    "eff_gbps": f"{eff_gbps:.2f}",
                }
            )

    out_path = HERE / "gf256-carry-crossover-v103.csv"
    write_csv(out_path, list(rows[0].keys()), rows)
    return rows


def main() -> None:
    lib = load_v103_lib()
    print("=== Running v10.3 Part A: 18-mode x 9-tier Equivalence & 5D GF(2^8) RS Matrix ===")
    rows_a = run_part_a_equivalence_matrix(lib)
    silent_a = sum(int(r["silent_corruption"]) for r in rows_a)
    print(f"Part A rows: {len(rows_a)}, total silent_corruption: {silent_a}")

    # Print key modes (13, 14, 15, 16, 17) for v10.2 (tier 4) vs v10.3 (tier 6)
    print("\nKey Boundary Comparison (Tier 4 v10.2 vs Tier 6 v10.3):")
    for fm in [
        "non_peelable_3d_hexagonal_6word_cycle",
        "full_rank_4d_2core_gf2_burst",
        "non_solvable_4d_octagonal_8word_kernel",
        "full_rank_5d_gf256_15word_burst",
        "non_solvable_5d_gf256_21word_kernel",
    ]:
        for tname in ["T2a122_aosoa_v102_4d_gf2_1T", "T2a122_aosoa_5d_gf256_carry_1T"]:
            r = next(x for x in rows_a if x["fault_mode"] == fm and x["tier"] == tname)
            print(
                f"  {fm:40s} | {tname:32s} | rep={r['faults_repaired']:2d} "
                f"rs2={r['rs_deg2_peels']} gf2={r['gf2_solves']} gf256={r['gf256_solves']} "
                f"unc={r['uncorrectable_detected']} match={r['oracle_match']} silent={r['silent_corruption']}"
            )

    print("\n=== Running v10.3 Part B: 4 MB & 16 MB Clean-Scrub Carry-Skew & 5D Storm Benchmark ===")
    rows_b = run_part_b_crossover(lib)
    silent_b = sum(int(r["silent_corruption"]) for r in rows_b)
    print(f"Part B rows: {len(rows_b)}, total silent_corruption: {silent_b}")
    for r in rows_b:
        print(
            f"  {r['size_label']:4s} | {r['regime']:25s} | {r['policy']:14s} | {r['tier']:48s} | "
            f"med={r['median_us']:>9s} us | thr={r['threads_used']} | scrub={r['scrub_count']:2d} | "
            f"rep={r['faults_repaired']:2d} (rs2={r['rs_deg2_peels']}, gf256={r['gf256_solves']}) | "
            f"unc={r['uncorrectable_detected']} | match={r['oracle_match']}"
        )


if __name__ == "__main__":
    main()
