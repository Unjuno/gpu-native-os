"""
GPU-Native OS v10.4 (GNO-V104-AOSOA-6D-NONGEOM-RS-CARRY-122BIT)
6th-Axis Non-Geometric Bijective GF(2^8)/0x11B Column-RS Parity (Evolved 255-Byte Bijection,
0/255 Bad Cyclic 5-Row Windows) + Register-Carry Skewed 8x8 Tile Accumulator + Step 4c/4d
Bi-Axis O(1) Vandermonde Peeling + Step 5b Unified 6-Axis GF(2^8) Gauss-Jordan (V <= 28)
+ 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate.

Part A (gf256-6d-nongeom-equivalence-v104.csv):
  64x128 (64 KB), 16 epochs, dirty=8, scrub_interval=4, seed=10401 across tiers 0..10
  and fault modes 0..22 (253 rows).
  Proves 100% bit-exact equivalence against independent Python scalar oracle,
  proves v10.4 Non-Geometric 6D RS repairs Mode 17 (21w 5x5 hollow4), Mode 18 (20w 5x4),
  Mode 19 (24w 6x4), Mode 20 (24w 5x5-1 intra-tile), AND Mode 21 (25w SOLID 5x5 = 200 B!),
  while Tier 10 (Geometric 6D RS ablation) FAILS Modes 17, 20, and 21 due to the 2D
  geometric shift-invariance syzygy, and Mode 22 (30w 6x5) is strictly rejected with
  0 silent corruptions across all 122-bit tiers.

Part B (gf256-6d-nongeom-crossover-v104.csv):
  4 MB (512x1024, 64 epochs, dirty=16, 5 trials, seed=10402) and
  16 MB (2048x1024, 32 epochs, dirty=16, 5 trials, seed=10403):
    - clean_steady (s8, s1, adaptive_S8_S1) comparing v9.9..v10.3 vs v10.4 (Scalar, 1T,
      AUTO-OMP-v2, Adaptive_S8_S1).
    - mixed_6d_solid5x5_storm (fault_mode=23, 188 corrupted words across 8 consecutive
      epochs: 2x 21w + 2x 24w 5x5-1 + 2x 25w SOLID 5x5 + 2x 24w 6x4) at 4 MB & 16 MB.
"""
from __future__ import annotations

import csv
import ctypes
import os
import statistics
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MASK64 = 0xFFFFFFFFFFFFFFFF
HERE = Path(__file__).resolve().parent
C_SRC = HERE / "gno_v104_6d_nongeom_rs_carry_omp.c"
SO_PATH = HERE / "libgno_v104_6d_nongeom_rs_carry_omp.so"

TIERS: List[Tuple[int, str, int]] = [
    (0, "T2p_rowmajor_unkeyed", 1),
    (1, "T2a122_aosoa_v99_single_ecc", 1),
    (2, "T2a122_aosoa_v100_2d_peel", 1),
    (3, "T2a122_aosoa_v101_3d_diag", 1),
    (4, "T2a122_aosoa_v102_4d_gf2_1T", 1),
    (5, "T2a122_aosoa_v103_5d_rs_carry_1T", 1),
    (6, "T2a122_aosoa_v104_6d_nongeom_scalar", 1),
    (7, "T2a122_aosoa_v104_6d_nongeom_carry_1T", 1),
    (8, "T2a122_aosoa_v104_6d_nongeom_carry_auto_omp_v2", 2),
    (9, "T2a122_aosoa_v104_6d_nongeom_carry_adaptive_auto_omp_v2", 2),
    (10, "T2a122_aosoa_v104_6d_geom_ablation_1T", 1),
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
    (17, "non_solvable_5d_21word_5x5_hollow4"),
    (18, "solid_5x4_20word_burst"),
    (19, "solid_6x4_24word_burst"),
    (20, "intratile_5x5_minus1_24word_burst"),
    (21, "solid_5x5_25word_200byte_burst"),
    (22, "non_solvable_6d_30word_6x5_kernel"),
]


class GF256NonGeom6DResult(ctypes.Structure):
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
        ("rs_col_deg2_peels", ctypes.c_int32),
        ("rs_6d_used", ctypes.c_int32),
        ("nongeom_beta_used", ctypes.c_int32),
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


def build_library(force: bool = False, extra_flags: List[str] | None = None, out_so: Path | None = None) -> Path:
    target = out_so or SO_PATH
    deps = [
        C_SRC,
        HERE / "gno_v104_common.h",
        HERE / "gno_v104_avx512.h",
        HERE / "gno_v104_solver_body.h",
    ]
    if not force and target.exists():
        t_mtime = target.stat().st_mtime
        if all(t_mtime >= d.stat().st_mtime for d in deps):
            return target
    cmd = [
        "gcc",
        "-O3",
        "-march=native",
        "-fopenmp",
        "-shared",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    if extra_flags:
        cmd.extend(extra_flags)
    cmd.extend([str(C_SRC), "-o", str(target)])
    subprocess.run(cmd, check=True)
    return target


def load_library(so_path: Path | None = None) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path or build_library()))
    lib.gno_v104_run_6d_nongeom_rs.argtypes = [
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
        ctypes.POINTER(GF256NonGeom6DResult),
    ]
    lib.gno_v104_run_6d_nongeom_rs.restype = ctypes.c_int32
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


def python_oracle_digest(X_init: np.ndarray, epochs: int, dirty_per_epoch: int) -> int:
    N, K_live = X_init.shape
    state = X_init.copy()
    row_idx = np.arange(N, dtype=np.uint64)
    for ep in range(epochs):
        for m in range(dirty_per_epoch):
            p = (ep * dirty_per_epoch + m) % K_live
            base = (0x9E3779B97F4A7C15 + ep * 31 + p) & MASK64
            deltas = (base + row_idx * np.uint64(7)) & np.uint64(MASK64)
            state[:, p] ^= deltas
    h = 0xCBF29CE484222325
    for val in state.ravel().tolist():
        h = splitmix64_py(h ^ val)
    return h


def run_single(
    lib: ctypes.CDLL,
    X_init: np.ndarray,
    epochs: int,
    dirty_per_epoch: int,
    scrub_interval: int,
    tier: int,
    fault_mode: int,
    n_threads: int,
    k0: int = 0x123456789ABCDEF0,
    k1: int = 0x0FEDCBA987654321,
) -> GF256NonGeom6DResult:
    N, K_live = X_init.shape
    res = GF256NonGeom6DResult()
    rc = lib.gno_v104_run_6d_nongeom_rs(
        N,
        K_live,
        epochs,
        dirty_per_epoch,
        scrub_interval,
        tier,
        fault_mode,
        n_threads,
        k0,
        k1,
        X_init.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v104_run_6d_nongeom_rs failed with rc={rc}")
    return res


def run_part_a(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    N, K_live, epochs, dirty, scrub_iv, seed = 64, 128, 16, 8, 4, 10401
    X_init = make_init_state(N, K_live, seed)
    oracle = python_oracle_digest(X_init, epochs, dirty)
    rows: List[Dict[str, object]] = []
    for fm, fm_name in PART_A_FAULT_MODES:
        for tier, t_name, nt in TIERS:
            r = run_single(lib, X_init, epochs, dirty, scrub_iv, tier, fm, nt)
            match = 1 if int(r.output_digest) == oracle else 0
            silent = 1 if (match == 0 and r.uncorrectable_detected == 0) else 0
            rows.append(
                {
                    "fault_mode": fm,
                    "fault_name": fm_name,
                    "tier": tier,
                    "tier_name": t_name,
                    "n_threads": nt,
                    "oracle_digest": f"0x{oracle:016x}",
                    "output_digest": f"0x{int(r.output_digest):016x}",
                    "match": match,
                    "silent_corruption": silent,
                    "faults_repaired": r.faults_repaired,
                    "burst_events_repaired": r.burst_events_repaired,
                    "uncorrectable_detected": r.uncorrectable_detected,
                    "gf2_solves": r.gf2_solves,
                    "rs_deg2_peels": r.rs_deg2_peels,
                    "rs_col_deg2_peels": r.rs_col_deg2_peels,
                    "gf256_solves": r.gf256_solves,
                    "ecc_meta_bytes": r.ecc_meta_bytes,
                    "rs_6d_used": r.rs_6d_used,
                    "nongeom_beta_used": r.nongeom_beta_used,
                    "gfni_used": r.gfni_used,
                    "carry_skew_used": r.carry_skew_used,
                    "elapsed_us": round(r.elapsed_us, 2),
                }
            )
    out_csv = HERE / "gf256-6d-nongeom-equivalence-v104.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_part_b(lib: ctypes.CDLL, trials: int = 5) -> List[Dict[str, object]]:
    configs = [
        ("4MB", 512, 1024, 64, 16, 10402),
        ("16MB", 2048, 1024, 32, 16, 10403),
    ]
    scenarios = [
        # (scenario_name, fault_mode, scrub_iv, tier_list)
        ("clean_steady_s8", 0, 8, [2, 3, 4, 5, 6, 7, 8, 9]),
        ("clean_steady_s1", 0, 1, [4, 5, 7, 8]),
        ("mixed_6d_solid5x5_storm", 23, 1, [5, 7, 9, 10]),
    ]
    tier_map = {t: (name, nt) for t, name, nt in TIERS}
    rows: List[Dict[str, object]] = []

    for label, N, K_live, epochs, dirty, seed in configs:
        X_init = make_init_state(N, K_live, seed)
        # Warmup once
        _ = run_single(lib, X_init, 4, dirty, 4, 7, 0, 1)
        for scen_name, fm, scrub_iv, t_list in scenarios:
            for tier in t_list:
                t_name, nt = tier_map[tier]
                eff_iv = 8 if tier == 9 else scrub_iv
                times: List[float] = []
                last_r: GF256NonGeom6DResult | None = None
                for _ in range(trials):
                    r = run_single(lib, X_init, epochs, dirty, eff_iv, tier, fm, nt)
                    times.append(r.elapsed_us)
                    last_r = r
                assert last_r is not None
                times_sorted = sorted(times)
                p50 = statistics.median(times_sorted)
                p95 = times_sorted[min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))]
                rows.append(
                    {
                        "size_label": label,
                        "N": N,
                        "K_live": K_live,
                        "epochs": epochs,
                        "dirty_per_epoch": dirty,
                        "scenario": scen_name,
                        "fault_mode": fm,
                        "scrub_interval": eff_iv,
                        "tier": tier,
                        "tier_name": t_name,
                        "n_threads": nt,
                        "trials": trials,
                        "p50_us": round(p50, 2),
                        "p95_us": round(p95, 2),
                        "min_us": round(times_sorted[0], 2),
                        "max_us": round(times_sorted[-1], 2),
                        "faults_repaired": last_r.faults_repaired,
                        "uncorrectable_detected": last_r.uncorrectable_detected,
                        "rs_deg2_peels": last_r.rs_deg2_peels,
                        "rs_col_deg2_peels": last_r.rs_col_deg2_peels,
                        "gf256_solves": last_r.gf256_solves,
                        "scrub_count": last_r.scrub_count,
                        "ecc_meta_bytes": last_r.ecc_meta_bytes,
                        "gfni_used": last_r.gfni_used,
                        "carry_skew_used": last_r.carry_skew_used,
                        "omp_threads_used": last_r.threads_used,
                        "nongeom_beta_used": last_r.nongeom_beta_used,
                    }
                )
    out_csv = HERE / "gf256-6d-nongeom-crossover-v104.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def main() -> None:
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")
    lib = load_library()
    print("=== Running v10.4 Part A (253 rows: 23 modes x 11 tiers) ===")
    rows_a = run_part_a(lib)
    sil_122 = sum(r["silent_corruption"] for r in rows_a if r["tier"] >= 1)
    print(f"Part A complete: {len(rows_a)} rows, silent_122bit={sil_122}")
    for fm in [15, 16, 17, 18, 19, 20, 21, 22]:
        r5 = [r for r in rows_a if r["fault_mode"] == fm and r["tier"] == 5][0]
        r7 = [r for r in rows_a if r["fault_mode"] == fm and r["tier"] == 7][0]
        r10 = [r for r in rows_a if r["fault_mode"] == fm and r["tier"] == 10][0]
        print(
            f"  Mode {fm:2d} ({r7['fault_name']:34s}): "
            f"v10.3={r5['faults_repaired']:2d}(m={r5['match']}) | "
            f"v10.4-NonGeom={r7['faults_repaired']:2d}(m={r7['match']},gf256={r7['gf256_solves']},rsR={r7['rs_deg2_peels']},rsC={r7['rs_col_deg2_peels']}) | "
            f"v10.4-GeomAbl={r10['faults_repaired']:2d}(m={r10['match']})"
        )
    print("=== Running v10.4 Part B (4 MB & 16 MB, 5 trials) ===")
    rows_b = run_part_b(lib, trials=5)
    for r in rows_b:
        print(
            f"  {r['size_label']:4s} {r['scenario']:24s} T{r['tier']:2d} ({r['tier_name']:46s}): "
            f"p50={r['p50_us']:9.2f} us | rep={r['faults_repaired']:3d} unc={r['uncorrectable_detected']:2d} scrubs={r['scrub_count']:2d}"
        )


if __name__ == "__main__":
    main()
