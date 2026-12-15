#!/usr/bin/env python3
"""
GPU-Native OS v10.4 (GNO-V104-AOSOA-6D-AESINV-RS-GFNI-122BIT)
Part A: 24-mode x 8-tier equivalence & 6D-Geom vs 6D-AESInv ablation (64 KB, 192 rows)
Part B: 4 MB & 16 MB CPU single-pass + adaptive crossover + GFNI/SWAR/Scalar ablation (7 trials)

All CPU timings are measured on local host (physical_gpu_ready = false).
"""
from __future__ import annotations

import csv
import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
C_SRC = EXP_DIR / "gno_v104_6d_aesinv_rs_gfni_omp.c"
SO_NATIVE = EXP_DIR / "libgno_v104.so"
SO_SWAR = Path("/tmp/libgno_v104_swar.so")
SO_SCALAR = Path("/tmp/libgno_v104_scalar.so")

EQ_CSV = EXP_DIR / "gf256-6d-aesinv-equivalence-v104.csv"
CROSS_CSV = EXP_DIR / "gfni-6d-crossover-v104.csv"

SECRET_K0 = 0x123456789ABCDEF1
SECRET_K1 = 0xFEDCBA987654321F


class GF256RS6DResult(ctypes.Structure):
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
        ("aosoa_used", ctypes.c_int32),
        ("rekey_used", ctypes.c_int32),
        ("peel_used", ctypes.c_int32),
        ("diag_3d_used", ctypes.c_int32),
        ("anti_4d_used", ctypes.c_int32),
        ("gf256_5d_used", ctypes.c_int32),
        ("auto_omp_v2_used", ctypes.c_int32),
        ("threads_used", ctypes.c_int32),
        ("auth_bits", ctypes.c_int32),
        ("gf256_6d_used", ctypes.c_int32),
        ("aesinv_weights_used", ctypes.c_int32),
    ]


MODE_NAMES: Dict[int, str] = {
    0: "clean_no_fault",
    1: "single_word_fault",
    2: "two_word_disjoint",
    3: "four_word_burst",
    4: "eight_word_line_burst",
    5: "rect_2x2_cycle_4w",
    6: "rect_3x3_9w",
    7: "two_row_16w_burst",
    8: "hex_3d_cycle_6w",
    9: "core_4d_2core_10w",
    10: "adv_data_tamper",
    11: "adv_parity_tamper",
    12: "adv_dual_tamper",
    13: "colliding_4d_cycles_8w",
    14: "core_4d_2core_alt_10w",
    15: "octagonal_8word_4d_kernel",
    16: "dense_4x4_16word_tile",
    17: "dense_5x4_20word_5d_kernel",
    18: "dense_6x4_24word_6d_repair",
    19: "hollow_5x5_m1_24word_aesinv",
    20: "dense_5x5_25word_aesinv",
    21: "dense_6x5_30word_aesinv",
    22: "non_solvable_6x6_36word_6d_kernel",
    23: "mixed_6d_aesinv_tile_storm_157w",
}

PART_A_TIERS: List[Tuple[int, str, int]] = [
    (4, "T4_v102_4d_gf2", 1),
    (6, "T6_v103_5d_gfni", 1),
    (9, "T9_v104_6d_geom_gfni", 1),
    (10, "T10_v104_6d_aesinv_scalar", 1),
    (11, "T11_v104_6d_aesinv_gfni_1T", 1),
    (12, "T12_v104_6d_aesinv_auto_omp", 1),
    (13, "T13_v104_6d_aesinv_adapt_s8", 8),
    (13, "T13_v104_6d_aesinv_adapt_s1", 1),
]


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def pure_python_oracle_digest(X_init: np.ndarray, epochs: int, dirty_per_epoch: int) -> int:
    """Independent Pure-Python exact scalar reference implementation (zero C/NumPy math)."""
    N, K_live = X_init.shape
    state = [[int(X_init[i, p]) for p in range(K_live)] for i in range(N)]
    for ep in range(epochs):
        for m in range(dirty_per_epoch):
            p = (ep * dirty_per_epoch + m) % K_live
            base = (0x9E3779B97F4A7C15 + ep * 31 + p) & 0xFFFFFFFFFFFFFFFF
            for i in range(N):
                delta = (base + i * 7) & 0xFFFFFFFFFFFFFFFF
                state[i][p] ^= delta
    h = 0xCBF29CE484222325
    for i in range(N):
        for p in range(K_live):
            h = _splitmix64(h ^ state[i][p])
    return h


def compile_libs() -> Tuple[ctypes.CDLL, ctypes.CDLL, ctypes.CDLL]:
    cmds = [
        (SO_NATIVE, ["-O3", "-march=native", "-fopenmp"]),
        (SO_SWAR, ["-O3", "-march=native", "-mno-gfni", "-fopenmp"]),
        (SO_SCALAR, ["-O3", "-mno-avx512ifma", "-mno-gfni", "-fopenmp"]),
    ]
    for out_so, flags in cmds:
        cmd = ["gcc", *flags, "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(C_SRC), "-o", str(out_so)]
        subprocess.run(cmd, check=True)
    libs = []
    for out_so, _ in cmds:
        lib = ctypes.CDLL(str(out_so))
        lib.gno_v104_run_6d_aesinv_rs.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(GF256RS6DResult),
        ]
        lib.gno_v104_run_6d_aesinv_rs.restype = ctypes.c_int
        libs.append(lib)
    return libs[0], libs[1], libs[2]


def run_c(
    lib: ctypes.CDLL,
    X: np.ndarray,
    epochs: int,
    dirty: int,
    scrub_iv: int,
    tier: int,
    fault_mode: int,
    n_threads: int = 2,
) -> GF256RS6DResult:
    N, K = X.shape
    res = GF256RS6DResult()
    rc = lib.gno_v104_run_6d_aesinv_rs(
        N, K, epochs, dirty, scrub_iv, tier, fault_mode, n_threads,
        SECRET_K0, SECRET_K1,
        X.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v104_run_6d_aesinv_rs failed rc={rc}")
    return res


def run_part_a(lib_native: ctypes.CDLL, lib_swar: ctypes.CDLL, lib_scalar: ctypes.CDLL) -> int:
    N, K, EP, DIRTY = 64, 128, 24, 2
    rng = np.random.default_rng(20261215)
    X = rng.integers(0, 1 << 64, size=(N, K), dtype=np.uint64)
    oracle = pure_python_oracle_digest(X, EP, DIRTY)
    print(f"[Part A] 64x128 (64 KB) Pure-Python oracle digest: 0x{oracle:016x}")

    rows = []
    for fm in range(24):
        for tier, label, sc_iv in PART_A_TIERS:
            r = run_c(lib_native, X, EP, DIRTY, sc_iv, tier, fm, n_threads=2)
            ora_ok = int(r.output_digest == oracle)
            silent = int(ora_ok == 0 and r.uncorrectable_detected == 0)
            rows.append({
                "fault_mode": fm,
                "mode_name": MODE_NAMES[fm],
                "tier_id": tier,
                "tier_label": label,
                "scrub_interval": sc_iv,
                "ecc_meta_bytes": r.ecc_meta_bytes,
                "faults_repaired": r.faults_repaired,
                "uncorrectable_detected": r.uncorrectable_detected,
                "gf2_solves": r.gf2_solves,
                "gf256_solves": r.gf256_solves,
                "gf256_6d_used": r.gf256_6d_used,
                "aesinv_weights_used": r.aesinv_weights_used,
                "oracle_match": ora_ok,
                "silent_corruption": silent,
                "output_digest": f"0x{r.output_digest:016x}",
            })
            assert silent == 0, f"Silent corruption on fm={fm}, tier={label}!"

    with EQ_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Part A] Wrote {len(rows)} rows to {EQ_CSV.name} (0 silent corruptions)")

    # Cross-ISA bit-exact verification across all 24 modes
    for fm in range(24):
        r_g = run_c(lib_native, X, EP, DIRTY, 1, 11, fm, n_threads=1)
        r_w = run_c(lib_swar, X, EP, DIRTY, 1, 11, fm, n_threads=1)
        r_s = run_c(lib_scalar, X, EP, DIRTY, 1, 11, fm, n_threads=1)
        r_t10 = run_c(lib_native, X, EP, DIRTY, 1, 10, fm, n_threads=1)
        assert (r_g.output_digest == r_w.output_digest == r_s.output_digest == r_t10.output_digest), f"ISA mismatch M{fm}"
        assert (r_g.faults_repaired == r_w.faults_repaired == r_s.faults_repaired == r_t10.faults_repaired), f"ISA rep mismatch M{fm}"
    print("[Part A] Cross-ISA bit-exact check (GFNI == SWAR == Scalar == T10) across all 24 modes: PASS")
    return oracle


def bench_trials(
    lib: ctypes.CDLL,
    X: np.ndarray,
    epochs: int,
    dirty: int,
    sc_iv: int,
    tier: int,
    fm: int,
    nt: int,
    trials: int = 7,
) -> Tuple[float, float, float, GF256RS6DResult]:
    # 1 warmup
    last = run_c(lib, X, epochs, dirty, sc_iv, tier, fm, n_threads=nt)
    times = []
    for _ in range(trials):
        last = run_c(lib, X, epochs, dirty, sc_iv, tier, fm, n_threads=nt)
        times.append(last.elapsed_us)
    arr = np.array(times, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(np.percentile(arr, 99)), last


def run_part_b(lib_native: ctypes.CDLL, lib_swar: ctypes.CDLL, lib_scalar: ctypes.CDLL) -> None:
    configs = [
        ("4MB", 512, 1024, 32, 4),
        ("16MB", 2048, 1024, 32, 4),
    ]
    rows = []
    for size_lbl, N, K, EP, DIRTY in configs:
        rng = np.random.default_rng(20261215 + N)
        X = rng.integers(0, 1 << 64, size=(N, K), dtype=np.uint64)
        clean_ref = run_c(lib_native, X, EP, DIRTY, 8, 11, 0, n_threads=1).output_digest

        cases = [
            ("clean_steady", 0, "v10.2_4D_s8_1T", "native", lib_native, 4, 8, 1),
            ("clean_steady", 0, "v10.3_5D_GFNI_s8_1T", "native", lib_native, 6, 8, 1),
            ("clean_steady", 0, "v10.4_6D_Geom_GFNI_s8_1T", "native", lib_native, 9, 8, 1),
            ("clean_steady", 0, "v10.4_6D_AESInv_GFNI_s8_1T", "native", lib_native, 11, 8, 1),
            ("clean_steady", 0, "v10.4_6D_AESInv_AUTO_OMP_s8", "native", lib_native, 12, 8, 2),
            ("clean_steady", 0, "v10.4_6D_AESInv_Adapt_s8", "native", lib_native, 13, 8, 2),
            ("clean_steady", 0, "v10.4_6D_AESInv_SWAR_s8_1T", "mno_gfni", lib_swar, 11, 8, 1),
            ("clean_steady", 0, "v10.4_6D_AESInv_Scalar_s8_1T", "scalar", lib_scalar, 11, 8, 1),
            ("mixed_6d_storm_157w", 23, "v10.3_5D_GFNI_s1_1T", "native", lib_native, 6, 1, 1),
            ("mixed_6d_storm_157w", 23, "v10.4_6D_Geom_GFNI_s1_1T", "native", lib_native, 9, 1, 1),
            ("mixed_6d_storm_157w", 23, "v10.4_6D_AESInv_GFNI_s1_1T", "native", lib_native, 11, 1, 1),
            ("mixed_6d_storm_157w", 23, "v10.4_6D_AESInv_AUTO_OMP_s1", "native", lib_native, 12, 1, 2),
            ("mixed_6d_storm_157w", 23, "v10.4_6D_AESInv_Adapt_S8_S1", "native", lib_native, 13, 8, 2),
            ("mixed_6d_storm_157w", 23, "v10.4_6D_AESInv_SWAR_Adapt", "mno_gfni", lib_swar, 13, 8, 2),
            ("mixed_6d_storm_157w", 23, "v10.4_6D_AESInv_Scalar_Adapt", "scalar", lib_scalar, 13, 8, 2),
        ]
        for wl, fm, lbl, lib_tag, lib, tier, sc_iv, nt in cases:
            p50, p95, p99, r = bench_trials(lib, X, EP, DIRTY, sc_iv, tier, fm, nt, trials=7)
            ora_ok = int(r.output_digest == clean_ref)
            rows.append({
                "size": size_lbl,
                "N": N,
                "K_live": K,
                "workload": wl,
                "config": lbl,
                "build": lib_tag,
                "tier_id": tier,
                "scrub_interval": sc_iv,
                "threads_used": r.threads_used,
                "p50_us": round(p50, 2),
                "p95_us": round(p95, 2),
                "p99_us": round(p99, 2),
                "faults_repaired": r.faults_repaired,
                "uncorrectable_detected": r.uncorrectable_detected,
                "gf256_solves": r.gf256_solves,
                "oracle_match": ora_ok,
                "ecc_meta_bytes": r.ecc_meta_bytes,
                "physical_gpu_ready": 0,
            })
            print(
                f"  [{size_lbl} {wl:20s}] {lbl:30s}: p50={p50:9.2f} us (p95={p95:9.2f}) "
                f"rep={r.faults_repaired:3d} det={r.uncorrectable_detected:2d} gf256={r.gf256_solves} ora={ora_ok}"
            )

    with CROSS_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Part B] Wrote {len(rows)} rows to {CROSS_CSV.name}")


def main() -> None:
    print(f"Host: {platform.platform()} | Python {sys.version.split()[0]} | physical_gpu_ready=false")
    lib_n, lib_w, lib_s = compile_libs()
    run_part_a(lib_n, lib_w, lib_s)
    run_part_b(lib_n, lib_w, lib_s)


if __name__ == "__main__":
    main()
