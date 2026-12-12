"""
GPU-Native OS v10.2 (GNO-V102-AOSOA-4D-ANTIDIAG-GF2-AUTO-OMP-V2-122BIT)
4D Anti-Diagonal Peeling + Bounded 64-Bit-Parallel GF(2) Gaussian Elimination ECC Solver
& Contention-Aware Adaptive OpenMP Dispatch (AUTO-OMP-v2) on 8x8 Tiled-AoSoA.

Part A (antidiag-gf2-equivalence-v102.csv):
  64x128 (64 KB), 16 epochs, dirty=8, scrub_interval=4, seed=10201 across tiers 0..7
  (n_threads=2 for AUTO-OMP-v2 tiers 6 & 7) and fault modes 0..15 (128 rows).
  Proves 100% bit-exact equivalence against independent Python scalar oracle,
  proves v10.2 repairs the 6-word 3D hexagonal cycle (mode 13, via Step 4b 4D anti-diag peel)
  and the 10-word 5x5 full-rank 4D 2-core (mode 14, via Step 5 GF(2) Gauss-Jordan, gf2_solves=1)
  where v9.9, v10.0, and v10.1 ALL fail, and proves 0 silent corruption on all 4 adversarial /
  rank-deficient 4D octagonal kernel boundary modes (modes 10, 11, 12, 15).

Part B (contention-omp-crossover-v102.csv):
  4 MB (512x1024, 64 epochs, dirty=16, 5 trials, seed=10202) and
  16 MB (2048x1024, 32 epochs, dirty=16, 5 trials, seed=10203):
    - clean_steady (s8, s1, adaptive_S8_S1) comparing T2p_rowmajor_unkeyed,
      T2a122_aosoa_v99_single_ecc, T2a122_aosoa_v100_2d_peel, T2a122_aosoa_v101_3d_diag,
      T2a122_aosoa_4d_gf2_simd_1T, T2a122_aosoa_4d_gf2_auto_omp_v2, and
      T2a122_aosoa_4d_gf2_adaptive_auto_omp_v2.
    - mixed_4d_cycle_storm (fault_mode=16, 40 corrupted words across 8 epochs) at 4 MB & 16 MB.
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
C_SRC = HERE / "gno_v102_4d_antidiag_gf2_omp.c"
SO_PATH = HERE / "libgno_v102.so"

TIERS: List[Tuple[int, str, int]] = [
    (0, "T2p_rowmajor_unkeyed", 1),
    (1, "T2a122_aosoa_v99_single_ecc", 1),
    (2, "T2a122_aosoa_v100_2d_peel", 1),
    (3, "T2a122_aosoa_v101_3d_diag", 1),
    (4, "T2a122_aosoa_4d_gf2_scalar", 1),
    (5, "T2a122_aosoa_4d_gf2_simd_1T", 1),
    (6, "T2a122_aosoa_4d_gf2_auto_omp_v2", 2),
    (7, "T2a122_aosoa_4d_gf2_adaptive_auto_omp_v2", 2),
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
]


class AntiDiagGF2Result(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("ecc_meta_bytes", ctypes.c_uint64),
        ("traffic_bytes", ctypes.c_uint64),
        ("faults_repaired", ctypes.c_int32),
        ("burst_events_repaired", ctypes.c_int32),
        ("uncorrectable_detected", ctypes.c_int32),
        ("gf2_solves", ctypes.c_int32),
        ("scrub_count", ctypes.c_int32),
        ("rekey_count", ctypes.c_int32),
        ("avx512_ifma_used", ctypes.c_int32),
        ("aosoa_used", ctypes.c_int32),
        ("rekey_used", ctypes.c_int32),
        ("peel_used", ctypes.c_int32),
        ("diag_3d_used", ctypes.c_int32),
        ("anti_4d_used", ctypes.c_int32),
        ("auto_omp_v2_used", ctypes.c_int32),
        ("threads_used", ctypes.c_int32),
        ("auth_bits", ctypes.c_int32),
    ]


def load_v102_lib() -> ctypes.CDLL:
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")
    if not SO_PATH.exists():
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
                str(SO_PATH),
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(SO_PATH))
    lib.gno_v102_run_4d_antidiag_gf2.argtypes = [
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
        ctypes.POINTER(AntiDiagGF2Result),
    ]
    lib.gno_v102_run_4d_antidiag_gf2.restype = ctypes.c_int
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


def python_v102_oracle(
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
) -> AntiDiagGF2Result:
    out = AntiDiagGF2Result()
    rc = lib.gno_v102_run_4d_antidiag_gf2(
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
        raise RuntimeError(f"gno_v102_run_4d_antidiag_gf2 failed with rc={rc}")
    return out


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_part_a_equivalence_matrix(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    N, K_live, epochs, dirty, scrub_iv = 64, 128, 16, 8, 4
    X_init = make_init_state(N, K_live, seed=10201)
    oracle_digest = python_v102_oracle(X_init, N, K_live, epochs, dirty)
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
                    "meta_overhead_pct": f"{100.0 * res.ecc_meta_bytes / state_bytes:.3f}",
                    "scrub_count": int(res.scrub_count),
                    "rekey_count": int(res.rekey_count),
                    "avx512_ifma_used": int(res.avx512_ifma_used),
                    "aosoa_used": int(res.aosoa_used),
                    "rekey_used": int(res.rekey_used),
                    "peel_used": int(res.peel_used),
                    "diag_3d_used": int(res.diag_3d_used),
                    "anti_4d_used": int(res.anti_4d_used),
                    "auto_omp_v2_used": int(res.auto_omp_v2_used),
                    "gf2_solves": int(res.gf2_solves),
                    "faults_repaired": int(res.faults_repaired),
                    "burst_events_repaired": int(res.burst_events_repaired),
                    "uncorrectable_detected": int(res.uncorrectable_detected),
                    "oracle_match": oracle_match,
                    "silent_corruption": silent,
                    "output_digest_hex": f"0x{int(res.output_digest):016x}",
                    "elapsed_us": f"{res.elapsed_us:.2f}",
                }
            )
    return rows


def _benchmark_config(
    lib: ctypes.CDLL,
    X_init: np.ndarray,
    N: int,
    K_live: int,
    epochs: int,
    dirty: int,
    scrub_iv: int,
    tier_id: int,
    fault_mode: int,
    n_threads: int,
    oracle_digest: int,
    trials: int,
) -> Tuple[float, float, AntiDiagGF2Result, int]:
    # Warmup trial
    _ = run_tier(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, fault_mode, n_threads=n_threads)
    latencies: List[float] = []
    last_res = None
    all_match = 1
    for _ in range(trials):
        res = run_tier(
            lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, fault_mode, n_threads=n_threads
        )
        latencies.append(float(res.elapsed_us))
        if int(res.output_digest) != oracle_digest:
            all_match = 0
        last_res = res
    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))]
    assert last_res is not None
    return p50, p95, last_res, all_match


def run_part_b_contention_omp_crossover_benchmark(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    size_configs = [
        ("4MB", 512, 1024, 64, 16, 5, 10202),
        ("16MB", 2048, 1024, 32, 16, 5, 10203),
    ]

    for size_label, N, K_live, epochs, dirty, trials, seed in size_configs:
        X_init = make_init_state(N, K_live, seed=seed)
        if N * K_live <= 512 * 1024:
            oracle_digest = python_v102_oracle(X_init, N, K_live, epochs, dirty)
        else:
            r_ref0 = run_tier(lib, X_init, N, K_live, epochs, dirty, 8, 0, 0, n_threads=1)
            r_ref4 = run_tier(lib, X_init, N, K_live, epochs, dirty, 8, 4, 0, n_threads=1)
            assert int(r_ref0.output_digest) == int(r_ref4.output_digest), "16MB scalar/rowmajor mismatch"
            oracle_digest = int(r_ref0.output_digest)

        state_bytes = N * K_live * 8
        t2p_p50_by_iv: Dict[int, float] = {}
        v99_p50_by_iv: Dict[int, float] = {}
        v100_p50_by_iv: Dict[int, float] = {}
        v101_p50_by_iv: Dict[int, float] = {}
        simd1t_p50_by_iv: Dict[int, float] = {}

        # 1. clean_steady at s8 and s1
        for scrub_iv in (8, 1):
            for tier_id, tier_name, n_threads in (
                (0, "T2p_rowmajor_unkeyed", 1),
                (1, "T2a122_aosoa_v99_single_ecc", 1),
                (2, "T2a122_aosoa_v100_2d_peel", 1),
                (3, "T2a122_aosoa_v101_3d_diag", 1),
                (5, "T2a122_aosoa_4d_gf2_simd_1T", 1),
                (6, "T2a122_aosoa_4d_gf2_auto_omp_v2", 2),
            ):
                p50, p95, res, all_match = _benchmark_config(
                    lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, 0, n_threads, oracle_digest, trials
                )
                if tier_id == 0:
                    t2p_p50_by_iv[scrub_iv] = p50
                elif tier_id == 1:
                    v99_p50_by_iv[scrub_iv] = p50
                elif tier_id == 2:
                    v100_p50_by_iv[scrub_iv] = p50
                elif tier_id == 3:
                    v101_p50_by_iv[scrub_iv] = p50
                elif tier_id == 5:
                    simd1t_p50_by_iv[scrub_iv] = p50

                rows.append(
                    {
                        "size_label": size_label,
                        "scenario": "clean_steady",
                        "state_bytes": state_bytes,
                        "scrub_policy": f"s{scrub_iv}",
                        "tier": tier_name,
                        "threads_used": int(res.threads_used),
                        "auth_bits": int(res.auth_bits),
                        "ecc_meta_bytes": int(res.ecc_meta_bytes),
                        "meta_overhead_pct": f"{100.0 * res.ecc_meta_bytes / state_bytes:.3f}",
                        "scrub_count": int(res.scrub_count),
                        "rekey_count": int(res.rekey_count),
                        "traffic_bytes": int(res.traffic_bytes),
                        "p50_us": f"{p50:.2f}",
                        "p95_us": f"{p95:.2f}",
                        "speedup_vs_1t_4d": f"{simd1t_p50_by_iv[scrub_iv] / p50:.3f}" if tier_id >= 5 else "n/a",
                        "speedup_vs_v101": f"{v101_p50_by_iv[scrub_iv] / p50:.3f}" if tier_id >= 3 else "n/a",
                        "speedup_vs_v100": f"{v100_p50_by_iv[scrub_iv] / p50:.3f}" if tier_id >= 2 else "n/a",
                        "speedup_vs_v99": f"{v99_p50_by_iv[scrub_iv] / p50:.3f}" if tier_id >= 1 else "n/a",
                        "overhead_vs_t2p_ratio": f"{p50 / t2p_p50_by_iv[scrub_iv]:.3f}",
                        "gf2_solves": int(res.gf2_solves),
                        "faults_repaired": int(res.faults_repaired),
                        "burst_events_repaired": int(res.burst_events_repaired),
                        "uncorrectable_detected": int(res.uncorrectable_detected),
                        "oracle_match": all_match,
                        "trials": trials,
                    }
                )

        # adaptive_S8_S1 in clean_steady (AUTO-OMP-v2)
        p50, p95, res, all_match = _benchmark_config(
            lib, X_init, N, K_live, epochs, dirty, 8, 7, 0, 2, oracle_digest, trials
        )
        rows.append(
            {
                "size_label": size_label,
                "scenario": "clean_steady",
                "state_bytes": state_bytes,
                "scrub_policy": "adaptive_S8_S1",
                "tier": "T2a122_aosoa_4d_gf2_adaptive_auto_omp_v2",
                "threads_used": int(res.threads_used),
                "auth_bits": int(res.auth_bits),
                "ecc_meta_bytes": int(res.ecc_meta_bytes),
                "meta_overhead_pct": f"{100.0 * res.ecc_meta_bytes / state_bytes:.3f}",
                "scrub_count": int(res.scrub_count),
                "rekey_count": int(res.rekey_count),
                "traffic_bytes": int(res.traffic_bytes),
                "p50_us": f"{p50:.2f}",
                "p95_us": f"{p95:.2f}",
                "speedup_vs_1t_4d": f"{simd1t_p50_by_iv[8] / p50:.3f}",
                "speedup_vs_v101": f"{v101_p50_by_iv[8] / p50:.3f}",
                "speedup_vs_v100": f"{v100_p50_by_iv[8] / p50:.3f}",
                "speedup_vs_v99": f"{v99_p50_by_iv[8] / p50:.3f}",
                "overhead_vs_t2p_ratio": f"{p50 / t2p_p50_by_iv[8]:.3f}",
                "gf2_solves": int(res.gf2_solves),
                "faults_repaired": int(res.faults_repaired),
                "burst_events_repaired": int(res.burst_events_repaired),
                "uncorrectable_detected": int(res.uncorrectable_detected),
                "oracle_match": all_match,
                "trials": trials,
            }
        )

        # 2. mixed_4d_cycle_storm (fault_mode = 16, 40 corrupted words across 8 epochs)
        storm_configs = [
            (1, "T2a122_aosoa_v99_single_ecc", 1, "s1", 1),
            (2, "T2a122_aosoa_v100_2d_peel", 1, "s1", 1),
            (3, "T2a122_aosoa_v101_3d_diag", 1, "s1", 1),
            (6, "T2a122_aosoa_4d_gf2_auto_omp_v2", 8, "s8", 2),
            (6, "T2a122_aosoa_4d_gf2_auto_omp_v2", 1, "s1", 2),
            (7, "T2a122_aosoa_4d_gf2_adaptive_auto_omp_v2", 8, "adaptive_S8_S1", 2),
        ]
        for tier_id, tier_name, scrub_iv, policy_label, n_threads in storm_configs:
            p50, p95, res, all_match = _benchmark_config(
                lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, 16, n_threads, oracle_digest, trials
            )
            rows.append(
                {
                    "size_label": size_label,
                    "scenario": "mixed_4d_cycle_storm",
                    "state_bytes": state_bytes,
                    "scrub_policy": policy_label,
                    "tier": tier_name,
                    "threads_used": int(res.threads_used),
                    "auth_bits": int(res.auth_bits),
                    "ecc_meta_bytes": int(res.ecc_meta_bytes),
                    "meta_overhead_pct": f"{100.0 * res.ecc_meta_bytes / state_bytes:.3f}",
                    "scrub_count": int(res.scrub_count),
                    "rekey_count": int(res.rekey_count),
                    "traffic_bytes": int(res.traffic_bytes),
                    "p50_us": f"{p50:.2f}",
                    "p95_us": f"{p95:.2f}",
                    "speedup_vs_1t_4d": f"{simd1t_p50_by_iv[1] / p50:.3f}",
                    "speedup_vs_v101": f"{v101_p50_by_iv[1] / p50:.3f}",
                    "speedup_vs_v100": f"{v100_p50_by_iv[1] / p50:.3f}",
                    "speedup_vs_v99": f"{v99_p50_by_iv[1] / p50:.3f}",
                    "overhead_vs_t2p_ratio": f"{p50 / t2p_p50_by_iv[1]:.3f}",
                    "gf2_solves": int(res.gf2_solves),
                    "faults_repaired": int(res.faults_repaired),
                    "burst_events_repaired": int(res.burst_events_repaired),
                    "uncorrectable_detected": int(res.uncorrectable_detected),
                    "oracle_match": all_match,
                    "trials": trials,
                }
            )

    return rows


def sha256_hex(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    lib = load_v102_lib()

    rows_a = run_part_a_equivalence_matrix(lib)
    csv_a = HERE / "antidiag-gf2-equivalence-v102.csv"
    write_csv(
        csv_a,
        [
            "tier",
            "fault_mode",
            "auth_bits",
            "threads_used",
            "state_bytes",
            "ecc_meta_bytes",
            "meta_overhead_pct",
            "scrub_count",
            "rekey_count",
            "avx512_ifma_used",
            "aosoa_used",
            "rekey_used",
            "peel_used",
            "diag_3d_used",
            "anti_4d_used",
            "auto_omp_v2_used",
            "gf2_solves",
            "faults_repaired",
            "burst_events_repaired",
            "uncorrectable_detected",
            "oracle_match",
            "silent_corruption",
            "output_digest_hex",
            "elapsed_us",
        ],
        rows_a,
    )

    rows_b = run_part_b_contention_omp_crossover_benchmark(lib)
    csv_b = HERE / "contention-omp-crossover-v102.csv"
    write_csv(
        csv_b,
        [
            "size_label",
            "scenario",
            "state_bytes",
            "scrub_policy",
            "tier",
            "threads_used",
            "auth_bits",
            "ecc_meta_bytes",
            "meta_overhead_pct",
            "scrub_count",
            "rekey_count",
            "traffic_bytes",
            "p50_us",
            "p95_us",
            "speedup_vs_1t_4d",
            "speedup_vs_v101",
            "speedup_vs_v100",
            "speedup_vs_v99",
            "overhead_vs_t2p_ratio",
            "gf2_solves",
            "faults_repaired",
            "burst_events_repaired",
            "uncorrectable_detected",
            "oracle_match",
            "trials",
        ],
        rows_b,
    )

    print(f"=== Part A: 4D Anti-Diag + GF(2) ECC Equivalence Matrix (64x128 = 64 KB, {len(rows_a)} rows) ===")
    for r in rows_a:
        print(
            f"{r['tier']:41s} | {r['fault_mode']:39s} | "
            f"bits={r['auth_bits']:3d} T={r['threads_used']} ifma={r['avx512_ifma_used']} "
            f"4d={r['anti_4d_used']} gf2={r['gf2_solves']} rep={r['faults_repaired']:2d} "
            f"ev={r['burst_events_repaired']} det={r['uncorrectable_detected']} "
            f"ora={r['oracle_match']} sil={r['silent_corruption']} digest={r['output_digest_hex']}"
        )

    print(f"\n=== Part B: Contention-Aware AUTO-OMP-v2 Crossover (4 MB & 16 MB, {len(rows_b)} rows, 5 trials) ===")
    for r in rows_b:
        print(
            f"{r['size_label']:4s} | {r['scenario']:20s} | {r['scrub_policy']:14s} | "
            f"{r['tier']:41s} | T={r['threads_used']} meta={r['meta_overhead_pct']}% "
            f"scrubs={r['scrub_count']:2d} p50={r['p50_us']:>9s} us p95={r['p95_us']:>9s} us "
            f"vs_1T4D={r['speedup_vs_1t_4d']:>6s}x vs_v101={r['speedup_vs_v101']:>6s}x "
            f"vs_t2p={r['overhead_vs_t2p_ratio']}x rep={r['faults_repaired']:2d} "
            f"ev={r['burst_events_repaired']} det={r['uncorrectable_detected']} ora={r['oracle_match']}"
        )

    print(f"\nSHA-256: {C_SRC.name}={sha256_hex(C_SRC)}")
    print(f"SHA-256: {Path(__file__).name}={sha256_hex(Path(__file__))}")
    print(f"SHA-256: {csv_a.name}={sha256_hex(csv_a)}")
    print(f"SHA-256: {csv_b.name}={sha256_hex(csv_b)}")


if __name__ == "__main__":
    main()
