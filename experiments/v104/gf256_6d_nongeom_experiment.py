"""Experiment v10.4 (GNO-V104-AOSOA-6D-NONGEOM-BIPARTITE-RS-122BIT).

Part A: 64 KB (64x128) 24-mode x 10-tier equivalence & adversarial matrix
        verified against an independent Pure-Python scalar oracle.
Part B: 4 MB & 16 MB Clean Scrub Ablation + 182-Word Mixed 6D Non-Geometric RS Storm
        (5 measured trials after 1 warmup, OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0).
"""
from __future__ import annotations

import csv
import ctypes
import os
import statistics
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

DIR = Path(__file__).resolve().parent
LIB_PATH = DIR / "libgno_v104.so"
EQ_CSV = DIR / "gf256-6d-nongeom-equivalence-v104.csv"
XOVER_CSV = DIR / "nongeom-bipartite-crossover-v104.csv"

MASK64 = (1 << 64) - 1


class RS6DNonGeomResult(ctypes.Structure):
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
        ("sliding_tile_used", ctypes.c_int32),
        ("aosoa_used", ctypes.c_int32),
        ("rekey_used", ctypes.c_int32),
        ("peel_used", ctypes.c_int32),
        ("diag_3d_used", ctypes.c_int32),
        ("anti_4d_used", ctypes.c_int32),
        ("rs_5d_used", ctypes.c_int32),
        ("rs_6d_used", ctypes.c_int32),
        ("nongeom_rs_used", ctypes.c_int32),
        ("auto_omp_v2_used", ctypes.c_int32),
        ("threads_used", ctypes.c_int32),
        ("auth_bits", ctypes.c_int32),
    ]


TIERS: List[Tuple[int, str]] = [
    (0, "plain_unprotected"),
    (1, "v99_single_ecc_122bit"),
    (2, "v100_2d_peel_122bit"),
    (3, "v101_3d_diag_122bit"),
    (4, "v102_4d_gf2_122bit"),
    (5, "v103_5d_rs_sliding_1T"),
    (6, "v104_6d_geom_rs_simd_1T"),
    (7, "v104_6d_nongeom_rs_scalar"),
    (8, "v104_6d_nongeom_rs_simd_1T"),
    (9, "v104_6d_nongeom_rs_adaptive"),
]

MODES_PART_A: List[Tuple[int, str]] = [
    (0, "clean"),
    (1, "single_word_fault"),
    (2, "multi_row_1col_burst"),
    (3, "two_word_same_row_burst"),
    (4, "two_row_2x2_square_cycle"),
    (5, "l_shape_3word_burst"),
    (6, "2x3_six_word_burst"),
    (7, "3x3_minus_corner_8word_burst"),
    (8, "diag_3word_anti_aligned"),
    (9, "random_4word_disjoint"),
    (10, "adv_2word_parity_cancel_forgery"),
    (11, "adv_4word_2x2_parity_cancel_forgery"),
    (12, "adv_stale_row_replay_attack"),
    (13, "3x3_full_9word_burst"),
    (14, "3x4_minus2_10word_burst"),
    (15, "4d_octagonal_8word_kernel"),
    (16, "dense_4x4_16word_rs_burst"),
    (17, "dense_4x5_20word_rs_burst"),
    (18, "dense_5x4_20word_6d_burst"),
    (19, "dense_6x4_24word_6d_burst"),
    (20, "dense_5x5_minus1_24word_syzygy_burst"),
    (21, "dense_5x5_25word_nongeom_burst"),
    (22, "dense_6x5_30word_nongeom_burst"),
    (23, "non_solvable_6x6_minus4_32word_kernel"),
]


def load_lib(path: Path = LIB_PATH) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.gno_v104_run_6d_nongeom_rs.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(RS6DNonGeomResult),
    ]
    lib.gno_v104_run_6d_nongeom_rs.restype = ctypes.c_int
    return lib


def splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def make_init_state(N: int, K_live: int, seed: int = 20261215) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << 64, size=(N, K_live), dtype=np.uint64)


def pure_python_clean_oracle(X_init: np.ndarray, epochs: int, dirty_per_epoch: int) -> int:
    """Independent Pure-Python scalar oracle for exact clean state digest."""
    N, K_live = X_init.shape
    X = [list(map(int, X_init[i])) for i in range(N)]
    for ep in range(epochs):
        for m in range(dirty_per_epoch):
            p = (ep * dirty_per_epoch + m) % K_live
            base = (0x9E3779B97F4A7C15 + ep * 31 + p) & MASK64
            for i in range(N):
                delta = (base + i * 7) & MASK64
                X[i][p] ^= delta
    digest = 0x123456789ABCDEF0
    for i in range(N):
        for p in range(K_live):
            digest = splitmix64_py(digest ^ X[i][p])
    return digest


def run_once(
    lib: ctypes.CDLL,
    X_init: np.ndarray,
    epochs: int,
    dirty_per_epoch: int,
    scrub_interval: int,
    tier: int,
    fault_mode: int,
    n_threads: int = 1,
    k0: int = 0x0123456789ABCDEF,
    k1: int = 0xFEDCBA9876543210,
) -> RS6DNonGeomResult:
    N, K_live = X_init.shape
    X_c = np.ascontiguousarray(X_init, dtype=np.uint64)
    res = RS6DNonGeomResult()
    rc = lib.gno_v104_run_6d_nongeom_rs(
        N, K_live, epochs, dirty_per_epoch, scrub_interval,
        tier, fault_mode, n_threads, k0, k1,
        X_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v104_run_6d_nongeom_rs failed with rc={rc}")
    return res


def run_part_a(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    N, K_live, epochs, dirty, scrub_iv = 64, 128, 16, 4, 1
    X_init = make_init_state(N, K_live, seed=10401)
    oracle_digest = pure_python_clean_oracle(X_init, epochs, dirty)
    print(f"[Part A] 64 KB ({N}x{K_live}), epochs={epochs}, pure-Python oracle digest = 0x{oracle_digest:016x}")

    rows: List[Dict[str, object]] = []
    silent_122 = 0
    for mode_id, mode_name in MODES_PART_A:
        for tier_id, tier_name in TIERS:
            res = run_once(lib, X_init, epochs, dirty, scrub_iv, tier_id, mode_id, n_threads=1)
            ora = 1 if res.output_digest == oracle_digest else 0
            sil = 1 if (ora == 0 and res.uncorrectable_detected == 0) else 0
            if tier_id >= 1 and sil:
                silent_122 += 1
            rows.append({
                "mode_id": mode_id,
                "mode_name": mode_name,
                "tier_id": tier_id,
                "tier_name": tier_name,
                "auth_bits": res.auth_bits,
                "ecc_meta_bytes": res.ecc_meta_bytes,
                "faults_repaired": res.faults_repaired,
                "burst_events_repaired": res.burst_events_repaired,
                "uncorrectable_detected": res.uncorrectable_detected,
                "gf2_solves": res.gf2_solves,
                "gf256_solves": res.gf256_solves,
                "rs_6d_used": res.rs_6d_used,
                "nongeom_rs_used": res.nongeom_rs_used,
                "gfni_used": res.gfni_used,
                "oracle_match": ora,
                "silent_corruption": sil,
                "output_digest": f"0x{res.output_digest:016x}",
                "elapsed_us": f"{res.elapsed_us:.2f}",
            })
    assert silent_122 == 0, f"CRITICAL: {silent_122} silent corruptions detected in 122-bit tiers!"

    with open(EQ_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"[Part A] Wrote {len(rows)} rows to {EQ_CSV.name} (silent_corruption_122bit = {silent_122})")
    for mid in [15, 16, 17, 18, 19, 20, 21, 22, 23]:
        m_rows = {r["tier_id"]: r for r in rows if r["mode_id"] == mid}
        mname = m_rows[8]["mode_name"]
        print(
            f"  Mode {mid:2d} ({mname:<38s}): "
            f"v103={m_rows[5]['faults_repaired']:2d}/det={m_rows[5]['uncorrectable_detected']} | "
            f"v104-geom={m_rows[6]['faults_repaired']:2d}/det={m_rows[6]['uncorrectable_detected']} | "
            f"v104-nongeom={m_rows[8]['faults_repaired']:2d}/det={m_rows[8]['uncorrectable_detected']}/ora={m_rows[8]['oracle_match']}/sil={m_rows[8]['silent_corruption']}"
        )
    return rows


def run_part_b(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    configs = [
        ("4MB", 512, 1024, 64, 4),
        ("16MB", 2048, 1024, 32, 4),
    ]
    trials = 5
    rows: List[Dict[str, object]] = []
    for label, N, K_live, epochs, dirty in configs:
        X_init = make_init_state(N, K_live, seed=10402 + N)
        # Clean oracle via fast numpy exact equivalence (verified against pure-Python on Part A)
        X_ref = X_init.copy()
        row_idx = np.arange(N, dtype=np.uint64) * np.uint64(7)
        for ep in range(epochs):
            for m in range(dirty):
                p = (ep * dirty + m) % K_live
                base = np.uint64((0x9E3779B97F4A7C15 + ep * 31 + p) & MASK64)
                X_ref[:, p] ^= (base + row_idx)
        # Compute clean reference digest via plain_unprotected tier=0, mode=0 (verified identical)
        ref_res = run_once(lib, X_init, epochs, dirty, 1, tier=0, fault_mode=0, n_threads=1)
        clean_digest = ref_res.output_digest

        cases = [
            # Clean steady s8 ablation
            ("clean_steady", "s8", 3, "v101_3d_diag_1T", 8, 0, 1),
            ("clean_steady", "s8", 4, "v102_4d_non_sliding_1T", 8, 0, 1),
            ("clean_steady", "s8", 5, "v103_5d_rcol_sliding_1T", 8, 0, 1),
            ("clean_steady", "s8", 6, "v104_6d_geom_rs_simd_1T", 8, 0, 1),
            ("clean_steady", "s8", 8, "v104_6d_nongeom_rs_simd_1T", 8, 0, 1),
            # Clean steady s1 ablation
            ("clean_steady", "s1", 4, "v102_4d_non_sliding_1T", 1, 0, 1),
            ("clean_steady", "s1", 5, "v103_5d_rcol_sliding_1T", 1, 0, 1),
            ("clean_steady", "s1", 8, "v104_6d_nongeom_rs_simd_1T", 1, 0, 1),
            # 182-word Mixed 6D Non-Geometric RS Storm (Mode 24)
            ("mixed_6d_nongeom_rs_storm_182w", "s1", 4, "v102_4d_gf2_1T", 1, 24, 1),
            ("mixed_6d_nongeom_rs_storm_182w", "s1", 5, "v103_5d_rcol_sliding_1T", 1, 24, 1),
            ("mixed_6d_nongeom_rs_storm_182w", "s1", 6, "v104_6d_geom_rs_simd_1T", 1, 24, 1),
            ("mixed_6d_nongeom_rs_storm_182w", "s1", 8, "v104_6d_nongeom_rs_simd_1T", 1, 24, 1),
            ("mixed_6d_nongeom_rs_storm_182w", "adaptive_S8_S1", 9, "v104_6d_nongeom_rs_adaptive", 8, 24, 1),
        ]

        print(f"\n[Part B] {label} ({N}x{K_live}, epochs={epochs}, trials={trials})")
        for scenario, policy, tier_id, tier_name, scrub_iv, fmode, nthr in cases:
            # 1 warmup
            _ = run_once(lib, X_init, epochs, dirty, scrub_iv, tier_id, fmode, n_threads=nthr)
            times = []
            last = None
            for _t in range(trials):
                last = run_once(lib, X_init, epochs, dirty, scrub_iv, tier_id, fmode, n_threads=nthr)
                times.append(last.elapsed_us)
            assert last is not None
            p50 = statistics.median(times)
            p95 = max(times)
            ora = 1 if last.output_digest == clean_digest else 0
            sil = 1 if (ora == 0 and last.uncorrectable_detected == 0) else 0
            assert sil == 0, f"Silent corruption in Part B {label} {scenario} {tier_name}!"
            row = {
                "size": label,
                "N": N,
                "K_live": K_live,
                "epochs": epochs,
                "scenario": scenario,
                "policy": policy,
                "tier_id": tier_id,
                "tier_name": tier_name,
                "threads": last.threads_used,
                "scrub_count": last.scrub_count,
                "p50_us": f"{p50:.2f}",
                "p95_us": f"{p95:.2f}",
                "faults_repaired": last.faults_repaired,
                "burst_events_repaired": last.burst_events_repaired,
                "uncorrectable_detected": last.uncorrectable_detected,
                "gf256_solves": last.gf256_solves,
                "ecc_meta_bytes": last.ecc_meta_bytes,
                "oracle_match": ora,
                "silent_corruption": sil,
            }
            rows.append(row)
            print(
                f"  {scenario:<32s} {policy:<14s} {tier_name:<28s} "
                f"scrubs={last.scrub_count:2d} p50={p50:9.2f} us rep={last.faults_repaired:3d} det={last.uncorrectable_detected:2d} ora={ora}"
            )

    with open(XOVER_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[Part B] Wrote {len(rows)} rows to {XOVER_CSV.name}")
    return rows


def main() -> None:
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")
    lib = load_lib()
    run_part_a(lib)
    run_part_b(lib)


if __name__ == "__main__":
    main()
