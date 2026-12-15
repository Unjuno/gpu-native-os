#!/usr/bin/env python3
"""
GPU-Native OS v10.5 (GNO-V105-AOSOA-7D-LAZY-NONGEOM-GF256-RS-122BIT)
Part A: Exact Equivalence & 26-Mode Fault-Injection Matrix (vs Pure-Python Exact Scalar Oracle)
Part B: CPU-Sandbox 4 MB & 16 MB Performance & 332-Word Mixed 7D 6x6/7x7/7x8 Storm Benchmark
Hardware Disclosure: CPU-only sandbox (physical_gpu_ready = false, is_measured_gpu = 0).
"""

import csv
import ctypes
import os
import statistics
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
C_SRC = HERE / "gno_v105_7d_lazy_rs.c"
SO_PATH = HERE / "libgno_v105.so"

MASK64 = (1 << 64) - 1


class V105Result(ctypes.Structure):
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
        ("escalations_7d", ctypes.c_int32),
        ("scrub_count", ctypes.c_int32),
        ("rekey_count", ctypes.c_int32),
        ("avx512_ifma_used", ctypes.c_int32),
        ("gfni_used", ctypes.c_int32),
        ("regcarry_used", ctypes.c_int32),
        ("wcol_5d_used", ctypes.c_int32),
        ("wrow_6d_used", ctypes.c_int32),
        ("wdiag_7d_used", ctypes.c_int32),
        ("lazy_7d_used", ctypes.c_int32),
        ("nongeom_weights_used", ctypes.c_int32),
        ("auto_omp_v2_used", ctypes.c_int32),
        ("threads_used", ctypes.c_int32),
        ("auth_bits", ctypes.c_int32),
    ]


def compile_library(src: Path = C_SRC, out_so: Path = SO_PATH, extra_flags=None) -> Path:
    cmd = ["gcc", "-O3", "-march=native", "-fopenmp", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror"]
    if extra_flags:
        cmd = ["gcc", "-O3"] + list(extra_flags) + ["-fPIC", "-shared", "-Wall", "-Wextra", "-Werror"]
    cmd += [str(src), "-o", str(out_so)]
    subprocess.run(cmd, check=True)
    return out_so


def load_library(so_path: Path = SO_PATH):
    if not so_path.exists():
        compile_library(C_SRC, so_path)
    lib = ctypes.CDLL(str(so_path))
    lib.gno_v105_run_7d_lazy_rs.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(V105Result),
    ]
    lib.gno_v105_run_7d_lazy_rs.restype = ctypes.c_int32
    return lib


def splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def pure_python_clean_oracle_digest(X_init: np.ndarray, epochs: int, dirty_per_epoch: int) -> int:
    """Independent Pure-Python exact scalar oracle for fault-free final state digest."""
    N, K_live = X_init.shape
    X = [int(v) for v in X_init.ravel()]
    for ep in range(epochs):
        for m in range(dirty_per_epoch):
            p = (ep * dirty_per_epoch + m) % K_live
            base = (0x9E3779B97F4A7C15 + ep * 31 + p) & MASK64
            for i in range(N):
                delta = (base + i * 7) & MASK64
                idx = i * K_live + p
                X[idx] ^= delta
    h = 0xCBF29CE484222325
    for v in X:
        h = splitmix64_py(h ^ v)
    return h


def make_init_state(N: int, K_live: int, seed: int = 20261215) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, (1 << 64) - 1, size=(N, K_live), dtype=np.uint64)


def run_once(lib, X_init: np.ndarray, epochs: int, dirty_per_epoch: int,
             scrub_interval: int, tier: int, fault_mode: int, n_threads: int = 2,
             k0: int = 0xD1B54A32D192ED03, k1: int = 0x94D049BB133111EB) -> V105Result:
    N, K_live = X_init.shape
    res = V105Result()
    rc = lib.gno_v105_run_7d_lazy_rs(
        N, K_live, epochs, dirty_per_epoch, scrub_interval, tier, fault_mode, n_threads,
        k0, k1, X_init.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.byref(res)
    )
    if rc != 0:
        raise RuntimeError(f"gno_v105_run_7d_lazy_rs returned {rc}")
    return res


TIER_NAMES = {
    0: "v102_4d_antidiag_gf2_1t",
    1: "v103_5d_geom_regcarry_1t",
    2: "v104_6d_nongeom_eager_1t",
    3: "v105_7d_nongeom_eager_1t",
    4: "v105_7d_lazy_nongeom_1t",
    5: "v105_7d_lazy_adaptive_S8_S1",
    6: "v105_7d_nongeom_scalar_ref",
}

MODE_SPECS = [
    (0,  "clean_steady",             0,  True),
    (1,  "1w_single_bitflip",        1,  True),
    (2,  "2w_same_row",              2,  True),
    (3,  "8w_cacheline_row",         8,  True),
    (4,  "4w_2x2_rect",              4,  True),
    (10, "adv_msb_mod2p64",          2,  False),
    (11, "adv_forged_tag",           0,  False),
    (12, "adv_stale_row_replay",     0,  False),
    (13, "3d_hex_6w_cycle",          6,  True),
    (14, "4d_10w_2core",            10,  True),
    (15, "4d_octagon_8w_null1",      8,  True),
    (16, "4x5_cornerfree_16w",      16,  True),
    (17, "5x4_cornerfree_16w",      16,  True),
    (18, "5x5_dense_25w_intratile", 25,  True),
    (19, "5x6_dense_30w_null6",     30,  True),
    (20, "6x5_dense_30w_null6",     30,  True),
    (21, "6x6_dense_36w_null9",     36,  True),
    (22, "7x7_dense_49w_null16",    49,  True),
    (23, "7x8_dense_56w_null20",    56,  True),
    (24, "8x8_dense_64w_reject",    64,  False),
]


def run_part_a(lib):
    N, K_live, epochs, dirty, scrub_iv = 64, 128, 16, 4, 1
    X_init = make_init_state(N, K_live, seed=10501)
    oracle = pure_python_clean_oracle_digest(X_init, epochs, dirty)

    rows = []
    silent_total = 0
    for mode, mname, expected_w, repairable in MODE_SPECS:
        for tier in range(7):
            r = run_once(lib, X_init, epochs, dirty, scrub_iv, tier, mode, n_threads=2)
            ora_ok = int(r.output_digest == oracle)
            silent = int((not ora_ok) and (r.uncorrectable_detected == 0))
            silent_total += silent
            rows.append({
                "mode": mode,
                "mode_name": mname,
                "expected_words": expected_w,
                "tier": tier,
                "tier_name": TIER_NAMES[tier],
                "meta_bytes": r.ecc_meta_bytes,
                "faults_repaired": r.faults_repaired,
                "bursts_repaired": r.burst_events_repaired,
                "uncorrectable_detected": r.uncorrectable_detected,
                "gf2_solves": r.gf2_solves,
                "gf256_solves": r.gf256_solves,
                "escalations_7d": r.escalations_7d,
                "oracle_match": ora_ok,
                "silent_corruption": silent,
                "gfni_used": r.gfni_used,
                "regcarry_used": r.regcarry_used,
                "lazy_7d_used": r.lazy_7d_used,
                "nongeom_used": r.nongeom_weights_used,
                "auth_bits": r.auth_bits,
            })

    out_csv = HERE / "gf256-7d-lazy-equivalence-v105.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"[Part A] Wrote {len(rows)} rows -> {out_csv.name} | oracle=0x{oracle:016x} | silent_corruptions={silent_total}")
    for m in [18, 19, 21, 22, 23, 24]:
        sub = [x for x in rows if x["mode"] == m and x["tier"] in (2, 3, 4)]
        summary = " | ".join(
            f"T{x['tier']}({x['faults_repaired']}/{x['expected_words']},det={x['uncorrectable_detected']},esc={x['escalations_7d']},ora={x['oracle_match']})"
            for x in sub
        )
        print(f"  Mode {m:2d} ({sub[0]['mode_name']:24s}): {summary}")
    return silent_total


def run_part_b(lib):
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    os.environ["GOMP_SPINCOUNT"] = "0"
    configs = [
        ("4MB",  512, 1024, 32, 8),
        ("16MB", 1024, 2048, 32, 8),
    ]
    workloads = [
        ("clean_steady_s8",       0, 8, [0, 1, 2, 3, 4, 5]),
        ("clean_steady_s1",       0, 1, [0, 1, 2, 3, 4]),
        ("mixed_7d_storm_s1",    25, 1, [1, 2, 3, 4, 5]),
    ]

    rows = []
    for label, N, K_live, epochs, dirty in configs:
        X_init = make_init_state(N, K_live, seed=10502 if label == "4MB" else 10503)
        ref_clean = run_once(lib, X_init, epochs, dirty, 8, 4, 0, n_threads=1).output_digest
        for wname, fmode, siv, tiers in workloads:
            for tier in tiers:
                eff_siv = 8 if tier == 5 else siv
                for _ in range(2):
                    run_once(lib, X_init, epochs, dirty, eff_siv, tier, fmode, n_threads=2)
                times = []
                last_r = None
                for _ in range(5):
                    r = run_once(lib, X_init, epochs, dirty, eff_siv, tier, fmode, n_threads=2)
                    times.append(r.elapsed_us)
                    last_r = r
                p50 = statistics.median(times)
                ora_ok = int(last_r.output_digest == ref_clean)
                rows.append({
                    "state_label": label,
                    "N": N,
                    "K_live": K_live,
                    "workload": wname,
                    "fault_mode": fmode,
                    "scrub_interval": eff_siv,
                    "tier": tier,
                    "tier_name": TIER_NAMES[tier],
                    "p50_us": round(p50, 2),
                    "min_us": round(min(times), 2),
                    "max_us": round(max(times), 2),
                    "meta_bytes": last_r.ecc_meta_bytes,
                    "scrub_count": last_r.scrub_count,
                    "escalations_7d": last_r.escalations_7d,
                    "faults_repaired": last_r.faults_repaired,
                    "uncorrectable_detected": last_r.uncorrectable_detected,
                    "gf256_solves": last_r.gf256_solves,
                    "threads_used": last_r.threads_used,
                    "oracle_match": ora_ok,
                    "is_measured_gpu": 0,
                    "physical_gpu_ready": 0,
                })
                print(f"[Part B] {label:4s} {wname:20s} T{tier} ({TIER_NAMES[tier]:28s}): p50={p50:9.2f} us | rep={last_r.faults_repaired:3d} det={last_r.uncorrectable_detected} esc={last_r.escalations_7d:2d} scrubs={last_r.scrub_count:2d} ora={ora_ok}")

    out_csv = HERE / "regcarry-7d-lazy-crossover-v105.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[Part B] Wrote {len(rows)} rows -> {out_csv.name}")


def main():
    compile_library()
    lib = load_library()
    silent = run_part_a(lib)
    if silent != 0:
        raise SystemExit(f"ABORT: {silent} silent corruptions detected!")
    run_part_b(lib)


if __name__ == "__main__":
    main()
