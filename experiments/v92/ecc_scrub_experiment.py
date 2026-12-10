"""
GPU-Native OS v9.2 (GNO-2DXOR-ECC-SCRUB-OS)
2D-XOR Product-Code ECC Scrubbing & 4-Tier Cost-vs-Resilience Pareto Experiment.

Closes the honest scope boundary identified in v9.1 (silent non-dirty bit-flips
undetected by transactional undo logs) by introducing:
  - T0: Undo-only baseline (0% ECC metadata, silent corruption on non-dirty faults)
  - T1: 1D column-parity scrub (K_live * 8 B, detects single/odd-col faults, cannot repair)
  - T2: 2D-XOR product-code scrub ((N + K_live) * 8 B = 2.34% at 64x128, O(1) incremental
        parity update on dirty writes, bit-exact single-word 1..64-bit burst SEC self-healing,
        and 100% 2-word same-row/col detection)
  - T3: Full-mirror DMR (100% metadata copy, repairs arbitrary multi-word faults including
        the 4-corner identical-mask rectangle blind spot of 2D-XOR)

All C timings are CPU-emulated (physical_gpu_ready = false).
"""
from __future__ import annotations

import csv
import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MASK64 = (1 << 64) - 1
DIR = Path(__file__).resolve().parent
C_SRC = DIR / "gno_v92_ecc_scrub.c"
SO_PATH = DIR / "libgno_v92.so"

TIER_NAMES = {
    0: "T0_undo_only",
    1: "T1_1d_col_parity",
    2: "T2_2d_xor_scrub",
    3: "T3_full_mirror_dmr",
}

FAULT_NAMES = {
    0: "none",
    1: "single_word_64bit_burst",
    2: "two_word_same_row",
    3: "four_corner_rectangle_same_mask",
}


class EccScrubResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("ecc_meta_bytes", ctypes.c_uint64),
        ("traffic_bytes", ctypes.c_uint64),
        ("faults_repaired", ctypes.c_int32),
        ("uncorrectable_detected", ctypes.c_int32),
        ("silent_undetected", ctypes.c_int32),
    ]


def load_v92_lib() -> ctypes.CDLL:
    if not SO_PATH.exists():
        cmd = [
            "gcc",
            "-O3",
            "-march=native",
            "-Wall",
            "-Wextra",
            "-shared",
            "-fPIC",
            str(C_SRC),
            "-o",
            str(SO_PATH),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(SO_PATH))
    lib.gno_v92_run_ecc_tier.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(EccScrubResult),
    ]
    lib.gno_v92_run_ecc_tier.restype = ctypes.c_int
    return lib


def make_initial_state(N: int, K_live: int, seed: int = 20260902) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << 64, size=(N * K_live,), dtype=np.uint64)


def python_v92_oracle(
    X_init: np.ndarray,
    N: int,
    K_live: int,
    epochs: int,
    dirty_per_epoch: int,
) -> int:
    """Independent exact mod-2^64 scalar Python oracle matching the clean state evolution."""
    state = [int(v) & MASK64 for v in X_init.tolist()]
    for ep in range(epochs):
        for m in range(dirty_per_epoch):
            p = (ep * dirty_per_epoch + m) % K_live
            base = 0x9E3779B97F4A7C15 + ep * 31 + p
            for i in range(N):
                delta = (base + i * 7) & MASK64
                state[i * K_live + p] ^= delta
    h = 0xCBF29CE484222325
    for v in state:
        h = ((h ^ v) * 0x100000001B3) & MASK64
    return h


def run_single(
    lib: ctypes.CDLL,
    X_init: np.ndarray,
    N: int,
    K_live: int,
    epochs: int,
    dirty_per_epoch: int,
    scrub_interval: int,
    tier: int,
    fault_mode: int,
) -> EccScrubResult:
    res = EccScrubResult()
    ptr = X_init.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    rc = lib.gno_v92_run_ecc_tier(
        N,
        K_live,
        epochs,
        dirty_per_epoch,
        scrub_interval,
        tier,
        fault_mode,
        ptr,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v92_run_ecc_tier failed with rc={rc}")
    return res


def run_part_a_fault_matrix(
    lib: ctypes.CDLL,
    N: int = 64,
    K_live: int = 128,
    epochs: int = 16,
    dirty_per_epoch: int = 8,
    scrub_interval: int = 4,
) -> List[Dict[str, object]]:
    X_init = make_initial_state(N, K_live, seed=20260902)
    oracle_digest = python_v92_oracle(X_init, N, K_live, epochs, dirty_per_epoch)
    state_bytes = N * K_live * 8

    rows: List[Dict[str, object]] = []
    for tier in range(4):
        for fault_mode in range(4):
            # Warmup + measured call
            _ = run_single(lib, X_init, N, K_live, epochs, dirty_per_epoch, scrub_interval, tier, fault_mode)
            res = run_single(lib, X_init, N, K_live, epochs, dirty_per_epoch, scrub_interval, tier, fault_mode)
            oracle_match = int(res.output_digest == oracle_digest)
            silent_corruption = int(
                fault_mode != 0
                and oracle_match == 0
                and res.uncorrectable_detected == 0
            )
            if fault_mode == 0:
                outcome = "CLEAN_EXACT" if oracle_match else "BUG_MISMATCH"
            elif oracle_match:
                outcome = "SELF_HEALED_EXACT"
            elif res.uncorrectable_detected > 0:
                outcome = "DETECTED_ESCALATE_ROLLBACK"
            else:
                outcome = "SILENT_CORRUPTION_BLIND_SPOT"

            rows.append(
                {
                    "tier_id": tier,
                    "tier_name": TIER_NAMES[tier],
                    "fault_mode_id": fault_mode,
                    "fault_mode": FAULT_NAMES[fault_mode],
                    "N": N,
                    "K_live": K_live,
                    "state_bytes": state_bytes,
                    "ecc_meta_bytes": int(res.ecc_meta_bytes),
                    "meta_overhead_pct": round(100.0 * res.ecc_meta_bytes / state_bytes, 4),
                    "traffic_bytes": int(res.traffic_bytes),
                    "faults_repaired": int(res.faults_repaired),
                    "uncorrectable_detected": int(res.uncorrectable_detected),
                    "oracle_match": oracle_match,
                    "silent_corruption": silent_corruption,
                    "outcome": outcome,
                    "elapsed_us": round(float(res.elapsed_us), 3),
                }
            )
    return rows


def run_part_b_pareto(
    lib: ctypes.CDLL,
    trials: int = 7,
) -> List[Dict[str, object]]:
    configs: List[Tuple[str, int, int, int, int, int]] = [
        # (config_name, N, K_live, epochs, dirty_per_epoch, scrub_interval)
        ("S64x128_scrub1", 64, 128, 32, 8, 1),
        ("S64x128_scrub4", 64, 128, 32, 8, 4),
        ("S64x128_scrub8", 64, 128, 32, 8, 8),
        ("S128x256_scrub1", 128, 256, 32, 16, 1),
        ("S128x256_scrub4", 128, 256, 32, 16, 4),
        ("S128x256_scrub8", 128, 256, 32, 16, 8),
    ]
    rows: List[Dict[str, object]] = []
    for cfg_name, N, K_live, epochs, dirty, scrub_iv in configs:
        X_init = make_initial_state(N, K_live, seed=20260902 + N + scrub_iv)
        oracle_digest = python_v92_oracle(X_init, N, K_live, epochs, dirty)
        state_bytes = N * K_live * 8

        t0_p50 = None
        for tier in range(4):
            # 2 warmup runs
            for _ in range(2):
                _ = run_single(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier, 0)
            latencies: List[float] = []
            last_res = None
            all_match = True
            for _ in range(trials):
                res = run_single(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier, 0)
                latencies.append(float(res.elapsed_us))
                if int(res.output_digest) != oracle_digest:
                    all_match = False
                last_res = res
            assert last_res is not None
            p50 = float(np.median(latencies))
            p95 = float(np.percentile(latencies, 95))
            if tier == 0:
                t0_p50 = p50
            overhead_ratio = p50 / t0_p50 if (t0_p50 and t0_p50 > 0) else 1.0
            rows.append(
                {
                    "config": cfg_name,
                    "N": N,
                    "K_live": K_live,
                    "epochs": epochs,
                    "dirty_per_epoch": dirty,
                    "scrub_interval": scrub_iv,
                    "tier_id": tier,
                    "tier_name": TIER_NAMES[tier],
                    "state_bytes": state_bytes,
                    "ecc_meta_bytes": int(last_res.ecc_meta_bytes),
                    "meta_overhead_pct": round(100.0 * last_res.ecc_meta_bytes / state_bytes, 4),
                    "traffic_bytes": int(last_res.traffic_bytes),
                    "p50_us": round(p50, 3),
                    "p95_us": round(p95, 3),
                    "latency_vs_t0_ratio": round(overhead_ratio, 4),
                    "oracle_match_all": int(all_match),
                    "trials": trials,
                }
            )
    return rows


def write_csv(path: Path, rows: List[Dict[str, object]]) -> str:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def main() -> None:
    lib = load_v92_lib()
    rows_a = run_part_a_fault_matrix(lib)
    rows_b = run_part_b_pareto(lib, trials=7)

    csv_a = DIR / "ecc-fault-matrix-v92.csv"
    csv_b = DIR / "ecc-pareto-v92.csv"
    sha_a = write_csv(csv_a, rows_a)
    sha_b = write_csv(csv_b, rows_b)

    print("=== v9.2 Part A: 4-Tier Fault-Injection Matrix (N=64, K_live=128) ===")
    for r in rows_a:
        print(
            f"{r['tier_name']:<20} | {r['fault_mode']:<32} | "
            f"meta={r['ecc_meta_bytes']:>6}B ({r['meta_overhead_pct']:>6.2f}%) | "
            f"rep={r['faults_repaired']} det={r['uncorrectable_detected']} "
            f"ora={r['oracle_match']} silent={r['silent_corruption']} | {r['outcome']}"
        )

    print("\n=== v9.2 Part B: Cost vs Resilience Pareto Frontier (trials=7) ===")
    for r in rows_b:
        print(
            f"{r['config']:<16} | {r['tier_name']:<20} | "
            f"meta={r['meta_overhead_pct']:>6.2f}% | "
            f"traffic={r['traffic_bytes']:>9}B | "
            f"P50={r['p50_us']:>8.3f}us P95={r['p95_us']:>8.3f}us "
            f"({r['latency_vs_t0_ratio']:>5.2f}x T0) | ora={r['oracle_match_all']}"
        )

    print(f"\nSHA-256 (12-char): {csv_a.name}={sha_a}, {csv_b.name}={sha_b}")


if __name__ == "__main__":
    main()
