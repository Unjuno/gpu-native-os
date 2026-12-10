"""
GPU-Native OS v9.3 (GNO-HYBRID-ECC-OS)
2D-XOR + Position-Weighted Mod-2^64 Row-Sum Hybrid ECC (T2+)
& Out-of-L2 (4 MB / 16 MB) Memory-Bandwidth-Bound Pareto Crossover Experiment.

Verifies:
  Part A: 5-tier x 5-fault-mode correctness matrix at N=64, K_live=128 (64 KB),
          proving T2+ closes the v9.2 4-corner identical-mask rectangle blind spot
          (including all-ones 0xFFFFFFFFFFFFFFFF masks) at only 3.125% metadata.
  Part B: Out-of-L2 scale sweep across 64 KB (L2-resident), 4 MB (L2-spill), and
          16 MB (L3/DRAM-bandwidth-bound) measuring exact capacity, traffic, and
          CPU-emulated P50/P95 wall-clock crossover between T2/T2+ and T3 DMR.

All C timings are CPU-emulated (physical_gpu_ready = false).
"""
from __future__ import annotations

import csv
import ctypes
import hashlib
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MASK64 = (1 << 64) - 1
DIR = Path(__file__).resolve().parent
C_SRC = DIR / "gno_v93_hybrid_ecc.c"
SO_PATH = DIR / "libgno_v93.so"

TIER_NAMES = {
    0: "T0_undo_only",
    1: "T1_1d_col_parity",
    2: "T2_2d_xor_scrub",
    3: "T2p_2dxor_wsum",
    4: "T3_full_mirror_dmr",
}

FAULT_NAMES = {
    0: "none",
    1: "single_word_64bit_burst",
    2: "two_word_same_row",
    3: "four_corner_rectangle_same_mask",
    4: "four_corner_all_ones_mask",
}


class HybridEccResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("ecc_meta_bytes", ctypes.c_uint64),
        ("traffic_bytes", ctypes.c_uint64),
        ("faults_repaired", ctypes.c_int32),
        ("uncorrectable_detected", ctypes.c_int32),
    ]


def load_v93_lib() -> ctypes.CDLL:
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
    lib.gno_v93_run_hybrid_tier.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(HybridEccResult),
    ]
    lib.gno_v93_run_hybrid_tier.restype = ctypes.c_int
    return lib


def make_initial_state(N: int, K_live: int, seed: int = 20260903) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << 64, size=(N * K_live,), dtype=np.uint64)


def python_v93_oracle(
    X_init: np.ndarray,
    N: int,
    K_live: int,
    epochs: int,
    dirty_per_epoch: int,
) -> int:
    """Independent exact mod-2^64 scalar Python oracle for clean state evolution."""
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
) -> HybridEccResult:
    res = HybridEccResult()
    ptr = X_init.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    rc = lib.gno_v93_run_hybrid_tier(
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
        raise RuntimeError(f"gno_v93_run_hybrid_tier failed with rc={rc}")
    return res


def run_part_a_fault_matrix(
    lib: ctypes.CDLL,
    N: int = 64,
    K_live: int = 128,
    epochs: int = 16,
    dirty_per_epoch: int = 8,
    scrub_interval: int = 4,
) -> List[Dict[str, object]]:
    X_init = make_initial_state(N, K_live, seed=20260903)
    oracle_digest = python_v93_oracle(X_init, N, K_live, epochs, dirty_per_epoch)
    state_bytes = N * K_live * 8

    rows: List[Dict[str, object]] = []
    for tier in range(5):
        for fault_mode in range(5):
            _ = run_single(lib, X_init, N, K_live, epochs, dirty_per_epoch, scrub_interval, tier, fault_mode)
            res = run_single(lib, X_init, N, K_live, epochs, dirty_per_epoch, scrub_interval, tier, fault_mode)
            oracle_match = int(res.output_digest == oracle_digest)
            silent_corruption = int(
                fault_mode != 0 and oracle_match == 0 and res.uncorrectable_detected == 0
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


def run_part_b_scale_crossover(
    lib: ctypes.CDLL,
    trials: int = 5,
) -> List[Dict[str, object]]:
    configs: List[Tuple[str, int, int, int, int, int]] = [
        # (config_name, N, K_live, epochs, dirty_per_epoch, scrub_interval)
        ("S64x128_64KB_s1", 64, 128, 16, 8, 1),
        ("S64x128_64KB_s4", 64, 128, 16, 8, 4),
        ("S512x1024_4MB_s1", 512, 1024, 16, 16, 1),
        ("S512x1024_4MB_s4", 512, 1024, 16, 16, 4),
        ("S1024x2048_16MB_s1", 1024, 2048, 16, 16, 1),
        ("S1024x2048_16MB_s4", 1024, 2048, 16, 16, 4),
    ]
    rows: List[Dict[str, object]] = []
    for cfg_name, N, K_live, epochs, dirty, scrub_iv in configs:
        X_init = make_initial_state(N, K_live, seed=20260903 + N + scrub_iv)
        state_bytes = N * K_live * 8
        # Use scalar Python oracle on 64KB; verify cross-tier exact digest equality on 4MB/16MB
        ref_digest = (
            python_v93_oracle(X_init, N, K_live, epochs, dirty)
            if N * K_live <= 65536
            else None
        )

        t0_p50 = None
        for tier in range(5):
            # 1 warmup run
            _ = run_single(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier, 0)
            latencies: List[float] = []
            last_res = None
            all_match = True
            for _ in range(trials):
                res = run_single(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier, 0)
                latencies.append(float(res.elapsed_us))
                if ref_digest is None:
                    ref_digest = int(res.output_digest)
                elif int(res.output_digest) != ref_digest:
                    all_match = False
                last_res = res
            assert last_res is not None
            p50 = float(np.median(latencies))
            p95 = float(np.percentile(latencies, 95))
            if tier == 0:
                t0_p50 = p50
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
                    "latency_vs_t0_ratio": round(p50 / t0_p50 if (t0_p50 and t0_p50 > 0) else 1.0, 4),
                    "digest_match_all": int(all_match),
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
    lib = load_v93_lib()
    rows_a = run_part_a_fault_matrix(lib)
    rows_b = run_part_b_scale_crossover(lib, trials=5)

    csv_a = DIR / "hybrid-fault-matrix-v93.csv"
    csv_b = DIR / "out-of-l2-crossover-v93.csv"
    sha_a = write_csv(csv_a, rows_a)
    sha_b = write_csv(csv_b, rows_b)

    print("=== v9.3 Part A: 5-Tier x 5-Fault Matrix (N=64, K_live=128) ===")
    for r in rows_a:
        print(
            f"{r['tier_name']:<20} | {r['fault_mode']:<32} | "
            f"meta={r['ecc_meta_bytes']:>6}B ({r['meta_overhead_pct']:>6.2f}%) | "
            f"rep={r['faults_repaired']} det={r['uncorrectable_detected']} "
            f"ora={r['oracle_match']} silent={r['silent_corruption']} | {r['outcome']}"
        )

    print("\n=== v9.3 Part B: Out-of-L2 (64KB / 4MB / 16MB) Crossover (trials=5) ===")
    for r in rows_b:
        print(
            f"{r['config']:<20} | {r['tier_name']:<20} | "
            f"meta={r['meta_overhead_pct']:>6.2f}% | "
            f"traffic={r['traffic_bytes']:>10}B | "
            f"P50={r['p50_us']:>10.3f}us ({r['latency_vs_t0_ratio']:>6.2f}x T0) | match={r['digest_match_all']}"
        )

    print(f"\nSHA-256 (12-char): {csv_a.name}={sha_a}, {csv_b.name}={sha_b}")


if __name__ == "__main__":
    main()
