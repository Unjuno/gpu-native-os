"""
GPU-Native OS v9.9 (GNO-TILED-AOSOA-EPOCH-REKEY-122BIT)
8x8 Tiled-AoSoA Zero-Gather / Zero-Transpose AVX-512 IFMA 122-Bit Dual MAC
& O(N) Zero-State-Read Homomorphic Per-Epoch Nonce Rotation (Epoch Re-Keying)
with Reactive Adaptive_S8_S1 Scrubbing.

Part A (aosoa-rekey-equivalence-v99.csv):
  64x128 (64 KB), 16 epochs, dirty=8, scrub_interval=4, seed=9901 across all 6 tiers
  and fault modes 0..4, 6 (forged_tag_a_bypass_test), 7 (stale_epoch_replay_attack).
  Proves 100% bit-exact equivalence across row-major, AoSoA scalar, and AoSoA SIMD,
  and proves stale_epoch_replay_attack is silently bypassed by static-pad tiers (0..3)
  while deterministically caught by epoch-rekeyed tiers (4..5).

Part B (out-of-l2-aosoa-rekey-v99.csv):
  512x1024 (4 MB, out-of-L2), 64 epochs, dirty=16, 5 trials, seed=9902:
    - clean_steady (fault_mode=0) at s8 and s1 across tiers 0..4 plus
      tier 5 (T2a122_aosoa_rekey_adaptive_S8_S1).
    - boundary_fault_storm (fault_mode=5, 8 bursts at ep=7..14) comparing
      T2a122_aosoa_scalar (s1), T2a122_aosoa_rekey_simd (s1),
      T2a122_aosoa_rekey_simd (s8), and T2a122_aosoa_rekey_adaptive_S8_S1.
"""
from __future__ import annotations

import csv
import ctypes
import hashlib
import statistics
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MASK64 = 0xFFFFFFFFFFFFFFFF
HERE = Path(__file__).resolve().parent
C_SRC = HERE / "gno_v99_aosoa_rekey.c"
SO_PATH = HERE / "libgno_v99.so"

TIERS: List[Tuple[int, str]] = [
    (0, "T2p_rowmajor_unkeyed"),
    (1, "T2a122_rowmajor_full_simd"),
    (2, "T2a122_aosoa_scalar"),
    (3, "T2a122_aosoa_full_simd"),
    (4, "T2a122_aosoa_rekey_simd"),
    (5, "T2a122_aosoa_rekey_adaptive_S8_S1"),
]

PART_A_FAULT_MODES: List[Tuple[int, str]] = [
    (0, "none"),
    (1, "single_word_64bit_burst"),
    (2, "two_word_same_row"),
    (3, "four_corner_same_mask"),
    (4, "four_corner_msb_involution"),
    (6, "forged_tag_a_bypass_test"),
    (7, "stale_epoch_replay_attack"),
]


class AoSoARekeyResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("ecc_meta_bytes", ctypes.c_uint64),
        ("traffic_bytes", ctypes.c_uint64),
        ("faults_repaired", ctypes.c_int32),
        ("uncorrectable_detected", ctypes.c_int32),
        ("scrub_count", ctypes.c_int32),
        ("rekey_count", ctypes.c_int32),
        ("avx512_ifma_used", ctypes.c_int32),
        ("aosoa_used", ctypes.c_int32),
        ("rekey_used", ctypes.c_int32),
        ("auth_bits", ctypes.c_int32),
    ]


def load_v99_lib() -> ctypes.CDLL:
    if not SO_PATH.exists():
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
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
    lib.gno_v99_run_aosoa_rekey.argtypes = [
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
        ctypes.POINTER(AoSoARekeyResult),
    ]
    lib.gno_v99_run_aosoa_rekey.restype = ctypes.c_int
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


def python_v99_oracle(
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
    secret_k0: int = 0xDEADBEEFCAFEBABE,
    secret_k1: int = 0x0123456789ABCDEF,
) -> AoSoARekeyResult:
    out = AoSoARekeyResult()
    rc = lib.gno_v99_run_aosoa_rekey(
        N,
        K_live,
        epochs,
        dirty_per_epoch,
        scrub_interval,
        tier,
        fault_mode,
        secret_k0,
        secret_k1,
        X_init.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(out),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v99_run_aosoa_rekey failed with rc={rc}")
    return out


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_part_a_equivalence_matrix(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    N, K_live, epochs, dirty, scrub_iv = 64, 128, 16, 8, 4
    X_init = make_init_state(N, K_live, seed=9901)
    oracle_digest = python_v99_oracle(X_init, N, K_live, epochs, dirty)
    state_bytes = N * K_live * 8

    rows: List[Dict[str, object]] = []
    for tier_id, tier_name in TIERS:
        for fm_id, fm_name in PART_A_FAULT_MODES:
            res = run_tier(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, fm_id)
            oracle_match = int(int(res.output_digest) == oracle_digest)
            silent = int((not oracle_match) and (int(res.uncorrectable_detected) == 0))
            rows.append(
                {
                    "tier": tier_name,
                    "fault_mode": fm_name,
                    "auth_bits": int(res.auth_bits),
                    "state_bytes": state_bytes,
                    "ecc_meta_bytes": int(res.ecc_meta_bytes),
                    "meta_overhead_pct": f"{100.0 * res.ecc_meta_bytes / state_bytes:.3f}",
                    "scrub_count": int(res.scrub_count),
                    "rekey_count": int(res.rekey_count),
                    "avx512_ifma_used": int(res.avx512_ifma_used),
                    "aosoa_used": int(res.aosoa_used),
                    "rekey_used": int(res.rekey_used),
                    "faults_repaired": int(res.faults_repaired),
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
    oracle_digest: int,
    trials: int,
) -> Tuple[float, float, AoSoARekeyResult, int]:
    # Warmup trial
    _ = run_tier(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, fault_mode)
    latencies: List[float] = []
    last_res = None
    all_match = 1
    for _ in range(trials):
        res = run_tier(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, fault_mode)
        latencies.append(float(res.elapsed_us))
        if int(res.output_digest) != oracle_digest:
            all_match = 0
        last_res = res
    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))]
    assert last_res is not None
    return p50, p95, last_res, all_match


def run_part_b_out_of_l2_benchmark(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    N, K_live, epochs, dirty, trials = 512, 1024, 64, 16, 5
    X_init = make_init_state(N, K_live, seed=9902)
    oracle_digest = python_v99_oracle(X_init, N, K_live, epochs, dirty)
    state_bytes = N * K_live * 8

    rows: List[Dict[str, object]] = []

    # 1. Clean steady (fault_mode = 0) at s8 and s1
    t2p_p50_by_iv: Dict[int, float] = {}
    rm_simd_p50_by_iv: Dict[int, float] = {}
    aosoa_scalar_p50_by_iv: Dict[int, float] = {}

    for scrub_iv in (8, 1):
        for tier_id, tier_name in (
            (0, "T2p_rowmajor_unkeyed"),
            (1, "T2a122_rowmajor_full_simd"),
            (2, "T2a122_aosoa_scalar"),
            (3, "T2a122_aosoa_full_simd"),
            (4, "T2a122_aosoa_rekey_simd"),
        ):
            p50, p95, res, all_match = _benchmark_config(
                lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, 0, oracle_digest, trials
            )
            if tier_id == 0:
                t2p_p50_by_iv[scrub_iv] = p50
            elif tier_id == 1:
                rm_simd_p50_by_iv[scrub_iv] = p50
            elif tier_id == 2:
                aosoa_scalar_p50_by_iv[scrub_iv] = p50

            ratio_vs_t2p = p50 / t2p_p50_by_iv[scrub_iv] if t2p_p50_by_iv[scrub_iv] > 0 else 1.0
            vs_rm_str = f"{rm_simd_p50_by_iv[scrub_iv] / p50:.3f}" if tier_id >= 1 else "n/a"
            vs_sc_str = f"{aosoa_scalar_p50_by_iv[scrub_iv] / p50:.3f}" if tier_id >= 2 else "n/a"

            rows.append(
                {
                    "scenario": "clean_steady",
                    "state_bytes": state_bytes,
                    "scrub_policy": f"s{scrub_iv}",
                    "tier": tier_name,
                    "auth_bits": int(res.auth_bits),
                    "ecc_meta_bytes": int(res.ecc_meta_bytes),
                    "meta_overhead_pct": f"{100.0 * res.ecc_meta_bytes / state_bytes:.3f}",
                    "scrub_count": int(res.scrub_count),
                    "rekey_count": int(res.rekey_count),
                    "traffic_bytes": int(res.traffic_bytes),
                    "p50_us": f"{p50:.2f}",
                    "p95_us": f"{p95:.2f}",
                    "speedup_vs_v98_rowmajor": vs_rm_str,
                    "speedup_vs_aosoa_scalar": vs_sc_str,
                    "overhead_vs_t2p_ratio": f"{ratio_vs_t2p:.3f}",
                    "faults_repaired": int(res.faults_repaired),
                    "uncorrectable_detected": int(res.uncorrectable_detected),
                    "oracle_match": all_match,
                    "trials": trials,
                }
            )

    # Tier 5: T2a122_aosoa_rekey_adaptive_S8_S1 in clean steady state (compared against s8 baselines)
    p50, p95, res, all_match = _benchmark_config(
        lib, X_init, N, K_live, epochs, dirty, 8, 5, 0, oracle_digest, trials
    )
    rows.append(
        {
            "scenario": "clean_steady",
            "state_bytes": state_bytes,
            "scrub_policy": "adaptive_S8_S1",
            "tier": "T2a122_aosoa_rekey_adaptive_S8_S1",
            "auth_bits": int(res.auth_bits),
            "ecc_meta_bytes": int(res.ecc_meta_bytes),
            "meta_overhead_pct": f"{100.0 * res.ecc_meta_bytes / state_bytes:.3f}",
            "scrub_count": int(res.scrub_count),
            "rekey_count": int(res.rekey_count),
            "traffic_bytes": int(res.traffic_bytes),
            "p50_us": f"{p50:.2f}",
            "p95_us": f"{p95:.2f}",
            "speedup_vs_v98_rowmajor": f"{rm_simd_p50_by_iv[8] / p50:.3f}",
            "speedup_vs_aosoa_scalar": f"{aosoa_scalar_p50_by_iv[8] / p50:.3f}",
            "overhead_vs_t2p_ratio": f"{p50 / t2p_p50_by_iv[8]:.3f}",
            "faults_repaired": int(res.faults_repaired),
            "uncorrectable_detected": int(res.uncorrectable_detected),
            "oracle_match": all_match,
            "trials": trials,
        }
    )

    # 2. Boundary fault storm (fault_mode = 5, 8 consecutive bursts at ep = 7..14)
    storm_configs = [
        (2, "T2a122_aosoa_scalar", 1, "s1"),
        (4, "T2a122_aosoa_rekey_simd", 1, "s1"),
        (4, "T2a122_aosoa_rekey_simd", 8, "s8"),
        (5, "T2a122_aosoa_rekey_adaptive_S8_S1", 8, "adaptive_S8_S1"),
    ]
    storm_scalar_s1_p50 = None
    for tier_id, tier_name, scrub_iv, policy_label in storm_configs:
        p50, p95, res, all_match = _benchmark_config(
            lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, 5, oracle_digest, trials
        )
        if tier_id == 2 and scrub_iv == 1:
            storm_scalar_s1_p50 = p50
        speedup_vs_sc = storm_scalar_s1_p50 / p50 if (storm_scalar_s1_p50 and p50 > 0) else 1.0
        rows.append(
            {
                "scenario": "boundary_fault_storm",
                "state_bytes": state_bytes,
                "scrub_policy": policy_label,
                "tier": tier_name,
                "auth_bits": int(res.auth_bits),
                "ecc_meta_bytes": int(res.ecc_meta_bytes),
                "meta_overhead_pct": f"{100.0 * res.ecc_meta_bytes / state_bytes:.3f}",
                "scrub_count": int(res.scrub_count),
                "rekey_count": int(res.rekey_count),
                "traffic_bytes": int(res.traffic_bytes),
                "p50_us": f"{p50:.2f}",
                "p95_us": f"{p95:.2f}",
                "speedup_vs_v98_rowmajor": f"{rm_simd_p50_by_iv[1] / p50:.3f}",
                "speedup_vs_aosoa_scalar": f"{speedup_vs_sc:.3f}",
                "overhead_vs_t2p_ratio": f"{p50 / t2p_p50_by_iv[1]:.3f}",
                "faults_repaired": int(res.faults_repaired),
                "uncorrectable_detected": int(res.uncorrectable_detected),
                "oracle_match": all_match,
                "trials": trials,
            }
        )

    return rows


def sha256_hex(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    lib = load_v99_lib()

    rows_a = run_part_a_equivalence_matrix(lib)
    csv_a = HERE / "aosoa-rekey-equivalence-v99.csv"
    write_csv(
        csv_a,
        [
            "tier",
            "fault_mode",
            "auth_bits",
            "state_bytes",
            "ecc_meta_bytes",
            "meta_overhead_pct",
            "scrub_count",
            "rekey_count",
            "avx512_ifma_used",
            "aosoa_used",
            "rekey_used",
            "faults_repaired",
            "uncorrectable_detected",
            "oracle_match",
            "silent_corruption",
            "output_digest_hex",
            "elapsed_us",
        ],
        rows_a,
    )

    rows_b = run_part_b_out_of_l2_benchmark(lib)
    csv_b = HERE / "out-of-l2-aosoa-rekey-v99.csv"
    write_csv(
        csv_b,
        [
            "scenario",
            "state_bytes",
            "scrub_policy",
            "tier",
            "auth_bits",
            "ecc_meta_bytes",
            "meta_overhead_pct",
            "scrub_count",
            "rekey_count",
            "traffic_bytes",
            "p50_us",
            "p95_us",
            "speedup_vs_v98_rowmajor",
            "speedup_vs_aosoa_scalar",
            "overhead_vs_t2p_ratio",
            "faults_repaired",
            "uncorrectable_detected",
            "oracle_match",
            "trials",
        ],
        rows_b,
    )

    print("=== Part A: Tiled-AoSoA & Epoch Re-Keying Equivalence Matrix (64x128 = 64 KB) ===")
    for r in rows_a:
        print(
            f"{r['tier']:33s} | {r['fault_mode']:26s} | "
            f"bits={r['auth_bits']:3d} ifma={r['avx512_ifma_used']} aosoa={r['aosoa_used']} "
            f"rekey={r['rekey_used']} rk={r['rekey_count']:2d} scrubs={r['scrub_count']:2d} "
            f"rep={r['faults_repaired']} det={r['uncorrectable_detected']} "
            f"ora={r['oracle_match']} sil={r['silent_corruption']} "
            f"digest={r['output_digest_hex']}"
        )

    print("\n=== Part B: Out-of-L2 4 MB Tiled-AoSoA & Epoch Re-Key Benchmark (512x1024, 64 ep, 5 trials) ===")
    for r in rows_b:
        print(
            f"{r['scenario']:20s} | {r['scrub_policy']:14s} | {r['tier']:33s} | "
            f"bits={r['auth_bits']:3d} meta={r['meta_overhead_pct']}% scrubs={r['scrub_count']:2d} "
            f"rk={r['rekey_count']:2d} p50={r['p50_us']:>9s} us p95={r['p95_us']:>9s} us "
            f"vs_v98={r['speedup_vs_v98_rowmajor']:>6s}x vs_sc={r['speedup_vs_aosoa_scalar']:>6s}x "
            f"vs_t2p={r['overhead_vs_t2p_ratio']}x "
            f"rep={r['faults_repaired']} det={r['uncorrectable_detected']} ora={r['oracle_match']}"
        )

    print(f"\nSHA-256: {C_SRC.name}={sha256_hex(C_SRC)}")
    print(f"SHA-256: {SO_PATH.name}={sha256_hex(SO_PATH)}")
    print(f"SHA-256: {csv_a.name}={sha256_hex(csv_a)}")
    print(f"SHA-256: {csv_b.name}={sha256_hex(csv_b)}")


if __name__ == "__main__":
    main()
