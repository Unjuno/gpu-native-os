"""
GPU-Native OS v9.6 (GNO-KEYED-MAC-BFT-TIER)
Prime-Field F_{2^61-1} Carter-Wegman Keyed Incremental Row MAC (T2-Auth)
vs. Unkeyed Mod-2^64 Weighted Row Sum (T2+ from v9.3/v9.5).

Part A (adversarial-mac-matrix-v96.csv):
  64x128 (64 KB), 16 epochs, dirty=8, scrub_interval=4, across 5 fault modes
  including fault_mode=4 (four_corner_msb_involution, mask=0x8000000000000000)
  which algebraically defeats ANY odd-weight mod-2^64 sum (2^63*W == 2^63 mod 2^64)
  and even FNV-1a over Z/2^64Z, but is deterministically caught by the F_{2^61-1}
  prime-field keyed MAC.

Part B (out-of-l2-auth-overhead-v96.csv):
  512x1024 (4 MB, > 2 MB L2/core), 16 epochs, dirty=16, scrub_interval in {1, 4},
  5 trials each, measuring exact P50/P95 latency overhead of F_{2^61-1} MAC vs T2+.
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
C_SRC = HERE / "gno_v96_keyed_mac.c"
SO_PATH = HERE / "libgno_v96.so"

TIERS: List[Tuple[int, str]] = [
    (0, "T2p_mod2_64_unkeyed"),
    (1, "T2a_mersenne61_mac"),
]

FAULT_MODES: List[Tuple[int, str]] = [
    (0, "none"),
    (1, "single_word_64bit_burst"),
    (2, "two_word_same_row"),
    (3, "four_corner_same_mask"),
    (4, "four_corner_msb_involution"),
]


class KeyedMacResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("ecc_meta_bytes", ctypes.c_uint64),
        ("traffic_bytes", ctypes.c_uint64),
        ("faults_repaired", ctypes.c_int32),
        ("uncorrectable_detected", ctypes.c_int32),
    ]


def load_v96_lib() -> ctypes.CDLL:
    if not SO_PATH.exists():
        subprocess.run(
            [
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
            ],
            check=True,
        )
    lib = ctypes.CDLL(str(SO_PATH))
    lib.gno_v96_run_auth_tier.argtypes = [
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
        ctypes.POINTER(KeyedMacResult),
    ]
    lib.gno_v96_run_auth_tier.restype = ctypes.c_int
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


def python_v96_oracle(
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
) -> KeyedMacResult:
    out = KeyedMacResult()
    rc = lib.gno_v96_run_auth_tier(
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
        raise RuntimeError(f"gno_v96_run_auth_tier failed with rc={rc}")
    return out


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_part_a_adversarial_matrix(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    N, K_live, epochs, dirty, scrub_iv = 64, 128, 16, 8, 4
    X_init = make_init_state(N, K_live, seed=9601)
    oracle_digest = python_v96_oracle(X_init, N, K_live, epochs, dirty)
    state_bytes = N * K_live * 8

    rows: List[Dict[str, object]] = []
    for tier_id, tier_name in TIERS:
        for fm_id, fm_name in FAULT_MODES:
            res = run_tier(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, fm_id)
            oracle_match = int(res.output_digest == oracle_digest)
            silent = int((not oracle_match) and (res.uncorrectable_detected == 0))
            rows.append(
                {
                    "tier": tier_name,
                    "fault_mode": fm_name,
                    "state_bytes": state_bytes,
                    "ecc_meta_bytes": int(res.ecc_meta_bytes),
                    "meta_overhead_pct": f"{100.0 * res.ecc_meta_bytes / state_bytes:.3f}",
                    "faults_repaired": int(res.faults_repaired),
                    "uncorrectable_detected": int(res.uncorrectable_detected),
                    "oracle_match": oracle_match,
                    "silent_corruption": silent,
                    "elapsed_us": f"{res.elapsed_us:.2f}",
                }
            )
    return rows


def run_part_b_out_of_l2_auth_overhead(lib: ctypes.CDLL) -> List[Dict[str, object]]:
    N, K_live, epochs, dirty, trials = 512, 1024, 16, 16, 5
    X_init = make_init_state(N, K_live, seed=9602)
    oracle_digest = python_v96_oracle(X_init, N, K_live, epochs, dirty)
    state_bytes = N * K_live * 8

    rows: List[Dict[str, object]] = []
    for scrub_iv in (1, 4):
        t2p_p50 = None
        for tier_id, tier_name in TIERS:
            _ = run_tier(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, 0)
            latencies: List[float] = []
            last_res = None
            all_match = 1
            for _ in range(trials):
                res = run_tier(lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, 0)
                latencies.append(float(res.elapsed_us))
                if int(res.output_digest) != oracle_digest:
                    all_match = 0
                last_res = res
            latencies.sort()
            p50 = statistics.median(latencies)
            p95 = latencies[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))]
            if tier_id == 0:
                t2p_p50 = p50
            ratio = p50 / t2p_p50 if (t2p_p50 and t2p_p50 > 0) else 1.0
            assert last_res is not None
            rows.append(
                {
                    "state_bytes": state_bytes,
                    "scrub_interval": scrub_iv,
                    "tier": tier_name,
                    "ecc_meta_bytes": int(last_res.ecc_meta_bytes),
                    "meta_overhead_pct": f"{100.0 * last_res.ecc_meta_bytes / state_bytes:.3f}",
                    "traffic_bytes": int(last_res.traffic_bytes),
                    "p50_us": f"{p50:.2f}",
                    "p95_us": f"{p95:.2f}",
                    "overhead_vs_t2p_ratio": f"{ratio:.3f}",
                    "oracle_match": all_match,
                    "trials": trials,
                }
            )
    return rows


def sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def main() -> None:
    lib = load_v96_lib()

    rows_a = run_part_a_adversarial_matrix(lib)
    csv_a = HERE / "adversarial-mac-matrix-v96.csv"
    write_csv(
        csv_a,
        [
            "tier",
            "fault_mode",
            "state_bytes",
            "ecc_meta_bytes",
            "meta_overhead_pct",
            "faults_repaired",
            "uncorrectable_detected",
            "oracle_match",
            "silent_corruption",
            "elapsed_us",
        ],
        rows_a,
    )

    rows_b = run_part_b_out_of_l2_auth_overhead(lib)
    csv_b = HERE / "out-of-l2-auth-overhead-v96.csv"
    write_csv(
        csv_b,
        [
            "state_bytes",
            "scrub_interval",
            "tier",
            "ecc_meta_bytes",
            "meta_overhead_pct",
            "traffic_bytes",
            "p50_us",
            "p95_us",
            "overhead_vs_t2p_ratio",
            "oracle_match",
            "trials",
        ],
        rows_b,
    )

    print("=== Part A: Adversarial MAC Fault Matrix (64x128 = 64 KB) ===")
    for r in rows_a:
        print(
            f"{r['tier']:22s} | {r['fault_mode']:28s} | "
            f"rep={r['faults_repaired']} det={r['uncorrectable_detected']} "
            f"ora={r['oracle_match']} sil={r['silent_corruption']} "
            f"meta={r['ecc_meta_bytes']}B ({r['meta_overhead_pct']}%)"
        )

    print("\n=== Part B: Out-of-L2 4 MB Auth MAC Overhead (512x1024, 5 trials) ===")
    for r in rows_b:
        print(
            f"s{r['scrub_interval']} | {r['tier']:22s} | "
            f"p50={r['p50_us']:>8s} us p95={r['p95_us']:>8s} us "
            f"ratio={r['overhead_vs_t2p_ratio']}x "
            f"meta={r['ecc_meta_bytes']}B ({r['meta_overhead_pct']}%) "
            f"traffic={r['traffic_bytes']}B ora={r['oracle_match']}"
        )

    print(f"\nSHA-256 (12-char): {csv_a.name}={sha256_short(csv_a)}, {csv_b.name}={sha256_short(csv_b)}")


if __name__ == "__main__":
    main()
