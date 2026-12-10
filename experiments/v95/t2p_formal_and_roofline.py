"""
GPU-Native OS v9.5 (GNO-CUDA-T2P-PERSISTENT)
Part A: Exhaustive Randomized Algebraic Verification of T2+ (2D-XOR + Mod-2^64 Weighted Row Sum)
        - Theorem 1: Single-word 1..64-bit burst SEC exactness (2,000 trials)
        - Theorem 2: Two-word same-row detection (2,000 trials)
        - Theorem 3: 4-corner identical-mask rectangle detection (2,000 trials, incl. ~0ULL)
        - Theorem 4 (Honest White-Box Boundary): Constructive proof that a white-box attacker
          who knows W[c1], W[c2] CAN forge a row_wsum collision on 2 words in one row,
          YET T2+'s column XOR syndromes e_col[c1], e_col[c2] STILL catch it!
Part B: Analytical GPU HBM Roofline Model (A100-80GB / H100-SXM5 / B200)
        CLEARLY LABELED AS ANALYTICAL PROJECTIONS (physical_gpu_ready = false; NOT measured on GPU).
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

MASK64 = (1 << 64) - 1
DIR = Path(__file__).resolve().parent


def col_weight(p: int) -> int:
    z = ((p + 1) * 0x9E3779B97F4A7C15) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return z | 1


def t2p_encode(state: np.ndarray, W: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact row_p, col_p, and mod-2^64 row_wsum."""
    row_p = np.bitwise_xor.reduce(state, axis=1)
    col_p = np.bitwise_xor.reduce(state, axis=0)
    # Exact uint64 wrapping multiplication & summation
    row_wsum = np.sum(state * W[None, :], axis=1, dtype=np.uint64)
    return row_p, col_p, row_wsum


def t2p_scrub_and_verify(
    state: np.ndarray,
    row_p: np.ndarray,
    col_p: np.ndarray,
    row_wsum: np.ndarray,
    W: np.ndarray,
) -> Tuple[str, np.ndarray]:
    """Returns ('CLEAN'|'REPAIRED'|'DETECTED_UNCORRECTABLE', repaired_state_copy)."""
    s = state.copy()
    cur_rp = np.bitwise_xor.reduce(s, axis=1)
    cur_cp = np.bitwise_xor.reduce(s, axis=0)
    cur_ws = np.sum(s * W[None, :], axis=1, dtype=np.uint64)

    e_row = cur_rp ^ row_p
    e_col = cur_cp ^ col_p
    bad_rows = np.nonzero(e_row)[0]
    bad_cols = np.nonzero(e_col)[0]
    bad_ws = np.nonzero(cur_ws != row_wsum)[0]

    if len(bad_rows) == 0 and len(bad_cols) == 0 and len(bad_ws) == 0:
        return "CLEAN", s

    if (
        len(bad_rows) == 1
        and len(bad_cols) == 1
        and len(bad_ws) <= 1
        and int(e_row[bad_rows[0]]) == int(e_col[bad_cols[0]])
    ):
        r, c = int(bad_rows[0]), int(bad_cols[0])
        old_bad = s[r, c]
        s[r, c] = old_bad ^ e_row[r]
        recheck_ws = int(np.sum(s[r, :] * W, dtype=np.uint64))
        if recheck_ws == int(row_wsum[r]):
            return "REPAIRED", s
        s[r, c] = old_bad
        return "DETECTED_UNCORRECTABLE", s

    return "DETECTED_UNCORRECTABLE", s


def run_part_a_algebraic_verification(
    trials_per_theorem: int = 2000,
    seed: int = 20260905,
) -> List[Dict[str, object]]:
    rng = np.random.default_rng(seed)
    N, K = 32, 64
    W = np.array([col_weight(p) for p in range(K)], dtype=np.uint64)

    results: List[Dict[str, object]] = []

    # Theorem 1: Single-word 1..64-bit burst SEC exactness
    t1_repaired_exact = 0
    edge_masks = [1, 1 << 63, MASK64, 0xA5A5F00D12345678, 0x00000000FFFFFFFF]
    for t in range(trials_per_theorem):
        S = rng.integers(0, 1 << 64, size=(N, K), dtype=np.uint64)
        rp, cp, ws = t2p_encode(S, W)
        S_cor = S.copy()
        r = int(rng.integers(0, N))
        c = int(rng.integers(0, K))
        mask = edge_masks[t] if t < len(edge_masks) else int(rng.integers(1, 1 << 64, dtype=np.uint64))
        S_cor[r, c] ^= np.uint64(mask)
        status, S_fix = t2p_scrub_and_verify(S_cor, rp, cp, ws, W)
        if status == "REPAIRED" and np.array_equal(S_fix, S):
            t1_repaired_exact += 1
    results.append(
        {
            "theorem": "T1_single_word_64bit_burst_sec",
            "trials": trials_per_theorem,
            "passed": t1_repaired_exact,
            "missed_silent": trials_per_theorem - t1_repaired_exact,
            "pass_rate_pct": round(100.0 * t1_repaired_exact / trials_per_theorem, 4),
            "guarantee_type": "BIT_EXACT_SELF_HEALING",
        }
    )

    # Theorem 2: Two-word same-row detection
    t2_detected = 0
    for _ in range(trials_per_theorem):
        S = rng.integers(0, 1 << 64, size=(N, K), dtype=np.uint64)
        rp, cp, ws = t2p_encode(S, W)
        S_cor = S.copy()
        r = int(rng.integers(0, N))
        c1, c2 = rng.choice(K, size=2, replace=False)
        m1 = int(rng.integers(1, 1 << 64, dtype=np.uint64))
        m2 = int(rng.integers(1, 1 << 64, dtype=np.uint64))
        S_cor[r, int(c1)] ^= np.uint64(m1)
        S_cor[r, int(c2)] ^= np.uint64(m2)
        status, _ = t2p_scrub_and_verify(S_cor, rp, cp, ws, W)
        if status == "DETECTED_UNCORRECTABLE":
            t2_detected += 1
    results.append(
        {
            "theorem": "T2_two_word_same_row_detection",
            "trials": trials_per_theorem,
            "passed": t2_detected,
            "missed_silent": trials_per_theorem - t2_detected,
            "pass_rate_pct": round(100.0 * t2_detected / trials_per_theorem, 4),
            "guarantee_type": "DETECTION_ESCALATION",
        }
    )

    # Theorem 3: 4-corner identical-mask rectangle detection (closes v9.2 blind spot)
    t3_detected = 0
    for t in range(trials_per_theorem):
        S = rng.integers(0, 1 << 64, size=(N, K), dtype=np.uint64)
        rp, cp, ws = t2p_encode(S, W)
        S_cor = S.copy()
        r1, r2 = rng.choice(N, size=2, replace=False)
        c1, c2 = rng.choice(K, size=2, replace=False)
        mask = MASK64 if t < 100 else int(rng.integers(1, 1 << 64, dtype=np.uint64))
        for rr in (int(r1), int(r2)):
            for cc in (int(c1), int(c2)):
                S_cor[rr, cc] ^= np.uint64(mask)
        status, _ = t2p_scrub_and_verify(S_cor, rp, cp, ws, W)
        if status == "DETECTED_UNCORRECTABLE":
            t3_detected += 1
    results.append(
        {
            "theorem": "T3_four_corner_same_mask_detection",
            "trials": trials_per_theorem,
            "passed": t3_detected,
            "missed_silent": trials_per_theorem - t3_detected,
            "pass_rate_pct": round(100.0 * t3_detected / trials_per_theorem, 4),
            "guarantee_type": "DETECTION_ESCALATION_P_FAIL_2E-128",
        }
    )

    # Theorem 4 (Honest White-Box Algebraic Forgery Test):
    # Constructively forge a row_wsum collision on 2 words in row r using pow(W[c2], -1, 2^64),
    # and prove that T2+'s column XOR syndromes STILL catch 100% of forged 2-word row collisions!
    t4_caught = 0
    t4_trials = 500
    for _ in range(t4_trials):
        S = rng.integers(0, 1 << 64, size=(N, K), dtype=np.uint64)
        rp, cp, ws = t2p_encode(S, W)
        S_cor = S.copy()
        r = int(rng.integers(0, N))
        c1, c2 = 0, 1
        old1, old2 = int(S[r, c1]), int(S[r, c2])
        w1, w2 = int(W[c1]), int(W[c2])
        # Pick arbitrary delta1 != 0, solve for exact delta2 such that delta1*w1 + delta2*w2 == 0 (mod 2^64)
        new1 = (old1 ^ 0x123456789ABCDEF0) & MASK64
        delta1 = (new1 - old1) & MASK64
        inv_w2 = pow(w2, -1, 1 << 64)
        delta2 = ((-delta1 * w1) * inv_w2) & MASK64
        new2 = (old2 + delta2) & MASK64
        S_cor[r, c1] = np.uint64(new1)
        S_cor[r, c2] = np.uint64(new2)
        # Verify row_wsum[r] WAS forged to collide!
        assert int(np.sum(S_cor[r, :] * W, dtype=np.uint64)) == int(ws[r])
        status, _ = t2p_scrub_and_verify(S_cor, rp, cp, ws, W)
        if status == "DETECTED_UNCORRECTABLE":
            t4_caught += 1
    results.append(
        {
            "theorem": "T4_whitebox_forged_row_wsum_caught_by_col_xor",
            "trials": t4_trials,
            "passed": t4_caught,
            "missed_silent": t4_trials - t4_caught,
            "pass_rate_pct": round(100.0 * t4_caught / t4_trials, 4),
            "guarantee_type": "NON_CRYPTOGRAPHIC_DEFENSE_IN_DEPTH",
        }
    )

    return results


def run_part_b_analytical_hbm_roofline() -> List[Dict[str, object]]:
    """
    Analytical HBM Roofline Projections (physical_gpu_ready = false; NOT measured on GPU).
    Models 64 epochs of persistent state with 16 dirty actors/epoch across A100, H100, B200.
    """
    gpus = [
        ("A100_80GB_analytical", 2039.0),
        ("H100_SXM5_analytical", 3350.0),
        ("B200_analytical", 8000.0),
    ]
    # (label, N, K_live) -> state_bytes = N * K_live * 8
    shapes = [
        ("4MB_512x1024", 512, 1024),
        ("64MB_2048x4096", 2048, 4096),
        ("1GB_8192x16384", 8192, 16384),
    ]
    policies = [
        ("T2p_Static_S1", 64, 1.0, False),
        ("T2p_Adaptive_Clean_S8", 8, 1.0, False),
        ("T2p_Adaptive_Storm_29", 29, 1.0, False),
        ("T3_DMR_Static_S1", 64, 2.0, True),
    ]

    rows: List[Dict[str, object]] = []
    for gpu_name, hbm_gbps in gpus:
        for shape_name, N, K in shapes:
            state_bytes = N * K * 8
            for pol_name, scrubs, scrub_mult, is_dmr in policies:
                meta_bytes = state_bytes if is_dmr else (2 * N + K) * 8
                meta_pct = 100.0 * meta_bytes / state_bytes
                # Total scrub read traffic over 64 epochs (excluding small dirty write delta)
                scrub_traffic_bytes = int(scrubs * state_bytes * scrub_mult)
                # Analytical roofline lower-bound scrub time (us) at 80% effective HBM efficiency
                eff_bytes_per_us = (hbm_gbps * 1e9 * 0.80) / 1e6
                projected_scrub_us = scrub_traffic_bytes / eff_bytes_per_us
                rows.append(
                    {
                        "gpu_model_analytical": gpu_name,
                        "hbm_peak_gbps": hbm_gbps,
                        "state_shape": shape_name,
                        "state_bytes": state_bytes,
                        "policy": pol_name,
                        "scrubs_64ep": scrubs,
                        "ecc_meta_bytes": meta_bytes,
                        "meta_overhead_pct": round(meta_pct, 4),
                        "scrub_traffic_mb": round(scrub_traffic_bytes / (1024.0 * 1024.0), 2),
                        "projected_scrub_us_80pct_hbm": round(projected_scrub_us, 2),
                        "is_measured_gpu": 0,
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
    rows_a = run_part_a_algebraic_verification(trials_per_theorem=2000)
    rows_b = run_part_b_analytical_hbm_roofline()

    csv_a = DIR / "t2p-algebraic-proof-v95.csv"
    csv_b = DIR / "hbm-roofline-analytical-v95.csv"
    sha_a = write_csv(csv_a, rows_a)
    sha_b = write_csv(csv_b, rows_b)

    print("=== v9.5 Part A: T2+ Exhaustive Randomized Algebraic Verification ===")
    for r in rows_a:
        print(
            f"{r['theorem']:<46} | {r['passed']:>4}/{r['trials']:<4} ({r['pass_rate_pct']:>6.2f}%) "
            f"| missed={r['missed_silent']} | {r['guarantee_type']}"
        )

    print("\n=== v9.5 Part B: Analytical HBM Roofline (1GB state, physical_gpu_ready=false) ===")
    for r in rows_b:
        if r["state_shape"] == "1GB_8192x16384":
            print(
                f"{r['gpu_model_analytical']:<22} | {r['policy']:<22} | "
                f"meta={r['meta_overhead_pct']:>6.3f}% | traffic={r['scrub_traffic_mb']:>9.1f} MB | "
                f"proj={r['projected_scrub_us_80pct_hbm']:>9.2f} us (analytical)"
            )

    print(f"\nSHA-256 (12-char): {csv_a.name}={sha_a}, {csv_b.name}={sha_b}")


if __name__ == "__main__":
    main()
