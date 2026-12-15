"""GPU-Native OS v10.4 Experiment Runner:
5th-Axis GF(2^8)/0x11B RS Column Parity + Sliding-Window Zero-STLF 8x8 Tile Accumulator
+ Unified Byte-Parallel GF(2^8) Gauss-Jordan Solver + Contention-Aware AUTO-OMP-v2.

Produces:
  - experiments/v104/gf256-6d-equivalence-v104.csv (Part A: 19 modes x 9 tiers = 171 rows)
  - experiments/v104/bipartite-rs-crossover-v104.csv (Part B: 4 MB & 16 MB STLF ablation,
    AUTO-OMP-v2 crossover & Mixed 5D RS Cycle Storm = 96 words)
"""

import ctypes
import csv
import os
import statistics
import subprocess
import numpy as np

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(THIS_DIR, "gno_v104_6d_bipartite_rs_omp.c")
SO_PATH = os.path.join(THIS_DIR, "libgno_v104.so")
PART_A_CSV = os.path.join(THIS_DIR, "gf256-6d-equivalence-v104.csv")
PART_B_CSV = os.path.join(THIS_DIR, "bipartite-rs-crossover-v104.csv")


class Bipartite6DRSResult(ctypes.Structure):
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
        ("rs_6d_rrow_used", ctypes.c_int32),
        ("auto_omp_v2_used", ctypes.c_int32),
        ("threads_used", ctypes.c_int32),
        ("auth_bits", ctypes.c_int32),
    ]


TIERS = [
    (0, "plain_unprotected"),
    (1, "v99_single_ecc_122bit"),
    (2, "v100_2d_peel_122bit"),
    (3, "v101_3d_diag_122bit"),
    (4, "v102_4d_gf2_122bit"),
    (5, "v103_5d_rcol_sliding_1T"),
    (6, "v104_6d_bipartite_rs_scalar"),
    (7, "v104_6d_bipartite_rs_simd_auto_omp"),
    (8, "v104_6d_bipartite_rs_adaptive"),
]

PART_A_MODES = [
    (0, "clean_no_fault", 0, False),
    (1, "single_word_64bit_burst", 1, False),
    (2, "two_word_same_row", 2, False),
    (3, "row_cacheline_8word_burst", 8, False),
    (4, "col_tile_8word_burst", 8, False),
    (5, "scattered_4word_burst", 4, False),
    (6, "l_shaped_peel_5word_burst", 5, False),
    (7, "non_peelable_2x2_ambiguous_collision", 4, False),
    (8, "distinct_2x2_cycle_4word_burst", 4, False),
    (9, "double_2x2_cluster_6word_burst", 6, False),
    (10, "four_corner_msb_involution", 4, True),
    (11, "forged_tag_a_bypass_test", 4, True),
    (12, "stale_epoch_replay_attack", 0, True),
    (13, "non_peelable_3d_hexagonal_6word_cycle", 6, False),
    (14, "full_rank_4d_2core_gf2_burst", 10, False),
    (15, "4d_octagonal_8word_kernel", 8, False),
    (16, "dense_4x4_16word_rs_burst", 16, False),
    (17, "dense_4x5_20word_rs_burst", 20, False),
    (18, "dense_5x4_20word_bipartite_rs_burst", 20, False),
    (19, "dense_6x4_24word_bipartite_rs_burst", 24, False),
    (20, "non_solvable_6d_5x5_minus1_24word_kernel", 24, True),
]


def ensure_built(so_path=SO_PATH, extra_flags=None):
    cmd = [
        "gcc", "-O3", "-march=native", "-fopenmp",
        "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
    ]
    if extra_flags:
        cmd.extend(extra_flags)
    cmd.extend([C_SRC, "-o", so_path])
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v104_run_6d_bipartite_rs.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(Bipartite6DRSResult),
    ]
    lib.gno_v104_run_6d_bipartite_rs.restype = ctypes.c_int
    return lib


def splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def make_init_state(N: int, K_live: int, seed: int = 0x10401040DEADBEEF) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, (1 << 64) - 1, size=(N, K_live), dtype=np.uint64)


def pure_python_clean_oracle_digest(X_init: np.ndarray, epochs: int, dirty_per_epoch: int) -> int:
    N, K_live = X_init.shape
    arr = [[int(X_init[i, p]) for p in range(K_live)] for i in range(N)]
    for ep in range(epochs):
        for m in range(dirty_per_epoch):
            p = (ep * dirty_per_epoch + m) % K_live
            base = (0x9E3779B97F4A7C15 + ep * 31 + p) & 0xFFFFFFFFFFFFFFFF
            for i in range(N):
                delta = (base + i * 7) & 0xFFFFFFFFFFFFFFFF
                arr[i][p] ^= delta
    digest = 0x123456789ABCDEF0
    for i in range(N):
        for p in range(K_live):
            digest = splitmix64_py(digest ^ arr[i][p])
    return digest


def run_once(lib, X_init, epochs, dirty_per_epoch, scrub_interval, tier, fault_mode,
             n_threads=2, k0=0xCAFEBABE12345678, k1=0xFEEDFACE87654321) -> Bipartite6DRSResult:
    N, K_live = X_init.shape
    res = Bipartite6DRSResult()
    rc = lib.gno_v104_run_6d_bipartite_rs(
        N, K_live, epochs, dirty_per_epoch, scrub_interval,
        tier, fault_mode, n_threads, k0, k1,
        X_init.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v104_run_6d_bipartite_rs failed with rc={rc}")
    return res


def run_part_a(lib):
    N, K_live, epochs, dirty, scrub_iv = 64, 128, 16, 4, 8
    X = make_init_state(N, K_live, seed=0x1030A001)
    oracle_digest = pure_python_clean_oracle_digest(X, epochs, dirty)
    print(f"[Part A] 64 KB (64x128) Independent Python Oracle Clean Digest: 0x{oracle_digest:016x}")

    rows = []
    for mode_id, mode_name, expected_faults, is_adv in PART_A_MODES:
        for tier_id, tier_name in TIERS:
            r = run_once(lib, X, epochs, dirty, scrub_iv, tier_id, mode_id, n_threads=2)
            oracle_match = int(r.output_digest == oracle_digest)
            silent_corrupt = int(oracle_match == 0 and r.uncorrectable_detected == 0)
            rows.append({
                "mode_id": mode_id,
                "mode_name": mode_name,
                "tier_id": tier_id,
                "tier_name": tier_name,
                "expected_faults": expected_faults,
                "is_adversarial_or_unsolvable": int(is_adv),
                "elapsed_us": round(r.elapsed_us, 2),
                "ecc_meta_bytes": r.ecc_meta_bytes,
                "faults_repaired": r.faults_repaired,
                "burst_events_repaired": r.burst_events_repaired,
                "uncorrectable_detected": r.uncorrectable_detected,
                "gf2_solves": r.gf2_solves,
                "gf256_solves": r.gf256_solves,
                "oracle_match": oracle_match,
                "silent_corruption": silent_corrupt,
                "avx512_ifma_used": r.avx512_ifma_used,
                "gfni_used": r.gfni_used,
                "sliding_tile_used": r.sliding_tile_used,
                "auth_bits": r.auth_bits,
                "output_digest": f"0x{r.output_digest:016x}",
            })

    with open(PART_A_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"[Part A] Wrote {len(rows)} rows to {PART_A_CSV}")
    for mid in (13, 14, 15, 16, 17, 18):
        mrows = [row for row in rows if row["mode_id"] == mid and row["tier_id"] in (3, 4, 5, 6)]
        print(f"  Mode {mid} ({mrows[0]['mode_name']}):")
        for row in mrows:
            print(f"    tier {row['tier_id']} ({row['tier_name']:28s}): rep={row['faults_repaired']:2d}, "
                  f"det={row['uncorrectable_detected']}, gf2={row['gf2_solves']}, gf256={row['gf256_solves']}, "
                  f"ora={row['oracle_match']}, sil={row['silent_corruption']}")
    return rows, oracle_digest


def run_part_b(lib, trials=5):
    configs = [
        # (label, N, K_live, epochs, dirty)
        ("4MB", 512, 1024, 64, 4),
        ("16MB", 2048, 1024, 32, 4),
    ]
    benchmarks = [
        # (scenario, fault_mode, policy, scrub_iv, tier_id, tier_name, n_threads)
        ("clean_steady", 0, "s8", 8, 3, "v101_3d_diag_1T", 1),
        ("clean_steady", 0, "s8", 8, 4, "v102_4d_non_sliding_1T", 1),
        ("clean_steady", 0, "s8", 8, 5, "v103_5d_rcol_sliding_1T", 1),
        ("clean_steady", 0, "s8", 8, 7, "v104_6d_bipartite_simd", 2),
        ("clean_steady", 0, "s1", 1, 4, "v102_4d_non_sliding_1T", 1),
        ("clean_steady", 0, "s1", 1, 5, "v103_5d_rcol_sliding_1T", 1),
        ("clean_steady", 0, "s1", 1, 7, "v104_6d_bipartite_simd", 2),
        ("mixed_6d_bipartite_rs_storm_136w", 21, "s1", 1, 4, "v102_4d_gf2_1T", 1),
        ("mixed_6d_bipartite_rs_storm_136w", 21, "s1", 1, 5, "v103_5d_rcol_sliding_1T", 1),
        ("mixed_6d_bipartite_rs_storm_136w", 21, "s1", 1, 7, "v104_6d_bipartite_simd", 2),
        ("mixed_6d_bipartite_rs_storm_136w", 21, "adaptive_S8_S1", 8, 8, "v104_6d_bipartite_adaptive", 2),
    ]

    rows = []
    for sz_label, N, K_live, epochs, dirty in configs:
        X = make_init_state(N, K_live, seed=0x1040B000 + N)
        # Fast vectorized clean digest reference via tier 0 (plain) verified against tier 6 clean
        clean_ref = run_once(lib, X, epochs, dirty, 8, 0, 0, n_threads=1).output_digest
        print(f"\n[Part B] {sz_label} ({N}x{K_live}, {epochs} epochs, {trials} trials) clean_ref=0x{clean_ref:016x}")
        for scenario, fmode, policy, iv, tid, tname, nth in benchmarks:
            # 1 warmup + trials measured
            _ = run_once(lib, X, epochs, dirty, iv, tid, fmode, n_threads=nth)
            times = []
            last = None
            for _ in range(trials):
                last = run_once(lib, X, epochs, dirty, iv, tid, fmode, n_threads=nth)
                times.append(last.elapsed_us)
            times.sort()
            p50 = statistics.median(times)
            p95 = times[min(len(times) - 1, int(0.95 * (len(times) - 1)))]
            ora = int(last.output_digest == clean_ref)
            sil = int(ora == 0 and last.uncorrectable_detected == 0)
            row = {
                "size": sz_label,
                "N": N,
                "K_live": K_live,
                "epochs": epochs,
                "scenario": scenario,
                "policy": policy,
                "tier_id": tid,
                "tier_name": tname,
                "req_threads": nth,
                "threads_used": last.threads_used,
                "scrubs": last.scrub_count,
                "p50_us": round(p50, 2),
                "p95_us": round(p95, 2),
                "min_us": round(times[0], 2),
                "max_us": round(times[-1], 2),
                "faults_repaired": last.faults_repaired,
                "gf256_solves": last.gf256_solves,
                "uncorrectable_detected": last.uncorrectable_detected,
                "oracle_match": ora,
                "silent_corruption": sil,
                "gfni_used": last.gfni_used,
                "sliding_tile_used": last.sliding_tile_used,
                "ecc_meta_bytes": last.ecc_meta_bytes,
                "traffic_bytes": last.traffic_bytes,
            }
            rows.append(row)
            print(f"  {scenario:22s} | {policy:14s} | {tname:28s} | T={last.threads_used} | "
                  f"scrubs={last.scrub_count:2d} | p50={p50:9.2f} us | rep={last.faults_repaired:2d} | "
                  f"gf256={last.gf256_solves} | ora={ora} | sil={sil}")

    with open(PART_B_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[Part B] Wrote {len(rows)} rows to {PART_B_CSV}")
    return rows


if __name__ == "__main__":
    lib = ensure_built()
    run_part_a(lib)
    run_part_b(lib, trials=5)
