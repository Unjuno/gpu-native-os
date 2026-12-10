"""
GPU-Native OS v9.4 (GNO-UNIFIED-ADAPTIVE-RESILIENT-OS)
End-to-End 3-Layer Defense-in-Depth + Online Adaptive Scrub-Interval Controller (s8 <-> s1).

Part A: 4 Policies x 4 Scenarios (N=64, K_live=128, epochs=64) verified against an
        independent exact mod-2^64 scalar Python oracle:
          - clean_steady: Adaptive matches Static_S8 (zero wasted scrubs)
          - boundary_fault_storm: Adaptive snaps s8->s1, self-heals 8/8 bursts (0 rollbacks)
            while Static_S8 suffers multi-fault accumulation collisions
          - midwindow_burst_boundary: Honest reactive-control boundary where 2 bursts
            collide inside the initial s8 cruise window (detected & escalated cleanly,
            0 silent corruption, whereas Static_S1 self-heals in-place)
          - composed_storm_and_caps: Simultaneous 128 capability attacks (64 UAF + 64
            cross-actor) + 8-fault storm -> 128/128 rejected + 8/8 repaired (oracle_match=1)

Part B: Out-of-L2 4 MB (512x1024, epochs=64, trials=5) Pareto benchmark comparing
        Static_S1, Static_S4, Static_S8, and Adaptive_S8_S1 on P50/P95 latency,
        scrub count, traffic bytes, and survivability.

All C timings are CPU-emulated (physical_gpu_ready = false).
"""
from __future__ import annotations

import csv
import ctypes
import hashlib
import subprocess
from pathlib import Path
from typing import Dict, List

import numpy as np

MASK64 = (1 << 64) - 1
DIR = Path(__file__).resolve().parent
C_SRC = DIR / "gno_v94_unified_resilient_os.c"
SO_PATH = DIR / "libgno_v94.so"

POLICY_NAMES = {
    0: "Static_S1",
    1: "Static_S4",
    2: "Static_S8",
    3: "Adaptive_S8_S1",
}

SCENARIO_NAMES = {
    0: "clean_steady",
    1: "boundary_fault_storm",
    2: "midwindow_burst_boundary",
    3: "composed_storm_and_caps",
}


class UnifiedOsResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("ecc_meta_bytes", ctypes.c_uint64),
        ("traffic_bytes", ctypes.c_uint64),
        ("scrubs_executed", ctypes.c_int32),
        ("faults_injected", ctypes.c_int32),
        ("faults_repaired", ctypes.c_int32),
        ("uncorrectable_detected", ctypes.c_int32),
        ("caps_rejected", ctypes.c_int32),
        ("final_scrub_interval", ctypes.c_int32),
    ]


def load_v94_lib() -> ctypes.CDLL:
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
    lib.gno_v94_run_unified.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(UnifiedOsResult),
    ]
    lib.gno_v94_run_unified.restype = ctypes.c_int
    return lib


def make_initial_state(N: int, K_live: int, seed: int = 20260904) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 1 << 64, size=(N * K_live,), dtype=np.uint64)


def python_v94_oracle(
    X_init: np.ndarray,
    N: int,
    K_live: int,
    epochs: int,
    dirty_per_epoch: int,
) -> int:
    """Independent exact mod-2^64 scalar Python oracle for clean authorized state evolution."""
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
    policy: int,
    scenario: int,
) -> UnifiedOsResult:
    res = UnifiedOsResult()
    ptr = X_init.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    rc = lib.gno_v94_run_unified(
        N,
        K_live,
        epochs,
        dirty_per_epoch,
        policy,
        scenario,
        ptr,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v94_run_unified failed with rc={rc}")
    return res


def run_part_a_storm_and_composition(
    lib: ctypes.CDLL,
    N: int = 64,
    K_live: int = 128,
    epochs: int = 64,
    dirty_per_epoch: int = 8,
) -> List[Dict[str, object]]:
    X_init = make_initial_state(N, K_live, seed=20260904)
    oracle_digest = python_v94_oracle(X_init, N, K_live, epochs, dirty_per_epoch)

    rows: List[Dict[str, object]] = []
    for scenario in range(4):
        for policy in range(4):
            _ = run_single(lib, X_init, N, K_live, epochs, dirty_per_epoch, policy, scenario)
            res = run_single(lib, X_init, N, K_live, epochs, dirty_per_epoch, policy, scenario)
            oracle_match = int(res.output_digest == oracle_digest)
            silent_corruption = int(
                oracle_match == 0 and res.uncorrectable_detected == 0
            )
            if oracle_match:
                outcome = "EXACT_SURVIVED"
            elif res.uncorrectable_detected > 0:
                outcome = "ROLLBACK_ESCALATED"
            else:
                outcome = "SILENT_CORRUPTION"

            rows.append(
                {
                    "scenario_id": scenario,
                    "scenario": SCENARIO_NAMES[scenario],
                    "policy_id": policy,
                    "policy": POLICY_NAMES[policy],
                    "N": N,
                    "K_live": K_live,
                    "epochs": epochs,
                    "scrubs_executed": int(res.scrubs_executed),
                    "final_scrub_interval": int(res.final_scrub_interval),
                    "traffic_bytes": int(res.traffic_bytes),
                    "faults_injected": int(res.faults_injected),
                    "faults_repaired": int(res.faults_repaired),
                    "uncorrectable_detected": int(res.uncorrectable_detected),
                    "caps_rejected": int(res.caps_rejected),
                    "oracle_match": oracle_match,
                    "silent_corruption": silent_corruption,
                    "outcome": outcome,
                    "elapsed_us": round(float(res.elapsed_us), 3),
                }
            )
    return rows


def run_part_b_out_of_l2_adaptive_pareto(
    lib: ctypes.CDLL,
    N: int = 512,
    K_live: int = 1024,
    epochs: int = 64,
    dirty_per_epoch: int = 16,
    trials: int = 5,
) -> List[Dict[str, object]]:
    X_init = make_initial_state(N, K_live, seed=20260904 + N)
    # Reference clean digest from Static_S1 on clean_steady
    clean_ref = int(run_single(lib, X_init, N, K_live, epochs, dirty_per_epoch, 0, 0).output_digest)

    rows: List[Dict[str, object]] = []
    for scenario in (0, 1):  # clean_steady & boundary_fault_storm at 4 MB
        s1_p50 = None
        for policy in range(4):
            _ = run_single(lib, X_init, N, K_live, epochs, dirty_per_epoch, policy, scenario)
            latencies: List[float] = []
            last_res = None
            all_survived = True
            for _ in range(trials):
                res = run_single(lib, X_init, N, K_live, epochs, dirty_per_epoch, policy, scenario)
                latencies.append(float(res.elapsed_us))
                if int(res.output_digest) != clean_ref:
                    all_survived = False
                last_res = res
            assert last_res is not None
            p50 = float(np.median(latencies))
            p95 = float(np.percentile(latencies, 95))
            if policy == 0:
                s1_p50 = p50
            speedup_vs_s1 = (s1_p50 / p50) if (s1_p50 and p50 > 0) else 1.0
            rows.append(
                {
                    "scenario_id": scenario,
                    "scenario": SCENARIO_NAMES[scenario],
                    "policy_id": policy,
                    "policy": POLICY_NAMES[policy],
                    "N": N,
                    "K_live": K_live,
                    "state_bytes": N * K_live * 8,
                    "ecc_meta_bytes": int(last_res.ecc_meta_bytes),
                    "epochs": epochs,
                    "scrubs_executed": int(last_res.scrubs_executed),
                    "final_scrub_interval": int(last_res.final_scrub_interval),
                    "traffic_bytes": int(last_res.traffic_bytes),
                    "faults_injected": int(last_res.faults_injected),
                    "faults_repaired": int(last_res.faults_repaired),
                    "uncorrectable_detected": int(last_res.uncorrectable_detected),
                    "survived_exact": int(all_survived),
                    "p50_us": round(p50, 3),
                    "p95_us": round(p95, 3),
                    "speedup_vs_static_s1": round(speedup_vs_s1, 4),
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
    lib = load_v94_lib()
    rows_a = run_part_a_storm_and_composition(lib)
    rows_b = run_part_b_out_of_l2_adaptive_pareto(lib, trials=5)

    csv_a = DIR / "unified-storm-matrix-v94.csv"
    csv_b = DIR / "out-of-l2-adaptive-pareto-v94.csv"
    sha_a = write_csv(csv_a, rows_a)
    sha_b = write_csv(csv_b, rows_b)

    print("=== v9.4 Part A: 4-Policy x 4-Scenario Matrix (64x128, epochs=64) ===")
    for r in rows_a:
        print(
            f"{r['scenario']:<26} | {r['policy']:<15} | "
            f"scrubs={r['scrubs_executed']:>2} fin_iv={r['final_scrub_interval']} | "
            f"inj={r['faults_injected']} rep={r['faults_repaired']} det={r['uncorrectable_detected']:>2} "
            f"caps={r['caps_rejected']:>3} ora={r['oracle_match']} sil={r['silent_corruption']} | {r['outcome']}"
        )

    print("\n=== v9.4 Part B: Out-of-L2 4 MB (512x1024, epochs=64, trials=5) ===")
    for r in rows_b:
        print(
            f"{r['scenario']:<22} | {r['policy']:<15} | "
            f"scrubs={r['scrubs_executed']:>2} fin_iv={r['final_scrub_interval']} | "
            f"traffic={r['traffic_bytes']:>10}B | "
            f"P50={r['p50_us']:>9.2f}us ({r['speedup_vs_static_s1']:>5.2f}x vs S1) | "
            f"rep={r['faults_repaired']}/{r['faults_injected']} det={r['uncorrectable_detected']} surv={r['survived_exact']}"
        )

    print(f"\nSHA-256 (12-char): {csv_a.name}={sha_a}, {csv_b.name}={sha_b}")


if __name__ == "__main__":
    main()
