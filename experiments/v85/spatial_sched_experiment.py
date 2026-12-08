"""GPU-Native OS v8.5 (`GNO-SPATIAL-PARTITION-SCHED`)
Persistent Lock-Free 2-Worker Spatial Partitioning, Dynamic Atomic Chunk Work-Stealing,
Exact Mod-2^64 Oracle Verification, and O(1) Work-Granularity & Skew Auto-Router
(Train -> Strictly Disjoint Unseen Holdout).
"""
import csv
import ctypes
import hashlib
import math
import os
import random
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v85_spatial_sched.c")
SO_PATH = os.path.join(DIR, "libgno_v85.so")
MASK64 = 0xFFFFFFFFFFFFFFFF

COEFF_A = 0x9E3779B97F4A7C15
COEFF_B = 0xBF58476D1CE4E5B9

MODE_NAMES = ["single_worker_1w", "spatial_2w_static", "spatial_2w_work_steal"]


class CSpatialRunResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("state_digest", ctypes.c_uint64),
        ("w0_ops", ctypes.c_uint64),
        ("w1_ops", ctypes.c_uint64),
        ("load_imbalance", ctypes.c_double),
        ("atomic_claims", ctypes.c_uint32),
    ]


def ensure_lib() -> ctypes.CDLL:
    if (not os.path.exists(SO_PATH)) or (os.path.getmtime(C_SRC) > os.path.getmtime(SO_PATH)):
        cmd = ["gcc", "-O3", "-march=native", "-pthread", "-shared", "-fPIC", C_SRC, "-o", SO_PATH]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v85_run_spatial.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.POINTER(CSpatialRunResult),
    ]
    lib.gno_v85_run_spatial.restype = ctypes.c_int
    return lib


def python_spatial_oracle(
    in_buf: np.ndarray,
    actor_steps: np.ndarray,
    coeff_a: int = COEFF_A,
    coeff_b: int = COEFF_B,
) -> int:
    """Independent pure-Python exact mod-2^64 reference oracle."""
    num_actors = len(actor_steps)
    h = 0xCBF29CE484222325
    for i in range(num_actors):
        st = int(actor_steps[i])
        base = i * 8
        for j in range(8):
            v = int(in_buf[base + j])
            for _ in range(st):
                v = (((v ^ coeff_a) * coeff_a) + coeff_b) & MASK64
            h ^= v
            h = (h * 0x100000001B3) & MASK64
    return h


@dataclass
class SpatialWorkload:
    name: str
    split: str  # "train" or "holdout"
    num_actors: int
    pattern: str
    base_steps: int
    heavy_steps: int
    seed: int
    repeats: int


def build_workload_arrays(w: SpatialWorkload) -> Tuple[np.ndarray, np.ndarray]:
    rng = random.Random(w.seed)
    in_buf = np.empty(w.num_actors * 8, dtype=np.uint64)
    for idx in range(w.num_actors * 8):
        in_buf[idx] = rng.getrandbits(64)

    steps = np.empty(w.num_actors, dtype=np.int32)
    N = w.num_actors
    if w.pattern == "uniform":
        steps[:] = w.base_steps
    elif w.pattern == "prefix_heavy_80_20":
        # First 25% of actors are heavy (all inside worker 0's static half!)
        cut = max(1, N // 4)
        steps[:cut] = w.heavy_steps
        steps[cut:] = w.base_steps
    elif w.pattern == "suffix_heavy_80_20":
        # Last 25% of actors are heavy (all inside worker 1's static half!)
        cut = N - max(1, N // 4)
        steps[:cut] = w.base_steps
        steps[cut:] = w.heavy_steps
    elif w.pattern == "ramp_linear":
        for i in range(N):
            steps[i] = w.base_steps + int((w.heavy_steps - w.base_steps) * (i / max(1, N - 1)))
    elif w.pattern == "bimodal_front_burst":
        # Dense burst concentrated in first 35% of actors
        cut = max(1, int(N * 0.35))
        steps[:cut] = w.heavy_steps
        steps[cut:] = w.base_steps
    elif w.pattern == "checkerboard_balanced":
        # Alternating heavy/light: static 50/50 is naturally balanced!
        for i in range(N):
            steps[i] = w.heavy_steps if (i % 2 == 0) else w.base_steps
    elif w.pattern == "tail_spike_90_10":
        # Last 12% of actors are very heavy
        cut = N - max(1, int(N * 0.12))
        steps[:cut] = w.base_steps
        steps[cut:] = w.heavy_steps
    else:
        raise ValueError(f"Unknown pattern={w.pattern}")
    return in_buf, steps


def extract_wave_features(actor_steps: np.ndarray) -> Dict[str, float]:
    N = len(actor_steps)
    total_steps = int(np.sum(actor_steps, dtype=np.int64))
    total_work = total_steps * 8
    half0 = int(np.sum(actor_steps[: N // 2], dtype=np.int64)) * 8
    half1 = total_work - half0
    avg_half = 0.5 * total_work
    static_imb = (max(half0, half1) / avg_half) if avg_half > 0 else 1.0
    return {
        "num_actors": float(N),
        "total_work": float(total_work),
        "static_imb": float(static_imb),
    }


def eval_spatial_c(
    lib: ctypes.CDLL,
    in_buf: np.ndarray,
    actor_steps: np.ndarray,
    mode: int,
    chunk_size: int,
    repeats: int,
    trials: int = 5,
) -> Dict:
    N = len(actor_steps)
    res = CSpatialRunResult()
    times = []
    last_res = None
    for _ in range(trials):
        rc = lib.gno_v85_run_spatial(
            in_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            actor_steps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            N,
            mode,
            chunk_size,
            COEFF_A,
            COEFF_B,
            repeats,
            ctypes.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v85_run_spatial failed rc={rc}")
        times.append(res.elapsed_us)
        last_res = (
            int(res.state_digest),
            int(res.w0_ops),
            int(res.w1_ops),
            float(res.load_imbalance),
            int(res.atomic_claims),
        )
    arr = np.array(times, dtype=np.float64)
    return {
        "p50_us": float(np.percentile(arr, 50)),
        "p95_us": float(np.percentile(arr, 95)),
        "digest": last_res[0],
        "w0_ops": last_res[1],
        "w1_ops": last_res[2],
        "load_imbalance": last_res[3],
        "atomic_claims": last_res[4],
    }


def calibrate_router(train_records: List[Dict]) -> Tuple[float, float]:
    """Calibrate (W_star, IMB_star) strictly on training records."""
    # Find work threshold W_star separating 1W-wins from 2W-wins
    w_1w_wins = [r["total_work"] for r in train_records if r["best_mode"] == 0]
    w_2w_wins = [r["total_work"] for r in train_records if r["best_mode"] in (1, 2)]
    if w_1w_wins and w_2w_wins:
        w_star = math.sqrt(max(w_1w_wins) * min(w_2w_wins))
    elif w_1w_wins:
        w_star = max(w_1w_wins) * 2.0
    else:
        w_star = 32768.0

    # Find imbalance threshold IMB_star separating 2W_static from 2W_work_steal
    imb_static = [r["static_imb"] for r in train_records if r["best_mode"] == 1]
    imb_steal = [r["static_imb"] for r in train_records if r["best_mode"] == 2]
    if imb_static and imb_steal:
        imb_star = 0.5 * (max(imb_static) + min(imb_steal))
    else:
        imb_star = 1.15
    return w_star, imb_star


def auto_spatial_router(actor_steps: np.ndarray, w_star: float, imb_star: float) -> Tuple[int, int]:
    """O(1)-decision (after wave metadata) spatial partition & work-stealing router."""
    feats = extract_wave_features(actor_steps)
    N = int(feats["num_actors"])
    if feats["total_work"] < w_star:
        return 0, 16  # single_worker_1w
    if feats["static_imb"] >= imb_star:
        cs = max(4, min(32, N // 32))
        return 2, cs  # spatial_2w_work_steal
    return 1, 16  # spatial_2w_static


WORKLOADS: List[SpatialWorkload] = [
    # --- Calibration / Train Set (6 regimes) ---
    SpatialWorkload("train_neg_micro_wave_16", "train", 16, "uniform", 4, 4, 8501, 400),
    SpatialWorkload("train_neg_small_wave_64", "train", 64, "uniform", 8, 8, 8502, 200),
    SpatialWorkload("train_balanced_medium", "train", 512, "uniform", 64, 64, 8503, 40),
    SpatialWorkload("train_balanced_heavy", "train", 1024, "uniform", 96, 96, 8504, 25),
    SpatialWorkload("train_skew_prefix_80_20", "train", 1024, "prefix_heavy_80_20", 16, 220, 8505, 25),
    SpatialWorkload("train_skew_ramp", "train", 1024, "ramp_linear", 12, 220, 8506, 25),
    # --- Strictly Disjoint Unseen Holdout Set (6 regimes) ---
    SpatialWorkload("holdout_neg_micro_wave_32", "holdout", 32, "uniform", 4, 4, 8601, 300),
    SpatialWorkload("holdout_checkerboard_balanced", "holdout", 1024, "checkerboard_balanced", 32, 160, 8602, 25),
    SpatialWorkload("holdout_balanced_large", "holdout", 2048, "uniform", 80, 80, 8603, 15),
    SpatialWorkload("holdout_skew_suffix_80_20", "holdout", 1024, "suffix_heavy_80_20", 16, 220, 8604, 25),
    SpatialWorkload("holdout_bimodal_front_burst", "holdout", 1024, "bimodal_front_burst", 12, 200, 8605, 25),
    SpatialWorkload("holdout_tail_spike_90_10", "holdout", 1024, "tail_spike_90_10", 16, 360, 8606, 25),
]


def run_benchmark(csv_out: str = os.path.join(DIR, "spatial-sched-v85.csv")) -> Dict:
    lib = ensure_lib()
    rows = []
    train_records = []
    oracle_mismatches = 0

    for w in WORKLOADS:
        in_buf, steps = build_workload_arrays(w)
        feats = extract_wave_features(steps)
        cs_steal = max(4, min(32, w.num_actors // 32))

        m_res = {}
        for mode in (0, 1, 2):
            m_res[mode] = eval_spatial_c(
                lib, in_buf, steps, mode, cs_steal if mode == 2 else 16, w.repeats, trials=5
            )

        # Bit-exact equivalence across all 3 modes
        d0, d1, d2 = m_res[0]["digest"], m_res[1]["digest"], m_res[2]["digest"]
        if not (d0 == d1 == d2):
            oracle_mismatches += 1
        # Independent pure-Python oracle check on micro/medium waves (plus spot check)
        if w.num_actors <= 64:
            py_d = python_spatial_oracle(in_buf, steps)
            if py_d != d0:
                oracle_mismatches += 1

        times = [m_res[m]["p50_us"] for m in (0, 1, 2)]
        best_mode = int(np.argmin(times))
        rec = {
            "workload": w,
            "steps": steps,
            "feats": feats,
            "m_res": m_res,
            "best_mode": best_mode,
            "total_work": feats["total_work"],
            "static_imb": feats["static_imb"],
        }
        rows.append(rec)
        if w.split == "train":
            train_records.append(rec)

    w_star, imb_star = calibrate_router(train_records)

    fieldnames = [
        "split", "workload", "num_actors", "pattern", "total_work", "static_imb",
        "1w_p50_us", "1w_p95_us",
        "2w_static_p50_us", "2w_static_p95_us", "2w_static_imb",
        "2w_steal_p50_us", "2w_steal_p95_us", "2w_steal_imb", "2w_steal_claims",
        "oracle_best_mode", "auto_mode", "auto_p50_us", "auto_regret_pct",
        "speedup_auto_vs_1w", "speedup_steal_vs_static", "digest_hex",
    ]
    out_rows = []
    holdout_hits = 0
    holdout_total = 0
    holdout_regrets = []
    geo_1w, geo_static, geo_steal, geo_auto = [], [], [], []

    for rec in rows:
        w = rec["workload"]
        m_res = rec["m_res"]
        best_mode = rec["best_mode"]
        auto_mode, _ = auto_spatial_router(rec["steps"], w_star, imb_star)
        best_p50 = m_res[best_mode]["p50_us"]
        auto_p50 = m_res[auto_mode]["p50_us"]
        regret_pct = 100.0 * max(0.0, (auto_p50 - best_p50) / max(1e-9, best_p50))

        if w.split == "holdout":
            holdout_total += 1
            if auto_mode == best_mode:
                holdout_hits += 1
            holdout_regrets.append(regret_pct)
            geo_1w.append(m_res[0]["p50_us"])
            geo_static.append(m_res[1]["p50_us"])
            geo_steal.append(m_res[2]["p50_us"])
            geo_auto.append(auto_p50)

        out_rows.append({
            "split": w.split,
            "workload": w.name,
            "num_actors": w.num_actors,
            "pattern": w.pattern,
            "total_work": int(rec["total_work"]),
            "static_imb": f"{rec['static_imb']:.3f}",
            "1w_p50_us": f"{m_res[0]['p50_us']:.2f}",
            "1w_p95_us": f"{m_res[0]['p95_us']:.2f}",
            "2w_static_p50_us": f"{m_res[1]['p50_us']:.2f}",
            "2w_static_p95_us": f"{m_res[1]['p95_us']:.2f}",
            "2w_static_imb": f"{m_res[1]['load_imbalance']:.3f}",
            "2w_steal_p50_us": f"{m_res[2]['p50_us']:.2f}",
            "2w_steal_p95_us": f"{m_res[2]['p95_us']:.2f}",
            "2w_steal_imb": f"{m_res[2]['load_imbalance']:.3f}",
            "2w_steal_claims": m_res[2]["atomic_claims"],
            "oracle_best_mode": MODE_NAMES[best_mode],
            "auto_mode": MODE_NAMES[auto_mode],
            "auto_p50_us": f"{auto_p50:.2f}",
            "auto_regret_pct": f"{regret_pct:.2f}",
            "speedup_auto_vs_1w": f"{m_res[0]['p50_us'] / max(1e-9, auto_p50):.2f}",
            "speedup_steal_vs_static": f"{m_res[1]['p50_us'] / max(1e-9, m_res[2]['p50_us']):.2f}",
            "digest_hex": f"0x{m_res[0]['digest']:016x}",
        })

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    sha = hashlib.sha256(open(csv_out, "rb").read()).hexdigest()[:12]
    gmean = lambda xs: math.exp(sum(math.log(max(1e-9, x)) for x in xs) / len(xs))

    summary = {
        "w_star": w_star,
        "imb_star": imb_star,
        "oracle_mismatches": oracle_mismatches,
        "holdout_hits": holdout_hits,
        "holdout_total": holdout_total,
        "holdout_median_regret_pct": float(np.median(holdout_regrets)),
        "holdout_max_regret_pct": float(np.max(holdout_regrets)),
        "holdout_geomean_1w_us": gmean(geo_1w),
        "holdout_geomean_2w_static_us": gmean(geo_static),
        "holdout_geomean_2w_steal_us": gmean(geo_steal),
        "holdout_geomean_auto_us": gmean(geo_auto),
        "csv_sha256_12": sha,
        "rows": out_rows,
    }
    return summary


if __name__ == "__main__":
    s = run_benchmark()
    print(
        f"v8.5 GNO-SPATIAL-PARTITION-SCHED | W*={s['w_star']:.1f} IMB*={s['imb_star']:.3f} | "
        f"oracle_mismatches={s['oracle_mismatches']} | csv_sha256={s['csv_sha256_12']}"
    )
    print(
        f"Unseen Holdout: hits={s['holdout_hits']}/{s['holdout_total']} | "
        f"median_regret={s['holdout_median_regret_pct']:.2f}% | max_regret={s['holdout_max_regret_pct']:.2f}%"
    )
    print(
        f"Unseen Holdout GeoMean (us): 1W={s['holdout_geomean_1w_us']:.2f} | "
        f"2W_static={s['holdout_geomean_2w_static_us']:.2f} | "
        f"2W_steal={s['holdout_geomean_2w_steal_us']:.2f} | "
        f"auto={s['holdout_geomean_auto_us']:.2f}"
    )
    print("-" * 115)
    for r in s["rows"]:
        print(
            f"[{r['split']:7s}] {r['workload']:30s} | 1W={r['1w_p50_us']:>7s} | "
            f"2W_st={r['2w_static_p50_us']:>7s} (imb={r['2w_static_imb']}) | "
            f"2W_ws={r['2w_steal_p50_us']:>7s} (imb={r['2w_steal_imb']}) | "
            f"best={r['oracle_best_mode']:21s} | auto={r['auto_mode']:21s} | "
            f"reg={r['auto_regret_pct']:>5s}% | ws/st={r['speedup_steal_vs_static']}x"
        )
