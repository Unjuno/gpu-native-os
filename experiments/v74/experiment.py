"""GPU-Native OS v7.4 (`GNO-SPATIAL-BATCH`)
Dynamic Micro-Batch Impulse Coalescing + Spatial Block-Row Partitioning (1W / 2W / Adaptive)
Throughput vs. Latency Pareto Benchmark.
"""
import csv
import ctypes
import hashlib
import os
import random
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v74_spatial_batch.c")
SO_PATH = os.path.join(DIR, "libgno_v74_spatial_batch.so")
MASK64 = (1 << 64) - 1


class GnoV74Metrics(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("ticks_per_sec", ctypes.c_double),
        ("checksum", ctypes.c_uint64),
        ("total_macs", ctypes.c_uint64),
        ("coalesced_blocks_total", ctypes.c_uint64),
        ("raw_blocks_total", ctypes.c_uint64),
        ("batches_1w", ctypes.c_uint64),
        ("batches_2w", ctypes.c_uint64),
        ("avx512_active", ctypes.c_int32),
    ]


_LIB = None


def load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    need_build = (not os.path.exists(SO_PATH)) or (
        os.path.getmtime(C_SRC) > os.path.getmtime(SO_PATH)
    )
    if need_build:
        res = subprocess.run(
            ["gcc", "-O3", "-march=native", "-pthread", "-shared", "-fPIC", C_SRC, "-o", SO_PATH],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            subprocess.run(
                ["gcc", "-O3", "-pthread", "-shared", "-fPIC", C_SRC, "-o", SO_PATH],
                check=True,
            )
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v74_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gno_v74_create.restype = ctypes.c_void_p
    lib.gno_v74_destroy.argtypes = [ctypes.c_void_p]
    lib.gno_v74_destroy.restype = None
    lib.gno_v74_run_batched.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(GnoV74Metrics),
    ]
    lib.gno_v74_run_batched.restype = None
    _LIB = lib
    return lib


def fnv1a64(arr: Sequence[int]) -> int:
    h = 14695981039346656037
    for v in arr:
        h = ((h ^ (v & MASK64)) * 1099511628211) & MASK64
    return h


def generate_block_sparse_matrix(n: int, density: float, seed: int) -> Tuple[List[int], List[int], List[int]]:
    assert n % 16 == 0
    nb = n // 8
    rng = random.Random(seed)
    rows: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    b_per_row = max(1, min(nb, int(round(nb * density))))
    for br in range(nb):
        for bc in sorted(rng.sample(range(nb), b_per_row)):
            for lr in range(8):
                r = br * 8 + lr
                for lc in range(8):
                    rows[r].append((bc * 8 + lc, rng.getrandbits(64) | 1))
    rp = [0]
    ci: List[int] = []
    va: List[int] = []
    for r in range(n):
        rows[r].sort(key=lambda t: t[0])
        for c, v in rows[r]:
            ci.append(c)
            va.append(v)
        rp.append(len(ci))
    return rp, ci, va


def generate_block_trace(
    nb: int,
    n_ticks: int,
    k_per_tick: int,
    hotspot_pool: int,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    rng = random.Random(seed)
    offsets = [0]
    bcs: List[int] = []
    bvals: List[int] = []
    pool = list(range(min(nb, hotspot_pool)))
    for _ in range(n_ticks):
        chosen = rng.sample(pool, min(len(pool), k_per_tick))
        for bc in chosen:
            bcs.append(bc)
            for _ in range(8):
                bvals.append(rng.getrandbits(64) | 1)
        offsets.append(len(bcs))
    return offsets, bcs, bvals


def python_oracle_batched(
    n: int,
    rp: Sequence[int],
    ci: Sequence[int],
    va: Sequence[int],
    offs: Sequence[int],
    bcs: Sequence[int],
    bvals: Sequence[int],
) -> int:
    x = [0] * n
    for k in range(len(bcs)):
        base = bcs[k] * 8
        for l in range(8):
            x[base + l] = (x[base + l] + bvals[k * 8 + l]) & MASK64
    y = [0] * n
    for r in range(n):
        acc = 0
        for p in range(rp[r], rp[r + 1]):
            acc = (acc + va[p] * x[ci[p]]) & MASK64
        y[r] = acc
    return fnv1a64(y)


def percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def run_experiment() -> Dict[str, Any]:
    lib = load_lib()
    n = 1024
    nb = n // 8
    repeats = 7
    work_thresh = 160000

    rp, ci, va = generate_block_sparse_matrix(n, 0.125, seed=7401)
    nnz = len(va)
    ctx = lib.gno_v74_create(
        n, nnz,
        (ctypes.c_int32 * len(rp))(*rp),
        (ctypes.c_int32 * nnz)(*ci),
        (ctypes.c_uint64 * nnz)(*va),
    )

    workloads = [
        ("hotspot_sparse", 128, 4, 16, 7411),
        ("uniform_heavy_burst", 64, 64, nb, 7412),
    ]

    rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    avx512_flag = 0

    try:
        for wname, n_ticks, k_per_tick, hpool, tseed in workloads:
            offs, bcs, bvals = generate_block_trace(nb, n_ticks, k_per_tick, hpool, tseed)
            ock = python_oracle_batched(n, rp, ci, va, offs, bcs, bvals)
            c_off = (ctypes.c_int32 * len(offs))(*offs)
            c_bc = (ctypes.c_int32 * len(bcs))(*bcs)
            c_bv = (ctypes.c_uint64 * len(bvals))(*bvals)

            batch_list = [1, 4, 8, 16] if wname == "hotspot_sparse" else [1, 4]
            for bs in batch_list:
                for wlabel, wmode in [("1W", 1), ("2W", 2), ("ADAPT", 0)]:
                    m0 = GnoV74Metrics()
                    lib.gno_v74_run_batched(
                        ctx, bs, wmode, work_thresh, n_ticks, c_off, c_bc, c_bv, ctypes.byref(m0)
                    )
                    avx512_flag = m0.avx512_active
                    if m0.checksum != ock:
                        oracle_mismatches += 1
                    times = []
                    for _ in range(repeats):
                        m = GnoV74Metrics()
                        lib.gno_v74_run_batched(
                            ctx, bs, wmode, work_thresh, n_ticks, c_off, c_bc, c_bv, ctypes.byref(m)
                        )
                        times.append(m.elapsed_us)
                    p50 = percentile(times, 0.50)
                    p99 = percentile(times, 0.99)
                    n_batches = (n_ticks + bs - 1) // bs
                    commit_lat_us = p50 / n_batches
                    coal_ratio = m0.coalesced_blocks_total / max(1, m0.raw_blocks_total)
                    rows.append({
                        "workload": wname,
                        "batch_size": bs,
                        "workers": wlabel,
                        "p50_us": round(p50, 2),
                        "p99_us": round(p99, 2),
                        "kticks_per_s": round((n_ticks * 1e3) / p50, 2),
                        "batch_commit_lat_us": round(commit_lat_us, 2),
                        "total_macs": m0.total_macs,
                        "coal_ratio": round(coal_ratio, 3),
                        "batches_1w": m0.batches_1w,
                        "batches_2w": m0.batches_2w,
                        "checksum_match": int(m0.checksum == ock),
                    })
    finally:
        lib.gno_v74_destroy(ctx)

    csv_path = os.path.join(DIR, "spatial-batch-v74.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(csv_path, "rb") as f:
        sha12 = hashlib.sha256(f.read()).hexdigest()[:12]

    print(
        f"GNO-SPATIAL-BATCH v7.4 Summary | physical_gpu_ready=false | avx512={avx512_flag} | "
        f"oracle_mismatches={oracle_mismatches} | spatial-batch-v74.csv={sha12}"
    )
    for r in rows:
        print(
            f"  {r['workload']:20s} B={r['batch_size']:2d} {r['workers']:5s} "
            f"| P50={r['p50_us']:8.2f}us P99={r['p99_us']:8.2f}us | {r['kticks_per_s']:7.1f} kticks/s "
            f"| lat/batch={r['batch_commit_lat_us']:6.2f}us | MACs={r['total_macs']:10d} "
            f"| coal={r['coal_ratio']:.3f} | 1W/2W={r['batches_1w']}/{r['batches_2w']} | eq={r['checksum_match']}"
        )
    return {"oracle_mismatches": oracle_mismatches, "rows": rows}


if __name__ == "__main__":
    run_experiment()
