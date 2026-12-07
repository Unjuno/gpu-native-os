"""GPU-Native OS v7.3 (`GNO-DELTA-BSR-TX`)
Unified 4-Level Block-Sparse Differential (`Delta-BSC-8x8` AVX-512DQ) Engine +
O(K_dirty) Transactional Undo-Log Rollback Benchmark.
"""
import csv
import ctypes
import hashlib
import os
import random
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v73_delta_bsr_tx.c")
SO_PATH = os.path.join(DIR, "libgno_v73_delta_bsr_tx.so")

MODE_DENSE = 0
MODE_CSR = 1
MODE_BSR8 = 2
MODE_DELTA_BSC8 = 3
MODE_AUTO = 4
MASK64 = (1 << 64) - 1


class GnoV73Metrics(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("checksum", ctypes.c_uint64),
        ("total_macs", ctypes.c_uint64),
        ("ckpt_bytes", ctypes.c_uint64),
        ("commits", ctypes.c_uint64),
        ("aborts", ctypes.c_uint64),
        ("dense_ticks", ctypes.c_uint64),
        ("csr_ticks", ctypes.c_uint64),
        ("bsr_ticks", ctypes.c_uint64),
        ("delta_bsc_ticks", ctypes.c_uint64),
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
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", C_SRC, "-o", SO_PATH],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", C_SRC, "-o", SO_PATH], check=True)
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v73_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gno_v73_create.restype = ctypes.c_void_p
    lib.gno_v73_destroy.argtypes = [ctypes.c_void_p]
    lib.gno_v73_destroy.restype = None
    lib.gno_v73_run_tx_trace.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(GnoV73Metrics),
    ]
    lib.gno_v73_run_tx_trace.restype = None
    _LIB = lib
    return lib


def fnv1a64(arr: Sequence[int]) -> int:
    h = 14695981039346656037
    for v in arr:
        h = ((h ^ (v & MASK64)) * 1099511628211) & MASK64
    return h


def generate_block_sparse_matrix(n: int, density: float, seed: int) -> Tuple[List[int], List[int], List[int]]:
    assert n % 8 == 0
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


def generate_tx_block_trace(
    nb: int,
    dirty_blocks_sched: Sequence[int],
    abort_rate: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    rng = random.Random(seed)
    offsets = [0]
    bcs: List[int] = []
    bvals: List[int] = []
    aborts: List[int] = []
    for kb in dirty_blocks_sched:
        kb_clamped = max(1, min(nb, kb))
        for bc in rng.sample(range(nb), kb_clamped):
            bcs.append(bc)
            for _ in range(8):
                bvals.append(rng.getrandbits(64) | 1)
        offsets.append(len(bcs))
        aborts.append(1 if rng.random() < abort_rate else 0)
    return offsets, bcs, bvals, aborts


def python_tx_oracle(
    n: int,
    row_ptr: Sequence[int],
    col_idx: Sequence[int],
    vals: Sequence[int],
    b_offsets: Sequence[int],
    dirty_bcs: Sequence[int],
    dirty_bvals: Sequence[int],
    aborts: Sequence[int],
) -> int:
    x = [0] * n
    n_ticks = len(b_offsets) - 1
    for t in range(n_ticks):
        if aborts[t]:
            continue
        for k in range(b_offsets[t], b_offsets[t + 1]):
            base = dirty_bcs[k] * 8
            for lane in range(8):
                x[base + lane] = (x[base + lane] + dirty_bvals[k * 8 + lane]) & MASK64
    y = [0] * n
    for r in range(n):
        acc = 0
        for p in range(row_ptr[r], row_ptr[r + 1]):
            acc = (acc + vals[p] * x[col_idx[p]]) & MASK64
        y[r] = acc
    return fnv1a64(y)


def percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def run_experiment() -> Dict[str, Any]:
    lib = load_lib()
    n = 512
    nb = n // 8
    repeats = 7

    rp, ci, va = generate_block_sparse_matrix(n, 0.125, seed=7301)
    nnz = len(va)
    c_rp = (ctypes.c_int32 * len(rp))(*rp)
    c_ci = (ctypes.c_int32 * nnz)(*ci)
    c_va = (ctypes.c_uint64 * nnz)(*va)
    ctx = lib.gno_v73_create(n, nnz, c_rp, c_ci, c_va)

    workloads = [
        ("sparse_delta_tx25", [2] * 64, 0.25, 7311),
        ("mixed_phase_tx25", [2] * 40 + [48] * 24, 0.25, 7312),
        ("burst_delta_tx25", [48] * 64, 0.25, 7313),
    ]
    modes = [
        ("dense_fullsnap", MODE_DENSE, 0),
        ("csr_fullsnap", MODE_CSR, 0),
        ("bsr8_fullsnap", MODE_BSR8, 0),
        ("delta_bsc8_fullsnap", MODE_DELTA_BSC8, 0),
        ("delta_bsc8_undo", MODE_DELTA_BSC8, 1),
        ("auto_unified_undo", MODE_AUTO, 1),
    ]

    rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    avx512_flag = 0

    try:
        for wname, sched, abort_rate, tseed in workloads:
            offs, bcs, bvals, aborts = generate_tx_block_trace(nb, sched, abort_rate, tseed)
            ock = python_tx_oracle(n, rp, ci, va, offs, bcs, bvals, aborts)

            c_off = (ctypes.c_int32 * len(offs))(*offs)
            c_bc = (ctypes.c_int32 * len(bcs))(*bcs)
            c_bv = (ctypes.c_uint64 * len(bvals))(*bvals)
            c_ab = (ctypes.c_uint8 * len(aborts))(*aborts)

            for mname, mid, use_undo in modes:
                m0 = GnoV73Metrics()
                lib.gno_v73_run_tx_trace(
                    ctx, mid, use_undo, len(sched), c_off, c_bc, c_bv, c_ab,
                    0.25, 0.35, 0.50, ctypes.byref(m0),
                )
                avx512_flag = m0.avx512_active
                if m0.checksum != ock:
                    oracle_mismatches += 1
                times = []
                for _ in range(repeats):
                    m = GnoV73Metrics()
                    lib.gno_v73_run_tx_trace(
                        ctx, mid, use_undo, len(sched), c_off, c_bc, c_bv, c_ab,
                        0.25, 0.35, 0.50, ctypes.byref(m),
                    )
                    times.append(m.elapsed_us)

                rows.append({
                    "workload": wname,
                    "mode": mname,
                    "p50_us": round(percentile(times, 0.50), 2),
                    "p95_us": round(percentile(times, 0.95), 2),
                    "p99_us": round(percentile(times, 0.99), 2),
                    "total_macs": m0.total_macs,
                    "ckpt_kb": round(m0.ckpt_bytes / 1024.0, 2),
                    "commits": m0.commits,
                    "aborts": m0.aborts,
                    "bsr_ticks": m0.bsr_ticks,
                    "delta_bsc_ticks": m0.delta_bsc_ticks,
                    "checksum_match": int(m0.checksum == ock),
                })
    finally:
        lib.gno_v73_destroy(ctx)

    csv_path = os.path.join(DIR, "delta-bsr-tx-v73.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(csv_path, "rb") as f:
        sha12 = hashlib.sha256(f.read()).hexdigest()[:12]

    print(
        f"GNO-DELTA-BSR-TX v7.3 Summary | physical_gpu_ready=false | avx512={avx512_flag} | "
        f"oracle_mismatches={oracle_mismatches} | delta-bsr-tx-v73.csv={sha12}"
    )
    for r in rows:
        print(
            f"  {r['workload']:18s} {r['mode']:20s} | P50={r['p50_us']:8.2f}us P99={r['p99_us']:8.2f}us "
            f"| MACs={r['total_macs']:10d} | ckpt={r['ckpt_kb']:6.1f}KB "
            f"| bsr/dbsc={r['bsr_ticks']:2d}/{r['delta_bsc_ticks']:2d} | eq={r['checksum_match']}"
        )
    return {"oracle_mismatches": oracle_mismatches, "rows": rows}


if __name__ == "__main__":
    run_experiment()
