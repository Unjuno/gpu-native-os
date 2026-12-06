"""GPU-Native OS v7.2 (`GNO-BSR-CODEGEN`)
Block-Sparse Row (BSR-8x8) AVX-512DQ Kernel Benchmark, Structural Fill-Ratio Auto-Router,
and CUDA/WGSL Multi-Backend Reference Codegen Validation.
"""
import csv
import ctypes
import hashlib
import os
import random
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v72_bsr_kernel.c")
SO_PATH = os.path.join(DIR, "libgno_v72_bsr_kernel.so")
CUDA_SRC = os.path.join(DIR, "gno_v72_bsr8_kernel.cu")
WGSL_SRC = os.path.join(DIR, "gno_v72_bsr8_kernel.wgsl")

MODE_DENSE = 0
MODE_CSR = 1
MODE_BSR8 = 2
MODE_AUTO = 3
MODE_NAMES = {0: "dense_gemv", 1: "sparse_csr", 2: "bsr8_avx512", 3: "auto_struct"}
MASK64 = (1 << 64) - 1


class GnoV72Metrics(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("checksum", ctypes.c_uint64),
        ("total_macs", ctypes.c_uint64),
        ("mem_dense_bytes", ctypes.c_uint64),
        ("mem_csr_bytes", ctypes.c_uint64),
        ("mem_bsr_bytes", ctypes.c_uint64),
        ("fill_ratio", ctypes.c_double),
        ("n_blocks", ctypes.c_int32),
        ("chosen_mode", ctypes.c_int32),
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
        cmd = ["gcc", "-O3", "-march=native", "-shared", "-fPIC", C_SRC, "-o", SO_PATH]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", C_SRC, "-o", SO_PATH], check=True)
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v72_create.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gno_v72_create.restype = ctypes.c_void_p
    lib.gno_v72_destroy.argtypes = [ctypes.c_void_p]
    lib.gno_v72_destroy.restype = None
    lib.gno_v72_run.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(GnoV72Metrics),
    ]
    lib.gno_v72_run.restype = None
    _LIB = lib
    return lib


def fnv1a64(arr: Sequence[int]) -> int:
    h = 14695981039346656037
    for v in arr:
        h = ((h ^ (v & MASK64)) * 1099511628211) & MASK64
    return h


def generate_structured_matrix(
    n: int,
    kind: str,
    density: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Generate deterministic CSR matrix: block_sparse (8x8), semi_block (50% fill), or unstructured."""
    assert n % 8 == 0
    nb = n // 8
    rng = random.Random(seed)
    rows: List[List[Tuple[int, int]]] = [[] for _ in range(n)]

    if kind == "block_sparse":
        b_per_row = max(1, min(nb, int(round(nb * density))))
        for br in range(nb):
            bcols = sorted(rng.sample(range(nb), b_per_row))
            for bc in bcols:
                for lr in range(8):
                    r = br * 8 + lr
                    for lc in range(8):
                        rows[r].append((bc * 8 + lc, rng.getrandbits(64) | 1))
    elif kind == "semi_block":
        b_per_row = max(1, min(nb, int(round(nb * density * 2.0))))
        for br in range(nb):
            bcols = sorted(rng.sample(range(nb), b_per_row))
            for bc in bcols:
                for lr in range(8):
                    r = br * 8 + lr
                    for lc in sorted(rng.sample(range(8), 4)):
                        rows[r].append((bc * 8 + lc, rng.getrandbits(64) | 1))
    else:
        k_per_row = max(1, min(n, int(round(n * density))))
        for r in range(n):
            for c in sorted(rng.sample(range(n), k_per_row)):
                rows[r].append((c, rng.getrandbits(64) | 1))

    row_ptr = [0]
    col_idx: List[int] = []
    vals: List[int] = []
    for r in range(n):
        rows[r].sort(key=lambda t: t[0])
        for c, v in rows[r]:
            col_idx.append(c)
            vals.append(v)
        row_ptr.append(len(col_idx))
    return row_ptr, col_idx, vals


def python_oracle_spmv(
    n: int,
    row_ptr: Sequence[int],
    col_idx: Sequence[int],
    vals: Sequence[int],
    x: Sequence[int],
) -> int:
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
    n_iters = 64
    repeats = 7
    rng_x = random.Random(7200)
    x_py = [rng_x.getrandbits(64) | 1 for _ in range(n)]
    c_x = (ctypes.c_uint64 * n)(*x_py)

    workloads = [
        ("block_sparse_06", "block_sparse", 0.0625, 7201),
        ("block_sparse_12", "block_sparse", 0.1250, 7202),
        ("block_sparse_25", "block_sparse", 0.2500, 7203),
        ("semi_block_06", "semi_block", 0.0625, 7204),
        ("unstructured_02", "unstructured", 0.0200, 7205),
    ]

    rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    avx512_flag = 0

    for name, kind, rho, seed in workloads:
        rp, ci, va = generate_structured_matrix(n, kind, rho, seed)
        nnz = len(va)
        oracle_ck = python_oracle_spmv(n, rp, ci, va, x_py)

        c_rp = (ctypes.c_int32 * len(rp))(*rp)
        c_ci = (ctypes.c_int32 * max(1, nnz))(*ci)
        c_va = (ctypes.c_uint64 * max(1, nnz))(*va)
        ctx = lib.gno_v72_create(n, nnz, c_rp, c_ci, c_va)

        try:
            for mode_id in (MODE_DENSE, MODE_CSR, MODE_BSR8, MODE_AUTO):
                m0 = GnoV72Metrics()
                lib.gno_v72_run(ctx, mode_id, n_iters, c_x, 0.35, 0.50, ctypes.byref(m0))
                avx512_flag = m0.avx512_active
                if m0.checksum != oracle_ck:
                    oracle_mismatches += 1
                times = []
                for _ in range(repeats):
                    m = GnoV72Metrics()
                    lib.gno_v72_run(ctx, mode_id, n_iters, c_x, 0.35, 0.50, ctypes.byref(m))
                    times.append(m.elapsed_us)

                mem_bytes = (
                    m0.mem_dense_bytes if m0.chosen_mode == MODE_DENSE
                    else m0.mem_csr_bytes if m0.chosen_mode == MODE_CSR
                    else m0.mem_bsr_bytes
                )
                rows.append({
                    "workload": name,
                    "kind": kind,
                    "density": rho,
                    "fill_ratio": round(m0.fill_ratio, 4),
                    "mode": MODE_NAMES[mode_id],
                    "routed_to": MODE_NAMES[m0.chosen_mode],
                    "p50_us": round(percentile(times, 0.50), 2),
                    "p95_us": round(percentile(times, 0.95), 2),
                    "p99_us": round(percentile(times, 0.99), 2),
                    "total_macs": m0.total_macs,
                    "mem_kb": round(mem_bytes / 1024.0, 2),
                    "checksum_match": int(m0.checksum == oracle_ck),
                })
        finally:
            lib.gno_v72_destroy(ctx)

    csv_path = os.path.join(DIR, "bsr-v72.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def _sha12(p: str) -> str:
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]

    print(
        f"GNO-BSR-CODEGEN v7.2 Summary | physical_gpu_ready=false | avx512={avx512_flag} | "
        f"oracle_mismatches={oracle_mismatches} | bsr-v72.csv={_sha12(csv_path)} | "
        f"cuda={_sha12(CUDA_SRC)} | wgsl={_sha12(WGSL_SRC)}"
    )
    for r in rows:
        print(
            f"  {r['workload']:16s} fill={r['fill_ratio']:6.3f} {r['mode']:12s}->{r['routed_to']:11s} "
            f"| P50={r['p50_us']:8.2f}us P99={r['p99_us']:8.2f}us | MACs={r['total_macs']:10d} "
            f"| mem={r['mem_kb']:7.1f}KB | eq={r['checksum_match']}"
        )
    return {"oracle_mismatches": oracle_mismatches, "rows": rows}


if __name__ == "__main__":
    run_experiment()
