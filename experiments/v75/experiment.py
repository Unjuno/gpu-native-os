"""GPU-Native OS v7.5 (`GNO-SLA-BATCH-CTRL`)
Online AIMD SLA-Bounded Dynamic Batch Controller + Abort-Aware Impulse Coalescing
over Non-Stationary Shifting OS Workloads.
"""
import csv
import ctypes
import hashlib
import os
import random
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v75_sla_ctrl.c")
SO_PATH = os.path.join(DIR, "libgno_v75_sla_ctrl.so")
MASK64 = (1 << 64) - 1


class GnoV75Metrics(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("kticks_per_s", ctypes.c_double),
        ("batch_p50_us", ctypes.c_double),
        ("batch_p95_us", ctypes.c_double),
        ("batch_p99_us", ctypes.c_double),
        ("sla_violation_pct", ctypes.c_double),
        ("avg_batch_size", ctypes.c_double),
        ("checksum", ctypes.c_uint64),
        ("total_macs", ctypes.c_uint64),
        ("total_batches", ctypes.c_uint64),
        ("sla_violations", ctypes.c_uint64),
        ("commits", ctypes.c_uint64),
        ("aborts", ctypes.c_uint64),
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
    lib.gno_v75_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gno_v75_create.restype = ctypes.c_void_p
    lib.gno_v75_destroy.argtypes = [ctypes.c_void_p]
    lib.gno_v75_destroy.restype = None
    lib.gno_v75_run_sla.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(GnoV75Metrics),
    ]
    lib.gno_v75_run_sla.restype = None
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


def generate_shifting_tx_trace(
    nb: int,
    phases: Sequence[Tuple[int, int, int]],
    abort_rate: float,
    seed: int,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    rng = random.Random(seed)
    offsets = [0]
    bcs: List[int] = []
    bvals: List[int] = []
    aborts: List[int] = []
    for n_ticks, k_per_tick, hpool in phases:
        pool = list(range(min(nb, hpool)))
        for _ in range(n_ticks):
            for bc in rng.sample(pool, min(len(pool), k_per_tick)):
                bcs.append(bc)
                for _ in range(8):
                    bvals.append(rng.getrandbits(64) | 1)
            offsets.append(len(bcs))
            aborts.append(1 if rng.random() < abort_rate else 0)
    return offsets, bcs, bvals, aborts


def python_tx_oracle(
    n: int,
    rp: Sequence[int],
    ci: Sequence[int],
    va: Sequence[int],
    offs: Sequence[int],
    bcs: Sequence[int],
    bvals: Sequence[int],
    aborts: Sequence[int],
) -> int:
    x = [0] * n
    for t in range(len(aborts)):
        if aborts[t]:
            continue
        for k in range(offs[t], offs[t + 1]):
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

    rp, ci, va = generate_block_sparse_matrix(n, 0.125, seed=7501)
    nnz = len(va)
    ctx = lib.gno_v75_create(
        n, nnz,
        (ctypes.c_int32 * len(rp))(*rp),
        (ctypes.c_int32 * nnz)(*ci),
        (ctypes.c_uint64 * nnz)(*va),
    )

    phases = [(128, 4, 16), (32, 48, nb), (128, 4, 16)]
    n_ticks = sum(p[0] for p in phases)
    offs, bcs, bvals, aborts = generate_shifting_tx_trace(nb, phases, abort_rate=0.15, seed=7511)
    ock = python_tx_oracle(n, rp, ci, va, offs, bcs, bvals, aborts)

    c_off = (ctypes.c_int32 * len(offs))(*offs)
    c_bc = (ctypes.c_int32 * len(bcs))(*bcs)
    c_bv = (ctypes.c_uint64 * len(bvals))(*bvals)
    c_ab = (ctypes.c_uint8 * len(aborts))(*aborts)

    configs = [
        ("sla_12us", 12.0, [
            ("static_B1", 0, 1, 1),
            ("static_B4", 0, 4, 4),
            ("static_B16", 0, 16, 16),
            ("aimd_sla_ctrl", 1, 4, 16),
        ]),
        ("sla_2us_tight", 2.0, [
            ("static_B1", 0, 1, 1),
            ("static_B16", 0, 16, 16),
            ("aimd_sla_ctrl", 1, 4, 16),
        ]),
    ]

    rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    avx512_flag = 0

    try:
        for scenario, sla_us, policies in configs:
            for pname, cmode, init_b, max_b in policies:
                m0 = GnoV75Metrics()
                lib.gno_v75_run_sla(
                    ctx, cmode, init_b, max_b, sla_us, n_ticks,
                    c_off, c_bc, c_bv, c_ab, ctypes.byref(m0),
                )
                avx512_flag = m0.avx512_active
                if m0.checksum != ock:
                    oracle_mismatches += 1

                tot_us_list, bp95_list, bp99_list, viol_list, avgb_list = [], [], [], [], []
                for _ in range(repeats):
                    m = GnoV75Metrics()
                    lib.gno_v75_run_sla(
                        ctx, cmode, init_b, max_b, sla_us, n_ticks,
                        c_off, c_bc, c_bv, c_ab, ctypes.byref(m),
                    )
                    tot_us_list.append(m.elapsed_us)
                    bp95_list.append(m.batch_p95_us)
                    bp99_list.append(m.batch_p99_us)
                    viol_list.append(m.sla_violation_pct)
                    avgb_list.append(m.avg_batch_size)

                p50_tot = percentile(tot_us_list, 0.50)
                rows.append({
                    "scenario": scenario,
                    "sla_us": sla_us,
                    "policy": pname,
                    "total_p50_us": round(p50_tot, 2),
                    "kticks_per_s": round((n_ticks * 1e3) / p50_tot, 2),
                    "batch_p95_us": round(percentile(bp95_list, 0.50), 2),
                    "batch_p99_us": round(percentile(bp99_list, 0.50), 2),
                    "sla_viol_pct": round(percentile(viol_list, 0.50), 2),
                    "avg_batch_size": round(percentile(avgb_list, 0.50), 2),
                    "total_macs": m0.total_macs,
                    "checksum_match": int(m0.checksum == ock),
                })
    finally:
        lib.gno_v75_destroy(ctx)

    csv_path = os.path.join(DIR, "sla-batch-v75.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(csv_path, "rb") as f:
        sha12 = hashlib.sha256(f.read()).hexdigest()[:12]

    print(
        f"GNO-SLA-BATCH-CTRL v7.5 Summary | physical_gpu_ready=false | avx512={avx512_flag} | "
        f"oracle_mismatches={oracle_mismatches} | sla-batch-v75.csv={sha12}"
    )
    for r in rows:
        print(
            f"  {r['scenario']:14s} {r['policy']:14s} | tot={r['total_p50_us']:7.2f}us ({r['kticks_per_s']:6.1f} kt/s) "
            f"| bP95={r['batch_p95_us']:5.2f}us bP99={r['batch_p99_us']:5.2f}us "
            f"| viol={r['sla_viol_pct']:5.1f}% | avgB={r['avg_batch_size']:5.2f} | MACs={r['total_macs']:8d} | eq={r['checksum_match']}"
        )
    return {"oracle_mismatches": oracle_mismatches, "rows": rows}


if __name__ == "__main__":
    run_experiment()
