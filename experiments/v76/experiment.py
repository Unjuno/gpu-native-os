"""GPU-Native OS v7.6 (`GNO-COST-FLOOR-CTRL`)
Self-Calibrating Cost-Floor-Aware Predictive SLA Batch Controller vs. Static & Reactive AIMD
across v7.5's 3-Phase Workload + Unseen 5-Phase Holdout Workload.
"""
import csv
import ctypes
import hashlib
import os
import random
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v76_cost_floor_ctrl.c")
SO_PATH = os.path.join(DIR, "libgno_v76_cost_floor_ctrl.so")
MASK64 = (1 << 64) - 1


class GnoV76Metrics(ctypes.Structure):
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
        ("burst_drain_batches", ctypes.c_uint64),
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
    lib.gno_v76_create.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gno_v76_create.restype = ctypes.c_void_p
    lib.gno_v76_destroy.argtypes = [ctypes.c_void_p]
    lib.gno_v76_destroy.restype = None
    lib.gno_v76_run.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(GnoV76Metrics),
    ]
    lib.gno_v76_run.restype = None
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

    scenarios = [
        ("v75_3phase_12us", 0.125, [(128, 4, 16), (32, 48, nb), (128, 4, 16)], 0.15, 12.0, 7501, 7511),
        ("v75_3phase_2us", 0.125, [(128, 4, 16), (32, 48, nb), (128, 4, 16)], 0.15, 2.0, 7501, 7511),
        ("holdout_5phase_5us", 0.200, [(96, 3, 12), (24, 56, nb), (64, 4, 16), (24, 56, nb), (96, 3, 12)], 0.20, 5.0, 7601, 7611),
    ]
    policies = [
        ("static_B1", 0, 1, 1),
        ("static_B16", 0, 16, 16),
        ("v75_aimd", 1, 4, 16),
        ("v76_cost_floor", 2, 4, 16),
    ]

    rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    avx512_flag = 0

    for sname, rho, phases, abort_rate, sla_us, mseed, tseed in scenarios:
        rp, ci, va = generate_block_sparse_matrix(n, rho, mseed)
        nnz = len(va)
        n_ticks = sum(p[0] for p in phases)
        offs, bcs, bvals, aborts = generate_shifting_tx_trace(nb, phases, abort_rate, tseed)
        ock = python_tx_oracle(n, rp, ci, va, offs, bcs, bvals, aborts)

        ctx = lib.gno_v76_create(
            n, nnz,
            (ctypes.c_int32 * len(rp))(*rp),
            (ctypes.c_int32 * nnz)(*ci),
            (ctypes.c_uint64 * nnz)(*va),
        )
        c_off = (ctypes.c_int32 * len(offs))(*offs)
        c_bc = (ctypes.c_int32 * len(bcs))(*bcs)
        c_bv = (ctypes.c_uint64 * len(bvals))(*bvals)
        c_ab = (ctypes.c_uint8 * len(aborts))(*aborts)

        try:
            for pname, cmode, init_b, max_b in policies:
                m0 = GnoV76Metrics()
                lib.gno_v76_run(
                    ctx, cmode, init_b, max_b, sla_us, n_ticks,
                    c_off, c_bc, c_bv, c_ab, ctypes.byref(m0),
                )
                avx512_flag = m0.avx512_active
                if m0.checksum != ock:
                    oracle_mismatches += 1

                tot_l, bp95_l, bp99_l, viol_l, avgb_l = [], [], [], [], []
                for _ in range(repeats):
                    m = GnoV76Metrics()
                    lib.gno_v76_run(
                        ctx, cmode, init_b, max_b, sla_us, n_ticks,
                        c_off, c_bc, c_bv, c_ab, ctypes.byref(m),
                    )
                    tot_l.append(m.elapsed_us)
                    bp95_l.append(m.batch_p95_us)
                    bp99_l.append(m.batch_p99_us)
                    viol_l.append(m.sla_violation_pct)
                    avgb_l.append(m.avg_batch_size)

                p50_tot = percentile(tot_l, 0.50)
                rows.append({
                    "scenario": sname,
                    "sla_us": sla_us,
                    "policy": pname,
                    "total_p50_us": round(p50_tot, 2),
                    "kticks_per_s": round((n_ticks * 1e3) / p50_tot, 2),
                    "batch_p95_us": round(percentile(bp95_l, 0.50), 2),
                    "batch_p99_us": round(percentile(bp99_l, 0.50), 2),
                    "sla_viol_pct": round(percentile(viol_l, 0.50), 2),
                    "avg_batch_size": round(percentile(avgb_l, 0.50), 2),
                    "burst_drains": m0.burst_drain_batches,
                    "total_macs": m0.total_macs,
                    "checksum_match": int(m0.checksum == ock),
                })
        finally:
            lib.gno_v76_destroy(ctx)

    csv_path = os.path.join(DIR, "cost-floor-v76.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(csv_path, "rb") as f:
        sha12 = hashlib.sha256(f.read()).hexdigest()[:12]

    print(
        f"GNO-COST-FLOOR-CTRL v7.6 Summary | physical_gpu_ready=false | avx512={avx512_flag} | "
        f"oracle_mismatches={oracle_mismatches} | cost-floor-v76.csv={sha12}"
    )
    for r in rows:
        print(
            f"  {r['scenario']:18s} {r['policy']:14s} | tot={r['total_p50_us']:7.2f}us ({r['kticks_per_s']:6.1f} kt/s) "
            f"| bP95={r['batch_p95_us']:5.2f}us | viol={r['sla_viol_pct']:5.1f}% | avgB={r['avg_batch_size']:5.2f} "
            f"| drains={r['burst_drains']:2d} | MACs={r['total_macs']:8d} | eq={r['checksum_match']}"
        )
    return {"oracle_mismatches": oracle_mismatches, "rows": rows}


if __name__ == "__main__":
    run_experiment()
