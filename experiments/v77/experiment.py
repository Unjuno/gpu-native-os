"""GPU-Native OS v7.7 (`GNO-SELF-BOOT-OS`)
End-to-End Unified Self-Booting GPU-Native Microkernel Benchmark & Ablation Study
vs. Real POSIX Reference OS (pthread_mutex + malloc + dense + B=1) + Independent Python Oracle.
"""
import csv
import ctypes
import hashlib
import os
import random
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v77_self_boot_os.c")
SO_PATH = os.path.join(DIR, "libgno_v77_self_boot_os.so")
MASK64 = (1 << 64) - 1

MODE_POSIX_REF = 0
MODE_GNO_NO_DELTA = 1
MODE_GNO_NO_BATCH = 2
MODE_GNO_FULL = 3


class GnoV77Metrics(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("kticks_per_s", ctypes.c_double),
        ("batch_p95_us", ctypes.c_double),
        ("sla_violation_pct", ctypes.c_double),
        ("composite_digest", ctypes.c_uint64),
        ("total_macs", ctypes.c_uint64),
        ("ckpt_bytes", ctypes.c_uint64),
        ("runtime_mallocs", ctypes.c_uint64),
        ("mutex_ops", ctypes.c_uint64),
        ("commits", ctypes.c_uint64),
        ("aborts", ctypes.c_uint64),
        ("stale_caps_rejected", ctypes.c_uint64),
        ("ledger_tx_applied", ctypes.c_uint64),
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
    lib.gno_v77_boot.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int32,
    ]
    lib.gno_v77_boot.restype = ctypes.c_void_p
    lib.gno_v77_shutdown.argtypes = [ctypes.c_void_p]
    lib.gno_v77_shutdown.restype = None
    lib.gno_v77_run_os.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(GnoV77Metrics),
    ]
    lib.gno_v77_run_os.restype = None
    _LIB = lib
    return lib


def fnv1a64_mix(h: int, arr: Sequence[int]) -> int:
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


def generate_os_workload(
    nb: int,
    n_accts: int,
    phases: Sequence[Tuple[int, int, int]],
    txs_per_tick: int,
    abort_rate: float,
    stale_cap_rate: float,
    seed: int,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    offsets = [0]
    bcs: List[int] = []
    bvals: List[int] = []
    aborts: List[int] = []
    msg_ep: List[int] = []
    min_ep: List[int] = []
    tx_src: List[int] = []
    tx_dst: List[int] = []
    tx_amt: List[int] = []

    cur_epoch = 1
    tick_id = 0
    for n_ticks, k_per_tick, hpool in phases:
        pool = list(range(min(nb, hpool)))
        for _ in range(n_ticks):
            tick_id += 1
            if tick_id % 64 == 0:
                cur_epoch += 1
            for bc in rng.sample(pool, min(len(pool), k_per_tick)):
                bcs.append(bc)
                for _ in range(8):
                    bvals.append(rng.getrandbits(64) | 1)
            offsets.append(len(bcs))
            is_stale = (rng.random() < stale_cap_rate)
            msg_ep.append(cur_epoch - 1 if is_stale else cur_epoch)
            min_ep.append(cur_epoch)
            aborts.append(1 if rng.random() < abort_rate else 0)
            for _ in range(txs_per_tick):
                a = rng.randrange(n_accts)
                b = (a + 1 + rng.randrange(n_accts - 1)) % n_accts
                tx_src.append(a)
                tx_dst.append(b)
                tx_amt.append(rng.randint(1, 50))

    init_bal = [100 + (i * 17) % 80 for i in range(n_accts)]
    return {
        "n_ticks": tick_id, "offsets": offsets, "bcs": bcs, "bvals": bvals,
        "aborts": aborts, "msg_ep": msg_ep, "min_ep": min_ep,
        "txs_per_tick": txs_per_tick, "tx_src": tx_src, "tx_dst": tx_dst, "tx_amt": tx_amt,
        "init_bal": init_bal,
    }


def python_full_os_oracle(
    n: int,
    rp: Sequence[int],
    ci: Sequence[int],
    va: Sequence[int],
    wl: Dict[str, Any],
) -> Tuple[int, int]:
    x = [0] * n
    bal = list(wl["init_bal"])
    commits = aborts = stale_rej = ledger_app = 0
    txs_per_tick = wl["txs_per_tick"]

    for t in range(wl["n_ticks"]):
        if wl["msg_ep"][t] < wl["min_ep"][t]:
            stale_rej += 1
            continue
        if wl["aborts"][t]:
            aborts += 1
            continue
        commits += 1
        base_tx = t * txs_per_tick
        for j in range(txs_per_tick):
            a = wl["tx_src"][base_tx + j]
            b = wl["tx_dst"][base_tx + j]
            amt = wl["tx_amt"][base_tx + j]
            if bal[a] >= amt:
                bal[a] -= amt
                bal[b] += amt
                ledger_app += 1
        for k in range(wl["offsets"][t], wl["offsets"][t + 1]):
            base = wl["bcs"][k] * 8
            for l in range(8):
                x[base + l] = (x[base + l] + wl["bvals"][k * 8 + l]) & MASK64

    y = [0] * n
    for r in range(n):
        acc = 0
        for p in range(rp[r], rp[r + 1]):
            acc = (acc + va[p] * x[ci[p]]) & MASK64
        y[r] = acc

    dig = 14695981039346656037
    dig = fnv1a64_mix(dig, y)
    dig = fnv1a64_mix(dig, bal)
    dig = fnv1a64_mix(dig, [commits, aborts, stale_rej, ledger_app])
    return dig, stale_rej


def percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def run_experiment() -> Dict[str, Any]:
    lib = load_lib()
    n = 512
    nb = n // 8
    n_accts = 16
    repeats = 7
    sla_us = 10.0

    rp, ci, va = generate_block_sparse_matrix(n, 0.125, seed=7701)
    nnz = len(va)
    phases = [(128, 2, 8), (32, 48, nb), (128, 2, 8)]
    wl = generate_os_workload(nb, n_accts, phases, txs_per_tick=16, abort_rate=0.20, stale_cap_rate=0.08, seed=7711)
    oracle_dig, expected_stale = python_full_os_oracle(n, rp, ci, va, wl)

    ctx = lib.gno_v77_boot(
        n, nnz,
        (ctypes.c_int32 * len(rp))(*rp),
        (ctypes.c_int32 * nnz)(*ci),
        (ctypes.c_uint64 * nnz)(*va),
        n_accts,
    )
    c_off = (ctypes.c_int32 * len(wl["offsets"]))(*wl["offsets"])
    c_bc = (ctypes.c_int32 * len(wl["bcs"]))(*wl["bcs"])
    c_bv = (ctypes.c_uint64 * len(wl["bvals"]))(*wl["bvals"])
    c_ab = (ctypes.c_uint8 * len(wl["aborts"]))(*wl["aborts"])
    c_me = (ctypes.c_uint32 * len(wl["msg_ep"]))(*wl["msg_ep"])
    c_mn = (ctypes.c_uint32 * len(wl["min_ep"]))(*wl["min_ep"])
    c_ts = (ctypes.c_int32 * len(wl["tx_src"]))(*wl["tx_src"])
    c_td = (ctypes.c_int32 * len(wl["tx_dst"]))(*wl["tx_dst"])
    c_ta = (ctypes.c_uint64 * len(wl["tx_amt"]))(*wl["tx_amt"])
    c_ib = (ctypes.c_uint64 * len(wl["init_bal"]))(*wl["init_bal"])

    modes = [
        ("posix_ref_os", MODE_POSIX_REF),
        ("gno_no_delta", MODE_GNO_NO_DELTA),
        ("gno_no_batch", MODE_GNO_NO_BATCH),
        ("gno_self_boot_full", MODE_GNO_FULL),
    ]

    rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    avx512_flag = 0

    try:
        for mname, mid in modes:
            m0 = GnoV77Metrics()
            lib.gno_v77_run_os(
                ctx, mid, sla_us, 16, wl["n_ticks"], c_off, c_bc, c_bv, c_ab,
                c_me, c_mn, wl["txs_per_tick"], c_ts, c_td, c_ta, c_ib, ctypes.byref(m0),
            )
            avx512_flag = m0.avx512_active
            if m0.composite_digest != oracle_dig or m0.stale_caps_rejected != expected_stale:
                oracle_mismatches += 1

            tot_l, p95_l = [], []
            for _ in range(repeats):
                m = GnoV77Metrics()
                lib.gno_v77_run_os(
                    ctx, mid, sla_us, 16, wl["n_ticks"], c_off, c_bc, c_bv, c_ab,
                    c_me, c_mn, wl["txs_per_tick"], c_ts, c_td, c_ta, c_ib, ctypes.byref(m),
                )
                tot_l.append(m.elapsed_us)
                p95_l.append(m.batch_p95_us)

            p50 = percentile(tot_l, 0.50)
            p99 = percentile(tot_l, 0.99)
            rows.append({
                "mode": mname,
                "p50_us": round(p50, 2),
                "p99_us": round(p99, 2),
                "kticks_per_s": round((wl["n_ticks"] * 1e3) / p50, 2),
                "batch_p95_us": round(percentile(p95_l, 0.50), 2),
                "total_macs": m0.total_macs,
                "ckpt_kb": round(m0.ckpt_bytes / 1024.0, 2),
                "runtime_mallocs": m0.runtime_mallocs,
                "mutex_ops": m0.mutex_ops,
                "stale_rejected": m0.stale_caps_rejected,
                "digest_match": int(m0.composite_digest == oracle_dig),
            })
    finally:
        lib.gno_v77_shutdown(ctx)

    posix_p50 = rows[0]["p50_us"]
    for r in rows:
        r["speedup_vs_posix"] = round(posix_p50 / r["p50_us"], 2)

    csv_path = os.path.join(DIR, "self-boot-os-v77.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(csv_path, "rb") as f:
        sha12 = hashlib.sha256(f.read()).hexdigest()[:12]

    print(
        f"GNO-SELF-BOOT-OS v7.7 Summary | physical_gpu_ready=false | avx512={avx512_flag} | "
        f"oracle_mismatches={oracle_mismatches} | expected_stale={expected_stale} | self-boot-os-v77.csv={sha12}"
    )
    for r in rows:
        print(
            f"  {r['mode']:19s} | P50={r['p50_us']:9.2f}us ({r['speedup_vs_posix']:6.2f}x POSIX, {r['kticks_per_s']:6.1f} kt/s) "
            f"| MACs={r['total_macs']:10d} | ckpt={r['ckpt_kb']:7.1f}KB "
            f"| mallocs={r['runtime_mallocs']:4d} | locks={r['mutex_ops']:5d} | stale={r['stale_rejected']:2d} | eq={r['digest_match']}"
        )
    return {"oracle_mismatches": oracle_mismatches, "rows": rows}


if __name__ == "__main__":
    run_experiment()
