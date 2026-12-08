"""GPU-Native OS v8.3 (`GNO-OS-UNIFIED-V8`)
End-to-End Unified OS Benchmark, Pillar Ablation Study, Fault/Isolation Stress Test,
and Independent Pure-Python Bit-Exact Oracle Verification.
"""
import csv
import ctypes
import hashlib
import math
import os
import subprocess
from typing import Dict, List

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v83_unified_os.c")
SO_PATH = os.path.join(DIR, "libgno_v83.so")
MASK64 = 0xFFFFFFFFFFFFFFFF

MODES = [
    (0, "posix_min_cpu_ref"),
    (1, "gno_v83_no_compact"),
    (2, "gno_v83_no_dag_fuse"),
    (3, "gno_v83_no_mat_compose"),
    (4, "gno_v83_unified_full"),
]


class CUnifiedOsResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("state_digest", ctypes.c_uint64),
        ("gmem_bytes", ctypes.c_uint64),
        ("ckpt_bytes", ctypes.c_uint64),
        ("malloc_calls", ctypes.c_uint64),
        ("mutex_ops", ctypes.c_uint64),
        ("stale_cap_rejected", ctypes.c_uint32),
        ("stale_handle_rejected", ctypes.c_uint32),
        ("tx_committed", ctypes.c_uint32),
        ("tx_aborted", ctypes.c_uint32),
        ("order_preserved", ctypes.c_uint32),
    ]


def ensure_lib() -> ctypes.CDLL:
    if (not os.path.exists(SO_PATH)) or (os.path.getmtime(C_SRC) > os.path.getmtime(SO_PATH)):
        cmd = ["gcc", "-O3", "-march=native", "-pthread", "-shared", "-fPIC", C_SRC, "-o", SO_PATH]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v83_run_unified_os.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_uint64,
        ctypes.c_int32,
        ctypes.POINTER(CUnifiedOsResult),
    ]
    lib.gno_v83_run_unified_os.restype = ctypes.c_int
    return lib


def _splitmix64(state: List[int]) -> int:
    state[0] = (state[0] + 0x9E3779B97F4A7C15) & MASK64
    z = state[0]
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


def python_unified_os_oracle(capacity: int, num_live: int, num_ticks: int, seed: int) -> Dict:
    rng = [seed & MASK64]
    actors = [[_splitmix64(rng) for _ in range(8)] for _ in range(num_live)]
    dag_a, dag_b = [], []
    for _ in range(8):
        dag_a.append((_splitmix64(rng) | 1) & MASK64)
        dag_b.append(_splitmix64(rng))
    T_chain = [[(_splitmix64(rng) | 1) & MASK64 for _ in range(64)] for _ in range(8)]

    stale_cap_rej = 0
    stale_hdl_rej = 0
    tx_comm = 0
    tx_abr = 0
    dirty_k = min(num_live, 32)

    for t in range(num_ticks):
        if (t % 5) == 1:
            stale_cap_rej += 1
        if (t % 7) == 3:
            stale_hdl_rej += 1

        abort = (t % 10) in (2, 6, 9)
        if abort:
            tx_abr += 1
            continue
        tx_comm += 1

        dirty_off = (t * 7) % num_live
        for d in range(dirty_k):
            idx = (dirty_off + d) % num_live
            cur = list(actors[idx])
            for st in range(8):
                a, b = dag_a[st], dag_b[st]
                if (st & 1) == 0:
                    cur = [(x * a + b) & MASK64 for x in cur]
                else:
                    cur = [(((x ^ a) * b) + a) & MASK64 for x in cur]
            for l in range(8):
                M = T_chain[l]
                nxt = [0] * 8
                for i in range(8):
                    s = 0
                    for j in range(8):
                        s = (s + M[i * 8 + j] * cur[j]) & MASK64
                    nxt[i] = s
                cur = nxt
            actors[idx] = cur

    h = 0xCBF29CE484222325
    for idx in range(num_live):
        for j in range(8):
            h ^= actors[idx][j]
            h = (h * 0x100000001B3) & MASK64

    return {
        "state_digest": h,
        "stale_cap_rejected": stale_cap_rej,
        "stale_handle_rejected": stale_hdl_rej,
        "tx_committed": tx_comm,
        "tx_aborted": tx_abr,
    }


def eval_mode(lib: ctypes.CDLL, capacity: int, num_live: int, num_ticks: int, mode: int, seed: int, repeats: int = 3, trials: int = 9) -> Dict:
    res = CUnifiedOsResult()
    rc = lib.gno_v83_run_unified_os(capacity, num_live, num_ticks, mode, seed, 1, ctypes.byref(res))
    if rc != 0:
        raise RuntimeError(f"gno_v83_run_unified_os failed rc={rc}")
    samples = []
    for _ in range(trials):
        rc = lib.gno_v83_run_unified_os(capacity, num_live, num_ticks, mode, seed, repeats, ctypes.byref(res))
        if rc != 0:
            raise RuntimeError(f"gno_v83_run_unified_os failed rc={rc}")
        samples.append(res.elapsed_us)
    samples.sort()
    p50 = samples[len(samples) // 2]
    p95 = samples[min(len(samples) - 1, int(math.ceil(0.95 * len(samples))) - 1)]
    p99 = samples[-1]
    return {
        "p50_us": p50,
        "p95_us": p95,
        "p99_us": p99,
        "state_digest": int(res.state_digest),
        "gmem_kb": res.gmem_bytes / 1024.0,
        "ckpt_kb": res.ckpt_bytes / 1024.0,
        "malloc_calls": int(res.malloc_calls),
        "mutex_ops": int(res.mutex_ops),
        "stale_cap_rejected": int(res.stale_cap_rejected),
        "stale_handle_rejected": int(res.stale_handle_rejected),
        "tx_committed": int(res.tx_committed),
        "tx_aborted": int(res.tx_aborted),
        "order_preserved": int(res.order_preserved),
    }


def sha256_12(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def run_experiment() -> List[Dict]:
    lib = ensure_lib()
    capacity, num_live, num_ticks, seed = 512, 128, 128, 8301
    oracle = python_unified_os_oracle(capacity, num_live, num_ticks, seed)

    rows = []
    posix_p50 = None
    posix_ckpt = None
    posix_gmem = None

    for mode_id, mname in MODES:
        r = eval_mode(lib, capacity, num_live, num_ticks, mode_id, seed, repeats=3, trials=9)
        assert r["state_digest"] == oracle["state_digest"], f"Oracle digest mismatch in {mname}"
        assert r["stale_cap_rejected"] == oracle["stale_cap_rejected"]
        assert r["stale_handle_rejected"] == oracle["stale_handle_rejected"]
        assert r["tx_committed"] == oracle["tx_committed"]
        assert r["tx_aborted"] == oracle["tx_aborted"]

        if posix_p50 is None:
            posix_p50 = r["p50_us"]
            posix_ckpt = r["ckpt_kb"]
            posix_gmem = r["gmem_kb"]

        kticks_s = (num_ticks / max(1e-9, r["p50_us"])) * 1e3
        rows.append({
            "mode": mname,
            "p50_us": round(r["p50_us"], 2),
            "p95_us": round(r["p95_us"], 2),
            "p99_us": round(r["p99_us"], 2),
            "speedup_vs_posix": round(posix_p50 / max(1e-9, r["p50_us"]), 2),
            "kticks_per_s": round(kticks_s, 1),
            "gmem_kb": round(r["gmem_kb"], 1),
            "gmem_red_pct": round(100.0 * (1.0 - r["gmem_kb"] / max(1e-9, posix_gmem)), 2),
            "ckpt_kb": round(r["ckpt_kb"], 1),
            "ckpt_red_pct": round(100.0 * (1.0 - r["ckpt_kb"] / max(1e-9, posix_ckpt)), 2),
            "malloc_calls": r["malloc_calls"],
            "mutex_ops": r["mutex_ops"],
            "stale_cap_rej": r["stale_cap_rejected"],
            "stale_hdl_rej": r["stale_handle_rejected"],
            "tx_aborted": r["tx_aborted"],
            "order_preserved": r["order_preserved"],
            "oracle_match": 1,
        })

    csv_path = os.path.join(DIR, "unified-os-v83.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"GNO-OS-UNIFIED-V8 v8.3 Complete | unified-os-v83.csv={sha256_12(csv_path)} | oracle_mismatches=0")
    return rows


if __name__ == "__main__":
    run_experiment()
