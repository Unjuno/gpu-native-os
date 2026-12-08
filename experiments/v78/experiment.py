"""GPU-Native OS v7.8 (`GNO-DYNAMIC-PTR-COMPACT`)
Dynamic Memory-Pointer O(1) Swap-With-Last Compaction vs. Pointer-Chasing Linked List,
Sparse 1-Bit Bitmap Slab, and Lazy-Threshold Compaction.
"""
import csv
import ctypes
import hashlib
import os
import random
import subprocess
from typing import Any, Dict, List, Sequence, Tuple

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v78_ptr_compact.c")
SO_PATH = os.path.join(DIR, "libgno_v78_ptr_compact.so")
MASK64 = (1 << 64) - 1

OP_ALLOC = 0
OP_FREE = 1
OP_SCAN = 2

LAYOUT_PTR_CHASE = 0
LAYOUT_BITMAP_SLAB = 1
LAYOUT_SWAP_LAST = 2
LAYOUT_LAZY_COMPACT = 3


class GnoV78Metrics(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("digest", ctypes.c_uint64),
        ("runtime_mallocs", ctypes.c_uint64),
        ("compaction_moves", ctypes.c_uint64),
        ("live_count", ctypes.c_uint64),
        ("active_scan_bytes", ctypes.c_uint64),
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
    lib.gno_v78_run_layout.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(GnoV78Metrics),
    ]
    lib.gno_v78_run_layout.restype = None
    _LIB = lib
    return lib


def generate_churn_trace(
    max_handles: int,
    target_live_frac: float,
    n_epochs: int,
    scans_per_epoch: int,
    churn_per_epoch: int,
    seed: int,
) -> Tuple[List[int], List[int], List[int], List[int]]:
    rng = random.Random(seed)
    kinds: List[int] = []
    handles: List[int] = []
    arg0: List[int] = []
    arg1: List[int] = []

    live_list = list(range(max_handles))
    for h in live_list:
        kinds.append(OP_ALLOC)
        handles.append(h)
        arg0.append(rng.getrandbits(64) | 1)
        arg1.append(rng.getrandbits(64) | 1)

    target_live = max(16, int(round(max_handles * target_live_frac)))
    rng.shuffle(live_list)
    to_free = live_list[target_live:]
    live_set = set(live_list[:target_live])
    free_list = list(to_free)
    for h in to_free:
        kinds.append(OP_FREE)
        handles.append(h)
        arg0.append(0)
        arg1.append(0)

    for _ in range(n_epochs):
        k_churn = min(churn_per_epoch, len(live_set) // 2, len(free_list))
        if k_churn > 0:
            live_sample = rng.sample(sorted(live_set), k_churn)
            for h in live_sample:
                kinds.append(OP_FREE)
                handles.append(h)
                arg0.append(0)
                arg1.append(0)
                live_set.remove(h)
                free_list.append(h)
            rng.shuffle(free_list)
            for _ in range(k_churn):
                h = free_list.pop()
                kinds.append(OP_ALLOC)
                handles.append(h)
                arg0.append(rng.getrandbits(64) | 1)
                arg1.append(rng.getrandbits(64) | 1)
                live_set.add(h)
        for _ in range(scans_per_epoch):
            kinds.append(OP_SCAN)
            handles.append(0)
            arg0.append(rng.getrandbits(64) | 1)
            arg1.append(rng.getrandbits(64) | 1)

    return kinds, handles, arg0, arg1


def python_dict_oracle(
    max_handles: int,
    kinds: Sequence[int],
    handles: Sequence[int],
    arg0: Sequence[int],
    arg1: Sequence[int],
) -> Tuple[int, int]:
    table: Dict[int, Tuple[int, int]] = {}
    for k, h, a0, a1 in zip(kinds, handles, arg0, arg1):
        if k == OP_ALLOC:
            table[h] = (a0 & MASK64, a1 & MASK64)
        elif k == OP_FREE:
            table.pop(h, None)
        else:
            m = a0 & MASK64
            c = a1 & MASK64
            for kh in list(table.keys()):
                v, w = table[kh]
                table[kh] = ((v * m + w + c) & MASK64, w)

    dig = 14695981039346656037
    for h in range(max_handles):
        if h in table:
            v = table[h][0]
            dig = ((dig ^ (((h << 32) ^ v) & MASK64)) * 1099511628211) & MASK64
    return dig, len(table)


def percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def run_experiment() -> Dict[str, Any]:
    lib = load_lib()
    repeats = 7
    max_handles = 16384

    workloads = [
        ("frag25_heavy_scan", 0.25, 16, 16, 256, 7801),
        ("frag50_mixed_scan", 0.50, 16, 8, 512, 7802),
        ("churn_only_0scan", 0.25, 16, 0, 1024, 7803),
    ]
    layouts = [
        ("heap_ptr_chase", LAYOUT_PTR_CHASE),
        ("bitmap_sparse_slab", LAYOUT_BITMAP_SLAB),
        ("lazy_compact_slab", LAYOUT_LAZY_COMPACT),
        ("swap_last_compact", LAYOUT_SWAP_LAST),
    ]

    rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    avx512_flag = 0

    for wname, live_frac, n_ep, scans_ep, churn_ep, seed in workloads:
        kinds, handles, a0, a1 = generate_churn_trace(
            max_handles, live_frac, n_ep, scans_ep, churn_ep, seed
        )
        n_ops = len(kinds)
        c_k = (ctypes.c_int32 * n_ops)(*kinds)
        c_h = (ctypes.c_int32 * n_ops)(*handles)
        c_a0 = (ctypes.c_uint64 * n_ops)(*a0)
        c_a1 = (ctypes.c_uint64 * n_ops)(*a1)

        ref_digest = None
        ptr_p50 = None
        for lname, lid in layouts:
            m0 = GnoV78Metrics()
            lib.gno_v78_run_layout(lid, max_handles, n_ops, c_k, c_h, c_a0, c_a1, ctypes.byref(m0))
            avx512_flag = m0.avx512_active
            if ref_digest is None:
                ref_digest = m0.digest
            elif m0.digest != ref_digest:
                oracle_mismatches += 1

            times = []
            for _ in range(repeats):
                m = GnoV78Metrics()
                lib.gno_v78_run_layout(lid, max_handles, n_ops, c_k, c_h, c_a0, c_a1, ctypes.byref(m))
                times.append(m.elapsed_us)
            p50 = percentile(times, 0.50)
            p99 = percentile(times, 0.99)
            if ptr_p50 is None:
                ptr_p50 = p50
            rows.append({
                "workload": wname,
                "layout": lname,
                "p50_us": round(p50, 2),
                "p99_us": round(p99, 2),
                "speedup_vs_ptr": round(ptr_p50 / p50, 2),
                "runtime_mallocs": m0.runtime_mallocs,
                "comp_moves": m0.compaction_moves,
                "live_count": m0.live_count,
                "scan_kb": round(m0.active_scan_bytes / 1024.0, 1),
                "digest_match": int(m0.digest == ref_digest),
            })

    csv_path = os.path.join(DIR, "ptr-compact-v78.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(csv_path, "rb") as f:
        sha12 = hashlib.sha256(f.read()).hexdigest()[:12]

    print(
        f"GNO-DYNAMIC-PTR-COMPACT v7.8 Summary | physical_gpu_ready=false | avx512={avx512_flag} | "
        f"cross_layout_mismatches={oracle_mismatches} | ptr-compact-v78.csv={sha12}"
    )
    for r in rows:
        print(
            f"  {r['workload']:18s} {r['layout']:19s} | P50={r['p50_us']:8.2f}us ({r['speedup_vs_ptr']:6.2f}x ptr) "
            f"| mallocs={r['runtime_mallocs']:5d} | moves={r['comp_moves']:5d} | scan={r['scan_kb']:5.1f}KB | eq={r['digest_match']}"
        )
    return {"oracle_mismatches": oracle_mismatches, "rows": rows}


if __name__ == "__main__":
    run_experiment()
