"""GPU-Native OS v7.9 (`GNO-PREFIX-COMPACT-GPU`)
Order-Preserving Prefix-Sum Stream Compaction + Scan-to-Churn Adaptive Arena Benchmark.
"""
import csv
import ctypes
import hashlib
import os
import subprocess
from typing import Any, Dict, List, Sequence

from experiments.v78.experiment import generate_churn_trace, python_dict_oracle

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v79_prefix_compact.c")
SO_PATH = os.path.join(DIR, "libgno_v79_prefix_compact.so")
CUDA_SRC = os.path.join(DIR, "gno_v79_prefix_compact.cu")
WGSL_SRC = os.path.join(DIR, "gno_v79_prefix_compact.wgsl")

MODE_BITMAP_ONLY = 0
MODE_SWAP_LAST = 1
MODE_PREFIX_ADAPTIVE = 2


class GnoV79Metrics(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("digest", ctypes.c_uint64),
        ("compaction_passes", ctypes.c_uint64),
        ("compaction_moves", ctypes.c_uint64),
        ("live_count", ctypes.c_uint64),
        ("order_preserved", ctypes.c_int32),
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
    lib.gno_v79_run.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(GnoV79Metrics),
    ]
    lib.gno_v79_run.restype = None
    _LIB = lib
    return lib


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
    modes = [
        ("bitmap_only", MODE_BITMAP_ONLY),
        ("swap_last_v78", MODE_SWAP_LAST),
        ("prefix_adaptive_v79", MODE_PREFIX_ADAPTIVE),
    ]

    rows: List[Dict[str, Any]] = []
    mismatches = 0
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

        ref_dig = None
        for mname, mid in modes:
            m0 = GnoV79Metrics()
            lib.gno_v79_run(mid, max_handles, n_ops, c_k, c_h, c_a0, c_a1, ctypes.byref(m0))
            avx512_flag = m0.avx512_active
            if ref_dig is None:
                ref_dig = m0.digest
            elif m0.digest != ref_dig:
                mismatches += 1

            times = []
            for _ in range(repeats):
                m = GnoV79Metrics()
                lib.gno_v79_run(mid, max_handles, n_ops, c_k, c_h, c_a0, c_a1, ctypes.byref(m))
                times.append(m.elapsed_us)

            rows.append({
                "workload": wname,
                "mode": mname,
                "p50_us": round(percentile(times, 0.50), 2),
                "p99_us": round(percentile(times, 0.99), 2),
                "comp_passes": m0.compaction_passes,
                "comp_moves": m0.compaction_moves,
                "order_preserved": m0.order_preserved,
                "digest_match": int(m0.digest == ref_dig),
            })

    csv_path = os.path.join(DIR, "prefix-compact-v79.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def _sha12(p: str) -> str:
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]

    print(
        f"GNO-PREFIX-COMPACT-GPU v7.9 Summary | physical_gpu_ready=false | avx512={avx512_flag} | "
        f"mismatches={mismatches} | csv={_sha12(csv_path)} | cuda={_sha12(CUDA_SRC)} | wgsl={_sha12(WGSL_SRC)}"
    )
    for r in rows:
        print(
            f"  {r['workload']:18s} {r['mode']:20s} | P50={r['p50_us']:8.2f}us P99={r['p99_us']:8.2f}us "
            f"| passes={r['comp_passes']:2d} | moves={r['comp_moves']:5d} | ord={r['order_preserved']} | eq={r['digest_match']}"
        )
    return {"mismatches": mismatches, "rows": rows}


if __name__ == "__main__":
    run_experiment()
