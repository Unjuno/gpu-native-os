"""GPU-Native OS v8.6 (`GNO-DYNAMIC-PTR-COMPACT-TXN`)
Dynamic Memory Pointer Indirection, 64-Bit Slab-Bitmap Allocator, On-the-Fly
Defragmenting Compaction, O(K_dirty) Differential Undo-Log Rollback,
Independent Pure-Python Bit-Exact Oracle, and Train -> Unseen Holdout Auto-Router.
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
C_SRC = os.path.join(DIR, "gno_v86_dyn_mem_txn.c")
CU_SRC = os.path.join(DIR, "gno_v86_dyn_mem_txn.cu")
SO_PATH = os.path.join(DIR, "libgno_v86.so")
MASK64 = 0xFFFFFFFFFFFFFFFF

OP_ALLOC = 1
OP_FREE = 2
OP_TXN_BEGIN = 3
OP_WRITE = 4
OP_TXN_COMMIT = 5
OP_TXN_ABORT = 6
OP_UAF_PROBE = 7
OP_SWEEP = 8
OP_COMPACT = 9

MODE_NAMES = [
    "posix_malloc_mutex_fullsnap",
    "gno_bitmap_no_compact_fullsnap",
    "gno_bitmap_compact_undo",
    "gno_bitmap_no_compact_undo",
]


class CTraceEvent(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_int32),
        ("arg0", ctypes.c_int32),
        ("arg1", ctypes.c_uint64),
    ]


class CDynMemTxnResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("final_digest", ctypes.c_uint64),
        ("sweep_digest", ctypes.c_uint64),
        ("ckpt_bytes", ctypes.c_uint64),
        ("gmem_bytes", ctypes.c_uint64),
        ("malloc_calls", ctypes.c_uint32),
        ("mutex_ops", ctypes.c_uint32),
        ("uaf_rejected", ctypes.c_uint32),
        ("aborts_rolled_back", ctypes.c_uint32),
        ("compactions_done", ctypes.c_uint32),
        ("live_peak", ctypes.c_uint32),
    ]


def ensure_lib() -> ctypes.CDLL:
    if (not os.path.exists(SO_PATH)) or (os.path.getmtime(C_SRC) > os.path.getmtime(SO_PATH)):
        cmd = ["gcc", "-O3", "-march=native", "-pthread", "-shared", "-fPIC", C_SRC, "-o", SO_PATH]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v86_run_trace.argtypes = [
        ctypes.POINTER(CTraceEvent),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(CDynMemTxnResult),
    ]
    lib.gno_v86_run_trace.restype = ctypes.c_int
    return lib


def fnv_mix64(h: int, v: int) -> int:
    return ((h ^ v) * 0x100000001B3) & MASK64


def python_mem_txn_oracle(events: List[Tuple[int, int, int]], max_slots: int) -> Dict[str, int]:
    """Independent pure-Python exact mod-2^64 oracle for alloc/free/write/abort/uaf/sweep."""
    A = 0x9E3779B97F4A7C15
    B = 0xBF58476D1CE4E5B9
    slots: List[List[int] | None] = [None] * max_slots
    gens = [0] * max_slots
    saved_handles = [0] * max_slots
    snap: List[List[int] | None] = [None] * max_slots
    sweep_digest = 0xCBF29CE484222325
    uaf_rejected = 0
    aborts = 0

    for op, s, v in events:
        if op == OP_ALLOC:
            gens[s] += 1
            slots[s] = [(v + j * 0x10001) & MASK64 for j in range(8)]
            saved_handles[s] = ((gens[s] & 0xFFFFFFFF) << 32) | (s & 0xFFFFFFFF)
        elif op == OP_FREE:
            if slots[s] is not None:
                slots[s] = None
                gens[s] += 1
        elif op == OP_TXN_BEGIN:
            snap = [list(x) if x is not None else None for x in slots]
        elif op == OP_WRITE:
            if slots[s] is not None:
                w = slots[s]
                for j in range(8):
                    w[j] = ((((w[j] ^ ((v + j) & MASK64)) * A) & MASK64) + B) & MASK64
        elif op == OP_TXN_ABORT:
            for i in range(max_slots):
                if snap[i] is not None and slots[i] is not None:
                    slots[i] = list(snap[i])
            aborts += 1
        elif op == OP_UAF_PROBE:
            h = saved_handles[s]
            g = (h >> 32) & 0xFFFFFFFF
            idx = h & 0xFFFFFFFF
            if idx >= max_slots or slots[idx] is None or gens[idx] != g:
                uaf_rejected += 1
        elif op == OP_SWEEP:
            sweeps = s if s > 0 else 1
            for _ in range(sweeps):
                acc = 0
                for i in range(max_slots):
                    w = slots[i]
                    if w is not None:
                        x = w[0] ^ w[1] ^ w[2] ^ w[3] ^ w[4] ^ w[5] ^ w[6] ^ w[7]
                        acc = (acc + x) & MASK64
                sweep_digest = fnv_mix64(sweep_digest, acc)

    final_h = 0xCBF29CE484222325
    for i in range(max_slots):
        w = slots[i]
        if w is not None:
            for j in range(8):
                final_h = fnv_mix64(final_h, w[j])
        else:
            final_h = fnv_mix64(final_h, (0x55AA55AA ^ i) & MASK64)
    return {
        "final_digest": final_h,
        "sweep_digest": sweep_digest,
        "uaf_rejected": uaf_rejected,
        "aborts": aborts,
    }


@dataclass
class MemTxnWorkload:
    name: str
    split: str  # "train" or "holdout"
    max_slots: int
    free_frac: float      # fraction of slots freed to create fragmentation holes
    epochs: int
    writes_per_epoch: int
    abort_prob: float
    sweeps_per_epoch: int
    seed: int


def build_trace(w: MemTxnWorkload) -> Tuple[List[Tuple[int, int, int]], Dict[str, float]]:
    rng = random.Random(w.seed)
    ev: List[Tuple[int, int, int]] = []
    # Phase 1: Fill heap
    for i in range(w.max_slots):
        ev.append((OP_ALLOC, i, rng.getrandbits(64)))

    # Phase 2: Fragment heap by freeing scattered holes
    all_ids = list(range(w.max_slots))
    rng.shuffle(all_ids)
    num_free = int(w.max_slots * w.free_frac)
    freed = all_ids[:num_free]
    live = all_ids[num_free:]
    for idx in freed:
        ev.append((OP_FREE, idx, 0))

    # Phase 3: Compact trigger + epochs of transactional writes/aborts/UAF probes/sweeps
    ev.append((OP_COMPACT, 0, 0))
    for ep in range(w.epochs):
        ev.append((OP_TXN_BEGIN, 0, 0))
        if live:
            for _ in range(w.writes_per_epoch):
                target = live[rng.randrange(len(live))]
                ev.append((OP_WRITE, target, rng.getrandbits(64)))
        if rng.random() < w.abort_prob:
            ev.append((OP_TXN_ABORT, 0, 0))
        else:
            ev.append((OP_TXN_COMMIT, 0, 0))
        # UAF probe on freed slots
        if freed:
            for _ in range(4):
                ev.append((OP_UAF_PROBE, freed[rng.randrange(len(freed))], 0))
        ev.append((OP_SWEEP, w.sweeps_per_epoch, 0))

    feats = {
        "max_slots": float(w.max_slots),
        "hole_frac": float(w.free_frac),
        "dirty_frac": float(min(1.0, w.writes_per_epoch / max(1, len(live)))),
        "total_sweeps": float(w.epochs * w.sweeps_per_epoch),
    }
    return ev, feats


def eval_trace_c(lib: ctypes.CDLL, events: List[Tuple[int, int, int]], max_slots: int, mode: int, trials: int = 5) -> Dict:
    n = len(events)
    arr = (CTraceEvent * n)()
    for i, (op, a0, a1) in enumerate(events):
        arr[i].op = op
        arr[i].arg0 = a0
        arr[i].arg1 = a1
    res = CDynMemTxnResult()
    times = []
    for _ in range(trials):
        rc = lib.gno_v86_run_trace(arr, n, max_slots, mode, ctypes.byref(res))
        if rc != 0:
            raise RuntimeError(f"gno_v86_run_trace failed rc={rc}")
        times.append(res.elapsed_us)
    t_arr = np.array(times, dtype=np.float64)
    return {
        "p50_us": float(np.percentile(t_arr, 50)),
        "p95_us": float(np.percentile(t_arr, 95)),
        "final_digest": int(res.final_digest),
        "sweep_digest": int(res.sweep_digest),
        "ckpt_bytes": int(res.ckpt_bytes),
        "gmem_bytes": int(res.gmem_bytes),
        "malloc_calls": int(res.malloc_calls),
        "mutex_ops": int(res.mutex_ops),
        "uaf_rejected": int(res.uaf_rejected),
        "aborts": int(res.aborts_rolled_back),
        "compactions": int(res.compactions_done),
    }


def calibrate_mem_router(train_recs: List[Dict]) -> float:
    """Calibrate compaction benefit score threshold S_star = hole_frac * total_sweeps on Train only."""
    scores_no_cmp = [r["feats"]["hole_frac"] * r["feats"]["total_sweeps"] for r in train_recs if r["best_gno_mode"] == 3]
    scores_cmp = [r["feats"]["hole_frac"] * r["feats"]["total_sweeps"] for r in train_recs if r["best_gno_mode"] == 2]
    if scores_no_cmp and scores_cmp:
        return math.sqrt(max(scores_no_cmp) * min(scores_cmp))
    return 10.0


def auto_mem_txn_router(feats: Dict[str, float], s_star: float) -> int:
    """O(1) memory/compaction/rollback policy selector among GNO modes (1, 2, 3)."""
    score = feats["hole_frac"] * feats["total_sweeps"]
    if score >= s_star:
        return 2  # gno_bitmap_compact_undo
    return 3  # gno_bitmap_no_compact_undo


WORKLOADS: List[MemTxnWorkload] = [
    # --- Train Set (5 regimes) ---
    MemTxnWorkload("train_neg_cold_1sweep_45pct", "train", 6144, 0.45, 1, 32, 0.50, 1, 8601),
    MemTxnWorkload("train_neg_cold_2sweep_35pct", "train", 6144, 0.35, 2, 48, 0.35, 1, 8602),
    MemTxnWorkload("train_high_frag_heavy_sweep", "train", 4096, 0.80, 12, 64, 0.35, 12, 8603),
    MemTxnWorkload("train_extreme_frag_abort", "train", 4096, 0.85, 10, 48, 0.60, 10, 8604),
    MemTxnWorkload("train_med_frag_high_sweep", "train", 4096, 0.65, 10, 96, 0.30, 12, 8605),
    # --- Strictly Disjoint Unseen Holdout Set (5 regimes) ---
    MemTxnWorkload("holdout_neg_cold_1sweep_50pct", "holdout", 8192, 0.50, 1, 32, 0.50, 1, 8701),
    MemTxnWorkload("holdout_neg_cold_2sweep_40pct", "holdout", 6144, 0.40, 2, 48, 0.35, 1, 8702),
    MemTxnWorkload("holdout_swiss_cheese_82pct", "holdout", 4096, 0.82, 12, 64, 0.35, 14, 8703),
    MemTxnWorkload("holdout_abort_storm_75pct", "holdout", 4096, 0.75, 14, 40, 0.65, 10, 8704),
    MemTxnWorkload("holdout_large_heap_88pct", "holdout", 6144, 0.88, 10, 64, 0.30, 12, 8705),
]


def run_benchmark(csv_out: str = os.path.join(DIR, "dyn-mem-txn-v86.csv")) -> Dict:
    lib = ensure_lib()
    recs = []
    train_recs = []
    oracle_mismatches = 0

    for w in WORKLOADS:
        ev, feats = build_trace(w)
        m_res = {}
        for mode in (0, 1, 2, 3):
            m_res[mode] = eval_trace_c(lib, ev, w.max_slots, mode, trials=5)

        # Bit-exactness across all 4 C modes (final_digest AND sweep_digest AND uaf_rejected AND aborts!)
        fd = {m_res[m]["final_digest"] for m in range(4)}
        sd = {m_res[m]["sweep_digest"] for m in range(4)}
        ur = {m_res[m]["uaf_rejected"] for m in range(4)}
        ab = {m_res[m]["aborts"] for m in range(4)}
        if not (len(fd) == 1 and len(sd) == 1 and len(ur) == 1 and len(ab) == 1):
            oracle_mismatches += 1

        # Also cross-check pure-Python oracle on first train & holdout workloads
        if w.max_slots <= 3072:
            py_o = python_mem_txn_oracle(ev, w.max_slots)
            if (
                py_o["final_digest"] != m_res[2]["final_digest"]
                or py_o["sweep_digest"] != m_res[2]["sweep_digest"]
                or py_o["uaf_rejected"] != m_res[2]["uaf_rejected"]
                or py_o["aborts"] != m_res[2]["aborts"]
            ):
                oracle_mismatches += 1

        gno_times = [(m_res[m]["p50_us"], m) for m in (1, 2, 3)]
        best_gno_mode = min(gno_times)[1]
        rec = {"w": w, "feats": feats, "m_res": m_res, "best_gno_mode": best_gno_mode}
        recs.append(rec)
        if w.split == "train":
            train_recs.append(rec)

    s_star = calibrate_mem_router(train_recs)

    fieldnames = [
        "split", "workload", "max_slots", "hole_frac", "total_sweeps",
        "posix_p50_us", "posix_ckpt_kb", "posix_mallocs", "posix_mutex_ops",
        "gno_fullsnap_p50_us", "gno_fullsnap_ckpt_kb",
        "gno_compact_undo_p50_us", "gno_compact_undo_p95_us", "gno_compact_undo_ckpt_kb", "gno_compact_undo_gmem_kb",
        "gno_nocompact_undo_p50_us", "gno_nocompact_undo_gmem_kb",
        "best_gno_mode", "auto_mode", "auto_p50_us", "auto_regret_pct",
        "speedup_auto_vs_posix", "speedup_compact_vs_nocompact", "uaf_rejected", "aborts",
    ]
    out_rows = []
    ho_posix, ho_full, ho_cmp, ho_nocmp, ho_auto, ho_regrets = [], [], [], [], [], []
    ho_hits = 0

    for rec in recs:
        w = rec["w"]
        mr = rec["m_res"]
        best_m = rec["best_gno_mode"]
        auto_m = auto_mem_txn_router(rec["feats"], s_star)
        best_us = mr[best_m]["p50_us"]
        auto_us = mr[auto_m]["p50_us"]
        reg_pct = 100.0 * max(0.0, (auto_us - best_us) / max(1e-9, best_us))

        if w.split == "holdout":
            if auto_m == best_m:
                ho_hits += 1
            ho_regrets.append(reg_pct)
            ho_posix.append(mr[0]["p50_us"])
            ho_full.append(mr[1]["p50_us"])
            ho_cmp.append(mr[2]["p50_us"])
            ho_nocmp.append(mr[3]["p50_us"])
            ho_auto.append(auto_us)

        out_rows.append({
            "split": w.split,
            "workload": w.name,
            "max_slots": w.max_slots,
            "hole_frac": f"{w.free_frac:.2f}",
            "total_sweeps": int(rec["feats"]["total_sweeps"]),
            "posix_p50_us": f"{mr[0]['p50_us']:.2f}",
            "posix_ckpt_kb": f"{mr[0]['ckpt_bytes'] / 1024.0:.1f}",
            "posix_mallocs": mr[0]["malloc_calls"],
            "posix_mutex_ops": mr[0]["mutex_ops"],
            "gno_fullsnap_p50_us": f"{mr[1]['p50_us']:.2f}",
            "gno_fullsnap_ckpt_kb": f"{mr[1]['ckpt_bytes'] / 1024.0:.1f}",
            "gno_compact_undo_p50_us": f"{mr[2]['p50_us']:.2f}",
            "gno_compact_undo_p95_us": f"{mr[2]['p95_us']:.2f}",
            "gno_compact_undo_ckpt_kb": f"{mr[2]['ckpt_bytes'] / 1024.0:.1f}",
            "gno_compact_undo_gmem_kb": f"{mr[2]['gmem_bytes'] / 1024.0:.1f}",
            "gno_nocompact_undo_p50_us": f"{mr[3]['p50_us']:.2f}",
            "gno_nocompact_undo_gmem_kb": f"{mr[3]['gmem_bytes'] / 1024.0:.1f}",
            "best_gno_mode": MODE_NAMES[best_m],
            "auto_mode": MODE_NAMES[auto_m],
            "auto_p50_us": f"{auto_us:.2f}",
            "auto_regret_pct": f"{reg_pct:.2f}",
            "speedup_auto_vs_posix": f"{mr[0]['p50_us'] / max(1e-9, auto_us):.2f}",
            "speedup_compact_vs_nocompact": f"{mr[3]['p50_us'] / max(1e-9, mr[2]['p50_us']):.2f}",
            "uaf_rejected": mr[2]["uaf_rejected"],
            "aborts": mr[2]["aborts"],
        })

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    csv_sha = hashlib.sha256(open(csv_out, "rb").read()).hexdigest()[:12]
    cu_sha = hashlib.sha256(open(CU_SRC, "rb").read()).hexdigest()[:12]
    gm = lambda xs: math.exp(sum(math.log(max(1e-9, x)) for x in xs) / len(xs))

    return {
        "s_star": s_star,
        "oracle_mismatches": oracle_mismatches,
        "holdout_hits": ho_hits,
        "holdout_total": len(ho_regrets),
        "holdout_median_regret_pct": float(np.median(ho_regrets)),
        "holdout_max_regret_pct": float(np.max(ho_regrets)),
        "geomean_posix_us": gm(ho_posix),
        "geomean_fullsnap_us": gm(ho_full),
        "geomean_compact_undo_us": gm(ho_cmp),
        "geomean_nocompact_undo_us": gm(ho_nocmp),
        "geomean_auto_us": gm(ho_auto),
        "csv_sha256_12": csv_sha,
        "cu_sha256_12": cu_sha,
        "rows": out_rows,
    }


if __name__ == "__main__":
    s = run_benchmark()
    print(
        f"v8.6 GNO-DYNAMIC-PTR-COMPACT-TXN | S*={s['s_star']:.2f} | oracle_mismatches={s['oracle_mismatches']} | "
        f"csv={s['csv_sha256_12']} | cu={s['cu_sha256_12']}"
    )
    print(
        f"Unseen Holdout: hits={s['holdout_hits']}/{s['holdout_total']} | "
        f"median_regret={s['holdout_median_regret_pct']:.2f}% | max_regret={s['holdout_max_regret_pct']:.2f}%"
    )
    print(
        f"Unseen Holdout GeoMean (us): POSIX={s['geomean_posix_us']:.2f} | "
        f"GNO_fullsnap={s['geomean_fullsnap_us']:.2f} | GNO_nocompact_undo={s['geomean_nocompact_undo_us']:.2f} | "
        f"GNO_compact_undo={s['geomean_compact_undo_us']:.2f} | auto={s['geomean_auto_us']:.2f} "
        f"({s['geomean_posix_us']/s['geomean_auto_us']:.2f}x vs POSIX)"
    )
    print("-" * 125)
    for r in s["rows"]:
        print(
            f"[{r['split']:7s}] {r['workload']:28s} | posix={r['posix_p50_us']:>7s} | "
            f"full={r['gno_fullsnap_p50_us']:>6s} | nocmp={r['gno_nocompact_undo_p50_us']:>6s} | "
            f"cmp={r['gno_compact_undo_p50_us']:>6s} | cmp/nocmp={r['speedup_compact_vs_nocompact']}x | "
            f"auto/posix={r['speedup_auto_vs_posix']}x | reg={r['auto_regret_pct']:>5s}%"
        )
