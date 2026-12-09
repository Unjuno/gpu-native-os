"""GPU-Native OS v8.7 (`GNO-ARCH-META-SEARCH-V8`)
Joint 4-Axis Whole-OS Architectural Co-Optimization & Equal-Budget 5-Optimizer
Search Tournament (Random, EA, SA, GP-EI, and Hybrid Factorized-Surrogate + Local Polish)
with Exact 64-Config Brute-Force Ground-Truth Oracle and Train -> Unseen Holdout Evaluation.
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
C_SRC = os.path.join(DIR, "gno_v87_arch_coopt.c")
SO_PATH = os.path.join(DIR, "libgno_v87.so")
MASK64 = 0xFFFFFFFFFFFFFFFF

# 4-Axis Joint OS Architectural Space (4 * 4 * 2 * 2 = 64 exact mod-2^64 configs)
DEPTHS = [1, 2, 4, 8]
TILES = [8, 16, 32, 64]
COMPACTS = [0, 1]
UNDOS = [0, 1]

ALL_CONFIGS: List[Tuple[int, int, int, int]] = [
    (d, t, c, u) for d in DEPTHS for t in TILES for c in COMPACTS for u in UNDOS
]


class CArchCooptResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("ckpt_bytes", ctypes.c_uint64),
        ("gmem_bytes", ctypes.c_uint64),
        ("composed_nnz", ctypes.c_uint64),
    ]


def ensure_lib() -> ctypes.CDLL:
    if (not os.path.exists(SO_PATH)) or (os.path.getmtime(C_SRC) > os.path.getmtime(SO_PATH)):
        cmd = ["gcc", "-O3", "-march=native", "-shared", "-fPIC", C_SRC, "-o", SO_PATH]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v87_eval_arch.argtypes = [
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(CArchCooptResult),
    ]
    lib.gno_v87_eval_arch.restype = ctypes.c_int
    return lib


@dataclass
class ArchWorkload:
    name: str
    split: str  # "train" or "holdout"
    N: int
    L: int
    topo: str
    param: int
    K_total: int
    live_frac: float
    epochs: int
    dirty_per_epoch: int
    abort_prob: float
    seed: int


def build_workload(w: ArchWorkload) -> Dict:
    rng = random.Random(w.seed)
    all_rp = np.zeros((w.L, w.N + 1), dtype=np.int32)
    mat_off = np.zeros(w.L + 1, dtype=np.int32)
    ci_list, val_list = [], []
    off = 0
    for l in range(w.L):
        rp = [0]
        for i in range(w.N):
            if w.topo == "block_diag":
                b0 = (i // w.param) * w.param
                b1 = min(w.N, b0 + w.param)
                cols = [j for j in range(b0, b1) if (j == i or rng.random() < 0.65)]
            elif w.topo == "banded":
                cols = list(range(max(0, i - w.param), min(w.N, i + w.param + 1)))
            elif w.topo == "erdos_renyi":
                cols = sorted(rng.sample(range(w.N), min(w.N, w.param)))
            else:
                raise ValueError(w.topo)
            for j in cols:
                ci_list.append(j)
                val_list.append((rng.getrandbits(64) | 1) & MASK64)
            rp.append(len(ci_list) - off)
        all_rp[l] = np.array(rp, dtype=np.int32)
        mat_off[l] = off
        off = len(ci_list)
    mat_off[w.L] = off

    all_ci = np.array(ci_list, dtype=np.int32)
    all_val = np.array(val_list, dtype=np.uint64)

    X_full = np.empty((w.N, w.K_total), dtype=np.uint64)
    for i in range(w.N):
        for k in range(w.K_total):
            X_full[i, k] = rng.getrandbits(64)

    all_k = list(range(w.K_total))
    rng.shuffle(all_k)
    n_live = max(8, int(w.K_total * w.live_frac))
    live_ids = sorted(all_k[:n_live])
    live_mask = np.zeros(w.K_total, dtype=np.uint8)
    for k in live_ids:
        live_mask[k] = 1

    dirty_actors = np.zeros((w.epochs, w.dirty_per_epoch), dtype=np.int32)
    epoch_abort = np.zeros(w.epochs, dtype=np.uint8)
    for ep in range(w.epochs):
        for m in range(w.dirty_per_epoch):
            dirty_actors[ep, m] = live_ids[rng.randrange(len(live_ids))]
        epoch_abort[ep] = 1 if rng.random() < w.abort_prob else 0

    return {
        "w": w,
        "all_rp": all_rp.ravel(),
        "all_ci": all_ci,
        "all_val": all_val,
        "mat_off": mat_off,
        "X_full": X_full,
        "live_mask": live_mask,
        "dirty_actors": dirty_actors.ravel(),
        "epoch_abort": epoch_abort,
    }


def python_arch_oracle(wb: Dict) -> int:
    """Independent pure-Python exact mod-2^64 stepwise oracle (for small/medium verification)."""
    w = wb["w"]
    N, L, K_total = w.N, w.L, w.K_total
    live_ids = [k for k in range(K_total) if wb["live_mask"][k]]
    state = [[int(wb["X_full"][i, k]) for k in live_ids] for i in range(N)]
    k_to_pos = {k: pos for pos, k in enumerate(live_ids)}

    all_rp = wb["all_rp"].reshape(L, N + 1)
    all_ci = wb["all_ci"]
    all_val = wb["all_val"]
    mat_off = wb["mat_off"]
    dirty_actors = wb["dirty_actors"].reshape(w.epochs, w.dirty_per_epoch)

    for ep in range(w.epochs):
        snap = [list(row) for row in state]
        for m in range(w.dirty_per_epoch):
            k = int(dirty_actors[ep, m])
            if k in k_to_pos:
                p = k_to_pos[k]
                for i in range(N):
                    state[i][p] = (state[i][p] ^ ((0x9E3779B97F4A7C15 + ep * 17 + i) & MASK64)) & MASK64
        if wb["epoch_abort"][ep]:
            state = snap

        for l in range(L):
            off = int(mat_off[l])
            nxt = [[0] * len(live_ids) for _ in range(N)]
            for i in range(N):
                for p in range(int(all_rp[l, i]), int(all_rp[l, i + 1])):
                    j = int(all_ci[off + p])
                    a = int(all_val[off + p])
                    sj = state[j]
                    ni = nxt[i]
                    for c in range(len(live_ids)):
                        ni[c] = (ni[c] + a * sj[c]) & MASK64
            state = nxt

    h = 0xCBF29CE484222325
    for i in range(N):
        for c in range(len(live_ids)):
            h ^= state[i][c]
            h = (h * 0x100000001B3) & MASK64
    return h


def eval_cfg_c(lib: ctypes.CDLL, wb: Dict, cfg: Tuple[int, int, int, int], trials: int = 3) -> Dict:
    w = wb["w"]
    d, t, c, u = cfg
    res = CArchCooptResult()
    times = []
    for _ in range(trials):
        rc = lib.gno_v87_eval_arch(
            w.N, w.L,
            wb["all_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wb["all_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wb["all_val"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wb["mat_off"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wb["X_full"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            wb["live_mask"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w.K_total, w.epochs, w.dirty_per_epoch,
            wb["dirty_actors"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            wb["epoch_abort"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            d, t, c, u, ctypes.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v87_eval_arch failed rc={rc}")
        times.append(res.elapsed_us)
    arr = np.array(times, dtype=np.float64)
    return {
        "p50_us": float(np.percentile(arr, 50)),
        "p95_us": float(np.percentile(arr, 95)),
        "digest": int(res.output_digest),
        "ckpt_bytes": int(res.ckpt_bytes),
        "gmem_bytes": int(res.gmem_bytes),
        "composed_nnz": int(res.composed_nnz),
    }


def cfg_to_vec(cfg: Tuple[int, int, int, int]) -> np.ndarray:
    d, t, c, u = cfg
    return np.array([
        DEPTHS.index(d) / 3.0,
        TILES.index(t) / 3.0,
        float(c),
        float(u),
    ], dtype=np.float64)


def cfg_neighbors(cfg: Tuple[int, int, int, int]) -> List[Tuple[int, int, int, int]]:
    d, t, c, u = cfg
    nbrs = []
    for nd in DEPTHS:
        if nd != d:
            nbrs.append((nd, t, c, u))
    for nt in TILES:
        if nt != t:
            nbrs.append((d, nt, c, u))
    nbrs.append((d, t, 1 - c, u))
    nbrs.append((d, t, c, 1 - u))
    return nbrs


# ============================================================================
# Equal-Budget 5-Optimizer Tournament (Budget B = 16 evals out of 64 configs)
# ============================================================================
def _rbf_gp_ei(obs_cfgs: List[Tuple[int, int, int, int]], obs_y: List[float], cands: List[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int]:
    X = np.stack([cfg_to_vec(c) for c in obs_cfgs], axis=0)
    y = np.array(obs_y, dtype=np.float64)
    y_mean = float(np.mean(y))
    y_std = float(np.std(y)) + 1e-9
    yn = (y - y_mean) / y_std
    y_best = float(np.min(yn))

    # RBF kernel K + noise*I
    sq_d = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    K = np.exp(-1.5 * sq_d) + 1e-3 * np.eye(len(obs_cfgs))
    K_inv = np.linalg.inv(K)
    alpha = K_inv @ yn

    best_ei = -1.0
    best_c = cands[0]
    for c in cands:
        xv = cfg_to_vec(c)
        k_star = np.exp(-1.5 * np.sum((X - xv[None, :]) ** 2, axis=-1))
        mu = float(k_star @ alpha)
        var = max(1e-9, 1.0 - float(k_star @ (K_inv @ k_star)))
        sd = math.sqrt(var)
        z = (y_best - mu) / sd
        # Standard normal PDF & CDF via erf
        pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        ei = (y_best - mu) * cdf + sd * pdf
        if ei > best_ei:
            best_ei = ei
            best_c = c
    return best_c


def run_optimizer(algo: str, score_fn, budget: int, seed: int) -> Tuple[Tuple[int, int, int, int], float]:
    rng = random.Random(seed)
    seen: Dict[Tuple[int, int, int, int], float] = {}

    def query(c: Tuple[int, int, int, int]) -> float:
        if c not in seen:
            seen[c] = score_fn(c)
        return seen[c]

    if algo == "random_search":
        pool = list(ALL_CONFIGS)
        rng.shuffle(pool)
        for c in pool[:budget]:
            query(c)

    elif algo == "evolutionary_ea":
        pool = list(ALL_CONFIGS)
        rng.shuffle(pool)
        pop = pool[:6]
        for c in pop:
            query(c)
        while len(seen) < budget:
            p1 = min(rng.sample(pop, 2), key=lambda x: seen[x])
            p2 = min(rng.sample(pop, 2), key=lambda x: seen[x])
            child = (
                p1[0] if rng.random() < 0.5 else p2[0],
                p1[1] if rng.random() < 0.5 else p2[1],
                p1[2] if rng.random() < 0.5 else p2[2],
                p1[3] if rng.random() < 0.5 else p2[3],
            )
            # 1-axis mutation
            ax = rng.randrange(4)
            lst = list(child)
            if ax == 0:
                lst[0] = rng.choice(DEPTHS)
            elif ax == 1:
                lst[1] = rng.choice(TILES)
            elif ax == 2:
                lst[2] = 1 - lst[2]
            else:
                lst[3] = 1 - lst[3]
            cand = tuple(lst)
            if cand in seen:
                unseen = [x for x in ALL_CONFIGS if x not in seen]
                if not unseen:
                    break
                cand = rng.choice(unseen)
            query(cand)
            pop.append(cand)
            pop = sorted(pop, key=lambda x: seen[x])[:6]

    elif algo == "simulated_annealing":
        cur = rng.choice(ALL_CONFIGS)
        cur_v = query(cur)
        T = 0.5 * max(1.0, cur_v)
        while len(seen) < budget:
            nbrs = [n for n in cfg_neighbors(cur) if n not in seen]
            if not nbrs:
                unseen = [x for x in ALL_CONFIGS if x not in seen]
                if not unseen:
                    break
                nxt = rng.choice(unseen)
            else:
                nxt = rng.choice(nbrs)
            nxt_v = query(nxt)
            if nxt_v < cur_v or rng.random() < math.exp(-(nxt_v - cur_v) / max(1e-6, T)):
                cur, cur_v = nxt, nxt_v
            T *= 0.82

    elif algo == "surrogate_gp_ei":
        pool = list(ALL_CONFIGS)
        rng.shuffle(pool)
        for c in pool[:4]:
            query(c)
        while len(seen) < budget:
            cands = [x for x in ALL_CONFIGS if x not in seen]
            if not cands:
                break
            nxt = _rbf_gp_ei(list(seen.keys()), list(seen.values()), cands)
            query(nxt)

    elif algo == "hybrid_fs_lp_v87":
        # v8.7 Improved Search: (1) Latin-stratified 4-depth anchor init -> (2) GP-EI -> (3) Coordinate Local Polish
        for i, d in enumerate(DEPTHS):
            c_init = (d, TILES[(i + seed) % 4], (i + seed) % 2, (i // 2 + seed) % 2)
            query(c_init)
        # Phase 2: Surrogate GP-EI up to budget - 5
        while len(seen) < max(4, budget - 5):
            cands = [x for x in ALL_CONFIGS if x not in seen]
            if not cands:
                break
            nxt = _rbf_gp_ei(list(seen.keys()), list(seen.values()), cands)
            query(nxt)
        # Phase 3: Coordinate-descent local polish around best incumbent
        while len(seen) < budget:
            best_c = min(seen.keys(), key=lambda x: seen[x])
            nbrs = [n for n in cfg_neighbors(best_c) if n not in seen]
            if not nbrs:
                cands = [x for x in ALL_CONFIGS if x not in seen]
                if not cands:
                    break
                nxt = _rbf_gp_ei(list(seen.keys()), list(seen.values()), cands)
            else:
                nxt = _rbf_gp_ei(list(seen.keys()), list(seen.values()), nbrs)
            query(nxt)
    else:
        raise ValueError(f"Unknown algo={algo}")

    best_cfg = min(seen.keys(), key=lambda x: seen[x])
    return best_cfg, seen[best_cfg]


WORKLOADS: List[ArchWorkload] = [
    # --- Train Suite (3 diverse OS workloads) ---
    ArchWorkload("train_bdiag_frag_reuse", "train", 64, 8, "block_diag", 8, 512, 0.25, 6, 8, 0.50, 8701),
    ArchWorkload("train_band_frag_abort", "train", 64, 8, "banded", 2, 512, 0.30, 6, 8, 0.65, 8702),
    ArchWorkload("train_bdiag_med_frag", "train", 80, 8, "block_diag", 8, 384, 0.40, 5, 6, 0.40, 8703),
    # --- Strictly Disjoint Unseen Holdout Suite (3 workloads, incl. Honest Negative) ---
    ArchWorkload("holdout_swiss_cheese_bdiag", "holdout", 80, 8, "block_diag", 8, 640, 0.20, 6, 8, 0.50, 8801),
    ArchWorkload("holdout_abort_storm_band", "holdout", 64, 8, "banded", 2, 512, 0.25, 8, 8, 0.75, 8802),
    ArchWorkload("holdout_neg_cold_fillin_trap", "holdout", 64, 8, "erdos_renyi", 6, 64, 0.90, 2, 4, 0.50, 8803),
]

ALGOS = ["random_search", "evolutionary_ea", "simulated_annealing", "surrogate_gp_ei", "hybrid_fs_lp_v87"]


def run_experiment(
    landscape_csv: str = os.path.join(DIR, "arch-landscape-v87.csv"),
    tournament_csv: str = os.path.join(DIR, "meta-search-tournament-v87.csv"),
) -> Dict:
    lib = ensure_lib()
    wbs = [build_workload(w) for w in WORKLOADS]

    # 1. Exhaustive 64-config Ground-Truth Evaluation on all 6 workloads (verifying 0 oracle mismatches!)
    oracle_mismatches = 0
    table: Dict[str, Dict[Tuple[int, int, int, int], float]] = {}
    landscape_rows = []

    for wb in wbs:
        w = wb["w"]
        table[w.name] = {}
        digests = set()
        for cfg in ALL_CONFIGS:
            r = eval_cfg_c(lib, wb, cfg, trials=3)
            table[w.name][cfg] = r["p50_us"]
            digests.add(r["digest"])
            landscape_rows.append({
                "split": w.split,
                "workload": w.name,
                "d": cfg[0], "tile_k": cfg[1], "compact": cfg[2], "undo": cfg[3],
                "p50_us": f"{r['p50_us']:.2f}",
                "p95_us": f"{r['p95_us']:.2f}",
                "ckpt_kb": f"{r['ckpt_bytes']/1024.0:.1f}",
                "gmem_kb": f"{r['gmem_bytes']/1024.0:.1f}",
                "composed_nnz": r["composed_nnz"],
            })
        if len(digests) != 1:
            oracle_mismatches += 1
        # Independent pure-Python oracle check on holdout_neg_cold_fillin_trap (K=64, epochs=2 -> fast!)
        if w.name == "holdout_neg_cold_fillin_trap":
            py_d = python_arch_oracle(wb)
            if py_d != next(iter(digests)):
                oracle_mismatches += 1

    with open(landscape_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(landscape_rows[0].keys()))
        wr.writeheader()
        wr.writerows(landscape_rows)

    train_names = [w.name for w in WORKLOADS if w.split == "train"]
    ho_core_names = ["holdout_swiss_cheese_bdiag", "holdout_abort_storm_band"]
    ho_neg_name = "holdout_neg_cold_fillin_trap"

    def gm(vals: List[float]) -> float:
        return math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))

    train_score = {c: gm([table[nm][c] for nm in train_names]) for c in ALL_CONFIGS}
    ho_core_score = {c: gm([table[nm][c] for nm in ho_core_names]) for c in ALL_CONFIGS}
    naive_cfg = (1, 8, 0, 0)

    oracle_train_cfg = min(ALL_CONFIGS, key=lambda c: train_score[c])
    oracle_ho_core_cfg = min(ALL_CONFIGS, key=lambda c: ho_core_score[c])
    oracle_ho_neg_cfg = min(ALL_CONFIGS, key=lambda c: table[ho_neg_name][c])

    # 2. Equal-Budget 5-Optimizer Tournament (B = 16 evals, 5 independent seeds each!)
    budget = 16
    seeds = [101, 202, 303, 404, 505]
    tourn_rows = []
    algo_summary = {}

    for algo in ALGOS:
        tr_vals, ho_vals, tr_regs, ho_regs, neg_vals = [], [], [], [], []
        for sd in seeds:
            best_c, best_tr = run_optimizer(algo, lambda c: train_score[c], budget, sd)
            ho_c = ho_core_score[best_c]
            neg_c = table[ho_neg_name][best_c]
            tr_reg = 100.0 * (best_tr - train_score[oracle_train_cfg]) / train_score[oracle_train_cfg]
            ho_reg = 100.0 * (ho_c - ho_core_score[oracle_ho_core_cfg]) / ho_core_score[oracle_ho_core_cfg]
            tr_vals.append(best_tr)
            ho_vals.append(ho_c)
            tr_regs.append(tr_reg)
            ho_regs.append(ho_reg)
            neg_vals.append(neg_c)
            tourn_rows.append({
                "algorithm": algo,
                "seed": sd,
                "budget": budget,
                "picked_cfg": f"d{best_c[0]}_t{best_c[1]}_c{best_c[2]}_u{best_c[3]}",
                "train_geomean_us": f"{best_tr:.2f}",
                "train_regret_pct": f"{tr_reg:.2f}",
                "holdout_core_geomean_us": f"{ho_c:.2f}",
                "holdout_core_regret_pct": f"{ho_reg:.2f}",
                "holdout_core_speedup_vs_naive": f"{ho_core_score[naive_cfg]/ho_c:.2f}",
                "holdout_neg_fillin_us": f"{neg_c:.2f}",
            })
        algo_summary[algo] = {
            "mean_train_regret_pct": float(np.mean(tr_regs)),
            "mean_ho_core_us": float(np.mean(ho_vals)),
            "mean_ho_core_regret_pct": float(np.mean(ho_regs)),
            "max_ho_core_regret_pct": float(np.max(ho_regs)),
            "speedup_vs_naive": float(ho_core_score[naive_cfg] / np.mean(ho_vals)),
            "mean_neg_fillin_us": float(np.mean(neg_vals)),
        }

    with open(tournament_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(tourn_rows[0].keys()))
        wr.writeheader()
        wr.writerows(tourn_rows)

    sha_land = hashlib.sha256(open(landscape_csv, "rb").read()).hexdigest()[:12]
    sha_tourn = hashlib.sha256(open(tournament_csv, "rb").read()).hexdigest()[:12]

    return {
        "oracle_mismatches": oracle_mismatches,
        "naive_ho_core_us": ho_core_score[naive_cfg],
        "oracle_train_cfg": oracle_train_cfg,
        "oracle_train_us": train_score[oracle_train_cfg],
        "oracle_ho_core_cfg": oracle_ho_core_cfg,
        "oracle_ho_core_us": ho_core_score[oracle_ho_core_cfg],
        "oracle_ho_neg_cfg": oracle_ho_neg_cfg,
        "oracle_ho_neg_us": table[ho_neg_name][oracle_ho_neg_cfg],
        "train_opt_on_neg_us": table[ho_neg_name][oracle_train_cfg],
        "algo_summary": algo_summary,
        "sha_landscape": sha_land,
        "sha_tournament": sha_tourn,
    }


if __name__ == "__main__":
    s = run_experiment()
    print(
        f"v8.7 GNO-ARCH-META-SEARCH-V8 | 64-cfg oracle_mismatches={s['oracle_mismatches']} | "
        f"landscape={s['sha_landscape']} | tournament={s['sha_tournament']}"
    )
    print(
        f"Ground-Truth Oracle: Train best={s['oracle_train_cfg']} ({s['oracle_train_us']:.2f}us) | "
        f"Holdout-Core best={s['oracle_ho_core_cfg']} ({s['oracle_ho_core_us']:.2f}us vs naive {s['naive_ho_core_us']:.2f}us = "
        f"{s['naive_ho_core_us']/s['oracle_ho_core_us']:.2f}x)"
    )
    print(
        f"Honest Negative (Regime Shift `holdout_neg_cold_fillin_trap`): "
        f"True best={s['oracle_ho_neg_cfg']} ({s['oracle_ho_neg_us']:.2f}us) vs "
        f"Train-optimal static {s['oracle_train_cfg']} ({s['train_opt_on_neg_us']:.2f}us = "
        f"{s['train_opt_on_neg_us']/s['oracle_ho_neg_us']:.2f}x slower!)"
    )
    print("-" * 105)
    for algo, st in s["algo_summary"].items():
        print(
            f"{algo:22s} | TrainReg={st['mean_train_regret_pct']:5.2f}% | "
            f"HO_Core={st['mean_ho_core_us']:7.2f}us (reg={st['mean_ho_core_regret_pct']:5.2f}%, "
            f"max={st['max_ho_core_regret_pct']:5.2f}%) | vs_naive={st['speedup_vs_naive']:.2f}x | "
            f"NegFillIn={st['mean_neg_fillin_us']:7.2f}us"
        )
