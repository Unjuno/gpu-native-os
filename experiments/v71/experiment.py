"""GPU-Native OS v7.1 (`GNO-HIER-SPARSE-BO`)
Hierarchical Equivalent Matrix/CSR/Delta-CSC State-Transition Engine &
Equal-Budget 4-Optimizer Tournament (Random vs Evolutionary EA vs GP-EI BO vs Reg-UCB Hybrid).
"""
import csv
import ctypes
import hashlib
import math
import os
import random
import subprocess
import sys
from typing import Any, Dict, List, Sequence, Tuple

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v71_kernel.c")
SO_PATH = os.path.join(DIR, "libgno_v71_kernel.so")

MODE_DENSE = 0
MODE_CSR = 1
MODE_DELTA_CSC = 2
MODE_ADAPTIVE = 3

MASK64 = (1 << 64) - 1


class GnoV71Metrics(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("checksum", ctypes.c_uint64),
        ("total_macs", ctypes.c_uint64),
        ("dense_ticks", ctypes.c_uint64),
        ("csr_ticks", ctypes.c_uint64),
        ("delta_ticks", ctypes.c_uint64),
        ("mem_dense_bytes", ctypes.c_uint64),
        ("mem_csr_bytes", ctypes.c_uint64),
        ("mem_csc_bytes", ctypes.c_uint64),
        ("avx512_active", ctypes.c_int32),
    ]


_LIB_CACHE = None


def load_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    need_build = (not os.path.exists(SO_PATH)) or (
        os.path.getmtime(C_SRC) > os.path.getmtime(SO_PATH)
    )
    if need_build:
        cmd = ["gcc", "-O3", "-march=native", "-shared", "-fPIC", C_SRC, "-o", SO_PATH]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            cmd = ["gcc", "-O3", "-shared", "-fPIC", C_SRC, "-o", SO_PATH]
            subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v71_create.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.gno_v71_create.restype = ctypes.c_void_p
    lib.gno_v71_destroy.argtypes = [ctypes.c_void_p]
    lib.gno_v71_destroy.restype = None
    lib.gno_v71_run_trace.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(GnoV71Metrics),
    ]
    lib.gno_v71_run_trace.restype = None
    _LIB_CACHE = lib
    return lib


def fnv1a64(arr: Sequence[int]) -> int:
    h = 14695981039346656037
    for v in arr:
        h = ((h ^ (v & MASK64)) * 1099511628211) & MASK64
    return h


def generate_sparse_matrix(n: int, density: float, seed: int) -> Tuple[List[int], List[int], List[int]]:
    """Generate deterministic CSR matrix with exact 64-bit unsigned integer weights."""
    rng = random.Random(seed)
    row_ptr = [0]
    col_idx: List[int] = []
    vals: List[int] = []
    k_per_row = max(1, min(n, int(round(n * density))))
    for r in range(n):
        cols = sorted(rng.sample(range(n), k_per_row))
        for c in cols:
            col_idx.append(c)
            v = rng.getrandbits(64) | 1
            vals.append(v)
        row_ptr.append(len(col_idx))
    return row_ptr, col_idx, vals


def generate_trace(
    n: int,
    delta_schedule: Sequence[float],
    seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Generate deterministic sparse impulse trace (tick_offsets, dirty_idx, dirty_delta)."""
    rng = random.Random(seed)
    offsets = [0]
    d_idx: List[int] = []
    d_val: List[int] = []
    for delta in delta_schedule:
        k = max(1, min(n, int(round(n * delta))))
        cols = rng.sample(range(n), k)
        for c in cols:
            d_idx.append(c)
            d_val.append(rng.getrandbits(64) | 1)
        offsets.append(len(d_idx))
    return offsets, d_idx, d_val


def python_oracle_trace(
    n: int,
    row_ptr: Sequence[int],
    col_idx: Sequence[int],
    vals: Sequence[int],
    offsets: Sequence[int],
    dirty_idx: Sequence[int],
    dirty_delta: Sequence[int],
) -> Tuple[List[int], int]:
    """Independent pure-Python exact mod-2^64 scalar oracle."""
    x = [0] * n
    n_ticks = len(offsets) - 1
    for t in range(n_ticks):
        for p in range(offsets[t], offsets[t + 1]):
            c = dirty_idx[p]
            x[c] = (x[c] + dirty_delta[p]) & MASK64
    y = [0] * n
    for r in range(n):
        acc = 0
        for p in range(row_ptr[r], row_ptr[r + 1]):
            acc = (acc + vals[p] * x[col_idx[p]]) & MASK64
        y[r] = acc
    return y, fnv1a64(y)


class HierWorkload:
    """Pre-marshaled C workload handle for zero-overhead repeated benchmarking."""

    def __init__(self, n: int, density: float, delta_schedule: Sequence[float], mat_seed: int, trace_seed: int):
        self.lib = load_lib()
        self.n = n
        self.density = density
        self.row_ptr, self.col_idx, self.vals = generate_sparse_matrix(n, density, mat_seed)
        self.offsets, self.d_idx, self.d_val = generate_trace(n, delta_schedule, trace_seed)
        self.nnz = len(self.vals)
        self.n_ticks = len(delta_schedule)

        c_rp = (ctypes.c_int32 * len(self.row_ptr))(*self.row_ptr)
        c_ci = (ctypes.c_int32 * max(1, self.nnz))(*self.col_idx)
        c_va = (ctypes.c_uint64 * max(1, self.nnz))(*self.vals)
        self.ctx = self.lib.gno_v71_create(n, self.nnz, c_rp, c_ci, c_va)

        self._c_off = (ctypes.c_int32 * len(self.offsets))(*self.offsets)
        self._c_di = (ctypes.c_int32 * max(1, len(self.d_idx)))(*self.d_idx)
        self._c_dv = (ctypes.c_uint64 * max(1, len(self.d_val)))(*self.d_val)
        self._c_out_y = (ctypes.c_uint64 * n)()

    def run(
        self,
        mode: int,
        theta_delta: float = 0.05,
        theta_density: float = 0.15,
        unroll_factor: int = 2,
        prefetch_dist: int = 8,
    ) -> GnoV71Metrics:
        m = GnoV71Metrics()
        self.lib.gno_v71_run_trace(
            self.ctx,
            mode,
            self.n_ticks,
            self._c_off,
            self._c_di,
            self._c_dv,
            theta_delta,
            theta_density,
            unroll_factor,
            prefetch_dist,
            self._c_out_y,
            ctypes.byref(m),
        )
        return m

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.gno_v71_destroy(self.ctx)
            self.ctx = None


def percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _cholesky(a: List[List[float]]) -> List[List[float]]:
    n = len(a)
    l = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(l[i][k] * l[j][k] for k in range(j))
            if i == j:
                l[i][j] = math.sqrt(max(1e-12, a[i][i] - s))
            else:
                l[i][j] = (a[i][j] - s) / l[j][j]
    return l


def _solve_cholesky(l: List[List[float]], b: List[float]) -> List[float]:
    n = len(l)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(l[i][k] * y[k] for k in range(i))) / l[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(l[k][i] * x[k] for k in range(i + 1, n))) / l[i][i]
    return x


def _rbf(x1: Sequence[float], x2: Sequence[float], length_scale: float = 0.45) -> float:
    d2 = sum((a - b) ** 2 for a, b in zip(x1, x2))
    return math.exp(-0.5 * d2 / (length_scale * length_scale))


def gp_predict(
    x_obs: List[List[float]],
    y_obs: List[float],
    x_cand: List[List[float]],
    noise: float = 1e-3,
) -> Tuple[List[float], List[float]]:
    """Exact GP posterior mean and std for minimization (standardized y)."""
    n = len(y_obs)
    mean_y = sum(y_obs) / n
    std_y = math.sqrt(sum((v - mean_y) ** 2 for v in y_obs) / max(1, n)) + 1e-9
    yn = [(v - mean_y) / std_y for v in y_obs]

    k_mat = [[_rbf(x_obs[i], x_obs[j]) + (noise if i == j else 0.0) for j in range(n)] for i in range(n)]
    l = _cholesky(k_mat)
    alpha = _solve_cholesky(l, yn)

    means: List[float] = []
    stds: List[float] = []
    for xc in x_cand:
        k_star = [_rbf(xo, xc) for xo in x_obs]
        mu = sum(ks * al for ks, al in zip(k_star, alpha))
        v = [0.0] * n
        for i in range(n):
            v[i] = (k_star[i] - sum(l[i][j] * v[j] for j in range(i))) / l[i][i]
        var = max(1e-9, 1.0 - sum(vi * vi for vi in v))
        means.append(mu * std_y + mean_y)
        stds.append(math.sqrt(var) * std_y)
    return means, stds


THETA_DELTAS = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.60]
THETA_DENSITIES = [0.02, 0.05, 0.10, 0.20, 0.35, 0.60]
UNROLLS = [1, 2, 4]
PREFETCHES = [0, 8, 16]


def build_search_space() -> Tuple[List[Tuple[float, float, int, int]], List[List[float]]]:
    cfgs: List[Tuple[float, float, int, int]] = []
    feats: List[List[float]] = []
    for i, td in enumerate(THETA_DELTAS):
        for j, tr in enumerate(THETA_DENSITIES):
            for k, uf in enumerate(UNROLLS):
                for m, pf in enumerate(PREFETCHES):
                    cfgs.append((td, tr, uf, pf))
                    feats.append([
                        i / (len(THETA_DELTAS) - 1),
                        j / (len(THETA_DENSITIES) - 1),
                        k / (len(UNROLLS) - 1),
                        m / (len(PREFETCHES) - 1),
                    ])
    return cfgs, feats


def run_equal_budget_tournament(
    train_workloads: List[HierWorkload],
    budget: int = 24,
    seed: int = 7100,
) -> Dict[str, Dict[str, Any]]:
    """Compare 4 optimizers under identical evaluation budget B on the calibration suite."""
    cfgs, feats = build_search_space()
    n_space = len(cfgs)

    def eval_cfg(idx: int) -> float:
        td, tr, uf, pf = cfgs[idx]
        totals = []
        for _ in range(3):
            tot = 0.0
            for wl in train_workloads:
                tot += wl.run(MODE_ADAPTIVE, td, tr, uf, pf).elapsed_us
            totals.append(tot)
        return percentile(totals, 0.5)

    results: Dict[str, Dict[str, Any]] = {}

    # 1. Random Search (B evals)
    rng = random.Random(seed + 1)
    chosen_idxs = rng.sample(range(n_space), budget)
    best_i, best_v = chosen_idxs[0], float("inf")
    for idx in chosen_idxs:
        val = eval_cfg(idx)
        if val < best_v:
            best_i, best_v = idx, val
    results["random_search"] = {"best_idx": best_i, "best_cfg": cfgs[best_i], "train_us": best_v, "evals": budget}

    # 2. Evolutionary Algorithm (mu=4, lambda=4, elitism + coordinate mutation, B evals)
    rng = random.Random(seed + 2)
    pop_idxs = rng.sample(range(n_space), 6)
    seen = set(pop_idxs)
    scored = [(eval_cfg(i), i) for i in pop_idxs]
    evals = len(scored)
    while evals < budget:
        scored.sort(key=lambda x: x[0])
        elites = [idx for _, idx in scored[:4]]
        p1, p2 = rng.sample(elites, 2)
        c1, c2 = cfgs[p1], cfgs[p2]
        child = [
            c1[0] if rng.random() < 0.5 else c2[0],
            c1[1] if rng.random() < 0.5 else c2[1],
            c1[2] if rng.random() < 0.5 else c2[2],
            c1[3] if rng.random() < 0.5 else c2[3],
        ]
        mut_dim = rng.randrange(4)
        domains = [THETA_DELTAS, THETA_DENSITIES, UNROLLS, PREFETCHES]
        child[mut_dim] = rng.choice(domains[mut_dim])
        cand_idx = cfgs.index(tuple(child))  # type: ignore[arg-type]
        if cand_idx in seen:
            avail = [i for i in range(n_space) if i not in seen]
            cand_idx = rng.choice(avail)
        seen.add(cand_idx)
        scored.append((eval_cfg(cand_idx), cand_idx))
        evals += 1
    scored.sort(key=lambda x: x[0])
    results["evolutionary_ea"] = {
        "best_idx": scored[0][1], "best_cfg": cfgs[scored[0][1]], "train_us": scored[0][0], "evals": evals
    }

    # 3. Bayesian Optimization (GP + Expected Improvement, B evals)
    rng = random.Random(seed + 3)
    init_idxs = rng.sample(range(n_space), 6)
    obs_idxs = list(init_idxs)
    obs_y = [eval_cfg(i) for i in obs_idxs]
    while len(obs_idxs) < budget:
        obs_set = set(obs_idxs)
        cand_idxs = [i for i in range(n_space) if i not in obs_set]
        means, stds = gp_predict([feats[i] for i in obs_idxs], obs_y, [feats[i] for i in cand_idxs])
        y_best = min(obs_y)
        best_ei = -1.0
        next_idx = cand_idxs[0]
        for ci, mu, sd in zip(cand_idxs, means, stds):
            if sd < 1e-9:
                ei = 0.0
            else:
                z = (y_best - mu) / sd
                ei = (y_best - mu) * _norm_cdf(z) + sd * _norm_pdf(z)
            if ei > best_ei:
                best_ei = ei
                next_idx = ci
        obs_idxs.append(next_idx)
        obs_y.append(eval_cfg(next_idx))
    bi = min(range(len(obs_y)), key=lambda k: obs_y[k])
    results["bayesian_gp_ei"] = {
        "best_idx": obs_idxs[bi], "best_cfg": cfgs[obs_idxs[bi]], "train_us": obs_y[bi], "evals": len(obs_idxs)
    }

    # 4. Regularized GP-UCB + Complexity Penalty + Local Polish (B evals)
    rng = random.Random(seed + 4)
    init_idxs = rng.sample(range(n_space), 6)
    obs_idxs = list(init_idxs)
    obs_y = [eval_cfg(i) for i in obs_idxs]
    while len(obs_idxs) < budget:
        obs_set = set(obs_idxs)
        cand_idxs = [i for i in range(n_space) if i not in obs_set]
        means, stds = gp_predict([feats[i] for i in obs_idxs], obs_y, [feats[i] for i in cand_idxs])
        beta = 0.25 if len(obs_idxs) >= budget - 4 else 1.5
        best_score = float("inf")
        next_idx = cand_idxs[0]
        for ci, mu, sd in zip(cand_idxs, means, stds):
            f = feats[ci]
            reg = 0.02 * ((f[0] - 0.5) ** 2 + (f[1] - 0.5) ** 2) * abs(mu)
            lcb = mu - beta * sd + reg
            if lcb < best_score:
                best_score = lcb
                next_idx = ci
        obs_idxs.append(next_idx)
        obs_y.append(eval_cfg(next_idx))
    bi = min(range(len(obs_y)), key=lambda k: obs_y[k])
    results["reg_ucb_hybrid"] = {
        "best_idx": obs_idxs[bi], "best_cfg": cfgs[obs_idxs[bi]], "train_us": obs_y[bi], "evals": len(obs_idxs)
    }
    return results


def run_experiment() -> Dict[str, Any]:
    n = 512
    repeats = 7

    regimes = [
        ("sparse_idle", 0.02, [0.01] * 64, 7111, 7121),
        ("sparse_burst", 0.02, [0.50] * 64, 7112, 7122),
        ("dense_burst", 0.40, [0.50] * 64, 7113, 7123),
    ]
    crossover_rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    avx512_flag = 0

    for name, rho, sched, mseed, tseed in regimes:
        wl = HierWorkload(n, rho, sched, mseed, tseed)
        _, oracle_ck = python_oracle_trace(
            n, wl.row_ptr, wl.col_idx, wl.vals, wl.offsets, wl.d_idx, wl.d_val
        )
        for mode_name, mode_id in [
            ("dense_gemv", MODE_DENSE),
            ("sparse_csr", MODE_CSR),
            ("delta_csc", MODE_DELTA_CSC),
        ]:
            m0 = wl.run(mode_id, unroll_factor=2, prefetch_dist=8)
            avx512_flag = m0.avx512_active
            if m0.checksum != oracle_ck:
                oracle_mismatches += 1
            times = [wl.run(mode_id, unroll_factor=2, prefetch_dist=8).elapsed_us for _ in range(repeats)]
            crossover_rows.append({
                "regime": name,
                "density": rho,
                "delta": sched[0],
                "mode": mode_name,
                "p50_us": round(percentile(times, 0.50), 2),
                "p95_us": round(percentile(times, 0.95), 2),
                "p99_us": round(percentile(times, 0.99), 2),
                "total_macs": m0.total_macs,
                "checksum_match": int(m0.checksum == oracle_ck),
            })
        wl.close()

    train_sched = [0.01] * 24 + [0.08] * 12 + [0.55] * 12
    train_wls = [
        HierWorkload(n, 0.03, train_sched, 7201, 7211),
        HierWorkload(n, 0.35, train_sched, 7202, 7212),
    ]
    tournament = run_equal_budget_tournament(train_wls, budget=24, seed=7100)
    for wl in train_wls:
        wl.close()

    holdout_sched = [0.006] * 32 + [0.04] * 16 + [0.60] * 16
    holdout_wls = [
        HierWorkload(n, 0.015, holdout_sched, 7301, 7311),
        HierWorkload(n, 0.45, holdout_sched, 7302, 7312),
    ]
    holdout_oracle_cks = [
        python_oracle_trace(n, w.row_ptr, w.col_idx, w.vals, w.offsets, w.d_idx, w.d_val)[1]
        for w in holdout_wls
    ]

    eval_entries: List[Tuple[str, int, Tuple[float, float, int, int], float]] = [
        ("fixed_dense_gemv", MODE_DENSE, (0.0, 0.0, 2, 0), 0.0),
        ("fixed_sparse_csr", MODE_CSR, (0.0, 1.0, 2, 8), 0.0),
        ("fixed_delta_csc", MODE_DELTA_CSC, (1.0, 1.0, 2, 8), 0.0),
    ]
    for opt_name, info in tournament.items():
        eval_entries.append((opt_name, MODE_ADAPTIVE, info["best_cfg"], info["train_us"]))

    tournament_rows: List[Dict[str, Any]] = []
    for label, mode_id, cfg, train_us in eval_entries:
        td, tr, uf, pf = cfg
        tot_macs = 0
        d_ticks = c_ticks = l_ticks = 0
        for wl, ock in zip(holdout_wls, holdout_oracle_cks):
            m = wl.run(mode_id, td, tr, uf, pf)
            if m.checksum != ock:
                oracle_mismatches += 1
            tot_macs += m.total_macs
            d_ticks += m.dense_ticks
            c_ticks += m.csr_ticks
            l_ticks += m.delta_ticks

        rep_times = []
        for _ in range(repeats):
            t_sum = sum(wl.run(mode_id, td, tr, uf, pf).elapsed_us for wl in holdout_wls)
            rep_times.append(t_sum)

        tournament_rows.append({
            "policy": label,
            "theta_delta": td,
            "theta_density": tr,
            "unroll": uf,
            "prefetch": pf,
            "train_us": round(train_us, 2),
            "holdout_p50_us": round(percentile(rep_times, 0.50), 2),
            "holdout_p95_us": round(percentile(rep_times, 0.95), 2),
            "holdout_p99_us": round(percentile(rep_times, 0.99), 2),
            "holdout_macs": tot_macs,
            "dense_ticks": d_ticks,
            "csr_ticks": c_ticks,
            "delta_ticks": l_ticks,
        })

    for wl in holdout_wls:
        wl.close()

    best_holdout = min(r["holdout_p50_us"] for r in tournament_rows)
    for r in tournament_rows:
        r["regret_pct"] = round(100.0 * (r["holdout_p50_us"] - best_holdout) / best_holdout, 2)

    cross_csv = os.path.join(DIR, "crossover-v71.csv")
    with open(cross_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(crossover_rows[0].keys()))
        w.writeheader()
        w.writerows(crossover_rows)

    tourn_csv = os.path.join(DIR, "tournament-v71.csv")
    with open(tourn_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tournament_rows[0].keys()))
        w.writeheader()
        w.writerows(tournament_rows)

    def _sha12(p: str) -> str:
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]

    print(
        f"GNO-HIER-SPARSE-BO v7.1 Summary | physical_gpu_ready=false | avx512={avx512_flag} | "
        f"oracle_mismatches={oracle_mismatches} | crossover-v71.csv={_sha12(cross_csv)} | "
        f"tournament-v71.csv={_sha12(tourn_csv)}"
    )
    print("  --- 3-Regime Crossover (N=512, 64 ticks, median of 7) ---")
    for r in crossover_rows:
        print(
            f"  {r['regime']:13s} {r['mode']:11s} | P50={r['p50_us']:8.2f}us P99={r['p99_us']:8.2f}us "
            f"| MACs={r['total_macs']:10d} | eq={r['checksum_match']}"
        )
    print("  --- Equal-Budget (B=24) 4-Optimizer Tournament -> Unseen Holdout ---")
    for r in tournament_rows:
        print(
            f"  {r['policy']:18s} cfg=({r['theta_delta']:.3f},{r['theta_density']:.2f},u={r['unroll']},pf={r['prefetch']:2d}) "
            f"| holdout P50={r['holdout_p50_us']:8.2f}us P99={r['holdout_p99_us']:8.2f}us "
            f"| MACs={r['holdout_macs']:10d} | ticks(D/C/L)={r['dense_ticks']}/{r['csr_ticks']}/{r['delta_ticks']} "
            f"| regret={r['regret_pct']:5.2f}%"
        )

    return {
        "oracle_mismatches": oracle_mismatches,
        "crossover": crossover_rows,
        "tournament": tournament_rows,
    }


if __name__ == "__main__":
    run_experiment()
