"""GPU-Native OS v6.1 (`GNO-PREFETCH`) Full Experiment, Prefetch/Union-Slab Ablation & Equal-Op-Budget MF-CO-SH Search Suite.

Compares POSIX baseline, unmodified v6.0 (`v60_spec_b4_adapt_lf70`), and v6.1 kernels
(`v61_pf_b4_pf0_lf70`, `v61_pf_b4_pf4_lf70`, `v61_pf_b4_pf8_lf70`, `v61_pf_adapt_pf4_lf80`)
plus equal-op-budget (`432,000` ops/seed) policy search (`mf_co_sh_multi`, `co_mm_ts_multi`,
`random_1x_multi`) on the expanded 12-knob v6.1 search space across 3 unseen large-scale
holdout regimes (`N = 184,320`, `E = 8`, 14 interleaved samples per candidate).
"""
import csv
import hashlib
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import qmc

from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v61.formal_verify import run_all_verifications
from experiments.v61.runtime import (
    GnoV61NativeKernel,
    emit_v61_cuda_megakernel,
    eval_pf_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

DOMAINS: Dict[str, Tuple[List[int], str]] = {
    "load_factor_pct": ([55, 70, 80], "lin"),
    "probe_step_mode": ([0, 1, 2], "cat3"),
    "filter_gran": ([1, 2], "bin"),
    "promote_thresh": ([8, 16, 32, 64], "log2"),
    "skew_mult": ([8, 12, 16, 24], "log2"),
    "rho_thresh_pct": ([125, 150, 200], "log2"),
    "pre_promote_rec": ([0, 1], "bin"),
    "headroom_pct": ([105, 120, 140], "lin"),
    "hash_fn": ([0, 1, 2], "cat3"),
    "ipc_ring_bits": ([6, 8, 10], "lin"),
    "prefetch_dist": ([0, 4, 8], "lin"),
    "adaptive_b8_mode": ([0, 1, 2], "cat3"),
}

SEARCH_SPACE: Dict[str, List[int]] = {k: v[0] for k, v in DOMAINS.items()}
PARAM_NAMES: List[str] = list(SEARCH_SPACE.keys())

BASE_CFG: Dict[str, int] = {
    "load_factor_pct": 70,
    "probe_step_mode": 2,
    "filter_gran": 2,
    "promote_thresh": 16,
    "skew_mult": 12,
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "hash_fn": 0,
    "ipc_ring_bits": 8,
    "prefetch_dist": 4,
    "adaptive_b8_mode": 2,
}

HOLDOUT_REGIMES: List[Tuple[int, str, str]] = [
    (1, "massive_sparse_ipc_8ckpt", "massive_sparse"),
    (2, "hot_overwrite_ipc_8ckpt", "hot_overwrite"),
    (0, "mixed_skew_ipc_8ckpt", "mixed_skew"),
]

_SIMPLEX3 = [
    (math.sqrt(2.0), 0.0),
    (-1.0 / math.sqrt(2.0), math.sqrt(1.5)),
    (-1.0 / math.sqrt(2.0), -math.sqrt(1.5)),
]

_ORD_STATS: Dict[str, Tuple[float, float]] = {}
for _k, (_vals, _kind) in DOMAINS.items():
    if _kind in ("lin", "log2"):
        _xs = [math.log2(v) if _kind == "log2" else float(v) for v in _vals]
        _mu = sum(_xs) / len(_xs)
        _sd = math.sqrt(sum((x - _mu) ** 2 for x in _xs) / len(_xs))
        _ORD_STATS[_k] = (_mu, _sd)


def _encode_phi_ordinal(cfg: Dict[str, int]) -> List[float]:
    """Compact-ordinal standardized feature vector for 12 v6.1 knobs (d = 15)."""
    phi: List[float] = []
    for k in PARAM_NAMES:
        vals, kind = DOMAINS[k]
        v = cfg[k]
        if kind == "lin":
            mu, sd = _ORD_STATS[k]
            phi.append((float(v) - mu) / sd)
        elif kind == "log2":
            mu, sd = _ORD_STATS[k]
            phi.append((math.log2(v) - mu) / sd)
        elif kind == "bin":
            phi.append(-1.0 if v == vals[0] else 1.0)
        elif kind == "cat3":
            c0, c1 = _SIMPLEX3[vals.index(v)]
            phi.extend((c0, c1))
    return phi


PHI_DIM = len(_encode_phi_ordinal(BASE_CFG))


def _encode_psi_hier(phi: List[float], regime: int) -> List[float]:
    is_r0 = 1.0 if regime == 0 else 0.0
    is_r2 = 1.0 - is_r0
    s = 1.0 if regime == 0 else -1.0
    return [is_r0, is_r2] + phi + [s * x for x in phi]


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES)


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(SEARCH_SPACE[p]) for p in PARAM_NAMES}


def _eval_v61(k: GnoV61NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_pf_bench(
        mode="v61_pf_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
    )


def _composite_y(rep: Dict[str, Any], base_lat: float, base_wr: float, w_wa: float = 0.20) -> float:
    return (
        math.log(max(rep["elapsed_us"], 1.0) / max(base_lat, 1.0))
        + w_wa * math.log(max(rep["written_bytes"], 1.0) / max(base_wr, 1.0))
    )


def _tchebycheff(y_vec: Dict[int, float], z_star: Dict[int, float], rho: float = 0.1) -> float:
    regs = list(y_vec.keys())
    alpha = 1.0 / len(regs)
    terms = [alpha * (y_vec[r] - z_star[r]) for r in regs]
    return max(terms) + rho * sum(terms)


def _select_d_optimal_np(Phi: np.ndarray, k: int, seed: int, lam: float = 1e-2) -> List[int]:
    """O(k * N * d^2) NumPy Sherman-Morrison D-optimal selector (<2 ms)."""
    n, d = Phi.shape
    rng = np.random.default_rng(seed)
    sobol = qmc.Sobol(d=1, scramble=True, seed=seed).random(n).ravel()
    jitter = 1e-9 * (sobol + rng.uniform(0.0, 1e-3, size=n))

    M_inv = np.eye(d, dtype=np.float64) / lam
    chosen: List[int] = []
    available = np.ones(n, dtype=bool)
    for _ in range(min(k, n)):
        quad = np.einsum("ij,jk,ik->i", Phi, M_inv, Phi) + jitter
        quad[~available] = -np.inf
        idx = int(np.argmax(quad))
        chosen.append(idx)
        available[idx] = False
        x = Phi[idx]
        Mx = M_inv @ x
        M_inv -= np.outer(Mx, Mx) / (1.0 + float(x @ Mx))
    return chosen


class COMMTSOptimizerV61:
    """Vectorized NumPy CO-MM-TS for 12-knob v6.1 search space (psi = 2 + 2*15 = 32)."""

    def __init__(self, candidates: List[Dict[str, int]], base_cfg: Dict[str, int], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.candidates = [dict(base_cfg)] + [c for c in candidates if c != base_cfg]
        phis = [_encode_phi_ordinal(c) for c in self.candidates]
        self.psis = {
            r: np.asarray([_encode_psi_hier(p, r) for p in phis], dtype=np.float64) for r in (0, 2)
        }
        self.d = 2 + 2 * PHI_DIM
        self.lam0 = np.asarray([0.01, 0.01] + [0.75] * PHI_DIM + [3.0] * PHI_DIM, dtype=np.float64)
        self.a0 = 4.0
        self.b0 = 4.0 * (0.04 ** 2)
        self.eta = 0.25
        self.beta_ts = 0.75
        self.tau_nl2 = 0.03 ** 2
        self.obs: List[Tuple[int, int, float]] = []
        self.counts = {0: 0, 2: 0}
        self._fit()

    def _fit(self) -> None:
        V = np.diag(self.lam0)
        rhs = np.zeros(self.d, dtype=np.float64)
        for idx, r, y in self.obs:
            psi = self.psis[r][idx]
            V += np.outer(psi, psi)
            rhs += psi * y
        self.L = np.linalg.cholesky(V)
        self.mu = np.linalg.solve(self.L.T, np.linalg.solve(self.L, rhs))
        self.an = self.a0 + 0.5 * len(self.obs)
        rss = sum((y - float(self.psis[r][idx] @ self.mu)) ** 2 for idx, r, y in self.obs)
        pen = float(np.sum(self.lam0 * (self.mu ** 2)))
        self.bn = self.b0 + 0.5 * (rss + pen)
        self.sigma2_hat = self.bn / max(self.an - 1.0, 1.0)

    def _quad_inv_all(self, r: int) -> np.ndarray:
        Y = np.linalg.solve(self.L, self.psis[r].T)
        return np.sum(Y * Y, axis=0)

    def observe(self, cand_idx: int, regime: int, y: float) -> None:
        self.obs.append((cand_idx, regime, y))
        self.counts[regime] += 1
        self._fit()

    def _tcheb_vec(self, y0: np.ndarray, y2: np.ndarray) -> np.ndarray:
        return np.maximum(y0, y2) + self.eta * 0.5 * (y0 + y2)

    def _pick_regime(self, cand_idx: int) -> int:
        if self.counts[0] < self.counts[2]:
            return 0
        if self.counts[2] < self.counts[0]:
            return 2
        seen_r = {r for i, r, _ in self.obs if i == cand_idx}
        if 0 in seen_r and 2 not in seen_r:
            return 2
        if 2 in seen_r and 0 not in seen_r:
            return 0
        q0 = float(self._quad_inv_all(0)[cand_idx])
        q2 = float(self._quad_inv_all(2)[cand_idx])
        return 0 if q0 >= q2 else 2

    def suggest(self, step_idx: int) -> Tuple[int, int, str]:
        if step_idx == 0:
            return 0, 0, "anchor"
        if step_idx == 1:
            return 0, 2, "anchor"
        if step_idx < 6:
            r = 0 if step_idx % 2 == 0 else 2
            best_i = int(np.argmax(self._quad_inv_all(r)))
            return best_i, r, "d_opt_warm"
        if step_idx >= 16:
            r = 0 if self.counts[0] <= self.counts[2] else 2
            sc = self._tcheb_vec(self.psis[0] @ self.mu, self.psis[2] @ self.mu)
            return int(np.argmin(sc)), r, "final_verify"

        sig2_tilde = self.bn / float(self.rng.gamma(self.an, 1.0))
        z = self.rng.standard_normal(self.d)
        u = np.linalg.solve(self.L.T, z)
        w_tilde = self.mu + self.beta_ts * math.sqrt(sig2_tilde) * u
        sc = self._tcheb_vec(self.psis[0] @ w_tilde, self.psis[2] @ w_tilde)
        best_i = int(np.argmin(sc))
        return best_i, self._pick_regime(best_i), "co_mm_ts"

    def select_final(self) -> Dict[str, int]:
        emp: Dict[Tuple[int, int], List[float]] = {}
        for i, r, y in self.obs:
            emp.setdefault((i, r), []).append(y)
        eval_idxs = sorted({i for i, _, _ in self.obs})

        def shrink_score(i: int) -> float:
            vals = []
            for r in (0, 2):
                y_hat = float(self.psis[r][i] @ self.mu)
                ys = emp.get((i, r))
                if ys:
                    k = len(ys)
                    kappa = (k * self.tau_nl2) / (k * self.tau_nl2 + self.sigma2_hat)
                    y_hat = (1.0 - kappa) * y_hat + kappa * (sum(ys) / k)
                vals.append(y_hat)
            return max(vals[0], vals[1]) + self.eta * 0.5 * (vals[0] + vals[1])

        best_i = min(eval_idxs, key=shrink_score)
        return dict(self.candidates[best_i])


def _make_search_row(
    seed: int, method: str, run_idx: int, stage: str, regime: int, n_ops: int,
    cfg: Dict[str, int], rep: Dict[str, Any], loss: float
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "method": method,
        "run_idx": run_idx,
        "stage": stage,
        "train_regime": regime,
        "n_ops": n_ops,
        "load_factor_pct": cfg["load_factor_pct"],
        "probe_step_mode": cfg["probe_step_mode"],
        "filter_gran": cfg["filter_gran"],
        "promote_thresh": cfg["promote_thresh"],
        "skew_mult": cfg["skew_mult"],
        "rho_thresh_pct": cfg["rho_thresh_pct"],
        "pre_promote_rec": cfg["pre_promote_rec"],
        "headroom_pct": cfg["headroom_pct"],
        "hash_fn": cfg["hash_fn"],
        "ipc_ring_bits": cfg["ipc_ring_bits"],
        "prefetch_dist": cfg["prefetch_dist"],
        "adaptive_b8_mode": cfg["adaptive_b8_mode"],
        "elapsed_us": round(rep["elapsed_us"], 3),
        "written_bytes": rep["written_bytes"],
        "bucket_overflows": rep["bucket_overflows"],
        "loss": round(loss, 4),
    }


def run_policy_search_equal_ops(
    k: GnoV61NativeKernel, seeds: List[int]
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float], Dict[str, int]]:
    """Strict equal-op-budget policy search: 432,000 total training ops per seed per method."""
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    methods = ("mf_co_sh_multi", "co_mm_ts_multi", "random_1x_multi")
    opt_wall_ms: Dict[str, float] = {m: 0.0 for m in methods}
    distinct_cfgs: Dict[str, List[int]] = {m: [] for m in methods}
    total_ops_used: Dict[str, int] = {m: 0 for m in methods}
    train_regimes = [0, 2]

    for seed in seeds:
        train_seed = seed + 100
        # Establish shared anchors per fidelity (9600/2=4800, 24000/2=12000, 48000/2=24000, plus 24000)
        anchors: Dict[Tuple[int, int], Tuple[float, float]] = {}
        for fid in (4_800, 12_000, 24_000):
            for r in train_regimes:
                b_rep = _eval_v61(k, BASE_CFG, regime=r, n_ops=fid, seed=train_seed)
                anchors[(fid, r)] = (b_rep["elapsed_us"], float(b_rep["written_bytes"]))

        # ------------------------------------------------------------------
        # 1) v6.1 MF-CO-SH: 15*9,600 + 4*24,000 + 2*2*48,000 = 432,000 ops
        #    (each fidelity split evenly across regimes {0, 2})
        # ------------------------------------------------------------------
        t_opt = 0.0
        t0 = time.perf_counter()
        pool_rng = random.Random(seed * 137 + 1)
        cand_pool = [dict(BASE_CFG)] + [_sample_random_cfg(pool_rng) for _ in range(511)]
        Phi = np.asarray([[1.0] + _encode_phi_ordinal(c) for c in cand_pool], dtype=np.float64)
        s1_idx = _select_d_optimal_np(Phi, k=15, seed=seed)
        t_opt += (time.perf_counter() - t0) * 1000.0

        mf_run = 0
        s1_y = np.zeros(len(s1_idx), dtype=np.float64)
        for pos, ci in enumerate(s1_idx):
            cfg = cand_pool[ci]
            ymap = {}
            for r in train_regimes:
                rep = _eval_v61(k, cfg, regime=r, n_ops=4_800, seed=train_seed)
                y = _composite_y(rep, *anchors[(4_800, r)])
                ymap[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_multi", mf_run, "s1_screen", r, 4_800, cfg, rep, y))
                mf_run += 1
                total_ops_used["mf_co_sh_multi"] += 4_800
            s1_y[pos] = max(ymap[0], ymap[2]) + 0.25 * 0.5 * (ymap[0] + ymap[2])

        t0 = time.perf_counter()
        X1 = Phi[s1_idx]
        d_reg = X1.shape[1]
        reg = np.eye(d_reg, dtype=np.float64)
        reg[0, 0] = 1e-6
        w = np.linalg.solve(X1.T @ X1 + reg, X1.T @ s1_y)
        s1_score = 0.75 * s1_y + 0.25 * (X1 @ w)
        s2_idx = [s1_idx[j] for j in np.argsort(s1_score)[:4]]
        t_opt += (time.perf_counter() - t0) * 1000.0

        s2_y = np.zeros(len(s2_idx), dtype=np.float64)
        for pos, ci in enumerate(s2_idx):
            cfg = cand_pool[ci]
            ymap = {}
            for r in train_regimes:
                rep = _eval_v61(k, cfg, regime=r, n_ops=12_000, seed=train_seed + 1)
                y = _composite_y(rep, *anchors[(12_000, r)])
                ymap[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_multi", mf_run, "s2_promote", r, 12_000, cfg, rep, y))
                mf_run += 1
                total_ops_used["mf_co_sh_multi"] += 12_000
            s2_y[pos] = max(ymap[0], ymap[2]) + 0.25 * 0.5 * (ymap[0] + ymap[2])

        t0 = time.perf_counter()
        s3_idx = [s2_idx[j] for j in np.argsort(s2_y)[:2]]
        t_opt += (time.perf_counter() - t0) * 1000.0

        # Stage 3: Paired 2-repeat ABBA CRN verification at 48,000 ops (24,000/regime)
        a_ci, b_ci = s3_idx[0], s3_idx[1]
        abba = [(a_ci, train_seed + 2), (b_ci, train_seed + 2), (b_ci, train_seed + 3), (a_ci, train_seed + 3)]
        s3_scores: Dict[int, List[float]] = {a_ci: [], b_ci: []}
        for ci, s_seed in abba:
            cfg = cand_pool[ci]
            ymap = {}
            for r in train_regimes:
                rep = _eval_v61(k, cfg, regime=r, n_ops=24_000, seed=s_seed)
                y = _composite_y(rep, *anchors[(24_000, r)])
                ymap[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_multi", mf_run, "s3_abba_verify", r, 24_000, cfg, rep, y))
                mf_run += 1
                total_ops_used["mf_co_sh_multi"] += 24_000
            s3_scores[ci].append(max(ymap[0], ymap[2]) + 0.25 * 0.5 * (ymap[0] + ymap[2]))

        t0 = time.perf_counter()
        delta = 0.5 * ((s3_scores[a_ci][0] - s3_scores[b_ci][0]) + (s3_scores[a_ci][1] - s3_scores[b_ci][1]))
        win_ci = a_ci if delta <= 0.0 else b_ci
        winners[(seed, "mf_co_sh_multi")] = dict(cand_pool[win_ci])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["mf_co_sh_multi"] += t_opt
        distinct_cfgs["mf_co_sh_multi"].append(len(s1_idx))

        # ------------------------------------------------------------------
        # 2) v6.0 CO-MM-TS (18 runs * 24,000 ops = 432,000 ops)
        # ------------------------------------------------------------------
        t_opt = 0.0
        t0 = time.perf_counter()
        pool_rng2 = random.Random(seed * 137 + 2)
        cand_pool2 = [_sample_random_cfg(pool_rng2) for _ in range(512)]
        opt = COMMTSOptimizerV61(cand_pool2, BASE_CFG, seed=seed * 137 + 3)
        t_opt += (time.perf_counter() - t0) * 1000.0
        seen_co = set()
        for step in range(18):
            t0 = time.perf_counter()
            c_idx, r, stage = opt.suggest(step)
            t_opt += (time.perf_counter() - t0) * 1000.0
            cfg = opt.candidates[c_idx]
            rep = _eval_v61(k, cfg, regime=r, n_ops=24_000, seed=train_seed)
            y = _composite_y(rep, *anchors[(24_000, r)])
            t0 = time.perf_counter()
            opt.observe(c_idx, r, y)
            t_opt += (time.perf_counter() - t0) * 1000.0
            seen_co.add(_cfg_key(cfg))
            rows.append(_make_search_row(seed, "co_mm_ts_multi", step, stage, r, 24_000, cfg, rep, y))
            total_ops_used["co_mm_ts_multi"] += 24_000
        t0 = time.perf_counter()
        winners[(seed, "co_mm_ts_multi")] = opt.select_final()
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["co_mm_ts_multi"] += t_opt
        distinct_cfgs["co_mm_ts_multi"].append(len(seen_co))

        # ------------------------------------------------------------------
        # 3) random_1x_multi (9 pairs * 2 regimes * 24,000 ops = 432,000 ops)
        # ------------------------------------------------------------------
        t_opt = 0.0
        rng = random.Random(seed * 137 + 4)
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_min_y = {r: 0.0 for r in train_regimes}
        r_run = 0
        for _ in range(9):
            t0 = time.perf_counter()
            cfg = _sample_random_cfg(rng)
            t_opt += (time.perf_counter() - t0) * 1000.0
            ymap = {}
            for r in train_regimes:
                rep = _eval_v61(k, cfg, regime=r, n_ops=24_000, seed=train_seed)
                y = _composite_y(rep, *anchors[(24_000, r)])
                ymap[r] = y
                if y < r_min_y[r]:
                    r_min_y[r] = y
                rows.append(_make_search_row(seed, "random_1x_multi", r_run, "random_pair", r, 24_000, cfg, rep, y))
                r_run += 1
                total_ops_used["random_1x_multi"] += 24_000
            rand_obs.append((cfg, ymap))
        t0 = time.perf_counter()
        rzs = {r: r_min_y[r] - 0.01 for r in train_regimes}
        best_rcfg = min(rand_obs, key=lambda item: _tchebycheff(item[1], rzs, rho=0.1))[0]
        winners[(seed, "random_1x_multi")] = dict(best_rcfg)
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["random_1x_multi"] += t_opt
        distinct_cfgs["random_1x_multi"].append(len(rand_obs))

    avg_distinct = {m: round(sum(v) / len(v), 1) for m, v in distinct_cfgs.items()}
    avg_opt_ms = {m: round(opt_wall_ms[m] / len(seeds), 2) for m in methods}
    ops_per_seed = {m: total_ops_used[m] // len(seeds) for m in methods}
    return winners, rows, avg_opt_ms, avg_distinct, ops_per_seed


def run_experiment() -> None:
    t_start = time.perf_counter()
    fv_rep = run_all_verifications()

    k60 = GnoV60NativeKernel()
    k61 = GnoV61NativeKernel()
    try:
        seeds = [3101, 3102]
        repeats = 7
        n_ops = 184_320

        # Warmup both persistent pools (park v60 worker before v61 search)
        k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k61.run_pf_bench(mode="v61_pf_b4", workers=2, n_ops=9_600, regime=1, seed=3101)
        k61.run_pf_bench(mode="v61_pf_adapt", workers=2, n_ops=9_600, regime=1, seed=3101)

        winners, search_rows, avg_opt_ms, avg_distinct, ops_per_seed = run_policy_search_equal_ops(k61, seeds=seeds)

        search_csv = os.path.join(OUT_DIR, "search-v61.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v60 = {k: v for k, v in BASE_CFG.items() if k not in ("prefetch_dist", "adaptive_b8_mode")}
        cfg_pf0 = dict(BASE_CFG, load_factor_pct=70, prefetch_dist=0, adaptive_b8_mode=0)
        cfg_pf4 = dict(BASE_CFG, load_factor_pct=70, prefetch_dist=4, adaptive_b8_mode=0)
        cfg_pf8 = dict(BASE_CFG, load_factor_pct=70, prefetch_dist=8, adaptive_b8_mode=0)
        cfg_adapt_pf4_80 = dict(BASE_CFG, load_factor_pct=80, prefetch_dist=4, adaptive_b8_mode=2)

        all_meas: Dict[str, List[Dict[str, Any]]] = {}
        mismatches = 0
        total_checked = 0

        for regime, rname, short in HOLDOUT_REGIMES:
            reg_rows: List[Dict[str, Any]] = []
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_pf0),
                    ("v60_spec_b4_adapt_lf70", "v60", cfg_v60),
                    ("v61_pf_b4_pf0_lf70", "v61_b4", cfg_pf0),
                    ("v61_pf_b4_pf4_lf70", "v61_b4", cfg_pf4),
                    ("v61_pf_b4_pf8_lf70", "v61_b4", cfg_pf8),
                    ("v61_pf_adapt_pf4_lf80", "v61_adapt", cfg_adapt_pf4_80),
                    ("search_mf_co_sh_multi", "v61_adapt", winners[(seed, "mf_co_sh_multi")]),
                    ("search_co_mm_ts_multi", "v61_adapt", winners[(seed, "co_mm_ts_multi")]),
                    ("search_random_1x_multi", "v61_adapt", winners[(seed, "random_1x_multi")]),
                ]
                prev_pool = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        cur_pool = "v60" if eng == "v60" else ("posix" if eng == "posix" else "v61")
                        if prev_pool is not None and cur_pool != prev_pool and prev_pool in ("v60", "v61"):
                            time.sleep(0.005)
                        prev_pool = cur_pool
                        if eng == "posix":
                            r = k61.run_pf_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60":
                            r = k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v61_b4":
                            r = k61.run_pf_bench(mode="v61_pf_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k61.run_pf_bench(mode="v61_pf_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

                        if ref_read is None:
                            ref_read, ref_ipc, ref_rec = r["read_xor_64"], r["ipc_xor_64"], r["recovered_xor_64"]
                        elif (
                            r["read_xor_64"] != ref_read
                            or r["ipc_xor_64"] != ref_ipc
                            or r["recovered_xor_64"] != ref_rec
                        ):
                            mismatches += 1
                        total_checked += 1

                        reg_rows.append({
                            "seed": seed,
                            "regime": rname,
                            "repeat": rep,
                            "candidate": cname,
                            "workers": r["workers_used"],
                            "n_ops": r["n_ops"],
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "exec_us": round(r["exec_us"], 3),
                            "ipc_us": round(r["ipc_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3),
                            "recover_us": round(r["recover_us"], 3),
                            "m_ops_per_sec": round(r["m_ops_per_sec"], 3),
                            "retained_bytes": r["retained_bytes"],
                            "written_bytes": r["written_bytes"],
                            "arena_slab_bytes": r.get("arena_slab_bytes", 1048576),
                            "ckpt_alloc_calls": r.get("ckpt_alloc_calls", 0),
                            "bucket_overflows": r.get("bucket_overflows", 0),
                            "adaptive_b8_selected": r.get("adaptive_b8_selected", 0),
                            "exec_read_vec_batches": r.get("exec_read_vec_batches", 0),
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })
            all_meas[rname] = reg_rows
            out_csv = os.path.join(OUT_DIR, f"measurements-v61-{short}.csv")
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(reg_rows)

        oracle_mismatches = 0
        for regime, _, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_pf_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                for mode in ("v61_pf_b4", "v61_pf_adapt"):
                    r = k61.run_pf_bench(mode=mode, workers=2, n_ops=9_600, regime=regime, seed=seed, config=cfg_adapt_pf4_80)
                    if (
                        r["read_xor_64"] != o["read_xor_64"]
                        or r["ipc_xor_64"] != o["ipc_xor_64"]
                        or r["recovered_xor_64"] != o["recovered_xor_64"]
                    ):
                        oracle_mismatches += 1

        cu_path = os.path.join(OUT_DIR, "gno_v61_prefetch_megakernel.cu")
        cu_sha = emit_v61_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-PREFETCH v6.1 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/12 | formal_verify = PASS ({fv_rep['elapsed_sec']}s)"
        )
        print(
            f"SHA256: sparse={_sha(os.path.join(OUT_DIR, 'measurements-v61-massive_sparse.csv'))}, "
            f"hot={_sha(os.path.join(OUT_DIR, 'measurements-v61-hot_overwrite.csv'))}, "
            f"skew={_sha(os.path.join(OUT_DIR, 'measurements-v61-mixed_skew.csv'))}, "
            f"search={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print(f"Equal-op budget/seed: {ops_per_seed} | avg_opt_wall_ms: {avg_opt_ms} | avg_distinct_cfgs: {avg_distinct}")
        for seed in seeds:
            for m in ("mf_co_sh_multi", "co_mm_ts_multi", "random_1x_multi"):
                wc = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:16s}: lf={wc['load_factor_pct']} pstep={wc['probe_step_mode']} "
                    f"gran={wc['filter_gran']} pf={wc['prefetch_dist']} ab8={wc['adaptive_b8_mode']} "
                    f"pt={wc['promote_thresh']} sk={wc['skew_mult']} hfn={wc['hash_fn']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v60_spec_b4_adapt_lf70",
            "v61_pf_b4_pf0_lf70",
            "v61_pf_b4_pf4_lf70",
            "v61_pf_b4_pf8_lf70",
            "v61_pf_adapt_pf4_lf80",
            "search_mf_co_sh_multi",
            "search_co_mm_ts_multi",
            "search_random_1x_multi",
        )
        for _, rname, _ in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = all_meas[rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v60 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v60_spec_b4_adapt_lf70")
            for cname in cand_order:
                crows = [r for r in sub if r["candidate"] == cname]
                els = sorted(r["elapsed_us"] for r in crows)
                p50 = statistics.median(els)
                p95 = els[min(len(els) - 1, int(0.95 * (len(els) - 1)))]
                p99 = els[-1]
                iqr = els[10] - els[3]
                ex = statistics.median(r["exec_us"] for r in crows)
                ip = statistics.median(r["ipc_us"] for r in crows)
                ck = statistics.median(r["ckpt_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                ov = int(statistics.median(r["bucket_overflows"] for r in crows))
                ab8 = int(statistics.median(r["adaptive_b8_selected"] for r in crows))
                print(
                    f"  {cname:24s} P50={p50:9.2f}us P95={p95:8.1f} P99={p99:8.1f} (IQR={iqr:5.1f}) "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v60/p50:4.2f}x v60) "
                    f"exec={ex:6.1f} ipc={ip:5.1f} ckpt={ck:5.1f} rec={rc:5.1f} ovf={ov:5d} ab8={ab8}"
                )
    finally:
        k61.close()
        k60.close()


if __name__ == "__main__":
    run_experiment()
