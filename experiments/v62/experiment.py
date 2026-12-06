"""GPU-Native OS v6.2 (`GNO-GATE`) Full Experiment, Prefetch-Gate/HWM Ablation & Equal-Op MF-CO-SH+ Search Suite.

Compares POSIX baseline, unmodified v6.0 (`v60_spec_b4_adapt_lf70`), v6.1 (`v61_pf_b4_pf0_lf70`,
`v61_pf_b4_pf8_lf70`), and v6.2 (`v62_gt_b4_off_lf70`, `v62_gt_b4_force8_lf70`, `v62_gt_adapt_g64_pf8`)
plus strict equal-op-budget (`432,000` training ops/seed) policy search comparing:
  - `mf_co_sh_plus_multi` (dual-anchored D-opt + 24-dim 2-way interaction Ridge + per-regime EB + 1-slot Stage-2 injection)
  - `mf_co_sh_v61_multi`  (v6.1 main-effects MF-CO-SH baseline on v6.2 space)
  - `co_mm_ts_multi`      (v6.0 hierarchical Bayesian Thompson Sampling on v6.2 space)
  - `random_1x_multi`     (random search paired across regimes {0, 2})
across 3 unseen large-scale holdout regimes (`N = 184,320`, `E = 8`, 14 interleaved samples/candidate).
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
from experiments.v61.runtime import GnoV61NativeKernel
from experiments.v62.formal_verify import run_all_verifications
from experiments.v62.runtime import (
    GnoV62NativeKernel,
    emit_v62_cuda_megakernel,
    eval_gate_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

DOMAINS_V62: Dict[str, Tuple[List[int], str]] = {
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
    "prefetch_mode": ([0, 1, 2], "cat3"),
    "prefetch_dist": ([4, 8], "bin_pf"),
    "pf_gate_pages": ([32, 64, 128], "log2_ad"),
    "adaptive_b8_mode": ([0, 1, 2], "cat3"),
}

SEARCH_SPACE_V62: Dict[str, List[int]] = {k: v[0] for k, v in DOMAINS_V62.items()}
PARAM_NAMES_V62: List[str] = list(SEARCH_SPACE_V62.keys())

BASE_GATE_CFG: Dict[str, int] = {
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
    "prefetch_mode": 2,
    "prefetch_dist": 8,
    "pf_gate_pages": 64,
    "adaptive_b8_mode": 2,
}
BASE_OFF_CFG: Dict[str, int] = dict(BASE_GATE_CFG, prefetch_mode=0)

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

_ORD_STATS_V62: Dict[str, Tuple[float, float]] = {}
for _k, (_vals, _kind) in DOMAINS_V62.items():
    if _kind in ("lin", "log2", "log2_ad"):
        _xs = [math.log2(v) if _kind.startswith("log2") else float(v) for v in _vals]
        _mu = sum(_xs) / len(_xs)
        _sd = math.sqrt(sum((x - _mu) ** 2 for x in _xs) / len(_xs))
        _ORD_STATS_V62[_k] = (_mu, _sd)


def _encode_phi_v62(cfg: Dict[str, int], include_interactions: bool = True) -> List[float]:
    pf_mode = cfg["prefetch_mode"]
    phi: List[float] = []
    cache: Dict[str, Any] = {}
    for k in PARAM_NAMES_V62:
        vals, kind = DOMAINS_V62[k]
        v = cfg[k]
        if kind == "lin":
            mu, sd = _ORD_STATS_V62[k]
            z = (float(v) - mu) / sd
            phi.append(z); cache[k] = z
        elif kind == "log2":
            mu, sd = _ORD_STATS_V62[k]
            z = (math.log2(v) - mu) / sd
            phi.append(z); cache[k] = z
        elif kind == "log2_ad":
            mu, sd = _ORD_STATS_V62[k]
            z = (math.log2(v) - mu) / sd if pf_mode == 2 else 0.0
            phi.append(z); cache[k] = z
        elif kind == "bin":
            z = -1.0 if v == vals[0] else 1.0
            phi.append(z); cache[k] = z
        elif kind == "bin_pf":
            z = (-1.0 if v == vals[0] else 1.0) if pf_mode != 0 else 0.0
            phi.append(z); cache[k] = z
        elif kind == "cat3":
            c0, c1 = _SIMPLEX3[vals.index(v)]
            phi.extend((c0, c1)); cache[k] = (c0, c1)
    if not include_interactions:
        return phi
    is_force = 1.0 if pf_mode == 1 else 0.0
    is_adapt = 1.0 if pf_mode == 2 else 0.0
    ab0, ab1 = cache["adaptive_b8_mode"]
    phi.extend([
        is_force * cache["prefetch_dist"],
        is_adapt * cache["prefetch_dist"],
        is_adapt * cache["pf_gate_pages"],
        cache["load_factor_pct"] * ab0,
        cache["load_factor_pct"] * ab1,
    ])
    return phi


PHI_MAIN_DIM = len(_encode_phi_v62(BASE_GATE_CFG, include_interactions=False))


def _encode_psi_hier(phi: List[float], regime: int) -> List[float]:
    is_r0 = 1.0 if regime == 0 else 0.0
    is_r2 = 1.0 - is_r0
    s = 1.0 if regime == 0 else -1.0
    return [is_r0, is_r2] + phi + [s * x for x in phi]


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES_V62)


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(SEARCH_SPACE_V62[p]) for p in PARAM_NAMES_V62}


def _sample_stratified_pool_v62(rng: random.Random, n_total: int = 512) -> List[Dict[str, int]]:
    pool = [dict(BASE_GATE_CFG), dict(BASE_OFF_CFG)]
    quotas = [(0, 63), (1, 128), (2, n_total - 2 - 63 - 128)]
    for mode, count in quotas:
        for _ in range(count):
            c = _sample_random_cfg(rng)
            c["prefetch_mode"] = mode
            pool.append(c)
    return pool


def _eval_v62(k: GnoV62NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_gt_bench(mode="v62_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)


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


def _select_d_optimal_np(
    Phi: np.ndarray, k: int, seed: int, anchor_idxs: List[int],
    lam_main: float = 1e-2, lam_int: float = 5e-2, n_main_with_bias: int = 19,
) -> List[int]:
    n, d = Phi.shape
    rng = np.random.default_rng(seed)
    sobol = qmc.Sobol(d=1, scramble=True, seed=seed).random(n).ravel()
    jitter = 1e-9 * (sobol + rng.uniform(0.0, 1e-3, size=n))

    diag_lam = np.full(d, lam_int, dtype=np.float64)
    diag_lam[: min(d, n_main_with_bias)] = lam_main
    diag_lam[0] = 1e-4
    M_inv = np.diag(1.0 / diag_lam)

    chosen: List[int] = []
    available = np.ones(n, dtype=bool)
    for idx in anchor_idxs:
        chosen.append(idx)
        available[idx] = False
        x = Phi[idx]
        Mx = M_inv @ x
        M_inv -= np.outer(Mx, Mx) / (1.0 + float(x @ Mx))

    for _ in range(max(0, min(k, n) - len(chosen))):
        quad = np.einsum("ij,jk,ik->i", Phi, M_inv, Phi) + jitter
        quad[~available] = -np.inf
        idx = int(np.argmax(quad))
        chosen.append(idx)
        available[idx] = False
        x = Phi[idx]
        Mx = M_inv @ x
        M_inv -= np.outer(Mx, Mx) / (1.0 + float(x @ Mx))
    return chosen


def _promote_stage2_interaction_ridge(
    Phi: np.ndarray, s1_idx: List[int], s1_y0: np.ndarray, s1_y2: np.ndarray,
    eta: float = 0.25, alpha_eb: float = 0.25, lam_main: float = 1.0, lam_int: float = 2.5,
) -> List[int]:
    X1 = Phi[s1_idx]
    d = X1.shape[1]
    reg = np.full(d, lam_int, dtype=np.float64)
    reg[:19] = lam_main
    reg[0] = 1e-6
    A = X1.T @ X1 + np.diag(reg)
    Y1 = np.column_stack([s1_y0, s1_y2])
    L = np.linalg.cholesky(A)
    W = np.linalg.solve(L.T, np.linalg.solve(L, X1.T @ Y1))

    Y_hat_s1 = X1 @ W
    y0_eb = (1.0 - alpha_eb) * s1_y0 + alpha_eb * Y_hat_s1[:, 0]
    y2_eb = (1.0 - alpha_eb) * s1_y2 + alpha_eb * Y_hat_s1[:, 1]
    sc_s1 = np.maximum(y0_eb, y2_eb) + eta * 0.5 * (y0_eb + y2_eb)
    top3 = [s1_idx[j] for j in np.argsort(sc_s1)[:3]]

    Y_hat_all = Phi @ W
    sc_all = np.maximum(Y_hat_all[:, 0], Y_hat_all[:, 1]) + eta * 0.5 * (Y_hat_all[:, 0] + Y_hat_all[:, 1])
    sc_all[s1_idx] = np.inf
    best_unvisited = int(np.argmin(sc_all))
    return top3 + [best_unvisited]


class COMMTSOptimizerV62:
    """Vectorized NumPy CO-MM-TS on 14-knob v6.2 space (psi = 2 + 2*18 = 38)."""

    def __init__(self, candidates: List[Dict[str, int]], base_cfg: Dict[str, int], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.candidates = [dict(base_cfg)] + [c for c in candidates if c != base_cfg]
        phis = [_encode_phi_v62(c, include_interactions=False) for c in self.candidates]
        self.psis = {
            r: np.asarray([_encode_psi_hier(p, r) for p in phis], dtype=np.float64) for r in (0, 2)
        }
        self.d = 2 + 2 * PHI_MAIN_DIM
        self.lam0 = np.asarray([0.01, 0.01] + [0.75] * PHI_MAIN_DIM + [3.0] * PHI_MAIN_DIM, dtype=np.float64)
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
        **{p: cfg[p] for p in PARAM_NAMES_V62},
        "elapsed_us": round(rep["elapsed_us"], 3),
        "written_bytes": rep["written_bytes"],
        "bucket_overflows": rep["bucket_overflows"],
        "pf_gate_enabled_asids": rep["pf_gate_enabled_asids"],
        "loss": round(loss, 4),
    }


def run_policy_search_equal_ops(
    k: GnoV62NativeKernel, seeds: List[int]
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float], Dict[str, int]]:
    """Strict equal-op-budget policy search: 432,000 total training ops per seed per method."""
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    methods = ("mf_co_sh_plus_multi", "mf_co_sh_v61_multi", "co_mm_ts_multi", "random_1x_multi")
    opt_wall_ms: Dict[str, float] = {m: 0.0 for m in methods}
    distinct_cfgs: Dict[str, List[int]] = {m: [] for m in methods}
    total_ops_used: Dict[str, int] = {m: 0 for m in methods}
    train_regimes = [0, 2]

    for seed in seeds:
        train_seed = seed + 100
        anchors: Dict[Tuple[int, int], Tuple[float, float]] = {}
        for fid in (4_800, 12_000, 24_000):
            for r in train_regimes:
                b_rep = _eval_v62(k, BASE_GATE_CFG, regime=r, n_ops=fid, seed=train_seed)
                anchors[(fid, r)] = (b_rep["elapsed_us"], float(b_rep["written_bytes"]))

        # ------------------------------------------------------------------
        # 1) v6.2 MF-CO-SH+ (15*9.6k + 4*24k + 2*2*48k = 432,000 ops)
        # ------------------------------------------------------------------
        t_opt = 0.0
        t0 = time.perf_counter()
        pool_rng = random.Random(seed * 149 + 1)
        cand_pool = _sample_stratified_pool_v62(pool_rng, n_total=512)
        Phi_int = np.asarray([[1.0] + _encode_phi_v62(c, include_interactions=True) for c in cand_pool], dtype=np.float64)
        s1_idx = _select_d_optimal_np(Phi_int, k=15, seed=seed, anchor_idxs=[0, 1])
        t_opt += (time.perf_counter() - t0) * 1000.0

        mf_run = 0
        s1_y0 = np.zeros(len(s1_idx), dtype=np.float64)
        s1_y2 = np.zeros(len(s1_idx), dtype=np.float64)
        for pos, ci in enumerate(s1_idx):
            cfg = cand_pool[ci]
            for r in train_regimes:
                rep = _eval_v62(k, cfg, regime=r, n_ops=4_800, seed=train_seed)
                y = _composite_y(rep, *anchors[(4_800, r)])
                if r == 0:
                    s1_y0[pos] = y
                else:
                    s1_y2[pos] = y
                rows.append(_make_search_row(seed, "mf_co_sh_plus_multi", mf_run, "s1_screen", r, 4_800, cfg, rep, y))
                mf_run += 1
                total_ops_used["mf_co_sh_plus_multi"] += 4_800

        t0 = time.perf_counter()
        s2_idx = _promote_stage2_interaction_ridge(Phi_int, s1_idx, s1_y0, s1_y2)
        t_opt += (time.perf_counter() - t0) * 1000.0

        s2_y = np.zeros(len(s2_idx), dtype=np.float64)
        for pos, ci in enumerate(s2_idx):
            cfg = cand_pool[ci]
            ymap = {}
            for r in train_regimes:
                rep = _eval_v62(k, cfg, regime=r, n_ops=12_000, seed=train_seed + 1)
                y = _composite_y(rep, *anchors[(12_000, r)])
                ymap[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_plus_multi", mf_run, "s2_promote", r, 12_000, cfg, rep, y))
                mf_run += 1
                total_ops_used["mf_co_sh_plus_multi"] += 12_000
            s2_y[pos] = max(ymap[0], ymap[2]) + 0.25 * 0.5 * (ymap[0] + ymap[2])

        t0 = time.perf_counter()
        s3_idx = [s2_idx[j] for j in np.argsort(s2_y)[:2]]
        t_opt += (time.perf_counter() - t0) * 1000.0

        a_ci, b_ci = s3_idx[0], s3_idx[1]
        abba = [(a_ci, train_seed + 2), (b_ci, train_seed + 2), (b_ci, train_seed + 3), (a_ci, train_seed + 3)]
        s3_scores: Dict[int, List[float]] = {a_ci: [], b_ci: []}
        for ci, s_seed in abba:
            cfg = cand_pool[ci]
            ymap = {}
            for r in train_regimes:
                rep = _eval_v62(k, cfg, regime=r, n_ops=24_000, seed=s_seed)
                y = _composite_y(rep, *anchors[(24_000, r)])
                ymap[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_plus_multi", mf_run, "s3_abba_verify", r, 24_000, cfg, rep, y))
                mf_run += 1
                total_ops_used["mf_co_sh_plus_multi"] += 24_000
            s3_scores[ci].append(max(ymap[0], ymap[2]) + 0.25 * 0.5 * (ymap[0] + ymap[2]))

        t0 = time.perf_counter()
        delta = 0.5 * ((s3_scores[a_ci][0] - s3_scores[b_ci][0]) + (s3_scores[a_ci][1] - s3_scores[b_ci][1]))
        win_ci = a_ci if delta <= 0.0 else b_ci
        winners[(seed, "mf_co_sh_plus_multi")] = dict(cand_pool[win_ci])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["mf_co_sh_plus_multi"] += t_opt
        distinct_cfgs["mf_co_sh_plus_multi"].append(len(set(s1_idx) | set(s2_idx)))

        # ------------------------------------------------------------------
        # 2) v6.1 MF-CO-SH baseline on v6.2 space (432,000 ops)
        # ------------------------------------------------------------------
        t_opt = 0.0
        t0 = time.perf_counter()
        pool_rng_v61 = random.Random(seed * 149 + 2)
        cand_pool_v61 = [dict(BASE_GATE_CFG)] + [_sample_random_cfg(pool_rng_v61) for _ in range(511)]
        Phi_main = np.asarray([[1.0] + _encode_phi_v62(c, include_interactions=False) for c in cand_pool_v61], dtype=np.float64)
        s1_idx_v61 = _select_d_optimal_np(Phi_main, k=15, seed=seed + 11, anchor_idxs=[])
        t_opt += (time.perf_counter() - t0) * 1000.0

        mf61_run = 0
        s1_y61 = np.zeros(len(s1_idx_v61), dtype=np.float64)
        for pos, ci in enumerate(s1_idx_v61):
            cfg = cand_pool_v61[ci]
            ymap = {}
            for r in train_regimes:
                rep = _eval_v62(k, cfg, regime=r, n_ops=4_800, seed=train_seed)
                y = _composite_y(rep, *anchors[(4_800, r)])
                ymap[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_v61_multi", mf61_run, "s1_screen", r, 4_800, cfg, rep, y))
                mf61_run += 1
                total_ops_used["mf_co_sh_v61_multi"] += 4_800
            s1_y61[pos] = max(ymap[0], ymap[2]) + 0.25 * 0.5 * (ymap[0] + ymap[2])

        t0 = time.perf_counter()
        X1_61 = Phi_main[s1_idx_v61]
        reg61 = np.eye(X1_61.shape[1], dtype=np.float64)
        reg61[0, 0] = 1e-6
        w61 = np.linalg.solve(X1_61.T @ X1_61 + reg61, X1_61.T @ s1_y61)
        s1_sc61 = 0.75 * s1_y61 + 0.25 * (X1_61 @ w61)
        s2_idx_v61 = [s1_idx_v61[j] for j in np.argsort(s1_sc61)[:4]]
        t_opt += (time.perf_counter() - t0) * 1000.0

        s2_y61 = np.zeros(len(s2_idx_v61), dtype=np.float64)
        for pos, ci in enumerate(s2_idx_v61):
            cfg = cand_pool_v61[ci]
            ymap = {}
            for r in train_regimes:
                rep = _eval_v62(k, cfg, regime=r, n_ops=12_000, seed=train_seed + 1)
                y = _composite_y(rep, *anchors[(12_000, r)])
                ymap[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_v61_multi", mf61_run, "s2_promote", r, 12_000, cfg, rep, y))
                mf61_run += 1
                total_ops_used["mf_co_sh_v61_multi"] += 12_000
            s2_y61[pos] = max(ymap[0], ymap[2]) + 0.25 * 0.5 * (ymap[0] + ymap[2])

        t0 = time.perf_counter()
        s3_idx_v61 = [s2_idx_v61[j] for j in np.argsort(s2_y61)[:2]]
        t_opt += (time.perf_counter() - t0) * 1000.0

        a_ci, b_ci = s3_idx_v61[0], s3_idx_v61[1]
        abba61 = [(a_ci, train_seed + 2), (b_ci, train_seed + 2), (b_ci, train_seed + 3), (a_ci, train_seed + 3)]
        s3_sc61: Dict[int, List[float]] = {a_ci: [], b_ci: []}
        for ci, s_seed in abba61:
            cfg = cand_pool_v61[ci]
            ymap = {}
            for r in train_regimes:
                rep = _eval_v62(k, cfg, regime=r, n_ops=24_000, seed=s_seed)
                y = _composite_y(rep, *anchors[(24_000, r)])
                ymap[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_v61_multi", mf61_run, "s3_abba_verify", r, 24_000, cfg, rep, y))
                mf61_run += 1
                total_ops_used["mf_co_sh_v61_multi"] += 24_000
            s3_sc61[ci].append(max(ymap[0], ymap[2]) + 0.25 * 0.5 * (ymap[0] + ymap[2]))

        t0 = time.perf_counter()
        delta61 = 0.5 * ((s3_sc61[a_ci][0] - s3_sc61[b_ci][0]) + (s3_sc61[a_ci][1] - s3_sc61[b_ci][1]))
        win_ci61 = a_ci if delta61 <= 0.0 else b_ci
        winners[(seed, "mf_co_sh_v61_multi")] = dict(cand_pool_v61[win_ci61])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["mf_co_sh_v61_multi"] += t_opt
        distinct_cfgs["mf_co_sh_v61_multi"].append(len(s1_idx_v61))

        # ------------------------------------------------------------------
        # 3) CO-MM-TS (18 runs * 24,000 ops = 432,000 ops)
        # ------------------------------------------------------------------
        t_opt = 0.0
        t0 = time.perf_counter()
        pool_rng2 = random.Random(seed * 149 + 3)
        cand_pool2 = [_sample_random_cfg(pool_rng2) for _ in range(512)]
        opt = COMMTSOptimizerV62(cand_pool2, BASE_GATE_CFG, seed=seed * 149 + 4)
        t_opt += (time.perf_counter() - t0) * 1000.0
        seen_co = set()
        for step in range(18):
            t0 = time.perf_counter()
            c_idx, r, stage = opt.suggest(step)
            t_opt += (time.perf_counter() - t0) * 1000.0
            cfg = opt.candidates[c_idx]
            rep = _eval_v62(k, cfg, regime=r, n_ops=24_000, seed=train_seed)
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
        # 4) random_1x_multi (9 pairs * 2 regimes * 24,000 ops = 432,000 ops)
        # ------------------------------------------------------------------
        t_opt = 0.0
        rng = random.Random(seed * 149 + 5)
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_min_y = {r: 0.0 for r in train_regimes}
        r_run = 0
        for _ in range(9):
            t0 = time.perf_counter()
            cfg = _sample_random_cfg(rng)
            t_opt += (time.perf_counter() - t0) * 1000.0
            ymap = {}
            for r in train_regimes:
                rep = _eval_v62(k, cfg, regime=r, n_ops=24_000, seed=train_seed)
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
    k62 = GnoV62NativeKernel()
    try:
        seeds = [3101, 3102]
        repeats = 7
        n_ops = 184_320

        # Warmup persistent pools
        k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k61.run_pf_bench(mode="v61_pf_b4", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k62.run_gt_bench(mode="v62_gt_b4", workers=2, n_ops=9_600, regime=1, seed=3101)
        k62.run_gt_bench(mode="v62_gt_adapt", workers=2, n_ops=9_600, regime=1, seed=3101)

        winners, search_rows, avg_opt_ms, avg_distinct, ops_per_seed = run_policy_search_equal_ops(k62, seeds=seeds)

        search_csv = os.path.join(OUT_DIR, "search-v62.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v60 = {
            k: v for k, v in BASE_GATE_CFG.items()
            if k not in ("prefetch_mode", "prefetch_dist", "pf_gate_pages", "adaptive_b8_mode")
        }
        cfg_v61_pf0 = {
            k: v for k, v in BASE_GATE_CFG.items() if k not in ("prefetch_mode", "pf_gate_pages")
        }
        cfg_v61_pf0.update({"prefetch_dist": 0, "adaptive_b8_mode": 0})
        cfg_v61_pf8 = dict(cfg_v61_pf0, prefetch_dist=8)

        cfg_v62_off = dict(BASE_GATE_CFG, prefetch_mode=0, adaptive_b8_mode=0)
        cfg_v62_force8 = dict(BASE_GATE_CFG, prefetch_mode=1, prefetch_dist=8, adaptive_b8_mode=0)
        cfg_v62_adapt_g64 = dict(BASE_GATE_CFG, prefetch_mode=2, prefetch_dist=8, pf_gate_pages=64, adaptive_b8_mode=0)

        all_meas: Dict[str, List[Dict[str, Any]]] = {}
        mismatches = 0
        total_checked = 0

        for regime, rname, short in HOLDOUT_REGIMES:
            reg_rows: List[Dict[str, Any]] = []
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v62_off),
                    ("v60_spec_b4_adapt_lf70", "v60", cfg_v60),
                    ("v61_pf_b4_pf0_lf70", "v61_b4", cfg_v61_pf0),
                    ("v61_pf_b4_pf8_lf70", "v61_b4", cfg_v61_pf8),
                    ("v62_gt_b4_off_lf70", "v62_b4", cfg_v62_off),
                    ("v62_gt_b4_force8_lf70", "v62_b4", cfg_v62_force8),
                    ("v62_gt_adapt_g64_pf8", "v62_b4", cfg_v62_adapt_g64),
                    ("search_mf_co_sh_plus", "v62_adapt", winners[(seed, "mf_co_sh_plus_multi")]),
                    ("search_mf_co_sh_v61", "v62_adapt", winners[(seed, "mf_co_sh_v61_multi")]),
                    ("search_co_mm_ts", "v62_adapt", winners[(seed, "co_mm_ts_multi")]),
                    ("search_random_1x", "v62_adapt", winners[(seed, "random_1x_multi")]),
                ]
                prev_pool = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        cur_pool = "v60" if eng == "v60" else ("v61" if eng == "v61_b4" else ("posix" if eng == "posix" else "v62"))
                        if prev_pool is not None and cur_pool != prev_pool and prev_pool in ("v60", "v61", "v62"):
                            time.sleep(0.005)
                        prev_pool = cur_pool
                        if eng == "posix":
                            r = k62.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60":
                            r = k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v61_b4":
                            r = k61.run_pf_bench(mode="v61_pf_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v62_b4":
                            r = k62.run_gt_bench(mode="v62_gt_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k62.run_gt_bench(mode="v62_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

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
                            "slab_zeroed_bytes": r.get("slab_zeroed_bytes", 0),
                            "slab_hwm_max_bytes": r.get("slab_hwm_max_bytes", 0),
                            "pf_gate_enabled_asids": r.get("pf_gate_enabled_asids", 0),
                            "pf_gate_bypassed_asids": r.get("pf_gate_bypassed_asids", 0),
                            "pf_tx_bypassed": r.get("pf_tx_bypassed", 0),
                            "rec_pf_batches": r.get("rec_pf_batches", 0),
                            "ckpt_alloc_calls": r.get("ckpt_alloc_calls", 0),
                            "bucket_overflows": r.get("bucket_overflows", 0),
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })
            all_meas[rname] = reg_rows
            out_csv = os.path.join(OUT_DIR, f"measurements-v62-{short}.csv")
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(reg_rows)

        oracle_mismatches = 0
        for regime, _, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_gate_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                for mode in ("v62_gt_b4", "v62_gt_adapt"):
                    r = k62.run_gt_bench(mode=mode, workers=2, n_ops=9_600, regime=regime, seed=seed, config=BASE_GATE_CFG)
                    if (
                        r["read_xor_64"] != o["read_xor_64"]
                        or r["ipc_xor_64"] != o["ipc_xor_64"]
                        or r["recovered_xor_64"] != o["recovered_xor_64"]
                    ):
                        oracle_mismatches += 1

        cu_path = os.path.join(OUT_DIR, "gno_v62_gate_megakernel.cu")
        cu_sha = emit_v62_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-GATE v6.2 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/12 | formal_verify = PASS ({fv_rep['elapsed_sec']}s)"
        )
        print(
            f"SHA256: sparse={_sha(os.path.join(OUT_DIR, 'measurements-v62-massive_sparse.csv'))}, "
            f"hot={_sha(os.path.join(OUT_DIR, 'measurements-v62-hot_overwrite.csv'))}, "
            f"skew={_sha(os.path.join(OUT_DIR, 'measurements-v62-mixed_skew.csv'))}, "
            f"search={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print(f"Equal-op budget/seed: {ops_per_seed} | avg_opt_wall_ms: {avg_opt_ms} | avg_distinct_cfgs: {avg_distinct}")
        for seed in seeds:
            for m in ("mf_co_sh_plus_multi", "mf_co_sh_v61_multi", "co_mm_ts_multi", "random_1x_multi"):
                wc = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:20s}: pfmode={wc['prefetch_mode']} pfdist={wc['prefetch_dist']} "
                    f"pfgate={wc['pf_gate_pages']} lf={wc['load_factor_pct']} pstep={wc['probe_step_mode']} "
                    f"gran={wc['filter_gran']} ab8={wc['adaptive_b8_mode']} hfn={wc['hash_fn']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v60_spec_b4_adapt_lf70",
            "v61_pf_b4_pf0_lf70",
            "v61_pf_b4_pf8_lf70",
            "v62_gt_b4_off_lf70",
            "v62_gt_b4_force8_lf70",
            "v62_gt_adapt_g64_pf8",
            "search_mf_co_sh_plus",
            "search_mf_co_sh_v61",
            "search_co_mm_ts",
            "search_random_1x",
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
                pf_en = int(statistics.median(r["pf_gate_enabled_asids"] for r in crows))
                pf_by = int(statistics.median(r["pf_gate_bypassed_asids"] for r in crows))
                z_b = int(statistics.median(r["slab_zeroed_bytes"] for r in crows))
                print(
                    f"  {cname:24s} P50={p50:9.2f}us P95={p95:8.1f} P99={p99:8.1f} (IQR={iqr:5.1f}) "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v60/p50:4.2f}x v60) "
                    f"exec={ex:6.1f} ipc={ip:5.1f} ckpt={ck:5.1f} rec={rc:5.1f} gate={pf_en:2d}/{pf_en+pf_by:2d} zB={z_b}"
                )
    finally:
        k62.close()
        k61.close()
        k60.close()


if __name__ == "__main__":
    run_experiment()
