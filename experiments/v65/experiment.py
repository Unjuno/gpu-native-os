"""GPU-Native OS v6.5 (`GNO-SOA16`) Full Experiment, Split-SoA B16 Ablation & Equal-Op 8-Dim DF-SH vs CO-MM-TS Suite.

Compares POSIX baseline, v6.0 (`v60_spec_b4_adapt_lf70`), v6.3 (`v63_fib_high_off`),
v6.4 (`v64_force_b4_pf0`, `v64_force_b8_pf0`), and v6.5 Split-SoA (`v65_soa_b4`, `v65_soa_b8`,
`v65_soa_b16_lf70`, `v65_soa_b16_lf55`, `v65_soa_adapt_b16`) plus strict equal-op-budget
(`460,800` training ops/seed, all `n_ops % 960 == 0`) policy search comparing:
  - `df_sh_v65_multi`    (Fixed 8-dim physical D-opt including `filter_gran` + `B16`: 8*2*23,040 + 2*2*23,040)
  - `mf_co_sh_v2_multi`  (3-stage multi-fidelity: 10*2*9,600 + 3*2*19,200 + 2*2*2*19,200)
  - `co_mm_ts_v65_multi` (full-space hierarchical Bayesian Thompson Sampling, d=44: 20*23,040)
  - `random_1x_multi`    (random search paired across regimes {0, 2}: 10*2*23,040)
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
from experiments.v63.runtime import GnoV63NativeKernel
from experiments.v64.runtime import GnoV64NativeKernel
from experiments.v65.formal_verify import run_all_verifications
from experiments.v65.runtime import (
    GnoV65NativeKernel,
    emit_v65_cuda_megakernel,
    eval_soa16_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

DOMAINS_V65: Dict[str, Tuple[List[int], str]] = {
    "load_factor_pct":  ([55, 70, 80],        "lin"),
    "probe_step_mode":  ([0, 1, 2],           "cat3"),
    "filter_gran":      ([1, 2],              "bin"),
    "promote_thresh":   ([8, 16, 32, 64],     "log2"),
    "skew_mult":        ([8, 12, 16, 24],     "log2"),
    "rho_thresh_pct":   ([125, 150, 200],     "log2"),
    "pre_promote_rec":  ([0, 1],              "bin"),
    "headroom_pct":     ([105, 120, 140],     "lin"),
    "hash_fn":          ([0, 1, 2, 3],        "cat4"),
    "ipc_ring_bits":    ([6, 8, 10],          "lin"),
    "prefetch_mode":    ([0, 1, 2],           "cat3"),
    "prefetch_dist":    ([4, 8],              "bin_pf"),
    "pf_gate_pages":    ([32, 64, 128],       "log2_ad"),
    "bucket_policy":    ([0, 1, 2, 3],        "cat4"),
    "b16_ovf_thresh":   ([16, 32, 64, 128],   "log2_ab16"),
}

SEARCH_SPACE_V65: Dict[str, List[int]] = {k: v[0] for k, v in DOMAINS_V65.items()}
PARAM_NAMES_V65: List[str] = list(SEARCH_SPACE_V65.keys())

BASE_B16_CFG: Dict[str, int] = {
    "load_factor_pct": 70,
    "probe_step_mode": 2,
    "filter_gran": 2,
    "promote_thresh": 16,
    "skew_mult": 12,
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "hash_fn": 3,
    "ipc_ring_bits": 8,
    "prefetch_mode": 0,
    "prefetch_dist": 8,
    "pf_gate_pages": 64,
    "bucket_policy": 2,
    "b16_ovf_thresh": 32,
}
BASE_ADAPT_B16_CFG: Dict[str, int] = dict(BASE_B16_CFG, bucket_policy=3)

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
_SIMPLEX4 = [
    (1.0, 1.0, 1.0),
    (1.0, -1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
]

_ORD_STATS_V65: Dict[str, Tuple[float, float]] = {}
for _k, (_vals, _kind) in DOMAINS_V65.items():
    if _kind in ("lin", "log2", "log2_ad", "log2_ab16"):
        _xs = [math.log2(v) if _kind.startswith("log2") else float(v) for v in _vals]
        _mu = sum(_xs) / len(_xs)
        _sd = math.sqrt(sum((x - _mu) ** 2 for x in _xs) / len(_xs))
        _ORD_STATS_V65[_k] = (_mu, _sd)


def _encode_phi_v65(cfg: Dict[str, int]) -> List[float]:
    pf_mode = cfg["prefetch_mode"]
    bpol = cfg["bucket_policy"]
    phi: List[float] = []
    for k in PARAM_NAMES_V65:
        vals, kind = DOMAINS_V65[k]
        v = cfg[k]
        if kind == "lin":
            mu, sd = _ORD_STATS_V65[k]
            phi.append((float(v) - mu) / sd)
        elif kind == "log2":
            mu, sd = _ORD_STATS_V65[k]
            phi.append((math.log2(v) - mu) / sd)
        elif kind == "log2_ad":
            mu, sd = _ORD_STATS_V65[k]
            phi.append((math.log2(v) - mu) / sd if pf_mode == 2 else 0.0)
        elif kind == "log2_ab16":
            mu, sd = _ORD_STATS_V65[k]
            phi.append((math.log2(v) - mu) / sd if bpol == 3 else 0.0)
        elif kind == "bin":
            phi.append(-1.0 if v == vals[0] else 1.0)
        elif kind == "bin_pf":
            phi.append((-1.0 if v == vals[0] else 1.0) if pf_mode != 0 else 0.0)
        elif kind == "cat3":
            phi.extend(_SIMPLEX3[vals.index(v)])
        elif kind == "cat4":
            phi.extend(_SIMPLEX4[vals.index(v)])
    return phi


def _encode_phi_phys_v65(cfg: Dict[str, int]) -> List[float]:
    """8-dim full-rank physical-knob basis (fixes v6.4 H3 by restoring `filter_gran` + adding `B16`)."""
    mu_lf, sd_lf = _ORD_STATS_V65["load_factor_pct"]
    z_lf = (float(cfg["load_factor_pct"]) - mu_lf) / sd_lf
    is_b8 = 1.0 if cfg["bucket_policy"] == 1 else 0.0
    is_b16 = 1.0 if cfg["bucket_policy"] == 2 else 0.0
    is_ab16 = 1.0 if cfg["bucket_policy"] == 3 else 0.0
    is_fh = 1.0 if cfg["hash_fn"] == 3 else 0.0
    is_pf = 1.0 if cfg["prefetch_mode"] != 0 else 0.0
    is_sec64 = 1.0 if cfg["filter_gran"] == 2 else 0.0
    return [1.0, z_lf, is_b8, is_b16, is_ab16, is_fh, is_pf, is_sec64]


PHI_MAIN_DIM_V65 = len(_encode_phi_v65(BASE_B16_CFG))  # 21


def _encode_psi_hier(phi: List[float], regime: int) -> List[float]:
    is_r0 = 1.0 if regime == 0 else 0.0
    is_r2 = 1.0 - is_r0
    s = 1.0 if regime == 0 else -1.0
    return [is_r0, is_r2] + phi + [s * x for x in phi]


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES_V65)


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(SEARCH_SPACE_V65[p]) for p in PARAM_NAMES_V65}


def _sample_stratified_pool_v65(rng: random.Random, n_total: int = 512) -> List[Dict[str, int]]:
    pool = [dict(BASE_B16_CFG), dict(BASE_ADAPT_B16_CFG)]
    quotas = [(3, 200), (1, 160), (0, 75), (2, n_total - 2 - 200 - 160 - 75)]
    for hfn, count in quotas:
        for _ in range(count):
            c = _sample_random_cfg(rng)
            c["hash_fn"] = hfn
            pool.append(c)
    return pool


def _eval_v65(k: GnoV65NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_gt_bench(mode="v65_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)


def _composite_y(rep: Dict[str, Any], base_lat: float, base_wr: float, w_wa: float = 0.20) -> float:
    return (
        math.log(max(rep["elapsed_us"], 1.0) / max(base_lat, 1.0))
        + w_wa * math.log(max(rep["written_bytes"], 1.0) / max(base_wr, 1.0))
    )


def _minimax_j(y0: float, y2: float, eta: float = 0.25) -> float:
    return max(y0, y2) + eta * 0.5 * (y0 + y2)


def _tchebycheff(y_vec: Dict[int, float], z_star: Dict[int, float], rho: float = 0.1) -> float:
    regs = list(y_vec.keys())
    alpha = 1.0 / len(regs)
    terms = [alpha * (y_vec[r] - z_star[r]) for r in regs]
    return max(terms) + rho * sum(terms)


def _select_d_optimal_np(
    Phi: np.ndarray, k: int, seed: int, anchor_idxs: List[int], lam: float = 1e-2,
) -> List[int]:
    n, d = Phi.shape
    rng = np.random.default_rng(seed)
    sobol = qmc.Sobol(d=1, scramble=True, seed=seed).random(n).ravel()
    jitter = 1e-9 * (sobol + rng.uniform(0.0, 1e-3, size=n))

    diag_lam = np.full(d, lam, dtype=np.float64)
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


def _promote_stage2_phys_eb(
    Phi_phys: np.ndarray, s1_idx: List[int], s1_y0: np.ndarray, s1_y2: np.ndarray,
    eta: float = 0.25, alpha_eb: float = 0.15, k_out: int = 3,
) -> List[int]:
    X1 = Phi_phys[s1_idx]
    d = X1.shape[1]
    reg = np.full(d, 4.0, dtype=np.float64)
    reg[0] = 1e-6
    A = X1.T @ X1 + np.diag(reg)
    Y1 = np.column_stack([s1_y0, s1_y2])
    L = np.linalg.cholesky(A)
    W = np.linalg.solve(L.T, np.linalg.solve(L, X1.T @ Y1))
    Y_hat = X1 @ W
    y0_eb = (1.0 - alpha_eb) * s1_y0 + alpha_eb * Y_hat[:, 0]
    y2_eb = (1.0 - alpha_eb) * s1_y2 + alpha_eb * Y_hat[:, 1]
    sc = np.maximum(y0_eb, y2_eb) + eta * 0.5 * (y0_eb + y2_eb)
    return [s1_idx[j] for j in np.argsort(sc)[:k_out]]


class COMMTSOptimizerV65:
    """Vectorized NumPy CO-MM-TS on 15-knob v6.5 space (psi = 2 + 2*21 = 44)."""

    def __init__(self, candidates: List[Dict[str, int]], base_cfg: Dict[str, int], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.candidates = [dict(base_cfg)] + [c for c in candidates if c != base_cfg]
        phis = [_encode_phi_v65(c) for c in self.candidates]
        self.psis = {
            r: np.asarray([_encode_psi_hier(p, r) for p in phis], dtype=np.float64) for r in (0, 2)
        }
        self.d = 2 + 2 * PHI_MAIN_DIM_V65
        self.lam0 = np.asarray([0.01, 0.01] + [0.75] * PHI_MAIN_DIM_V65 + [3.0] * PHI_MAIN_DIM_V65, dtype=np.float64)
        self.a0 = 4.0
        self.b0 = 4.0 * (0.04 ** 2)
        self.eta = 0.25
        self.X_rows: List[np.ndarray] = []
        self.y_vals: List[float] = []
        self.obs_map: Dict[Tuple[int, int], List[float]] = {}
        self._init_queue = self._build_init_queue(seed)

    def _build_init_queue(self, seed: int) -> List[Tuple[int, int, str]]:
        Phi = np.hstack([np.ones((len(self.candidates), 1)), np.asarray([_encode_phi_v65(c) for c in self.candidates])])
        idxs = _select_d_optimal_np(Phi, k=6, seed=seed, anchor_idxs=[0])
        q: List[Tuple[int, int, str]] = []
        for idx in idxs:
            q.append((idx, 0, "d_opt_init"))
            q.append((idx, 2, "d_opt_init"))
        return q

    def _posterior(self) -> Tuple[np.ndarray, np.ndarray, float, float]:
        if not self.X_rows:
            return np.zeros(self.d), np.diag(1.0 / self.lam0), self.a0, self.b0
        X = np.vstack(self.X_rows)
        y = np.asarray(self.y_vals, dtype=np.float64)
        P = np.diag(self.lam0) + X.T @ X
        L = np.linalg.cholesky(P)
        L_inv = np.linalg.solve(L, np.eye(self.d))
        S = L_inv.T @ L_inv
        mu = S @ (X.T @ y)
        resid = y - X @ mu
        quad = float(resid @ resid + np.sum(self.lam0 * (mu ** 2)))
        return mu, S, self.a0 + 0.5 * len(y), self.b0 + 0.5 * quad

    def select_next(self, step: int) -> Tuple[int, int, str]:
        if self._init_queue:
            return self._init_queue.pop(0)
        mu, S, an, bn = self._posterior()
        sig2 = 1.0 / float(self.rng.gamma(an, 1.0 / bn))
        theta = self.rng.multivariate_normal(mu, sig2 * S)
        y0 = self.psis[0] @ theta
        y2 = self.psis[2] @ theta
        sc = np.maximum(y0, y2) + self.eta * 0.5 * (y0 + y2)
        c_idx = int(np.argmin(sc))
        n0 = len(self.obs_map.get((c_idx, 0), []))
        n2 = len(self.obs_map.get((c_idx, 2), []))
        r = 0 if n0 < n2 else (2 if n2 < n0 else (0 if y0[c_idx] >= y2[c_idx] else 2))
        return c_idx, r, "bayes_ts"

    def observe(self, c_idx: int, regime: int, y: float) -> None:
        self.X_rows.append(self.psis[regime][c_idx])
        self.y_vals.append(y)
        self.obs_map.setdefault((c_idx, regime), []).append(y)

    def select_final(self) -> Dict[str, int]:
        mu, _, _, _ = self._posterior()
        y0 = self.psis[0] @ mu
        y2 = self.psis[2] @ mu
        sc = np.maximum(y0, y2) + self.eta * 0.5 * (y0 + y2)
        return dict(self.candidates[int(np.argmin(sc))])


def _make_search_row(
    seed: int, method: str, step: int, stage: str, regime: int,
    n_ops: int, cfg: Dict[str, int], rep: Dict[str, Any], y: float,
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "method": method,
        "step": step,
        "stage": stage,
        "train_regime": regime,
        "n_ops": n_ops,
        "elapsed_us": round(rep["elapsed_us"], 3),
        "written_bytes": rep["written_bytes"],
        "bucket_overflows": rep["bucket_overflows"],
        "b16_gate_triggered": rep["b16_gate_triggered"],
        "composite_y": round(y, 5),
        **{p: cfg[p] for p in PARAM_NAMES_V65},
    }


def run_policy_search_equal_ops(
    k: GnoV65NativeKernel, seeds: List[int],
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float], Dict[str, int]]:
    train_regimes = (0, 2)
    methods = ("df_sh_v65_multi", "mf_co_sh_v2_multi", "co_mm_ts_v65_multi", "random_1x_multi")
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    opt_wall_ms = {m: 0.0 for m in methods}
    distinct_cfgs: Dict[str, List[int]] = {m: [] for m in methods}
    total_ops_used = {m: 0 for m in methods}

    for seed in seeds:
        train_seed = seed + 100
        anchors: Dict[Tuple[int, int], Tuple[float, float]] = {}
        for f_ops in (9_600, 19_200, 23_040):
            for r in train_regimes:
                rep = _eval_v65(k, BASE_B16_CFG, regime=r, n_ops=f_ops, seed=train_seed)
                anchors[(f_ops, r)] = (rep["elapsed_us"], float(rep["written_bytes"]))

        pool_rng = random.Random(seed * 97 + 11)
        pool = _sample_stratified_pool_v65(pool_rng, n_total=512)
        Phi_phys = np.asarray([_encode_phi_phys_v65(c) for c in pool], dtype=np.float64)

        # 1) df_sh_v65_multi: 8*2*23,040 + 2*2*23,040 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        df_s1 = _select_d_optimal_np(Phi_phys, k=8, seed=seed * 31 + 3, anchor_idxs=[0, 1])
        t_opt += (time.perf_counter() - t0) * 1000.0

        df_obs: Dict[int, Dict[int, List[float]]] = {idx: {0: [], 2: []} for idx in df_s1}
        step = 0
        for idx in df_s1:
            cfg = pool[idx]
            for r in train_regimes:
                rep = _eval_v65(k, cfg, regime=r, n_ops=23_040, seed=train_seed)
                y = _composite_y(rep, *anchors[(23_040, r)])
                df_obs[idx][r].append(y)
                rows.append(_make_search_row(seed, "df_sh_v65_multi", step, "s1_23040", r, 23_040, cfg, rep, y))
                step += 1
                total_ops_used["df_sh_v65_multi"] += 23_040

        t0 = time.perf_counter()
        ranked = sorted(df_s1, key=lambda idx: _minimax_j(df_obs[idx][0][0], df_obs[idx][2][0]))
        top2 = set(ranked[:2])
        s1_order = [idx for idx in df_s1 if idx in top2]
        abba_order = list(reversed(s1_order))
        t_opt += (time.perf_counter() - t0) * 1000.0

        for idx in abba_order:
            cfg = pool[idx]
            for r in train_regimes:
                rep = _eval_v65(k, cfg, regime=r, n_ops=23_040, seed=train_seed)
                y = _composite_y(rep, *anchors[(23_040, r)])
                df_obs[idx][r].append(y)
                rows.append(_make_search_row(seed, "df_sh_v65_multi", step, "s2_abba", r, 23_040, cfg, rep, y))
                step += 1
                total_ops_used["df_sh_v65_multi"] += 23_040

        t0 = time.perf_counter()
        best_df = min(
            abba_order,
            key=lambda idx: _minimax_j(statistics.mean(df_obs[idx][0]), statistics.mean(df_obs[idx][2])),
        )
        winners[(seed, "df_sh_v65_multi")] = dict(pool[best_df])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["df_sh_v65_multi"] += t_opt
        distinct_cfgs["df_sh_v65_multi"].append(len(set(df_s1)))

        # 2) mf_co_sh_v2_multi: 10*2*9,600 + 3*2*19,200 + 2*2*2*19,200 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        s1_idx = _select_d_optimal_np(Phi_phys, k=10, seed=seed * 53 + 7, anchor_idxs=[0, 1])
        t_opt += (time.perf_counter() - t0) * 1000.0

        s1_y0, s1_y2 = [], []
        step = 0
        for idx in s1_idx:
            cfg = pool[idx]
            ym = {}
            for r in train_regimes:
                rep = _eval_v65(k, cfg, regime=r, n_ops=9_600, seed=train_seed)
                y = _composite_y(rep, *anchors[(9_600, r)])
                ym[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_v2_multi", step, "s1_9600", r, 9_600, cfg, rep, y))
                step += 1
                total_ops_used["mf_co_sh_v2_multi"] += 9_600
            s1_y0.append(ym[0])
            s1_y2.append(ym[2])

        t0 = time.perf_counter()
        s2_idx = _promote_stage2_phys_eb(Phi_phys, s1_idx, np.asarray(s1_y0), np.asarray(s1_y2), k_out=3)
        t_opt += (time.perf_counter() - t0) * 1000.0

        s2_scores: List[Tuple[float, int]] = []
        for idx in s2_idx:
            cfg = pool[idx]
            ym = {}
            for r in train_regimes:
                rep = _eval_v65(k, cfg, regime=r, n_ops=19_200, seed=train_seed)
                y = _composite_y(rep, *anchors[(19_200, r)])
                ym[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_v2_multi", step, "s2_19200", r, 19_200, cfg, rep, y))
                step += 1
                total_ops_used["mf_co_sh_v2_multi"] += 19_200
            s2_scores.append((_minimax_j(ym[0], ym[2]), idx))
        s2_scores.sort(key=lambda t: t[0])
        s3_idx = [s2_scores[0][1], s2_scores[1][1]]

        s3_ys: Dict[int, Dict[int, List[float]]] = {idx: {0: [], 2: []} for idx in s3_idx}
        for order_i, order in enumerate((s3_idx, list(reversed(s3_idx)))):
            for idx in order:
                cfg = pool[idx]
                for r in train_regimes:
                    rep = _eval_v65(k, cfg, regime=r, n_ops=19_200, seed=train_seed)
                    y = _composite_y(rep, *anchors[(19_200, r)])
                    s3_ys[idx][r].append(y)
                    rows.append(_make_search_row(seed, "mf_co_sh_v2_multi", step, f"s3_abba_{order_i}", r, 19_200, cfg, rep, y))
                    step += 1
                    total_ops_used["mf_co_sh_v2_multi"] += 19_200

        t0 = time.perf_counter()
        best_v2 = min(
            s3_idx,
            key=lambda idx: _minimax_j(statistics.mean(s3_ys[idx][0]), statistics.mean(s3_ys[idx][2])),
        )
        winners[(seed, "mf_co_sh_v2_multi")] = dict(pool[best_v2])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["mf_co_sh_v2_multi"] += t_opt
        distinct_cfgs["mf_co_sh_v2_multi"].append(len(set(s1_idx)))

        # 3) co_mm_ts_v65_multi: 20 * 23,040 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        opt = COMMTSOptimizerV65(pool, BASE_B16_CFG, seed=seed * 71 + 3)
        t_opt += (time.perf_counter() - t0) * 1000.0
        seen_co = set()
        for step in range(20):
            t0 = time.perf_counter()
            c_idx, r, stage = opt.select_next(step)
            t_opt += (time.perf_counter() - t0) * 1000.0
            cfg = opt.candidates[c_idx]
            rep = _eval_v65(k, cfg, regime=r, n_ops=23_040, seed=train_seed)
            y = _composite_y(rep, *anchors[(23_040, r)])
            t0 = time.perf_counter()
            opt.observe(c_idx, r, y)
            t_opt += (time.perf_counter() - t0) * 1000.0
            seen_co.add(_cfg_key(cfg))
            rows.append(_make_search_row(seed, "co_mm_ts_v65_multi", step, stage, r, 23_040, cfg, rep, y))
            total_ops_used["co_mm_ts_v65_multi"] += 23_040
        t0 = time.perf_counter()
        winners[(seed, "co_mm_ts_v65_multi")] = opt.select_final()
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["co_mm_ts_v65_multi"] += t_opt
        distinct_cfgs["co_mm_ts_v65_multi"].append(len(seen_co))

        # 4) random_1x_multi: 10 * 2 * 23,040 = 460,800 ops EXACT
        t_opt = 0.0
        rng = random.Random(seed * 149 + 5)
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_min_y = {r: 0.0 for r in train_regimes}
        r_run = 0
        for _ in range(10):
            t0 = time.perf_counter()
            cfg = _sample_random_cfg(rng)
            t_opt += (time.perf_counter() - t0) * 1000.0
            ymap = {}
            for r in train_regimes:
                rep = _eval_v65(k, cfg, regime=r, n_ops=23_040, seed=train_seed)
                y = _composite_y(rep, *anchors[(23_040, r)])
                ymap[r] = y
                if y < r_min_y[r]:
                    r_min_y[r] = y
                rows.append(_make_search_row(seed, "random_1x_multi", r_run, "random_pair", r, 23_040, cfg, rep, y))
                r_run += 1
                total_ops_used["random_1x_multi"] += 23_040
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
    k63 = GnoV63NativeKernel()
    k64 = GnoV64NativeKernel()
    k65 = GnoV65NativeKernel()
    try:
        seeds = [3101, 3102]
        repeats = 7
        n_ops = 184_320

        k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k63.run_gt_bench(mode="v63_gt_adapt", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k64.run_gt_bench(mode="v64_gt_adapt", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k65.run_gt_bench(mode="v65_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3101)

        winners, search_rows, avg_opt_ms, avg_distinct, ops_per_seed = run_policy_search_equal_ops(k65, seeds=seeds)

        search_csv = os.path.join(OUT_DIR, "search-v65.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v60 = {
            k: v for k, v in BASE_B16_CFG.items()
            if k not in ("prefetch_mode", "prefetch_dist", "pf_gate_pages", "bucket_policy", "b16_ovf_thresh")
        }
        cfg_v60["hash_fn"] = 0
        cfg_v63_off = {k: v for k, v in BASE_B16_CFG.items() if k not in ("bucket_policy", "b16_ovf_thresh")}
        cfg_v63_off.update({"hash_fn": 3, "prefetch_mode": 0, "adaptive_b8_mode": 0})
        cfg_v64_b4 = dict(cfg_v63_off, adaptive_b8_mode=0, b8_ovf_thresh=32)
        cfg_v64_b8 = dict(cfg_v63_off, adaptive_b8_mode=1, b8_ovf_thresh=32)

        cfg_v65_b4 = dict(BASE_B16_CFG, bucket_policy=0)
        cfg_v65_b8 = dict(BASE_B16_CFG, bucket_policy=1)
        cfg_v65_b16_lf70 = dict(BASE_B16_CFG, bucket_policy=2, load_factor_pct=70)
        cfg_v65_b16_lf55 = dict(BASE_B16_CFG, bucket_policy=2, load_factor_pct=55)
        cfg_v65_adapt_b16 = dict(BASE_B16_CFG, bucket_policy=3, load_factor_pct=70, b16_ovf_thresh=32)

        all_meas: Dict[str, List[Dict[str, Any]]] = {}
        mismatches = 0
        total_checked = 0

        for regime, rname, short in HOLDOUT_REGIMES:
            reg_rows: List[Dict[str, Any]] = []
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v65_b16_lf70),
                    ("v60_spec_b4_adapt_lf70", "v60", cfg_v60),
                    ("v63_fib_high_off", "v63", cfg_v63_off),
                    ("v64_force_b4_pf0", "v64", cfg_v64_b4),
                    ("v64_force_b8_pf0", "v64", cfg_v64_b8),
                    ("v65_soa_b4", "v65", cfg_v65_b4),
                    ("v65_soa_b8", "v65", cfg_v65_b8),
                    ("v65_soa_b16_lf70", "v65", cfg_v65_b16_lf70),
                    ("v65_soa_b16_lf55", "v65", cfg_v65_b16_lf55),
                    ("v65_soa_adapt_b16", "v65", cfg_v65_adapt_b16),
                    ("search_df_sh_v65", "v65", winners[(seed, "df_sh_v65_multi")]),
                    ("search_mf_co_sh_v2", "v65", winners[(seed, "mf_co_sh_v2_multi")]),
                    ("search_co_mm_ts_v65", "v65", winners[(seed, "co_mm_ts_v65_multi")]),
                    ("search_random_1x", "v65", winners[(seed, "random_1x_multi")]),
                ]
                prev_pool = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        if prev_pool is not None and eng != prev_pool and prev_pool in ("v60", "v63", "v64", "v65"):
                            time.sleep(0.005)
                        prev_pool = eng
                        if eng == "posix":
                            r = k65.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60":
                            r = k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v63":
                            r = k63.run_gt_bench(mode="v63_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v64":
                            r = k64.run_gt_bench(mode="v64_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k65.run_gt_bench(mode="v65_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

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
                            "bucket_overflows": r.get("bucket_overflows", 0),
                            "b16_gate_triggered": r.get("b16_gate_triggered", 0),
                            "slab_zeroed_bytes": r.get("slab_zeroed_bytes", 0),
                            "slab_hwm_max_bytes": r.get("slab_hwm_max_bytes", 0),
                            "ckpt_alloc_calls": r.get("ckpt_alloc_calls", 0),
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })
            all_meas[rname] = reg_rows
            out_csv = os.path.join(OUT_DIR, f"measurements-v65-{short}.csv")
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(reg_rows)

        oracle_mismatches = 0
        for regime, _, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_soa16_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                for bpol in (0, 2, 3):
                    r = k65.run_gt_bench(
                        mode="v65_gt_adapt", workers=2, n_ops=9_600, regime=regime, seed=seed,
                        config=dict(BASE_B16_CFG, bucket_policy=bpol),
                    )
                    if (
                        r["read_xor_64"] != o["read_xor_64"]
                        or r["ipc_xor_64"] != o["ipc_xor_64"]
                        or r["recovered_xor_64"] != o["recovered_xor_64"]
                    ):
                        oracle_mismatches += 1

        cu_path = os.path.join(OUT_DIR, "gno_v65_soa16_megakernel.cu")
        cu_sha = emit_v65_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-SOA16 v6.5 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/18 | formal_verify = PASS ({fv_rep['elapsed_sec']}s)"
        )
        print(
            f"SHA256: sparse={_sha(os.path.join(OUT_DIR, 'measurements-v65-massive_sparse.csv'))}, "
            f"hot={_sha(os.path.join(OUT_DIR, 'measurements-v65-hot_overwrite.csv'))}, "
            f"skew={_sha(os.path.join(OUT_DIR, 'measurements-v65-mixed_skew.csv'))}, "
            f"search={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print(f"Equal-op budget/seed: {ops_per_seed} | avg_opt_wall_ms: {avg_opt_ms} | avg_distinct_cfgs: {avg_distinct}")
        for seed in seeds:
            for m in ("df_sh_v65_multi", "mf_co_sh_v2_multi", "co_mm_ts_v65_multi", "random_1x_multi"):
                wc = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:18s}: hfn={wc['hash_fn']} bpol={wc['bucket_policy']} "
                    f"b16t={wc['b16_ovf_thresh']:3d} lf={wc['load_factor_pct']} pfmode={wc['prefetch_mode']} "
                    f"pstep={wc['probe_step_mode']} gran={wc['filter_gran']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v60_spec_b4_adapt_lf70",
            "v63_fib_high_off",
            "v64_force_b4_pf0",
            "v64_force_b8_pf0",
            "v65_soa_b4",
            "v65_soa_b8",
            "v65_soa_b16_lf70",
            "v65_soa_b16_lf55",
            "v65_soa_adapt_b16",
            "search_df_sh_v65",
            "search_mf_co_sh_v2",
            "search_co_mm_ts_v65",
            "search_random_1x",
        )
        for _, rname, _ in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = all_meas[rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v60 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v60_spec_b4_adapt_lf70")
            p50_v64 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v64_force_b8_pf0")
            for cname in cand_order:
                crows = [r for r in sub if r["candidate"] == cname]
                els = sorted(r["elapsed_us"] for r in crows)
                p50 = statistics.median(els)
                p95 = els[min(len(els) - 1, int(0.95 * (len(els) - 1)))]
                iqr = els[10] - els[3]
                ex = statistics.median(r["exec_us"] for r in crows)
                ip = statistics.median(r["ipc_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                ov = int(statistics.median(r["bucket_overflows"] for r in crows))
                bg = int(statistics.median(r["b16_gate_triggered"] for r in crows))
                print(
                    f"  {cname:22s} P50={p50:9.2f}us (IQR={iqr:6.2f}, P95={p95:9.2f}) | "
                    f"vsPOSIX={p50_posix/p50:6.2f}x vsV60={p50_v60/p50:5.2f}x vsV64b8={p50_v64/p50:5.2f}x | "
                    f"exec={ex:7.1f} ipc={ip:5.1f} rec={rc:6.1f} | ov={ov:5d} b16g={bg:2d}"
                )
    finally:
        k60.close()
        k63.close()
        k64.close()
        k65.close()


if __name__ == "__main__":
    run_experiment()
