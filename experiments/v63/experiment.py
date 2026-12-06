"""GPU-Native OS v6.3 (`GNO-HASH`) Full Experiment, Hash/Specialization Ablation & Equal-Op MF-CO-SH v2 Search Suite.

Compares POSIX baseline, unmodified v6.0 (`v60_spec_b4_adapt_lf70`), v6.2 (`v62_gt_adapt_g64_pf8`),
and v6.3 (`v63_fib_low_adapt`, `v63_fib_high_adapt`, `v63_murmur3_adapt`, `v63_fib_high_b8`,
`v63_fib_high_off`) plus strict equal-op-budget (`432,000` training ops/seed) policy search comparing:
  - `mf_co_sh_v2_multi`  (9,600-op Stage-1 floor + 7-dim physical-knob D-opt/Ridge + conservative EB, zero unvisited extrapolation)
  - `mf_co_sh_v61_multi` (v6.1/v6.2 low-fidelity 4,800-op Stage-1 floor baseline on v6.3 space)
  - `co_mm_ts_multi`     (hierarchical Bayesian Thompson Sampling on v6.3 space, d=40)
  - `random_1x_multi`    (random search paired across regimes {0, 2})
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
from experiments.v62.runtime import GnoV62NativeKernel
from experiments.v63.formal_verify import run_all_verifications
from experiments.v63.runtime import (
    GnoV63NativeKernel,
    emit_v63_cuda_megakernel,
    eval_hash_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

DOMAINS_V63: Dict[str, Tuple[List[int], str]] = {
    "load_factor_pct": ([55, 70, 80], "lin"),
    "probe_step_mode": ([0, 1, 2], "cat3"),
    "filter_gran": ([1, 2], "bin"),
    "promote_thresh": ([8, 16, 32, 64], "log2"),
    "skew_mult": ([8, 12, 16, 24], "log2"),
    "rho_thresh_pct": ([125, 150, 200], "log2"),
    "pre_promote_rec": ([0, 1], "bin"),
    "headroom_pct": ([105, 120, 140], "lin"),
    "hash_fn": ([0, 1, 2, 3], "cat4"),
    "ipc_ring_bits": ([6, 8, 10], "lin"),
    "prefetch_mode": ([0, 1, 2], "cat3"),
    "prefetch_dist": ([4, 8], "bin_pf"),
    "pf_gate_pages": ([32, 64, 128], "log2_ad"),
    "adaptive_b8_mode": ([0, 1, 2], "cat3"),
}

SEARCH_SPACE_V63: Dict[str, List[int]] = {k: v[0] for k, v in DOMAINS_V63.items()}
PARAM_NAMES_V63: List[str] = list(SEARCH_SPACE_V63.keys())

BASE_HASH_CFG: Dict[str, int] = {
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
    "prefetch_mode": 2,
    "prefetch_dist": 8,
    "pf_gate_pages": 64,
    "adaptive_b8_mode": 2,
}
BASE_MURMUR_OFF_CFG: Dict[str, int] = dict(BASE_HASH_CFG, hash_fn=1, prefetch_mode=0)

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

_ORD_STATS_V63: Dict[str, Tuple[float, float]] = {}
for _k, (_vals, _kind) in DOMAINS_V63.items():
    if _kind in ("lin", "log2", "log2_ad"):
        _xs = [math.log2(v) if _kind.startswith("log2") else float(v) for v in _vals]
        _mu = sum(_xs) / len(_xs)
        _sd = math.sqrt(sum((x - _mu) ** 2 for x in _xs) / len(_xs))
        _ORD_STATS_V63[_k] = (_mu, _sd)


def _encode_phi_v63(cfg: Dict[str, int]) -> List[float]:
    pf_mode = cfg["prefetch_mode"]
    phi: List[float] = []
    for k in PARAM_NAMES_V63:
        vals, kind = DOMAINS_V63[k]
        v = cfg[k]
        if kind == "lin":
            mu, sd = _ORD_STATS_V63[k]
            phi.append((float(v) - mu) / sd)
        elif kind == "log2":
            mu, sd = _ORD_STATS_V63[k]
            phi.append((math.log2(v) - mu) / sd)
        elif kind == "log2_ad":
            mu, sd = _ORD_STATS_V63[k]
            phi.append((math.log2(v) - mu) / sd if pf_mode == 2 else 0.0)
        elif kind == "bin":
            phi.append(-1.0 if v == vals[0] else 1.0)
        elif kind == "bin_pf":
            phi.append((-1.0 if v == vals[0] else 1.0) if pf_mode != 0 else 0.0)
        elif kind == "cat3":
            phi.extend(_SIMPLEX3[vals.index(v)])
        elif kind == "cat4":
            phi.extend(_SIMPLEX4[vals.index(v)])
    return phi


def _encode_phi_phys_v63(cfg: Dict[str, int]) -> List[float]:
    """7-dim physical-knob basis (d=7 < n=10 Stage-1 samples) for MF-CO-SH v2."""
    mu_lf, sd_lf = _ORD_STATS_V63["load_factor_pct"]
    z_lf = (float(cfg["load_factor_pct"]) - mu_lf) / sd_lf
    is_b8 = 1.0 if cfg["adaptive_b8_mode"] == 1 else 0.0
    is_ab8 = 1.0 if cfg["adaptive_b8_mode"] == 2 else 0.0
    is_fh = 1.0 if cfg["hash_fn"] == 3 else 0.0
    is_m3 = 1.0 if cfg["hash_fn"] == 1 else 0.0
    is_pf = 1.0 if cfg["prefetch_mode"] != 0 else 0.0
    return [1.0, z_lf, is_b8, is_ab8, is_fh, is_m3, is_pf]


PHI_MAIN_DIM_V63 = len(_encode_phi_v63(BASE_HASH_CFG))  # 19


def _encode_psi_hier(phi: List[float], regime: int) -> List[float]:
    is_r0 = 1.0 if regime == 0 else 0.0
    is_r2 = 1.0 - is_r0
    s = 1.0 if regime == 0 else -1.0
    return [is_r0, is_r2] + phi + [s * x for x in phi]


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES_V63)


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(SEARCH_SPACE_V63[p]) for p in PARAM_NAMES_V63}


def _sample_stratified_pool_v63(rng: random.Random, n_total: int = 512) -> List[Dict[str, int]]:
    pool = [dict(BASE_HASH_CFG), dict(BASE_MURMUR_OFF_CFG)]
    quotas = [(3, 200), (1, 160), (0, 75), (2, n_total - 2 - 200 - 160 - 75)]
    for hfn, count in quotas:
        for _ in range(count):
            c = _sample_random_cfg(rng)
            c["hash_fn"] = hfn
            pool.append(c)
    return pool


def _eval_v63(k: GnoV63NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_gt_bench(mode="v63_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)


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
    """Heavily regularized 7-dim Ridge EB strictly on evaluated Stage-1 candidates (zero unvisited extrapolation)."""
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


class COMMTSOptimizerV63:
    """Vectorized NumPy CO-MM-TS on 14-knob v6.3 space (psi = 2 + 2*19 = 40)."""

    def __init__(self, candidates: List[Dict[str, int]], base_cfg: Dict[str, int], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.candidates = [dict(base_cfg)] + [c for c in candidates if c != base_cfg]
        phis = [_encode_phi_v63(c) for c in self.candidates]
        self.psis = {
            r: np.asarray([_encode_psi_hier(p, r) for p in phis], dtype=np.float64) for r in (0, 2)
        }
        self.d = 2 + 2 * PHI_MAIN_DIM_V63
        self.lam0 = np.asarray([0.01, 0.01] + [0.75] * PHI_MAIN_DIM_V63 + [3.0] * PHI_MAIN_DIM_V63, dtype=np.float64)
        self.a0 = 4.0
        self.b0 = 4.0 * (0.04 ** 2)
        self.eta = 0.25
        self.X_rows: List[np.ndarray] = []
        self.y_vals: List[float] = []
        self.obs_map: Dict[Tuple[int, int], List[float]] = {}
        self._init_queue = self._build_init_queue(seed)

    def _build_init_queue(self, seed: int) -> List[Tuple[int, int, str]]:
        Phi = np.hstack([np.ones((len(self.candidates), 1)), np.asarray([_encode_phi_v63(c) for c in self.candidates])])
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
        "composite_y": round(y, 5),
        **{p: cfg[p] for p in PARAM_NAMES_V63},
    }


def run_policy_search_equal_ops(
    k: GnoV63NativeKernel, seeds: List[int],
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float], Dict[str, int]]:
    train_regimes = (0, 2)
    methods = ("mf_co_sh_v2_multi", "mf_co_sh_v61_multi", "co_mm_ts_multi", "random_1x_multi")
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    opt_wall_ms = {m: 0.0 for m in methods}
    distinct_cfgs: Dict[str, List[int]] = {m: [] for m in methods}
    total_ops_used = {m: 0 for m in methods}

    for seed in seeds:
        train_seed = seed + 100
        anchors: Dict[Tuple[int, int], Tuple[float, float]] = {}
        for f_ops in (4_800, 9_600, 14_400, 19_200, 20_400, 24_000):
            for r in train_regimes:
                rep = _eval_v63(k, BASE_HASH_CFG, regime=r, n_ops=f_ops, seed=train_seed)
                anchors[(f_ops, r)] = (rep["elapsed_us"], float(rep["written_bytes"]))

        pool_rng = random.Random(seed * 97 + 11)
        pool = _sample_stratified_pool_v63(pool_rng, n_total=512)
        Phi_phys = np.asarray([_encode_phi_phys_v63(c) for c in pool], dtype=np.float64)
        Phi_main = np.hstack([np.ones((len(pool), 1)), np.asarray([_encode_phi_v63(c) for c in pool], dtype=np.float64)])

        # ------------------------------------------------------------------
        # 1) mf_co_sh_v2_multi: 10*2*9600 + 3*2*14400 + 2*2*2*19200 = 432,000
        # ------------------------------------------------------------------
        t_opt = 0.0
        t0 = time.perf_counter()
        s1_idx = _select_d_optimal_np(Phi_phys, k=10, seed=seed * 31 + 3, anchor_idxs=[0, 1])
        t_opt += (time.perf_counter() - t0) * 1000.0

        s1_y0, s1_y2 = [], []
        step = 0
        for idx in s1_idx:
            cfg = pool[idx]
            ym = {}
            for r in train_regimes:
                rep = _eval_v63(k, cfg, regime=r, n_ops=9_600, seed=train_seed)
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
                rep = _eval_v63(k, cfg, regime=r, n_ops=14_400, seed=train_seed)
                y = _composite_y(rep, *anchors[(14_400, r)])
                ym[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_v2_multi", step, "s2_14400", r, 14_400, cfg, rep, y))
                step += 1
                total_ops_used["mf_co_sh_v2_multi"] += 14_400
            sc = max(ym[0], ym[2]) + 0.25 * 0.5 * (ym[0] + ym[2])
            s2_scores.append((sc, idx))
        s2_scores.sort(key=lambda t: t[0])
        s3_idx = [s2_scores[0][1], s2_scores[1][1]]

        s3_ys: Dict[int, Dict[int, List[float]]] = {idx: {0: [], 2: []} for idx in s3_idx}
        for order_i, order in enumerate((s3_idx, list(reversed(s3_idx)))):
            for idx in order:
                cfg = pool[idx]
                for r in train_regimes:
                    rep = _eval_v63(k, cfg, regime=r, n_ops=19_200, seed=train_seed)
                    y = _composite_y(rep, *anchors[(19_200, r)])
                    s3_ys[idx][r].append(y)
                    rows.append(_make_search_row(seed, "mf_co_sh_v2_multi", step, f"s3_abba_{order_i}", r, 19_200, cfg, rep, y))
                    step += 1
                    total_ops_used["mf_co_sh_v2_multi"] += 19_200

        t0 = time.perf_counter()
        best_v2 = min(
            s3_idx,
            key=lambda idx: max(statistics.mean(s3_ys[idx][0]), statistics.mean(s3_ys[idx][2]))
            + 0.25 * 0.5 * (statistics.mean(s3_ys[idx][0]) + statistics.mean(s3_ys[idx][2])),
        )
        winners[(seed, "mf_co_sh_v2_multi")] = dict(pool[best_v2])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["mf_co_sh_v2_multi"] += t_opt
        distinct_cfgs["mf_co_sh_v2_multi"].append(len(set(s1_idx)))

        # ------------------------------------------------------------------
        # 2) mf_co_sh_v61_multi: 16*2*4800 + 4*2*14400 + 2*2*2*20400 = 432,000
        # ------------------------------------------------------------------
        t_opt = 0.0
        t0 = time.perf_counter()
        v61_s1 = _select_d_optimal_np(Phi_main, k=16, seed=seed * 53 + 7, anchor_idxs=[0])
        t_opt += (time.perf_counter() - t0) * 1000.0

        v61_scores = []
        step = 0
        for idx in v61_s1:
            cfg = pool[idx]
            ym = {}
            for r in train_regimes:
                rep = _eval_v63(k, cfg, regime=r, n_ops=4_800, seed=train_seed)
                y = _composite_y(rep, *anchors[(4_800, r)])
                ym[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_v61_multi", step, "s1_4800", r, 4_800, cfg, rep, y))
                step += 1
                total_ops_used["mf_co_sh_v61_multi"] += 4_800
            v61_scores.append((max(ym[0], ym[2]) + 0.25 * 0.5 * (ym[0] + ym[2]), idx))
        v61_scores.sort(key=lambda t: t[0])
        v61_s2 = [idx for _, idx in v61_scores[:4]]

        v61_s2_sc = []
        for idx in v61_s2:
            cfg = pool[idx]
            ym = {}
            for r in train_regimes:
                rep = _eval_v63(k, cfg, regime=r, n_ops=14_400, seed=train_seed)
                y = _composite_y(rep, *anchors[(14_400, r)])
                ym[r] = y
                rows.append(_make_search_row(seed, "mf_co_sh_v61_multi", step, "s2_14400", r, 14_400, cfg, rep, y))
                step += 1
                total_ops_used["mf_co_sh_v61_multi"] += 14_400
            v61_s2_sc.append((max(ym[0], ym[2]) + 0.25 * 0.5 * (ym[0] + ym[2]), idx))
        v61_s2_sc.sort(key=lambda t: t[0])
        v61_s3 = [v61_s2_sc[0][1], v61_s2_sc[1][1]]

        v61_s3_ys: Dict[int, Dict[int, List[float]]] = {idx: {0: [], 2: []} for idx in v61_s3}
        for order_i, order in enumerate((v61_s3, list(reversed(v61_s3)))):
            for idx in order:
                cfg = pool[idx]
                for r in train_regimes:
                    rep = _eval_v63(k, cfg, regime=r, n_ops=20_400, seed=train_seed)
                    y = _composite_y(rep, *anchors[(20_400, r)])
                    v61_s3_ys[idx][r].append(y)
                    rows.append(_make_search_row(seed, "mf_co_sh_v61_multi", step, f"s3_abba_{order_i}", r, 20_400, cfg, rep, y))
                    step += 1
                    total_ops_used["mf_co_sh_v61_multi"] += 20_400

        t0 = time.perf_counter()
        best_v61 = min(
            v61_s3,
            key=lambda idx: max(statistics.mean(v61_s3_ys[idx][0]), statistics.mean(v61_s3_ys[idx][2]))
            + 0.25 * 0.5 * (statistics.mean(v61_s3_ys[idx][0]) + statistics.mean(v61_s3_ys[idx][2])),
        )
        winners[(seed, "mf_co_sh_v61_multi")] = dict(pool[best_v61])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["mf_co_sh_v61_multi"] += t_opt
        distinct_cfgs["mf_co_sh_v61_multi"].append(len(set(v61_s1)))

        # ------------------------------------------------------------------
        # 3) co_mm_ts_multi (18 * 24,000 = 432,000 ops)
        # ------------------------------------------------------------------
        t_opt = 0.0
        t0 = time.perf_counter()
        opt = COMMTSOptimizerV63(pool, BASE_HASH_CFG, seed=seed * 71 + 3)
        t_opt += (time.perf_counter() - t0) * 1000.0
        seen_co = set()
        for step in range(18):
            t0 = time.perf_counter()
            c_idx, r, stage = opt.select_next(step)
            t_opt += (time.perf_counter() - t0) * 1000.0
            cfg = opt.candidates[c_idx]
            rep = _eval_v63(k, cfg, regime=r, n_ops=24_000, seed=train_seed)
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
        # 4) random_1x_multi (9 pairs * 2 regimes * 24,000 = 432,000 ops)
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
                rep = _eval_v63(k, cfg, regime=r, n_ops=24_000, seed=train_seed)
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
    k62 = GnoV62NativeKernel()
    k63 = GnoV63NativeKernel()
    try:
        seeds = [3101, 3102]
        repeats = 7
        n_ops = 184_320

        # Warmup persistent pools
        k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k62.run_gt_bench(mode="v62_gt_b4", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k63.run_gt_bench(mode="v63_gt_adapt", workers=2, n_ops=9_600, regime=1, seed=3101)

        winners, search_rows, avg_opt_ms, avg_distinct, ops_per_seed = run_policy_search_equal_ops(k63, seeds=seeds)

        search_csv = os.path.join(OUT_DIR, "search-v63.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v60 = {
            k: v for k, v in BASE_HASH_CFG.items()
            if k not in ("prefetch_mode", "prefetch_dist", "pf_gate_pages", "adaptive_b8_mode")
        }
        cfg_v60["hash_fn"] = 0
        cfg_v62_adapt = dict(BASE_HASH_CFG, hash_fn=0, prefetch_mode=2, prefetch_dist=8, pf_gate_pages=64, adaptive_b8_mode=0)
        cfg_v63_fib_low = dict(BASE_HASH_CFG, hash_fn=0)
        cfg_v63_fib_high = dict(BASE_HASH_CFG, hash_fn=3)
        cfg_v63_murmur3 = dict(BASE_HASH_CFG, hash_fn=1)
        cfg_v63_fib_high_b8 = dict(BASE_HASH_CFG, hash_fn=3, adaptive_b8_mode=1)
        cfg_v63_fib_high_off = dict(BASE_HASH_CFG, hash_fn=3, prefetch_mode=0)

        all_meas: Dict[str, List[Dict[str, Any]]] = {}
        mismatches = 0
        total_checked = 0

        for regime, rname, short in HOLDOUT_REGIMES:
            reg_rows: List[Dict[str, Any]] = []
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v63_fib_high),
                    ("v60_spec_b4_adapt_lf70", "v60", cfg_v60),
                    ("v62_gt_adapt_g64_pf8", "v62_b4", cfg_v62_adapt),
                    ("v63_fib_low_adapt", "v63_adapt", cfg_v63_fib_low),
                    ("v63_fib_high_adapt", "v63_adapt", cfg_v63_fib_high),
                    ("v63_murmur3_adapt", "v63_adapt", cfg_v63_murmur3),
                    ("v63_fib_high_b8", "v63_adapt", cfg_v63_fib_high_b8),
                    ("v63_fib_high_off", "v63_adapt", cfg_v63_fib_high_off),
                    ("search_mf_co_sh_v2", "v63_adapt", winners[(seed, "mf_co_sh_v2_multi")]),
                    ("search_mf_co_sh_v61", "v63_adapt", winners[(seed, "mf_co_sh_v61_multi")]),
                    ("search_co_mm_ts", "v63_adapt", winners[(seed, "co_mm_ts_multi")]),
                    ("search_random_1x", "v63_adapt", winners[(seed, "random_1x_multi")]),
                ]
                prev_pool = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        cur_pool = "v60" if eng == "v60" else ("v62" if eng == "v62_b4" else ("posix" if eng == "posix" else "v63"))
                        if prev_pool is not None and cur_pool != prev_pool and prev_pool in ("v60", "v62", "v63"):
                            time.sleep(0.005)
                        prev_pool = cur_pool
                        if eng == "posix":
                            r = k63.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60":
                            r = k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v62_b4":
                            r = k62.run_gt_bench(mode="v62_gt_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k63.run_gt_bench(mode="v63_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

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
                            "bucket_overflows": r.get("bucket_overflows", 0),
                            "hash_fn_used": r.get("hash_fn_used", 0),
                            "hash_fastpath_dispatches": r.get("hash_fastpath_dispatches", 0),
                            "hash_fallback_dispatches": r.get("hash_fallback_dispatches", 0),
                            "bucket_shift_min": r.get("bucket_shift_min", 0),
                            "bucket_shift_max": r.get("bucket_shift_max", 0),
                            "pf_gate_enabled_asids": r.get("pf_gate_enabled_asids", 0),
                            "pf_gate_bypassed_asids": r.get("pf_gate_bypassed_asids", 0),
                            "ckpt_alloc_calls": r.get("ckpt_alloc_calls", 0),
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })
            all_meas[rname] = reg_rows
            out_csv = os.path.join(OUT_DIR, f"measurements-v63-{short}.csv")
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(reg_rows)

        oracle_mismatches = 0
        for regime, _, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_hash_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                for hfn in (0, 1, 3):
                    r = k63.run_gt_bench(
                        mode="v63_gt_adapt", workers=2, n_ops=9_600, regime=regime, seed=seed,
                        config=dict(BASE_HASH_CFG, hash_fn=hfn),
                    )
                    if (
                        r["read_xor_64"] != o["read_xor_64"]
                        or r["ipc_xor_64"] != o["ipc_xor_64"]
                        or r["recovered_xor_64"] != o["recovered_xor_64"]
                    ):
                        oracle_mismatches += 1

        cu_path = os.path.join(OUT_DIR, "gno_v63_hash_megakernel.cu")
        cu_sha = emit_v63_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-HASH v6.3 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/18 | formal_verify = PASS ({fv_rep['elapsed_sec']}s)"
        )
        print(
            f"SHA256: sparse={_sha(os.path.join(OUT_DIR, 'measurements-v63-massive_sparse.csv'))}, "
            f"hot={_sha(os.path.join(OUT_DIR, 'measurements-v63-hot_overwrite.csv'))}, "
            f"skew={_sha(os.path.join(OUT_DIR, 'measurements-v63-mixed_skew.csv'))}, "
            f"search={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print(f"Equal-op budget/seed: {ops_per_seed} | avg_opt_wall_ms: {avg_opt_ms} | avg_distinct_cfgs: {avg_distinct}")
        for seed in seeds:
            for m in ("mf_co_sh_v2_multi", "mf_co_sh_v61_multi", "co_mm_ts_multi", "random_1x_multi"):
                wc = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:20s}: hfn={wc['hash_fn']} ab8={wc['adaptive_b8_mode']} "
                    f"lf={wc['load_factor_pct']} pfmode={wc['prefetch_mode']} pfdist={wc['prefetch_dist']} "
                    f"pfgate={wc['pf_gate_pages']} pstep={wc['probe_step_mode']} gran={wc['filter_gran']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v60_spec_b4_adapt_lf70",
            "v62_gt_adapt_g64_pf8",
            "v63_fib_low_adapt",
            "v63_fib_high_adapt",
            "v63_murmur3_adapt",
            "v63_fib_high_b8",
            "v63_fib_high_off",
            "search_mf_co_sh_v2",
            "search_mf_co_sh_v61",
            "search_co_mm_ts",
            "search_random_1x",
        )
        for _, rname, _ in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = all_meas[rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v60 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v60_spec_b4_adapt_lf70")
            p50_v62 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v62_gt_adapt_g64_pf8")
            for cname in cand_order:
                crows = [r for r in sub if r["candidate"] == cname]
                els = sorted(r["elapsed_us"] for r in crows)
                p50 = statistics.median(els)
                p95 = els[min(len(els) - 1, int(0.95 * (len(els) - 1)))]
                iqr = els[10] - els[3]
                ex = statistics.median(r["exec_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                ov = int(statistics.median(r["bucket_overflows"] for r in crows))
                fp = int(statistics.median(r["hash_fastpath_dispatches"] for r in crows))
                print(
                    f"  {cname:24s} P50={p50:9.2f}us (IQR={iqr:6.2f}, P95={p95:9.2f}) | "
                    f"vsPOSIX={p50_posix/p50:6.2f}x vsV60={p50_v60/p50:5.2f}x vsV62={p50_v62/p50:5.2f}x | "
                    f"exec={ex:7.1f} rec={rc:7.1f} | ov={ov:5d} fp={fp:2d}"
                )
    finally:
        k60.close()
        k62.close()
        k63.close()


if __name__ == "__main__":
    run_experiment()
