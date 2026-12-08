"""GPU-Native OS v7.0 (`GNO-ROBUST16`) Full Experiment, Dense-Hot/RecFast Ablation & Huber-IRLS Search Suite.

Compares POSIX baseline, v6.0 (`v60_gt_b4`), v6.5 Split-SoA (`v65_soa16_b16`), v6.8 (`v68_p1_r1_b16`),
v6.9 (`v69_d1_i1_b16`), and v7.0 Dense-Hot Speculative Batching / Branchless Fast Recovery
(`v70_dh0_rf0_b16`, `v70_dh1_rf0_b16`, `v70_dh0_rf1_b16`, `v70_dh1_rf1_b16`,
`v70_dh1_rf1_b16_lf55`, `v70_dh1_rf1_adapt`)
plus strict equal-op-budget (`460,800` training ops/seed, all `n_ops % 960 == 0`) 25-knob policy search comparing:
  - `oa_df_sh_rob_v70_multi`  (17-dim `Phi_phys_v70` / 19-dim `Psi_phys_v70`, Huber-IRLS + full-pool consensus `f1` + weight-adaptive EB OA `f2` + Huber-weighted Stage-2 ABBA combine: 8*3*15,360 + 2*3*15,360 = 460,800 ops EXACT)
  - `oa_df_sh_v69_multi`      (v6.9 raw unweighted Stage-1 `_promote_stage2_eb(alpha_eb=0.15)` + unweighted Stage-1/2 mean on same pool: 8*3*15,360 + 2*3*15,360 = 460,800 ops EXACT)
  - `co_mm_ts_phys_v70_multi` (Physical-Basis Hierarchical Bayesian TS, shared-slope `d = 3 + 16 = 19` on `Psi_phys_v70`: 30*15,360 = 460,800 ops EXACT)
  - `random_1x_multi`         (Uniform random search across regimes {0, 1, 2}: 10*3*15,360 = 460,800 ops EXACT)
across 3 unseen large-scale holdout regimes (`N = 184,320`, `E = 8`, 2 seeds x 7 ABBA repeats = 14 samples/candidate).
"""
import csv
import hashlib
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import qmc

from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v65.runtime import GnoV65NativeKernel
from experiments.v68.runtime import GnoV68NativeKernel
from experiments.v69.runtime import GnoV69NativeKernel
from experiments.v70.runtime import (
    DEFAULT_GT_CONFIG,
    GnoV70NativeKernel,
    MODE_MAP,
    emit_v70_cuda_megakernel,
    eval_robust16_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ALPHA_OVF_US_PER_KOP = 18.0
TRAIN_REGIMES: Tuple[int, int, int] = (0, 1, 2)
TRAIN_N_OPS = 15_360       # 16 * 960 -> 10 * 3 * 15,360 = 460,800 ops/seed EXACT
EQUAL_OP_BUDGET = 460_800

DOMAINS_V70: Dict[str, Tuple[List[int], str]] = {
    "load_factor_pct":     ([55, 70, 80],        "lin"),
    "probe_step_mode":     ([0, 1, 2],           "cat3"),
    "filter_gran":         ([1, 2],              "bin"),
    "promote_thresh":      ([8, 16, 32, 64],     "log2"),
    "skew_mult":           ([8, 12, 16, 24],     "log2"),
    "rho_thresh_pct":      ([125, 150, 200],     "log2"),
    "pre_promote_rec":     ([0, 1],              "bin"),
    "headroom_pct":        ([105, 120, 140],     "lin"),
    "hash_fn":             ([0, 1, 2, 3],        "cat4"),
    "ipc_ring_bits":       ([6, 8, 10],          "lin"),
    "prefetch_mode":       ([0, 1, 2],           "cat3"),
    "prefetch_dist":       ([4, 8],              "bin_pf"),
    "pf_gate_pages":       ([32, 64, 128],       "log2_ad"),
    "bucket_policy":       ([0, 1, 2, 3],        "cat4"),
    "b16_ovf_thresh":      ([16, 32, 64, 128],   "log2_ab16"),
    "pipe_mode":           ([0, 1, 2],           "cat3"),
    "unique_rec_fastpath": ([0, 1],              "bin"),
    "cmpge_live_mode":     ([0, 1],              "bin"),
    "flat_root_mode":      ([0, 1],              "bin"),
    "parent_df_spec_mode": ([0, 1],              "bin"),
    "rec_batch16_mode":    ([0, 1],              "bin"),
    "dense_opt_mode":      ([0, 1],              "bin"),
    "ipc_rec_opt_mode":    ([0, 1],              "bin"),
    "dense_hot_spec_mode": ([0, 1],              "bin"),
    "rec_fast_opt_mode":   ([0, 1],              "bin"),
}

SEARCH_SPACE_V70: Dict[str, List[int]] = {k: v[0] for k, v in DOMAINS_V70.items()}
PARAM_NAMES_V70: List[str] = list(SEARCH_SPACE_V70.keys())

BASE_ROBUST16_CFG: Dict[str, int] = {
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
    "pipe_mode": 0,
    "unique_rec_fastpath": 1,
    "cmpge_live_mode": 1,
    "flat_root_mode": 1,
    "parent_df_spec_mode": 1,
    "rec_batch16_mode": 1,
    "dense_opt_mode": 1,
    "ipc_rec_opt_mode": 1,
    "dense_hot_spec_mode": 1,
    "rec_fast_opt_mode": 1,
}
BASE_ADAPT_ROBUST16_CFG: Dict[str, int] = dict(BASE_ROBUST16_CFG, bucket_policy=3)

HOLDOUT_REGIMES: List[Tuple[int, str, str]] = [
    (1, "massive_sparse_ipc_8ckpt", "massive_sparse"),
    (2, "hot_overwrite_ipc_8ckpt", "hot_overwrite"),
    (0, "mixed_skew_ipc_8ckpt", "mixed_skew"),
]

_ORD_STATS_V70: Dict[str, Tuple[float, float]] = {}
for _k, (_vals, _kind) in DOMAINS_V70.items():
    if _kind in ("lin", "log2", "log2_ad", "log2_ab16"):
        _xs = [math.log2(v) if _kind.startswith("log2") else float(v) for v in _vals]
        _mu = sum(_xs) / len(_xs)
        _sd = math.sqrt(sum((x - _mu) ** 2 for x in _xs) / len(_xs))
        _ORD_STATS_V70[_k] = (_mu, _sd)


def _encode_phi_phys_base8(cfg: Dict[str, int]) -> List[float]:
    """8-dim shared physical-knob basis."""
    mu_lf, sd_lf = _ORD_STATS_V70["load_factor_pct"]
    z_lf = (float(cfg["load_factor_pct"]) - mu_lf) / sd_lf
    is_b8 = 1.0 if cfg["bucket_policy"] == 1 else 0.0
    is_b16 = 1.0 if cfg["bucket_policy"] == 2 else 0.0
    is_ab16 = 1.0 if cfg["bucket_policy"] == 3 else 0.0
    is_fh = 1.0 if cfg["hash_fn"] == 3 else 0.0
    is_pf = 1.0 if cfg["prefetch_mode"] != 0 else 0.0
    is_sec64 = 1.0 if cfg["filter_gran"] == 2 else 0.0
    return [1.0, z_lf, is_b8, is_b16, is_ab16, is_fh, is_pf, is_sec64]


def _ovf_prior_per_kops(cfg: Dict[str, int]) -> float:
    """Deterministic structural overflow prior (per 1k ops)."""
    lanes_map = {0: 4.0, 1: 8.0, 2: 16.0, 3: 12.0}
    lanes = lanes_map.get(cfg["bucket_policy"], 4.0)
    lf = float(cfg["load_factor_pct"]) / 100.0
    return math.exp(5.0 * lf) / (lanes * lanes)


def _encode_phi_phys_v70(cfg: Dict[str, int], ovf_per_kops: Optional[float] = None) -> List[float]:
    """17-dim v7.0 overflow-aware physical basis: v6.9's 15-dim + `dense_hot_spec_mode` + `rec_fast_opt_mode`."""
    base8 = _encode_phi_phys_base8(cfg)
    ovf_val = _ovf_prior_per_kops(cfg) if ovf_per_kops is None else max(float(ovf_per_kops), 0.0)
    return base8 + [
        1.0 if cfg["cmpge_live_mode"] else 0.0,
        1.0 if cfg["flat_root_mode"] else 0.0,
        1.0 if cfg["parent_df_spec_mode"] else 0.0,
        1.0 if cfg["rec_batch16_mode"] else 0.0,
        1.0 if cfg["dense_opt_mode"] else 0.0,
        1.0 if cfg["ipc_rec_opt_mode"] else 0.0,
        1.0 if cfg["dense_hot_spec_mode"] else 0.0,
        1.0 if cfg["rec_fast_opt_mode"] else 0.0,
        math.log1p(ovf_val),
    ]


PHI_PHYS_DIM_V70 = len(_encode_phi_phys_v70(BASE_ROBUST16_CFG))     # 17
PSI_PHYS_DIM_V70 = 3 + (PHI_PHYS_DIM_V70 - 1)                       # 19 (3 regime intercepts + 16 physical/ovf slopes)


def _encode_psi_phys_shared_3r(phi_phys_17: List[float], regime: int) -> List[float]:
    """19-dim shared-slope physical-basis vector: 3 regime intercepts + 16 physical/ovf slopes."""
    is_r = [1.0 if regime == r else 0.0 for r in TRAIN_REGIMES]
    return is_r + phi_phys_17[1:]


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES_V70)


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(SEARCH_SPACE_V70[p]) for p in PARAM_NAMES_V70}


def _sample_stratified_pool_v70(rng: random.Random, n_total: int = 512) -> List[Dict[str, int]]:
    pool = [dict(BASE_ROBUST16_CFG), dict(BASE_ADAPT_ROBUST16_CFG)]
    quotas = [(3, 200), (1, 160), (0, 75), (2, n_total - 2 - 200 - 160 - 75)]
    for hfn, count in quotas:
        for _ in range(count):
            c = _sample_random_cfg(rng)
            c["hash_fn"] = hfn
            pool.append(c)
    return pool


def _eval_v70(k: GnoV70NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_gt_bench(mode="v70_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)


def _struct_elapsed_us(rep: Dict[str, Any], n_ops: int, alpha_ovf: float = ALPHA_OVF_US_PER_KOP) -> float:
    ovf_per_kops = 1000.0 * float(rep["bucket_overflows"]) / max(float(n_ops), 1.0)
    return float(rep["elapsed_us"]) + alpha_ovf * ovf_per_kops


def _composite_y(rep: Dict[str, Any], base_lat: float, base_wr: float, w_wa: float = 0.20) -> float:
    return (
        math.log(max(rep["elapsed_us"], 1.0) / max(base_lat, 1.0))
        + w_wa * math.log(max(rep["written_bytes"], 1.0) / max(base_wr, 1.0))
    )


def _composite_y_struct(
    rep: Dict[str, Any], base_struct_lat: float, base_wr: float, n_ops: int,
    w_wa: float = 0.20, alpha_ovf: float = ALPHA_OVF_US_PER_KOP,
) -> float:
    j_struct = _struct_elapsed_us(rep, n_ops=n_ops, alpha_ovf=alpha_ovf)
    return (
        math.log(max(j_struct, 1.0) / max(base_struct_lat, 1.0))
        + w_wa * math.log(max(rep["written_bytes"], 1.0) / max(base_wr, 1.0))
    )


def _minimax_j_multi(ys: List[float], eta: float = 0.25) -> float:
    return max(ys) + eta * (sum(ys) / len(ys))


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


def _promote_stage2_eb(
    X1: np.ndarray,
    s1_idx: List[int],
    Y1: np.ndarray,
    eta: float = 0.25,
    alpha_eb: float = 0.15,
    reg_val: float = 4.0,
    reg_last: Optional[float] = None,
    k_out: int = 2,
) -> List[int]:
    """v6.9 unweighted Empirical Bayes Stage-1 -> Stage-2 promotion using L2 ridge shrinkage."""
    d = X1.shape[1]
    reg = np.full(d, reg_val, dtype=np.float64)
    reg[0] = 1e-6
    if reg_last is not None and d > 1:
        reg[-1] = reg_last
    A = X1.T @ X1 + np.diag(reg)
    L = np.linalg.cholesky(A)
    W = np.linalg.solve(L.T, np.linalg.solve(L, X1.T @ Y1))
    Y_hat = X1 @ W
    Y_eb = (1.0 - alpha_eb) * Y1 + alpha_eb * Y_hat
    sc = np.max(Y_eb, axis=1) + eta * np.mean(Y_eb, axis=1)
    return [s1_idx[j] for j in np.argsort(sc)[:k_out]]


def _huber_reg_diag(d: int, lam_intercept: float, lam_phys: float, lam_ovf: float) -> np.ndarray:
    """Builds diagonal regularization vector for shared-slope Psi_phys_v70 (3 intercepts + phys slopes + ovf)."""
    lam = np.full(d, lam_phys, dtype=np.float64)
    n_int = min(3, d)
    lam[:n_int] = lam_intercept
    if d > n_int:
        lam[-1] = lam_ovf
    return lam


def _huber_penalized_obj(
    X: np.ndarray, y: np.ndarray, theta: np.ndarray, c_thresh: float, lam_diag: np.ndarray,
) -> float:
    """Exact penalized Huber objective J(theta) = sum_i ell_c(y_i - x_i^T theta) + 0.5 * theta^T Lambda theta."""
    r = np.abs(y - X @ theta)
    quad_mask = r <= c_thresh
    loss = np.where(quad_mask, 0.5 * (r ** 2), c_thresh * r - 0.5 * (c_thresh ** 2))
    return float(np.sum(loss) + 0.5 * np.sum(lam_diag * (theta ** 2)))


def fit_huber_irls(
    X: np.ndarray,
    y: np.ndarray,
    delta: float = 1.345,
    s_min: float = 0.05,
    lam_intercept: float = 1e-4,
    lam_phys: float = 1.5,
    lam_ovf: float = 0.75,
    max_iter: int = 25,
    tol: float = 1e-7,
) -> Tuple[np.ndarray, np.ndarray, int, List[float]]:
    """Deterministic Huber-IRLS (MM quadratic majorization) with frozen MAD scale.

    Minimizes the strictly convex penalized Huber objective:
      J(theta) = sum_i ell_c(y_i - x_i^T theta) + 0.5 * theta^T diag(lam) theta,
    where c = delta * s and s = max(1.4826 * MAD(r^(0)), s_min) is frozen after the
    initial L2 ridge fit so every IRLS step is an exact Majorization-Minimization (MM)
    descent step guaranteeing J(theta^(t+1)) <= J(theta^(t)).

    Returns:
      (theta, weights, n_iters, obj_trace)
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n, d = X.shape
    lam_diag = _huber_reg_diag(d, lam_intercept=lam_intercept, lam_phys=lam_phys, lam_ovf=lam_ovf)
    Lam = np.diag(lam_diag)

    # Initial L2 ridge fit for robust MAD scale estimation
    A0 = X.T @ X + Lam
    L0 = np.linalg.cholesky(A0)
    theta = np.linalg.solve(L0.T, np.linalg.solve(L0, X.T @ y))

    r0 = y - X @ theta
    med_r0 = float(np.median(r0))
    mad = float(np.median(np.abs(r0 - med_r0)))
    scale = max(1.4826 * mad, float(s_min))
    c_thresh = float(delta) * scale

    obj_trace: List[float] = [_huber_penalized_obj(X, y, theta, c_thresh, lam_diag)]
    n_iters = 0

    for it in range(1, max_iter + 1):
        resid = y - X @ theta
        abs_r = np.abs(resid)
        weights = np.where(abs_r <= c_thresh, 1.0, c_thresh / np.maximum(abs_r, 1e-15))

        Xw = X * weights[:, None]
        A = Xw.T @ X + Lam
        L = np.linalg.cholesky(A)
        theta_next = np.linalg.solve(L.T, np.linalg.solve(L, Xw.T @ y))

        n_iters = it
        step_norm = float(np.linalg.norm(theta_next - theta))
        theta = theta_next
        obj_trace.append(_huber_penalized_obj(X, y, theta, c_thresh, lam_diag))
        if step_norm <= tol:
            break

    final_abs_r = np.abs(y - X @ theta)
    final_weights = np.where(final_abs_r <= c_thresh, 1.0, c_thresh / np.maximum(final_abs_r, 1e-15))
    return theta, final_weights, n_iters, obj_trace


def _combine_stage2_huber(y_s1: Optional[float], y_s2: float, w_s1: float = 1.0) -> float:
    """Huber-weighted Stage-1/Stage-2 combine rule.

    When w_s1 == 1.0 (clean Stage-1 observation), reduces to exact unweighted mean (y_s1 + y_s2) / 2.
    When w_s1 << 1.0 (Stage-1 CFS spike), suppresses the corrupted Stage-1 sample quadratically
    so the clean Stage-2 ABBA measurement dominates.
    """
    if y_s1 is None:
        return float(y_s2)
    w_eff = float(w_s1) * float(w_s1)
    return (w_eff * float(y_s1) + float(y_s2)) / (w_eff + 1.0)


def _select_stage2_robust(
    pool_phi_phys: np.ndarray,
    s1_idx: List[int],
    Y1: np.ndarray,
    X1_phi_phys: Optional[np.ndarray] = None,
    eta: float = 0.25,
    alpha_eb_base: float = 0.15,
    delta: float = 1.345,
    s_min: float = 0.05,
    lam_intercept: float = 1e-4,
    lam_phys: float = 1.5,
    lam_ovf: float = 0.75,
) -> Tuple[List[int], Dict[int, Dict[int, float]], Dict[str, Any]]:
    """Selects 2 distinct Stage-2 ABBA finalists using Huber-IRLS on pooled Psi_phys_v70 (d = 19).

    Finalists:
      - f1: Full-pool surrogate-consensus finalist minimizing minimax(Y_hat_pool) across ALL pool configs.
      - f2: Weight-adaptive Empirical Bayes OA finalist among Stage-1 configs (distinct from f1),
            where obs_weight = (1 - alpha_eb_base) * w_huber^2 shrinks spiked Stage-1 observations
            to the Huber-IRLS surrogate while preserving v6.9 EB behavior (alpha=0.15) on clean points.

    Returns:
      (finalists=[f1, f2], s1_weights_map={pool_idx: {regime: w}}, meta_dict)
    """
    pool_phi_phys = np.asarray(pool_phi_phys, dtype=np.float64)
    Y1 = np.asarray(Y1, dtype=np.float64)
    k_s1 = len(s1_idx)
    phi_s1 = pool_phi_phys[s1_idx] if X1_phi_phys is None else np.asarray(X1_phi_phys, dtype=np.float64)

    # Build pooled shared-slope design matrix X_obs (k_s1 * 3, 19) and response y_obs (k_s1 * 3,)
    X_rows: List[List[float]] = []
    y_vals: List[float] = []
    for j in range(k_s1):
        phi_j = phi_s1[j].tolist()
        for ri, r in enumerate(TRAIN_REGIMES):
            X_rows.append(_encode_psi_phys_shared_3r(phi_j, r))
            y_vals.append(float(Y1[j, ri]))
    X_obs = np.asarray(X_rows, dtype=np.float64)
    y_obs = np.asarray(y_vals, dtype=np.float64)

    theta, weights, n_iters, obj_trace = fit_huber_irls(
        X_obs,
        y_obs,
        delta=delta,
        s_min=s_min,
        lam_intercept=lam_intercept,
        lam_phys=lam_phys,
        lam_ovf=lam_ovf,
    )
    W1 = weights.reshape(k_s1, len(TRAIN_REGIMES))
    Y_hat_s1 = (X_obs @ theta).reshape(k_s1, len(TRAIN_REGIMES))

    # Finalist f1: full-pool surrogate-consensus optimum
    slopes = theta[len(TRAIN_REGIMES):]
    base_pool = pool_phi_phys[:, 1:] @ slopes
    Y_hat_pool = np.column_stack([theta[ri] + base_pool for ri in range(len(TRAIN_REGIMES))])
    sc_pool = np.max(Y_hat_pool, axis=1) + eta * np.mean(Y_hat_pool, axis=1)
    f1 = int(np.argmin(sc_pool))

    # Finalist f2: weight-adaptive EB OA finalist (distinct from f1)
    obs_w = (1.0 - alpha_eb_base) * (W1 ** 2)
    Y_eb = obs_w * Y1 + (1.0 - obs_w) * Y_hat_s1
    sc_s1 = np.max(Y_eb, axis=1) + eta * np.mean(Y_eb, axis=1)
    order_s1 = [s1_idx[j] for j in np.argsort(sc_s1)]
    f2 = next((idx for idx in order_s1 if idx != f1), order_s1[0])

    s1_weights_map: Dict[int, Dict[int, float]] = {
        s1_idx[j]: {r: float(W1[j, ri]) for ri, r in enumerate(TRAIN_REGIMES)}
        for j in range(k_s1)
    }
    meta = {
        "f1": f1,
        "f2": f2,
        "theta": theta,
        "weights": weights,
        "n_iters": n_iters,
        "obj_trace": obj_trace,
    }
    return [f1, f2], s1_weights_map, meta


class COMMTSPhysOptimizerV70:
    """Physical-Basis Hierarchical Bayesian TS on Psi_phys_v70 (d = 3 + 16 = 19)."""

    def __init__(self, candidates: List[Dict[str, int]], base_cfg: Dict[str, int], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.candidates = [dict(base_cfg)] + [c for c in candidates if c != base_cfg]
        phis_phys = [_encode_phi_phys_v70(c) for c in self.candidates]
        self.psis = {
            r: np.asarray([_encode_psi_phys_shared_3r(p, r) for p in phis_phys], dtype=np.float64)
            for r in TRAIN_REGIMES
        }
        self.d = PSI_PHYS_DIM_V70  # 19
        self.lam0 = np.asarray(
            [0.01, 0.01, 0.01] + [0.75] * (PHI_PHYS_DIM_V70 - 1),
            dtype=np.float64,
        )
        self.a0 = 4.0
        self.b0 = 4.0 * (0.04 ** 2)
        self.eta = 0.25
        self.X_rows: List[np.ndarray] = []
        self.y_vals: List[float] = []
        self.obs_map: Dict[Tuple[int, int], List[float]] = {}
        self._init_queue = self._build_init_queue(phis_phys, seed)

    def _build_init_queue(self, phis_phys: List[List[float]], seed: int) -> List[Tuple[int, int, str]]:
        Phi = np.asarray(phis_phys, dtype=np.float64)
        idxs = _select_d_optimal_np(Phi, k=6, seed=seed, anchor_idxs=[0])
        q: List[Tuple[int, int, str]] = []
        for idx in idxs:
            for r in TRAIN_REGIMES:
                q.append((idx, r, "d_opt_phys_init"))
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
        Y = np.column_stack([self.psis[r] @ theta for r in TRAIN_REGIMES])
        sc = np.max(Y, axis=1) + self.eta * np.mean(Y, axis=1)
        c_idx = int(np.argmin(sc))
        counts = [(len(self.obs_map.get((c_idx, r), [])), -float(Y[c_idx, i]), r) for i, r in enumerate(TRAIN_REGIMES)]
        counts.sort()
        return c_idx, counts[0][2], "bayes_ts_phys"

    def observe(self, c_idx: int, regime: int, y: float) -> None:
        self.X_rows.append(self.psis[regime][c_idx])
        self.y_vals.append(y)
        self.obs_map.setdefault((c_idx, regime), []).append(y)

    def select_final(self) -> Dict[str, int]:
        mu, _, _, _ = self._posterior()
        Y = np.column_stack([self.psis[r] @ mu for r in TRAIN_REGIMES])
        sc = np.max(Y, axis=1) + self.eta * np.mean(Y, axis=1)
        return dict(self.candidates[int(np.argmin(sc))])


def _make_search_row(
    seed: int, method: str, step: int, stage: str, regime: int,
    n_ops: int, cfg: Dict[str, int], rep: Dict[str, Any], y: float, j_struct: float,
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "method": method,
        "step": step,
        "stage": stage,
        "train_regime": regime,
        "n_ops": n_ops,
        "elapsed_us": round(rep["elapsed_us"], 3),
        "j_struct_us": round(j_struct, 3),
        "written_bytes": rep["written_bytes"],
        "bucket_overflows": rep["bucket_overflows"],
        "b16_gate_triggered": rep["b16_gate_triggered"],
        "pipe_prehash_batches": rep["pipe_prehash_batches"],
        "rec_unique_inserts": rep["rec_unique_inserts"],
        "rec_pf_pages": rep["rec_pf_pages"],
        "cmpge_fastpath_asids": rep["cmpge_fastpath_asids"],
        "flat_root_reads": rep["flat_root_reads"],
        "parent_df_spec_asids": rep["parent_df_spec_asids"],
        "rec_batch16_multiseg_batches": rep["rec_batch16_multiseg_batches"],
        "rec_rev_hit_skips": rep["rec_rev_hit_skips"],
        "rec_ver_m4_fast_skips": rep["rec_ver_m4_fast_skips"],
        "dense_epoch_fast_hits": rep["dense_epoch_fast_hits"],
        "ipc_inc_hash_sectors": rep["ipc_inc_hash_sectors"],
        "rec_sr_ver_pages": rep["rec_sr_ver_pages"],
        "dense_hot_spec_batches": rep["dense_hot_spec_batches"],
        "rec_branchless_commits": rep["rec_branchless_commits"],
        "rec_dense_rev_skips": rep["rec_dense_rev_skips"],
        "rec_ver_dense_free_blks": rep["rec_ver_dense_free_blks"],
        "composite_y": round(y, 5),
        **{p: cfg[p] for p in PARAM_NAMES_V70},
    }


def run_policy_search_equal_ops(
    k: GnoV70NativeKernel, seeds: List[int],
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float], Dict[str, int]]:
    methods = (
        "oa_df_sh_rob_v70_multi",
        "oa_df_sh_v69_multi",
        "co_mm_ts_phys_v70_multi",
        "random_1x_multi",
    )
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    opt_wall_ms = {m: 0.0 for m in methods}
    distinct_cfgs: Dict[str, List[int]] = {m: [] for m in methods}
    total_ops_used = {m: 0 for m in methods}

    for seed in seeds:
        train_seed = seed + 100
        anchors_raw: Dict[int, Tuple[float, float]] = {}
        anchors_struct: Dict[int, Tuple[float, float]] = {}
        for r in TRAIN_REGIMES:
            rep = _eval_v70(k, BASE_ROBUST16_CFG, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
            anchors_raw[r] = (rep["elapsed_us"], float(rep["written_bytes"]))
            anchors_struct[r] = (_struct_elapsed_us(rep, n_ops=TRAIN_N_OPS), float(rep["written_bytes"]))

        pool_rng = random.Random(seed * 97 + 11)
        pool = _sample_stratified_pool_v70(pool_rng, n_total=512)
        Phi_phys_v70 = np.asarray([_encode_phi_phys_v70(c) for c in pool], dtype=np.float64)

        # 1) oa_df_sh_rob_v70_multi: v7.0 Huber-IRLS on Psi_phys_v70 (d=19) + full-pool consensus f1
        #    + weight-adaptive EB OA f2 + Huber-weighted Stage-2 ABBA combine.
        #    Stage-1 8*3*15,360 + Stage-2 ABBA 2*3*15,360 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        rob_s1 = _select_d_optimal_np(Phi_phys_v70, k=8, seed=seed * 53 + 7, anchor_idxs=[0, 1])
        t_opt += (time.perf_counter() - t0) * 1000.0

        rob_s1_obs: Dict[int, Dict[int, float]] = {idx: {} for idx in rob_s1}
        rob_ovf_kops: Dict[int, List[float]] = {idx: [] for idx in rob_s1}
        step = 0
        for idx in rob_s1:
            cfg = pool[idx]
            for r in TRAIN_REGIMES:
                rep = _eval_v70(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                rob_s1_obs[idx][r] = y
                rob_ovf_kops[idx].append(1000.0 * float(rep["bucket_overflows"]) / float(TRAIN_N_OPS))
                rows.append(_make_search_row(seed, "oa_df_sh_rob_v70_multi", step, "s1_15360", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_rob_v70_multi"] += TRAIN_N_OPS

        t0 = time.perf_counter()
        X1_rob = np.asarray(
            [_encode_phi_phys_v70(pool[idx], ovf_per_kops=statistics.mean(rob_ovf_kops[idx])) for idx in rob_s1],
            dtype=np.float64,
        )
        Y1_rob = np.asarray([[rob_s1_obs[idx][r] for r in TRAIN_REGIMES] for idx in rob_s1], dtype=np.float64)
        finalists_rob, s1_w_map, _ = _select_stage2_robust(
            Phi_phys_v70, rob_s1, Y1_rob, X1_phi_phys=X1_rob, alpha_eb_base=0.15,
        )
        # ABBA ordering for Stage-2: reverse Stage-1 order when both are in Stage-1, else [f2, f1]
        if all(idx in rob_s1_obs for idx in finalists_rob):
            s1_pos = {idx: pos for pos, idx in enumerate(rob_s1)}
            abba_rob = sorted(finalists_rob, key=lambda idx: -s1_pos[idx])
        else:
            abba_rob = [finalists_rob[1], finalists_rob[0]]
        t_opt += (time.perf_counter() - t0) * 1000.0

        rob_s2_obs: Dict[int, Dict[int, float]] = {idx: {} for idx in abba_rob}
        for idx in abba_rob:
            cfg = pool[idx]
            for r in TRAIN_REGIMES:
                rep = _eval_v70(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                rob_s2_obs[idx][r] = y
                rows.append(_make_search_row(seed, "oa_df_sh_rob_v70_multi", step, "s2_abba_rob", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_rob_v70_multi"] += TRAIN_N_OPS

        t0 = time.perf_counter()
        best_rob = min(
            abba_rob,
            key=lambda idx: _minimax_j_multi([
                _combine_stage2_huber(
                    rob_s1_obs[idx][r] if idx in rob_s1_obs else None,
                    rob_s2_obs[idx][r],
                    s1_w_map[idx][r] if idx in s1_w_map else 1.0,
                )
                for r in TRAIN_REGIMES
            ]),
        )
        winners[(seed, "oa_df_sh_rob_v70_multi")] = dict(pool[best_rob])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["oa_df_sh_rob_v70_multi"] += t_opt
        distinct_cfgs["oa_df_sh_rob_v70_multi"].append(len(set(rob_s1) | set(abba_rob)))

        # 2) oa_df_sh_v69_multi: v6.9 raw unweighted Stage-1 _promote_stage2_eb(alpha_eb=0.15)
        #    + unweighted Stage-1/2 mean on same pool.
        #    Stage-1 8*3*15,360 + Stage-2 ABBA 2*3*15,360 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        oa_s1 = _select_d_optimal_np(Phi_phys_v70, k=8, seed=seed * 53 + 7, anchor_idxs=[0, 1])
        t_opt += (time.perf_counter() - t0) * 1000.0

        oa_obs: Dict[int, Dict[int, List[float]]] = {idx: {r: [] for r in TRAIN_REGIMES} for idx in oa_s1}
        oa_ovf_kops: Dict[int, List[float]] = {idx: [] for idx in oa_s1}
        step = 0
        for idx in oa_s1:
            cfg = pool[idx]
            for r in TRAIN_REGIMES:
                rep = _eval_v70(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                oa_obs[idx][r].append(y)
                oa_ovf_kops[idx].append(1000.0 * float(rep["bucket_overflows"]) / float(TRAIN_N_OPS))
                rows.append(_make_search_row(seed, "oa_df_sh_v69_multi", step, "s1_15360", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_v69_multi"] += TRAIN_N_OPS

        t0 = time.perf_counter()
        X1_oa = np.asarray(
            [_encode_phi_phys_v70(pool[idx], ovf_per_kops=statistics.mean(oa_ovf_kops[idx])) for idx in oa_s1],
            dtype=np.float64,
        )
        Y1_oa = np.asarray([[oa_obs[idx][r][0] for r in TRAIN_REGIMES] for idx in oa_s1], dtype=np.float64)
        top2_oa = set(_promote_stage2_eb(X1_oa, oa_s1, Y1_oa, alpha_eb=0.15, reg_val=4.0, reg_last=2.0, k_out=2))
        s1_oa_order = [idx for idx in oa_s1 if idx in top2_oa]
        abba_oa = list(reversed(s1_oa_order))
        t_opt += (time.perf_counter() - t0) * 1000.0

        for idx in abba_oa:
            cfg = pool[idx]
            for r in TRAIN_REGIMES:
                rep = _eval_v70(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                oa_obs[idx][r].append(y)
                rows.append(_make_search_row(seed, "oa_df_sh_v69_multi", step, "s2_abba", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_v69_multi"] += TRAIN_N_OPS

        t0 = time.perf_counter()
        best_oa = min(
            abba_oa,
            key=lambda idx: _minimax_j_multi([statistics.mean(oa_obs[idx][r]) for r in TRAIN_REGIMES]),
        )
        winners[(seed, "oa_df_sh_v69_multi")] = dict(pool[best_oa])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["oa_df_sh_v69_multi"] += t_opt
        distinct_cfgs["oa_df_sh_v69_multi"].append(len(set(oa_s1)))

        # 3) co_mm_ts_phys_v70_multi: Physical-Basis Hierarchical Bayesian TS (d = 3 + 16 = 19)
        #    30 * 15,360 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        opt_phys = COMMTSPhysOptimizerV70(pool, BASE_ROBUST16_CFG, seed=seed * 67 + 5)
        t_opt += (time.perf_counter() - t0) * 1000.0
        seen_phys = set()
        for step in range(30):
            t0 = time.perf_counter()
            c_idx, r, stage = opt_phys.select_next(step)
            t_opt += (time.perf_counter() - t0) * 1000.0
            cfg = opt_phys.candidates[c_idx]
            rep = _eval_v70(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
            js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
            y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
            t0 = time.perf_counter()
            opt_phys.observe(c_idx, r, y)
            t_opt += (time.perf_counter() - t0) * 1000.0
            seen_phys.add(_cfg_key(cfg))
            rows.append(_make_search_row(seed, "co_mm_ts_phys_v70_multi", step, stage, r, TRAIN_N_OPS, cfg, rep, y, js))
            total_ops_used["co_mm_ts_phys_v70_multi"] += TRAIN_N_OPS
        t0 = time.perf_counter()
        winners[(seed, "co_mm_ts_phys_v70_multi")] = opt_phys.select_final()
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["co_mm_ts_phys_v70_multi"] += t_opt
        distinct_cfgs["co_mm_ts_phys_v70_multi"].append(len(seen_phys))

        # 4) random_1x_multi: Uniform random baseline: 10 * 3 * 15,360 = 460,800 ops EXACT
        t_opt = 0.0
        rng = random.Random(seed * 149 + 5)
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_min_y = {r: 0.0 for r in TRAIN_REGIMES}
        r_run = 0
        for _ in range(10):
            t0 = time.perf_counter()
            cfg = _sample_random_cfg(rng)
            t_opt += (time.perf_counter() - t0) * 1000.0
            ymap = {}
            for r in TRAIN_REGIMES:
                rep = _eval_v70(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y(rep, *anchors_raw[r])
                ymap[r] = y
                if y < r_min_y[r]:
                    r_min_y[r] = y
                rows.append(_make_search_row(seed, "random_1x_multi", r_run, "random_triple", r, TRAIN_N_OPS, cfg, rep, y, js))
                r_run += 1
                total_ops_used["random_1x_multi"] += TRAIN_N_OPS
            rand_obs.append((cfg, ymap))
        t0 = time.perf_counter()
        rzs = {r: r_min_y[r] - 0.01 for r in TRAIN_REGIMES}
        best_rcfg = min(rand_obs, key=lambda item: _tchebycheff(item[1], rzs, rho=0.1))[0]
        winners[(seed, "random_1x_multi")] = dict(best_rcfg)
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["random_1x_multi"] += t_opt
        distinct_cfgs["random_1x_multi"].append(len(rand_obs))

    avg_distinct = {m: round(sum(v) / len(v), 1) for m, v in distinct_cfgs.items()}
    avg_opt_ms = {m: round(opt_wall_ms[m] / len(seeds), 2) for m in methods}
    ops_per_seed = {m: total_ops_used[m] // len(seeds) for m in methods}
    for m in methods:
        assert ops_per_seed[m] == EQUAL_OP_BUDGET, f"Equal-op budget mismatch for {m}: {ops_per_seed[m]} != {EQUAL_OP_BUDGET}"
    return winners, rows, avg_opt_ms, avg_distinct, ops_per_seed


def run_experiment() -> None:
    from experiments.v70.formal_verify import run_all_verifications

    t_start = time.perf_counter()
    fv_rep = run_all_verifications()

    posix_mode = "v70_posix" if "v70_posix" in MODE_MAP else "posix_pipe_criu"

    k60 = GnoV60NativeKernel()
    k65 = GnoV65NativeKernel()
    k68 = GnoV68NativeKernel()
    k69 = GnoV69NativeKernel()
    k70 = GnoV70NativeKernel()
    try:
        seeds = [3301, 3302]
        repeats = 7
        n_ops = 184_320

        # Warm up each kernel pool
        k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=9_600, regime=1, seed=3301)
        time.sleep(0.005)
        k65.run_gt_bench(mode="v65_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3301)
        time.sleep(0.005)
        k68.run_gt_bench(mode="v68_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3301)
        time.sleep(0.005)
        k69.run_gt_bench(mode="v69_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3301)
        time.sleep(0.005)
        k70.run_gt_bench(mode="v70_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3301)

        winners, search_rows, avg_opt_ms, avg_distinct, ops_per_seed = run_policy_search_equal_ops(k70, seeds=seeds)

        search_csv = os.path.join(OUT_DIR, "search-v70.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v60 = {
            k: v for k, v in BASE_ROBUST16_CFG.items()
            if k not in (
                "prefetch_mode", "prefetch_dist", "pf_gate_pages",
                "bucket_policy", "b16_ovf_thresh", "pipe_mode",
                "unique_rec_fastpath", "cmpge_live_mode", "flat_root_mode",
                "parent_df_spec_mode", "rec_batch16_mode",
                "dense_opt_mode", "ipc_rec_opt_mode",
                "dense_hot_spec_mode", "rec_fast_opt_mode",
            )
        }
        cfg_v60["hash_fn"] = 0

        cfg_v65_soa16_b16 = {
            k: v for k, v in BASE_ROBUST16_CFG.items()
            if k not in (
                "pipe_mode", "unique_rec_fastpath", "cmpge_live_mode",
                "flat_root_mode", "parent_df_spec_mode", "rec_batch16_mode",
                "dense_opt_mode", "ipc_rec_opt_mode",
                "dense_hot_spec_mode", "rec_fast_opt_mode",
            )
        }
        cfg_v65_soa16_b16.update({"bucket_policy": 2, "load_factor_pct": 70})

        cfg_v68_p1_r1_b16 = {
            k: v for k, v in BASE_ROBUST16_CFG.items()
            if k not in ("dense_opt_mode", "ipc_rec_opt_mode", "dense_hot_spec_mode", "rec_fast_opt_mode")
        }

        cfg_v69_d1_i1_b16 = {
            k: v for k, v in BASE_ROBUST16_CFG.items()
            if k not in ("dense_hot_spec_mode", "rec_fast_opt_mode")
        }

        cfg_v70_dh0_rf0_b16 = dict(BASE_ROBUST16_CFG, dense_hot_spec_mode=0, rec_fast_opt_mode=0, bucket_policy=2, load_factor_pct=70)
        cfg_v70_dh1_rf0_b16 = dict(BASE_ROBUST16_CFG, dense_hot_spec_mode=1, rec_fast_opt_mode=0, bucket_policy=2, load_factor_pct=70)
        cfg_v70_dh0_rf1_b16 = dict(BASE_ROBUST16_CFG, dense_hot_spec_mode=0, rec_fast_opt_mode=1, bucket_policy=2, load_factor_pct=70)
        cfg_v70_dh1_rf1_b16 = dict(BASE_ROBUST16_CFG, dense_hot_spec_mode=1, rec_fast_opt_mode=1, bucket_policy=2, load_factor_pct=70)
        cfg_v70_dh1_rf1_b16_lf55 = dict(BASE_ROBUST16_CFG, dense_hot_spec_mode=1, rec_fast_opt_mode=1, bucket_policy=2, load_factor_pct=55)
        cfg_v70_dh1_rf1_adapt = dict(BASE_ROBUST16_CFG, dense_hot_spec_mode=1, rec_fast_opt_mode=1, bucket_policy=3, load_factor_pct=70)

        all_meas: Dict[str, List[Dict[str, Any]]] = {}
        mismatches = 0
        total_checked = 0

        for regime, rname, short in HOLDOUT_REGIMES:
            reg_rows: List[Dict[str, Any]] = []
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v70_dh1_rf1_b16),
                    ("v60_gt_b4", "v60", cfg_v60),
                    ("v65_soa16_b16", "v65", cfg_v65_soa16_b16),
                    ("v68_p1_r1_b16", "v68", cfg_v68_p1_r1_b16),
                    ("v69_d1_i1_b16", "v69", cfg_v69_d1_i1_b16),
                    ("v70_dh0_rf0_b16", "v70", cfg_v70_dh0_rf0_b16),
                    ("v70_dh1_rf0_b16", "v70", cfg_v70_dh1_rf0_b16),
                    ("v70_dh0_rf1_b16", "v70", cfg_v70_dh0_rf1_b16),
                    ("v70_dh1_rf1_b16", "v70", cfg_v70_dh1_rf1_b16),
                    ("v70_dh1_rf1_b16_lf55", "v70", cfg_v70_dh1_rf1_b16_lf55),
                    ("v70_dh1_rf1_adapt", "v70", cfg_v70_dh1_rf1_adapt),
                    ("search_oa_df_sh_rob_v70", "v70", winners[(seed, "oa_df_sh_rob_v70_multi")]),
                    ("search_oa_df_sh_v69", "v70", winners[(seed, "oa_df_sh_v69_multi")]),
                    ("search_co_mm_ts_phys_v70", "v70", winners[(seed, "co_mm_ts_phys_v70_multi")]),
                    ("search_random_1x", "v70", winners[(seed, "random_1x_multi")]),
                ]
                prev_pool = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        if prev_pool is not None and eng != prev_pool and prev_pool in ("v60", "v65", "v68", "v69", "v70"):
                            time.sleep(0.005)
                        prev_pool = eng
                        if eng == "posix":
                            r = k70.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60":
                            r = k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v65":
                            r = k65.run_gt_bench(mode="v65_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v68":
                            r = k68.run_gt_bench(mode="v68_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v69":
                            r = k69.run_gt_bench(mode="v69_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k70.run_gt_bench(mode="v70_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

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
                            "pipe_prehash_batches": r.get("pipe_prehash_batches", 0),
                            "rec_unique_inserts": r.get("rec_unique_inserts", 0),
                            "rec_pf_pages": r.get("rec_pf_pages", 0),
                            "cmpge_fastpath_asids": r.get("cmpge_fastpath_asids", 0),
                            "flat_root_reads": r.get("flat_root_reads", 0),
                            "parent_df_spec_asids": r.get("parent_df_spec_asids", 0),
                            "rec_batch16_multiseg_batches": r.get("rec_batch16_multiseg_batches", 0),
                            "rec_rev_hit_skips": r.get("rec_rev_hit_skips", 0),
                            "rec_ver_m4_fast_skips": r.get("rec_ver_m4_fast_skips", 0),
                            "dense_epoch_fast_hits": r.get("dense_epoch_fast_hits", 0),
                            "ipc_inc_hash_sectors": r.get("ipc_inc_hash_sectors", 0),
                            "rec_sr_ver_pages": r.get("rec_sr_ver_pages", 0),
                            "dense_hot_spec_batches": r.get("dense_hot_spec_batches", 0),
                            "rec_branchless_commits": r.get("rec_branchless_commits", 0),
                            "rec_dense_rev_skips": r.get("rec_dense_rev_skips", 0),
                            "rec_ver_dense_free_blks": r.get("rec_ver_dense_free_blks", 0),
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })
            all_meas[rname] = reg_rows
            out_csv = os.path.join(OUT_DIR, f"measurements-v70-{short}.csv")
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(reg_rows)

        # 24 Python oracle checks: 3 regimes x 2 seeds x 2 dense_hot_spec_mode x 2 rec_fast_opt_mode
        oracle_mismatches = 0
        oracle_total = 0
        for regime, _, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_robust16_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                for dh in (0, 1):
                    for rf in (0, 1):
                        r = k70.run_gt_bench(
                            mode="v70_gt_adapt", workers=2, n_ops=9_600, regime=regime, seed=seed,
                            config=dict(BASE_ROBUST16_CFG, dense_hot_spec_mode=dh, rec_fast_opt_mode=rf),
                        )
                        if (
                            r["read_xor_64"] != o["read_xor_64"]
                            or r["ipc_xor_64"] != o["ipc_xor_64"]
                            or r["recovered_xor_64"] != o["recovered_xor_64"]
                        ):
                            oracle_mismatches += 1
                        oracle_total += 1

        cu_path = os.path.join(OUT_DIR, "gno_v70_robust16_megakernel.cu")
        cu_sha = emit_v70_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-ROBUST16 v7.0 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/{oracle_total} "
            f"| formal_verify = PASS ({fv_rep['invariants_passed']} invariants, {fv_rep['elapsed_sec']}s)"
        )
        print(
            f"SHA256: sparse={_sha(os.path.join(OUT_DIR, 'measurements-v70-massive_sparse.csv'))}, "
            f"hot={_sha(os.path.join(OUT_DIR, 'measurements-v70-hot_overwrite.csv'))}, "
            f"skew={_sha(os.path.join(OUT_DIR, 'measurements-v70-mixed_skew.csv'))}, "
            f"search={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print(f"Equal-op budget/seed: {ops_per_seed} | avg_opt_wall_ms: {avg_opt_ms} | avg_distinct_cfgs: {avg_distinct}")
        for seed in seeds:
            for m in (
                "oa_df_sh_rob_v70_multi",
                "oa_df_sh_v69_multi",
                "co_mm_ts_phys_v70_multi",
                "random_1x_multi",
            ):
                wc = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:24s}: hfn={wc['hash_fn']} bpol={wc['bucket_policy']} "
                    f"dh={wc['dense_hot_spec_mode']} rf={wc['rec_fast_opt_mode']} "
                    f"dopt={wc['dense_opt_mode']} iopt={wc['ipc_rec_opt_mode']} "
                    f"pdf={wc['parent_df_spec_mode']} rb16={wc['rec_batch16_mode']} "
                    f"lf={wc['load_factor_pct']} pfmode={wc['prefetch_mode']} gran={wc['filter_gran']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v60_gt_b4",
            "v65_soa16_b16",
            "v68_p1_r1_b16",
            "v69_d1_i1_b16",
            "v70_dh0_rf0_b16",
            "v70_dh1_rf0_b16",
            "v70_dh0_rf1_b16",
            "v70_dh1_rf1_b16",
            "v70_dh1_rf1_b16_lf55",
            "v70_dh1_rf1_adapt",
            "search_oa_df_sh_rob_v70",
            "search_oa_df_sh_v69",
            "search_co_mm_ts_phys_v70",
            "search_random_1x",
        )
        for _, rname, _ in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = all_meas[rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v60 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v60_gt_b4")
            p50_v69 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v69_d1_i1_b16")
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
                dhb = int(statistics.median(r["dense_hot_spec_batches"] for r in crows))
                rbc = int(statistics.median(r["rec_branchless_commits"] for r in crows))
                rds = int(statistics.median(r["rec_dense_rev_skips"] for r in crows))
                rdf = int(statistics.median(r["rec_ver_dense_free_blks"] for r in crows))
                print(
                    f"  {cname:26s} P50={p50:9.2f}us (IQR={iqr:6.2f}, P95={p95:9.2f}) | "
                    f"vsPOSIX={p50_posix/p50:6.2f}x vsV60={p50_v60/p50:5.2f}x vsV69={p50_v69/p50:5.2f}x | "
                    f"exec={ex:7.1f} ipc={ip:5.1f} rec={rc:6.1f} | ov={ov:5d} dhb={dhb:5d} rbc={rbc:5d} rds={rds:4d} rdf={rdf:4d}"
                )
    finally:
        k60.close()
        k65.close()
        k68.close()
        k69.close()
        k70.close()


if __name__ == "__main__":
    run_experiment()
