"""GPU-Native OS v7.1 (`GNO-DPTR16`) Full Experiment, Direct Dense-Ptr / Decoupled Prefetch Ablation & Local Search Suite.

Compares POSIX baseline, v6.0 (`v60`), v6.5 (`v65`), v6.8 (`v68`), v6.9 (`v69_d1_i1_b16`),
v7.0 (`v70_dh1_rf1_b16`, cross-pool), and v7.1 Direct Dense-Page Pointer / Decoupled Recovery Prefetch
(`v71_dp0_rpf0_b16`, `v71_dp1_rpf0_b16`, `v71_dp0_rpf1_b16`, `v71_dp1_rpf1_b16`,
`v71_dp1_rpf2_b16`, `v71_dp1_rpf1_adapt`)
plus strict equal-op-budget (`460,800` training ops/seed, all `n_ops % 960 == 0`) 27-knob policy search comparing:
  - `oa_df_sh_loc_v71_multi`  (Stage-1 D-optimal 8*3*7,680 + Stage-2 greedy 1-flip coordinate refinement 8*3*7,680
                               + Stage-3 ABBA verification 2*3*15,360 with `_agg_same_arm_robust(tau_spike=0.35)` = 460,800 ops EXACT)
  - `oa_df_sh_v69_multi`      (v6.9 raw unweighted Stage-1 `_promote_stage2_eb(alpha_eb=0.15)` + unweighted Stage-1/2 mean
                               on same pool: 8*3*15,360 + 2*3*15,360 = 460,800 ops EXACT)
  - `co_mm_ts_phys_v71_multi` (Physical-Basis Hierarchical Bayesian TS, shared-slope `d = 3 + 19 = 22` on `Psi_phys_v71`:
                               6*3*15,360 + 12*15,360 = 460,800 ops EXACT)
  - `random_1x_multi`         (Uniform random search across regimes {0, 1, 2}: 10*3*15,360 = 460,800 ops EXACT)
across 3 unseen large-scale holdout regimes (`N = 184,320`, `E = 8`, seeds `3401, 3402` x 7 ABBA repeats = 14 samples/candidate).
"""
from __future__ import annotations

import csv
import hashlib
import inspect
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
from experiments.v70.runtime import GnoV70NativeKernel
from experiments.v71.runtime import (
    DEFAULT_GT_CONFIG,
    GnoV71NativeKernel,
    MODE_MAP,
    emit_v71_cuda_megakernel,
    eval_dptr16_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ALPHA_OVF_US_PER_KOP = 18.0
TRAIN_REGIMES: Tuple[int, int, int] = (0, 1, 2)
TRAIN_N_OPS = 15_360        # 16 * 960 -> 10 * 3 * 15,360 = 460,800 ops/seed EXACT
TRAIN_HALF_N_OPS = 7_680    # 8 * 960  -> (8 + 8) * 3 * 7,680 + 2 * 3 * 15,360 = 460,800 ops/seed EXACT
EQUAL_OP_BUDGET = 460_800
TAU_SPIKE_DEFAULT = 0.35

DOMAINS_V71: Dict[str, Tuple[List[int], str]] = {
    "load_factor_pct":       ([55, 70, 80],        "lin"),
    "probe_step_mode":       ([0, 1, 2],           "cat3"),
    "filter_gran":           ([1, 2],              "bin"),
    "promote_thresh":        ([8, 16, 32, 64],     "log2"),
    "skew_mult":             ([8, 12, 16, 24],     "log2"),
    "rho_thresh_pct":        ([125, 150, 200],     "log2"),
    "pre_promote_rec":       ([0, 1],              "bin"),
    "headroom_pct":          ([105, 120, 140],     "lin"),
    "hash_fn":               ([0, 1, 2, 3],        "cat4"),
    "ipc_ring_bits":         ([6, 8, 10],          "lin"),
    "prefetch_mode":         ([0, 1, 2],           "cat3"),
    "prefetch_dist":         ([4, 8],              "bin_pf"),
    "pf_gate_pages":         ([32, 64, 128],       "log2_ad"),
    "bucket_policy":         ([0, 1, 2, 3],        "cat4"),
    "b16_ovf_thresh":        ([16, 32, 64, 128],   "log2_ab16"),
    "pipe_mode":             ([0, 1, 2],           "cat3"),
    "unique_rec_fastpath":   ([0, 1],              "bin"),
    "cmpge_live_mode":       ([0, 1],              "bin"),
    "flat_root_mode":        ([0, 1],              "bin"),
    "parent_df_spec_mode":   ([0, 1],              "bin"),
    "rec_batch16_mode":      ([0, 1],              "bin"),
    "dense_opt_mode":        ([0, 1],              "bin"),
    "ipc_rec_opt_mode":      ([0, 1],              "bin"),
    "dense_hot_spec_mode":   ([0, 1],              "bin"),
    "rec_fast_opt_mode":     ([0, 1],              "bin"),
    "dense_ptr_mode":        ([0, 1],              "bin"),
    "rec_pf_decoupled_mode": ([0, 1, 2],           "cat3"),
}

SEARCH_SPACE_V71: Dict[str, List[int]] = {k: v[0] for k, v in DOMAINS_V71.items()}
PARAM_NAMES_V71: List[str] = list(SEARCH_SPACE_V71.keys())

LOC_REFINE_KNOBS: Tuple[str, ...] = (
    "dense_ptr_mode",
    "rec_pf_decoupled_mode",
    "dense_hot_spec_mode",
    "rec_fast_opt_mode",
    "bucket_policy",
    "promote_thresh",
)

BASE_DPTR16_CFG: Dict[str, int] = {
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
    "dense_ptr_mode": 1,
    "rec_pf_decoupled_mode": 1,
}
BASE_ADAPT_DPTR16_CFG: Dict[str, int] = dict(BASE_DPTR16_CFG, bucket_policy=3)

HOLDOUT_REGIMES: List[Tuple[int, str, str]] = [
    (1, "massive_sparse_ipc_8ckpt", "massive_sparse"),
    (2, "hot_overwrite_ipc_8ckpt", "hot_overwrite"),
    (0, "mixed_skew_ipc_8ckpt", "mixed_skew"),
]

_ORD_STATS_V71: Dict[str, Tuple[float, float]] = {}
for _k, (_vals, _kind) in DOMAINS_V71.items():
    if _kind in ("lin", "log2", "log2_ad", "log2_ab16"):
        _xs = [math.log2(v) if _kind.startswith("log2") else float(v) for v in _vals]
        _mu = sum(_xs) / len(_xs)
        _sd = math.sqrt(sum((x - _mu) ** 2 for x in _xs) / len(_xs))
        _ORD_STATS_V71[_k] = (_mu, _sd)


def _encode_phi_phys_base8(cfg: Dict[str, int]) -> List[float]:
    """8-dim shared physical-knob basis."""
    mu_lf, sd_lf = _ORD_STATS_V71["load_factor_pct"]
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


def _encode_phi_phys_v71(cfg: Dict[str, int], ovf_per_kops: Optional[float] = None) -> List[float]:
    """20-dim v7.1 overflow-aware physical basis: v7.0's 17-dim + `dense_ptr_mode` + `rec_pf_decoupled_mode` (1, 2)."""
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
        1.0 if cfg["dense_ptr_mode"] else 0.0,
        1.0 if cfg["rec_pf_decoupled_mode"] == 1 else 0.0,
        1.0 if cfg["rec_pf_decoupled_mode"] == 2 else 0.0,
        math.log1p(ovf_val),
    ]


PHI_PHYS_DIM_V71 = len(_encode_phi_phys_v71(BASE_DPTR16_CFG))     # 20
PSI_PHYS_DIM_V71 = 3 + (PHI_PHYS_DIM_V71 - 1)                     # 22 (3 regime intercepts + 19 physical/ovf slopes)


def _encode_psi_phys_shared_3r(phi_phys_20: List[float], regime: int) -> List[float]:
    """22-dim shared-slope physical-basis vector: 3 regime intercepts + 19 physical/ovf slopes."""
    is_r = [1.0 if regime == r else 0.0 for r in TRAIN_REGIMES]
    return is_r + phi_phys_20[1:]


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES_V71)


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(SEARCH_SPACE_V71[p]) for p in PARAM_NAMES_V71}


def _sample_stratified_pool_v71(rng: random.Random, n_total: int = 512) -> List[Dict[str, int]]:
    pool = [dict(BASE_DPTR16_CFG), dict(BASE_ADAPT_DPTR16_CFG)]
    quotas = [(3, 200), (1, 160), (0, 75), (2, n_total - 2 - 200 - 160 - 75)]
    for hfn, count in quotas:
        for _ in range(count):
            c = _sample_random_cfg(rng)
            c["hash_fn"] = hfn
            pool.append(c)
    return pool


def _eval_v71(k: GnoV71NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_gt_bench(mode="v71_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)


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


def _agg_same_arm_robust(y_prev: Optional[float], y_s3: float, tau_spike: float = TAU_SPIKE_DEFAULT) -> float:
    """Spike-robust same-arm aggregation between Stage-1/2 (7,680 ops) and Stage-3 ABBA (15,360 ops).

    CFS preemptions produce large positive latency spikes (y_spiked - y_clean > tau_spike).
    If either measurement exceeds the other by more than `tau_spike`, discard the spiked value;
    otherwise return the op-weighted average `(y_prev + 2 * y_s3) / 3`.
    """
    if y_prev is None:
        return float(y_s3)
    diff = float(y_prev) - float(y_s3)
    if diff > tau_spike:
        return float(y_s3)
    if -diff > tau_spike:
        return float(y_prev)
    return (float(y_prev) + 2.0 * float(y_s3)) / 3.0


def _robust_arm_score_3r(ys: List[float], eta: float = 0.25, tau_spike: float = TAU_SPIKE_DEFAULT) -> float:
    """Spike-resistant 3-regime minimax score for Stage-1/2 ranking.

    Winsorizes a single-regime positive CFS outlier (`ys_sorted[-1] - median > tau_spike`) to
    the median so a single-regime 10x spike cannot demote the true incumbent or optimal neighbor.
    """
    if len(ys) < 3:
        return _minimax_j_multi(ys, eta=eta)
    s = sorted(float(v) for v in ys)
    med = s[len(s) // 2]
    if s[-1] - med > tau_spike:
        s[-1] = med
    return _minimax_j_multi(s, eta=eta)


def _ordered_knob_flips(knob: str, cur_val: int) -> List[int]:
    """Deterministic priority ordering of alternative values for 1-flip coordinate refinement."""
    dom = SEARCH_SPACE_V71[knob]
    if knob == "rec_pf_decoupled_mode":
        if cur_val == 1:
            return [2, 0]
        if cur_val == 0:
            return [1, 2]
        return [1, 0]
    if knob == "bucket_policy":
        pref = [2, 3, 1, 0]
        return [v for v in pref if v != cur_val]
    if knob == "promote_thresh":
        idx = dom.index(cur_val) if cur_val in dom else 1
        ordered = sorted((v for v in dom if v != cur_val), key=lambda v: (abs(dom.index(v) - idx), -v))
        return ordered
    return [v for v in dom if v != cur_val]


def _generate_coord_neighbors_v71(
    center_cfg: Dict[str, int],
    seen_keys: set,
    k_target: int = 8,
    backup_centers: Optional[List[Dict[str, int]]] = None,
    backfill_pool: Optional[List[Dict[str, int]]] = None,
) -> List[Dict[str, int]]:
    """Generates `k_target` unique 1-flip coordinate neighbors of `center_cfg` with deduplication & backfill.

    Priority pass 1 covers all 6 `LOC_REFINE_KNOBS` (`dense_ptr_mode`, `rec_pf_decoupled_mode`,
    `dense_hot_spec_mode`, `rec_fast_opt_mode`, `bucket_policy`, `promote_thresh`) so every knob
    gets at least 1 flip (and `rec_pf_decoupled_mode` gets both alternatives). Remaining slots
    are filled from deeper flips of `bucket_policy`/`promote_thresh`, then 1-flip neighbors of
    `backup_centers`, then unseen configs from `backfill_pool`.
    """
    local_seen = set(seen_keys)
    out: List[Dict[str, int]] = []

    def _try_add(cand: Dict[str, int]) -> bool:
        key = _cfg_key(cand)
        if key in local_seen:
            return False
        local_seen.add(key)
        out.append(cand)
        return True

    # Pass 1: primary 1-flip perturbations (1 for binary knobs, 2 for rec_pf_decoupled_mode,
    # 1 primary for bucket_policy and promote_thresh -> up to 7 core flips)
    primary_caps = {
        "dense_ptr_mode": 1,
        "rec_pf_decoupled_mode": 2,
        "dense_hot_spec_mode": 1,
        "rec_fast_opt_mode": 1,
        "bucket_policy": 1,
        "promote_thresh": 2,
    }
    for knob in LOC_REFINE_KNOBS:
        added = 0
        for alt in _ordered_knob_flips(knob, center_cfg[knob]):
            if len(out) >= k_target or added >= primary_caps[knob]:
                break
            cand = dict(center_cfg)
            cand[knob] = alt
            if _try_add(cand):
                added += 1

    # Pass 2: remaining 1-flip alternatives on LOC_REFINE_KNOBS of center_cfg
    for knob in LOC_REFINE_KNOBS:
        for alt in _ordered_knob_flips(knob, center_cfg[knob]):
            if len(out) >= k_target:
                break
            cand = dict(center_cfg)
            cand[knob] = alt
            _try_add(cand)

    # Pass 3: 1-flip neighbors of backup centers (e.g. 2nd-best Stage-1 arm)
    if backup_centers and len(out) < k_target:
        for bcfg in backup_centers:
            for knob in LOC_REFINE_KNOBS:
                for alt in _ordered_knob_flips(knob, bcfg[knob]):
                    if len(out) >= k_target:
                        break
                    cand = dict(bcfg)
                    cand[knob] = alt
                    _try_add(cand)
                if len(out) >= k_target:
                    break
            if len(out) >= k_target:
                break

    # Pass 4: backfill from unseen pool entries
    if backfill_pool and len(out) < k_target:
        for pcfg in backfill_pool:
            if len(out) >= k_target:
                break
            _try_add(dict(pcfg))

    return out[:k_target]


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


class COMMTSPhysOptimizerV71:
    """Physical-Basis Hierarchical Bayesian TS on Psi_phys_v71 (d = 3 + 19 = 22)."""

    def __init__(self, candidates: List[Dict[str, int]], base_cfg: Dict[str, int], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.candidates = [dict(base_cfg)] + [c for c in candidates if c != base_cfg]
        phis_phys = [_encode_phi_phys_v71(c) for c in self.candidates]
        self.psis = {
            r: np.asarray([_encode_psi_phys_shared_3r(p, r) for p in phis_phys], dtype=np.float64)
            for r in TRAIN_REGIMES
        }
        self.d = PSI_PHYS_DIM_V71  # 22
        self.lam0 = np.asarray(
            [0.01, 0.01, 0.01] + [0.75] * (PHI_PHYS_DIM_V71 - 1),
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
        "dense_ptr_spec_batches": rep["dense_ptr_spec_batches"],
        "dense_ptr_writes": rep["dense_ptr_writes"],
        "dense_ptr_epoch_misses": rep["dense_ptr_epoch_misses"],
        "rec_pf_decoupled_batches": rep["rec_pf_decoupled_batches"],
        "rec_pf_val_lines": rep["rec_pf_val_lines"],
        "composite_y": round(y, 5),
        **{p: cfg[p] for p in PARAM_NAMES_V71},
    }


def _emit_cuda_blueprint_v71(cu_path: str) -> str:
    """Calls `emit_v71_cuda_megakernel` compatibly whether it returns CUDA text or writes `out_path`."""
    sig = inspect.signature(emit_v71_cuda_megakernel)
    required = [
        p for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(required) == 0:
        cu_text = emit_v71_cuda_megakernel()
        with open(cu_path, "w", encoding="utf-8") as f:
            f.write(cu_text)
        return hashlib.sha256(cu_text.encode("utf-8")).hexdigest()[:12]
    res = emit_v71_cuda_megakernel(cu_path)
    if os.path.exists(cu_path):
        with open(cu_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    return str(res)[:12]


def run_policy_search_equal_ops(
    k: GnoV71NativeKernel, seeds: List[int],
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float], Dict[str, int]]:
    methods = (
        "oa_df_sh_loc_v71_multi",
        "oa_df_sh_v69_multi",
        "co_mm_ts_phys_v71_multi",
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
        anchors_struct_half: Dict[int, Tuple[float, float]] = {}
        for r in TRAIN_REGIMES:
            rep = _eval_v71(k, BASE_DPTR16_CFG, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
            anchors_raw[r] = (rep["elapsed_us"], float(rep["written_bytes"]))
            anchors_struct[r] = (_struct_elapsed_us(rep, n_ops=TRAIN_N_OPS), float(rep["written_bytes"]))
            rep_h = _eval_v71(k, BASE_DPTR16_CFG, regime=r, n_ops=TRAIN_HALF_N_OPS, seed=train_seed)
            anchors_struct_half[r] = (_struct_elapsed_us(rep_h, n_ops=TRAIN_HALF_N_OPS), float(rep_h["written_bytes"]))

        pool_rng = random.Random(seed * 97 + 11)
        pool = _sample_stratified_pool_v71(pool_rng, n_total=512)
        Phi_phys_v71 = np.asarray([_encode_phi_phys_v71(c) for c in pool], dtype=np.float64)

        # 1) oa_df_sh_loc_v71_multi:
        #    Stage 1: D-optimal 8 * 3 * 7,680 = 184,320 ops
        #    Stage 2: Greedy 1-flip coordinate refinement 8 * 3 * 7,680 = 184,320 ops
        #    Stage 3: ABBA verification 2 * 3 * 15,360 = 92,160 ops with _agg_same_arm_robust(tau_spike=0.35)
        #    Total = 460,800 ops/seed EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        loc_s1_idx = _select_d_optimal_np(Phi_phys_v71, k=8, seed=seed * 53 + 7, anchor_idxs=[0, 1])
        loc_s1_cfgs = [dict(pool[idx]) for idx in loc_s1_idx]
        t_opt += (time.perf_counter() - t0) * 1000.0

        loc_eval_cfgs: List[Dict[str, int]] = []
        loc_prev_obs: List[Dict[int, float]] = []
        seen_loc_keys = set()
        step = 0
        for cfg in loc_s1_cfgs:
            ymap: Dict[int, float] = {}
            for r in TRAIN_REGIMES:
                rep = _eval_v71(k, cfg, regime=r, n_ops=TRAIN_HALF_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_HALF_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct_half[r], n_ops=TRAIN_HALF_N_OPS)
                ymap[r] = y
                rows.append(_make_search_row(seed, "oa_df_sh_loc_v71_multi", step, "s1_7680", r, TRAIN_HALF_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_loc_v71_multi"] += TRAIN_HALF_N_OPS
            loc_eval_cfgs.append(cfg)
            loc_prev_obs.append(ymap)
            seen_loc_keys.add(_cfg_key(cfg))

        t0 = time.perf_counter()
        s1_ranked = sorted(
            range(len(loc_eval_cfgs)),
            key=lambda i: _robust_arm_score_3r([loc_prev_obs[i][r] for r in TRAIN_REGIMES], tau_spike=TAU_SPIKE_DEFAULT),
        )
        inc_cfg = loc_eval_cfgs[s1_ranked[0]]
        backup_cfgs = [loc_eval_cfgs[i] for i in s1_ranked[1:3]]
        loc_s2_cfgs = _generate_coord_neighbors_v71(
            inc_cfg,
            seen_keys=seen_loc_keys,
            k_target=8,
            backup_centers=backup_cfgs,
            backfill_pool=pool,
        )
        t_opt += (time.perf_counter() - t0) * 1000.0

        for cfg in loc_s2_cfgs:
            ymap = {}
            for r in TRAIN_REGIMES:
                rep = _eval_v71(k, cfg, regime=r, n_ops=TRAIN_HALF_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_HALF_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct_half[r], n_ops=TRAIN_HALF_N_OPS)
                ymap[r] = y
                rows.append(_make_search_row(seed, "oa_df_sh_loc_v71_multi", step, "s2_loc_7680", r, TRAIN_HALF_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_loc_v71_multi"] += TRAIN_HALF_N_OPS
            loc_eval_cfgs.append(cfg)
            loc_prev_obs.append(ymap)
            seen_loc_keys.add(_cfg_key(cfg))

        t0 = time.perf_counter()
        all_ranked = sorted(
            range(len(loc_eval_cfgs)),
            key=lambda i: _robust_arm_score_3r([loc_prev_obs[i][r] for r in TRAIN_REGIMES], tau_spike=TAU_SPIKE_DEFAULT),
        )
        fin_loc = all_ranked[:2]
        # Reverse order for Stage-3 ABBA verification relative to earlier evaluation order
        abba_loc = sorted(fin_loc, key=lambda i: -i)
        t_opt += (time.perf_counter() - t0) * 1000.0

        loc_s3_obs: Dict[int, Dict[int, float]] = {i: {} for i in abba_loc}
        for i in abba_loc:
            cfg = loc_eval_cfgs[i]
            for r in TRAIN_REGIMES:
                rep = _eval_v71(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                loc_s3_obs[i][r] = y
                rows.append(_make_search_row(seed, "oa_df_sh_loc_v71_multi", step, "s3_abba_15360", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_loc_v71_multi"] += TRAIN_N_OPS

        t0 = time.perf_counter()
        best_loc_i = min(
            abba_loc,
            key=lambda i: _minimax_j_multi([
                _agg_same_arm_robust(loc_prev_obs[i][r], loc_s3_obs[i][r], tau_spike=TAU_SPIKE_DEFAULT)
                for r in TRAIN_REGIMES
            ]),
        )
        winners[(seed, "oa_df_sh_loc_v71_multi")] = dict(loc_eval_cfgs[best_loc_i])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["oa_df_sh_loc_v71_multi"] += t_opt
        distinct_cfgs["oa_df_sh_loc_v71_multi"].append(len(seen_loc_keys))

        # 2) oa_df_sh_v69_multi: v6.9 raw unweighted Stage-1 _promote_stage2_eb(alpha_eb=0.15)
        #    + unweighted Stage-1/2 mean on same pool.
        #    Stage-1 8*3*15,360 + Stage-2 ABBA 2*3*15,360 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        oa_s1 = _select_d_optimal_np(Phi_phys_v71, k=8, seed=seed * 53 + 7, anchor_idxs=[0, 1])
        t_opt += (time.perf_counter() - t0) * 1000.0

        oa_obs: Dict[int, Dict[int, List[float]]] = {idx: {r: [] for r in TRAIN_REGIMES} for idx in oa_s1}
        oa_ovf_kops: Dict[int, List[float]] = {idx: [] for idx in oa_s1}
        step = 0
        for idx in oa_s1:
            cfg = pool[idx]
            for r in TRAIN_REGIMES:
                rep = _eval_v71(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                oa_obs[idx][r].append(y)
                oa_ovf_kops[idx].append(1000.0 * float(rep["bucket_overflows"]) / float(TRAIN_N_OPS))
                rows.append(_make_search_row(seed, "oa_df_sh_v69_multi", step, "s1_15360", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_v69_multi"] += TRAIN_N_OPS

        t0 = time.perf_counter()
        X1_oa = np.asarray(
            [_encode_phi_phys_v71(pool[idx], ovf_per_kops=statistics.mean(oa_ovf_kops[idx])) for idx in oa_s1],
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
                rep = _eval_v71(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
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

        # 3) co_mm_ts_phys_v71_multi: Physical-Basis Hierarchical Bayesian TS (d = 3 + 19 = 22)
        #    6 * 3 * 15,360 + 12 * 15,360 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        opt_phys = COMMTSPhysOptimizerV71(pool, BASE_DPTR16_CFG, seed=seed * 67 + 5)
        t_opt += (time.perf_counter() - t0) * 1000.0
        seen_phys = set()
        for step in range(30):
            t0 = time.perf_counter()
            c_idx, r, stage = opt_phys.select_next(step)
            t_opt += (time.perf_counter() - t0) * 1000.0
            cfg = opt_phys.candidates[c_idx]
            rep = _eval_v71(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
            js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
            y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
            t0 = time.perf_counter()
            opt_phys.observe(c_idx, r, y)
            t_opt += (time.perf_counter() - t0) * 1000.0
            seen_phys.add(_cfg_key(cfg))
            rows.append(_make_search_row(seed, "co_mm_ts_phys_v71_multi", step, stage, r, TRAIN_N_OPS, cfg, rep, y, js))
            total_ops_used["co_mm_ts_phys_v71_multi"] += TRAIN_N_OPS
        t0 = time.perf_counter()
        winners[(seed, "co_mm_ts_phys_v71_multi")] = opt_phys.select_final()
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["co_mm_ts_phys_v71_multi"] += t_opt
        distinct_cfgs["co_mm_ts_phys_v71_multi"].append(len(seen_phys))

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
                rep = _eval_v71(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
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
    from experiments.v71.formal_verify import run_all_verifications

    t_start = time.perf_counter()
    fv_rep = run_all_verifications()

    posix_mode = "v71_posix" if "v71_posix" in MODE_MAP else "posix_pipe_criu"

    k60 = GnoV60NativeKernel()
    k65 = GnoV65NativeKernel()
    k68 = GnoV68NativeKernel()
    k69 = GnoV69NativeKernel()
    k70 = GnoV70NativeKernel()
    k71 = GnoV71NativeKernel()
    try:
        seeds = [3401, 3402]
        repeats = 7
        n_ops = 184_320

        # Warm up each kernel pool
        k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=9_600, regime=1, seed=3401)
        time.sleep(0.005)
        k65.run_gt_bench(mode="v65_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3401)
        time.sleep(0.005)
        k68.run_gt_bench(mode="v68_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3401)
        time.sleep(0.005)
        k69.run_gt_bench(mode="v69_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3401)
        time.sleep(0.005)
        k70.run_gt_bench(mode="v70_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3401)
        time.sleep(0.005)
        k71.run_gt_bench(mode="v71_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3401)

        winners, search_rows, avg_opt_ms, avg_distinct, ops_per_seed = run_policy_search_equal_ops(k71, seeds=seeds)

        search_csv = os.path.join(OUT_DIR, "search-v71.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v60 = {
            k: v for k, v in BASE_DPTR16_CFG.items()
            if k not in (
                "prefetch_mode", "prefetch_dist", "pf_gate_pages",
                "bucket_policy", "b16_ovf_thresh", "pipe_mode",
                "unique_rec_fastpath", "cmpge_live_mode", "flat_root_mode",
                "parent_df_spec_mode", "rec_batch16_mode",
                "dense_opt_mode", "ipc_rec_opt_mode",
                "dense_hot_spec_mode", "rec_fast_opt_mode",
                "dense_ptr_mode", "rec_pf_decoupled_mode",
            )
        }
        cfg_v60["hash_fn"] = 0

        cfg_v65 = {
            k: v for k, v in BASE_DPTR16_CFG.items()
            if k not in (
                "pipe_mode", "unique_rec_fastpath", "cmpge_live_mode",
                "flat_root_mode", "parent_df_spec_mode", "rec_batch16_mode",
                "dense_opt_mode", "ipc_rec_opt_mode",
                "dense_hot_spec_mode", "rec_fast_opt_mode",
                "dense_ptr_mode", "rec_pf_decoupled_mode",
            )
        }
        cfg_v65.update({"bucket_policy": 2, "load_factor_pct": 70})

        cfg_v68 = {
            k: v for k, v in BASE_DPTR16_CFG.items()
            if k not in (
                "dense_opt_mode", "ipc_rec_opt_mode",
                "dense_hot_spec_mode", "rec_fast_opt_mode",
                "dense_ptr_mode", "rec_pf_decoupled_mode",
            )
        }

        cfg_v69_d1_i1_b16 = {
            k: v for k, v in BASE_DPTR16_CFG.items()
            if k not in (
                "dense_hot_spec_mode", "rec_fast_opt_mode",
                "dense_ptr_mode", "rec_pf_decoupled_mode",
            )
        }

        cfg_v70_dh1_rf1_b16 = {
            k: v for k, v in BASE_DPTR16_CFG.items()
            if k not in ("dense_ptr_mode", "rec_pf_decoupled_mode")
        }

        cfg_v71_dp0_rpf0_b16 = dict(BASE_DPTR16_CFG, dense_ptr_mode=0, rec_pf_decoupled_mode=0, bucket_policy=2, load_factor_pct=70)
        cfg_v71_dp1_rpf0_b16 = dict(BASE_DPTR16_CFG, dense_ptr_mode=1, rec_pf_decoupled_mode=0, bucket_policy=2, load_factor_pct=70)
        cfg_v71_dp0_rpf1_b16 = dict(BASE_DPTR16_CFG, dense_ptr_mode=0, rec_pf_decoupled_mode=1, bucket_policy=2, load_factor_pct=70)
        cfg_v71_dp1_rpf1_b16 = dict(BASE_DPTR16_CFG, dense_ptr_mode=1, rec_pf_decoupled_mode=1, bucket_policy=2, load_factor_pct=70)
        cfg_v71_dp1_rpf2_b16 = dict(BASE_DPTR16_CFG, dense_ptr_mode=1, rec_pf_decoupled_mode=2, bucket_policy=2, load_factor_pct=70)
        cfg_v71_dp1_rpf1_adapt = dict(BASE_DPTR16_CFG, dense_ptr_mode=1, rec_pf_decoupled_mode=1, bucket_policy=3, load_factor_pct=70)

        all_meas: Dict[str, List[Dict[str, Any]]] = {}
        mismatches = 0
        total_checked = 0

        for regime, rname, short in HOLDOUT_REGIMES:
            reg_rows: List[Dict[str, Any]] = []
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v71_dp1_rpf1_b16),
                    ("v60", "v60", cfg_v60),
                    ("v65", "v65", cfg_v65),
                    ("v68", "v68", cfg_v68),
                    ("v69_d1_i1_b16", "v69", cfg_v69_d1_i1_b16),
                    ("v70_dh1_rf1_b16", "v70", cfg_v70_dh1_rf1_b16),
                    ("v71_dp0_rpf0_b16", "v71", cfg_v71_dp0_rpf0_b16),
                    ("v71_dp1_rpf0_b16", "v71", cfg_v71_dp1_rpf0_b16),
                    ("v71_dp0_rpf1_b16", "v71", cfg_v71_dp0_rpf1_b16),
                    ("v71_dp1_rpf1_b16", "v71", cfg_v71_dp1_rpf1_b16),
                    ("v71_dp1_rpf2_b16", "v71", cfg_v71_dp1_rpf2_b16),
                    ("v71_dp1_rpf1_adapt", "v71", cfg_v71_dp1_rpf1_adapt),
                    ("search_oa_df_sh_loc_v71", "v71", winners[(seed, "oa_df_sh_loc_v71_multi")]),
                    ("search_oa_df_sh_v69", "v71", winners[(seed, "oa_df_sh_v69_multi")]),
                    ("search_co_mm_ts_phys_v71", "v71", winners[(seed, "co_mm_ts_phys_v71_multi")]),
                    ("search_random_1x", "v71", winners[(seed, "random_1x_multi")]),
                ]
                prev_pool = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        if prev_pool is not None and eng != prev_pool and prev_pool in ("v60", "v65", "v68", "v69", "v70", "v71"):
                            time.sleep(0.005)
                        prev_pool = eng
                        if eng == "posix":
                            r = k71.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60":
                            r = k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v65":
                            r = k65.run_gt_bench(mode="v65_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v68":
                            r = k68.run_gt_bench(mode="v68_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v69":
                            r = k69.run_gt_bench(mode="v69_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v70":
                            r = k70.run_gt_bench(mode="v70_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k71.run_gt_bench(mode="v71_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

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
                            "dense_ptr_spec_batches": r.get("dense_ptr_spec_batches", 0),
                            "dense_ptr_writes": r.get("dense_ptr_writes", 0),
                            "dense_ptr_epoch_misses": r.get("dense_ptr_epoch_misses", 0),
                            "rec_pf_decoupled_batches": r.get("rec_pf_decoupled_batches", 0),
                            "rec_pf_val_lines": r.get("rec_pf_val_lines", 0),
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })
            all_meas[rname] = reg_rows
            out_csv = os.path.join(OUT_DIR, f"measurements-v71-{short}.csv")
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(reg_rows)

        # 36 Python oracle checks: 3 regimes x 2 seeds x 2 dense_ptr_mode x 3 rec_pf_decoupled_mode
        oracle_mismatches = 0
        oracle_total = 0
        for regime, _, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_dptr16_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                for dp in (0, 1):
                    for rpf in (0, 1, 2):
                        r = k71.run_gt_bench(
                            mode="v71_gt_adapt", workers=2, n_ops=9_600, regime=regime, seed=seed,
                            config=dict(BASE_DPTR16_CFG, dense_ptr_mode=dp, rec_pf_decoupled_mode=rpf),
                        )
                        if (
                            r["read_xor_64"] != o["read_xor_64"]
                            or r["ipc_xor_64"] != o["ipc_xor_64"]
                            or r["recovered_xor_64"] != o["recovered_xor_64"]
                        ):
                            oracle_mismatches += 1
                        oracle_total += 1

        if mismatches != 0 or oracle_mismatches != 0:
            raise RuntimeError(
                f"Bit-exactness failure: cross_kernel_mismatches={mismatches}/{total_checked}, "
                f"python_oracle_mismatches={oracle_mismatches}/{oracle_total}"
            )

        cu_path = os.path.join(OUT_DIR, "gno_v71_dptr16_megakernel.cu")
        cu_sha = _emit_cuda_blueprint_v71(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-DPTR16 v7.1 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/{oracle_total} "
            f"| formal_verify = PASS ({fv_rep['invariants_passed']} invariants, {fv_rep['elapsed_sec']}s)"
        )
        print(
            f"SHA256: sparse={_sha(os.path.join(OUT_DIR, 'measurements-v71-massive_sparse.csv'))}, "
            f"hot={_sha(os.path.join(OUT_DIR, 'measurements-v71-hot_overwrite.csv'))}, "
            f"skew={_sha(os.path.join(OUT_DIR, 'measurements-v71-mixed_skew.csv'))}, "
            f"search={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print(f"Equal-op budget/seed: {ops_per_seed} | avg_opt_wall_ms: {avg_opt_ms} | avg_distinct_cfgs: {avg_distinct}")
        for seed in seeds:
            for m in (
                "oa_df_sh_loc_v71_multi",
                "oa_df_sh_v69_multi",
                "co_mm_ts_phys_v71_multi",
                "random_1x_multi",
            ):
                wc = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:24s}: hfn={wc['hash_fn']} bpol={wc['bucket_policy']} "
                    f"dp={wc['dense_ptr_mode']} rpf={wc['rec_pf_decoupled_mode']} "
                    f"dh={wc['dense_hot_spec_mode']} rf={wc['rec_fast_opt_mode']} "
                    f"pt={wc['promote_thresh']} lf={wc['load_factor_pct']} "
                    f"pfmode={wc['prefetch_mode']} gran={wc['filter_gran']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v60",
            "v65",
            "v68",
            "v69_d1_i1_b16",
            "v70_dh1_rf1_b16",
            "v71_dp0_rpf0_b16",
            "v71_dp1_rpf0_b16",
            "v71_dp0_rpf1_b16",
            "v71_dp1_rpf1_b16",
            "v71_dp1_rpf2_b16",
            "v71_dp1_rpf1_adapt",
            "search_oa_df_sh_loc_v71",
            "search_oa_df_sh_v69",
            "search_co_mm_ts_phys_v71",
            "search_random_1x",
        )
        for _, rname, _ in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = all_meas[rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v60 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v60")
            p50_v70 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v70_dh1_rf1_b16")
            p50_base = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v71_dp0_rpf0_b16")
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
                dpb = int(statistics.median(r["dense_ptr_spec_batches"] for r in crows))
                dpw = int(statistics.median(r["dense_ptr_writes"] for r in crows))
                rpf_b = int(statistics.median(r["rec_pf_decoupled_batches"] for r in crows))
                rpf_v = int(statistics.median(r["rec_pf_val_lines"] for r in crows))
                print(
                    f"  {cname:26s} P50={p50:9.2f}us (IQR={iqr:6.2f}, P95={p95:9.2f}) | "
                    f"vsPOSIX={p50_posix/p50:6.2f}x vsV60={p50_v60/p50:5.2f}x vsV70={p50_v70/p50:5.2f}x vsDP0={p50_base/p50:5.2f}x | "
                    f"exec={ex:7.1f} ipc={ip:5.1f} rec={rc:6.1f} | ov={ov:5d} dpb={dpb:5d} dpw={dpw:5d} rpfb={rpf_b:5d} rpfv={rpf_v:5d}"
                )
    finally:
        k60.close()
        k65.close()
        k68.close()
        k69.close()
        k70.close()
        k71.close()


if __name__ == "__main__":
    run_experiment()
