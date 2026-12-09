"""GPU-Native OS v7.3 (`GNO-HDPR16`) Full Experiment, SIMT-Predicated Dense Execution / All-Version Recovery Prefetch Ablation & Adaptive Ridge-Leverage Paired-Delta Search Suite.

Compares POSIX baseline, v6.0 (`v60`), v6.5 (`v65`), v6.8 (`v68`), v6.9 (`v69_d1_i1_b16`),
v7.0 (`v70_dh1_rf1_b16`), v7.1 (`v71_dp1_rpf1_b16`), v7.2 (`v72_lbm1_ebm1_b16`, cross-pool),
and v7.3 SIMT-Predicated Dense Execution / All-Version Recovery Prefetch (`v75_pd0_rv0_b16`,
`v75_pd1_rv0_b16`, `v75_pd0_rv1_b16`, `v75_pd1_rv1_b16`)
plus strict equal-op-budget (`460,800` training ops/seed, all `n_ops % 960 == 0`) 31-knob policy search comparing:
  - `oa_df_sh_pdelta_v75_multi` (Stage-1 D-optimal 6*3*15,360 + Stage-2 Adaptive Ridge-Leverage 4-knob 1-flip
                                 Paired-Delta 4*3*7,680 + Stage-3 ABBA verification 2*3*15,360 with
                                 `_agg_same_arm_robust(tau_spike=0.35)` = 460,800 ops EXACT)
  - `oa_df_sh_v69_multi`        (v6.9 raw unweighted Stage-1 `_promote_stage2_eb(alpha_eb=0.15)` + unweighted
                                 Stage-1/2 mean on same pool: 8*3*15,360 + 2*3*15,360 = 460,800 ops EXACT)
  - `co_mm_ts_phys_v75_multi`   (Physical-Basis Hierarchical Bayesian TS, shared-slope `d = 3 + 23 = 26` on
                                 `Psi_phys_v75`: 6*3*15,360 + 12*15,360 = 460,800 ops EXACT)
  - `random_1x_multi`           (Uniform random search across regimes {0, 1, 2}: 10*3*15,360 = 460,800 ops EXACT)
across 3 unseen large-scale holdout regimes (`N = 184,320`, `E = 8`, seeds `3601, 3602` x 7 ABBA repeats = 14 samples/candidate).
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import qmc

from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v65.runtime import GnoV65NativeKernel
from experiments.v68.runtime import GnoV68NativeKernel
from experiments.v69.runtime import GnoV69NativeKernel
from experiments.v70.runtime import GnoV70NativeKernel
from experiments.v71.runtime import GnoV71NativeKernel
from experiments.v72.runtime import GnoV72NativeKernel
from experiments.v73.runtime import GnoV73NativeKernel
from experiments.v73.experiment import (
    _agg_same_arm_robust,
    _composite_y,
    _composite_y_struct,
    _encode_phi_phys_base8,
    _encode_psi_phys_shared_3r,
    _make_search_row,
    _minimax_j_multi,
    _ovf_prior_per_kops,
    _promote_stage2_eb,
    _robust_arm_score_3r,
    _select_d_optimal_np,
    _struct_elapsed_us,
    _tchebycheff,
    _winsorize_y_matrix_3r,
)
from experiments.v75.runtime import (
    DEFAULT_GT_CONFIG,
    GnoV75NativeKernel,
    MODE_MAP,
    emit_v75_cuda_megakernel,
    eval_hdpr16_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ALPHA_OVF_US_PER_KOP = 18.0
TRAIN_REGIMES: Tuple[int, int, int] = (0, 1, 2)
TRAIN_N_OPS = 15_360        # 16 * 960 -> 10 * 3 * 15,360 = 460,800 ops/seed EXACT
TRAIN_HALF_N_OPS = 7_680    # 8 * 960  -> 6 * 3 * 15,360 + 4 * 3 * 7,680 + 2 * 3 * 15,360 = 460,800 ops/seed EXACT
EQUAL_OP_BUDGET = 460_800
TAU_SPIKE_DEFAULT = 0.35

DOMAINS_V73: Dict[str, Tuple[List[int], str]] = {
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
    "lazy_dense_bm_mode":    ([0, 1],              "bin"),
    "epoch_slot_bm_mode":    ([0, 1],              "bin"),
    "pred_dense_exec_mode":  ([0, 1],              "bin"),
    "rec_pf_val_all_mode":   ([0, 1],              "bin"),
    "perm_elide_pred_mode":  ([0, 1],              "bin"),
    "rec_phb_simd_pf_mode":  ([0, 1],              "bin"),
}

SEARCH_SPACE_V73: Dict[str, List[int]] = {k: v[0] for k, v in DOMAINS_V73.items()}
PARAM_NAMES_V73: List[str] = list(SEARCH_SPACE_V73.keys())

PDELTA_FRONTIER_V73: Tuple[str, ...] = (
    "perm_elide_pred_mode",
    "rec_phb_simd_pf_mode",
    "pred_dense_exec_mode",
    "rec_pf_val_all_mode",
    "lazy_dense_bm_mode",
    "epoch_slot_bm_mode",
    "dense_ptr_mode",
    "rec_pf_decoupled_mode",
)

BASE_SIMT16_CFG: Dict[str, int] = {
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
    "lazy_dense_bm_mode": 1,
    "epoch_slot_bm_mode": 1,
    "pred_dense_exec_mode": 1,
    "rec_pf_val_all_mode": 1,
    "perm_elide_pred_mode": 1,
    "rec_phb_simd_pf_mode": 1,
    "ipc_hoist_pf_mode": 1,
    "exec_hoist_sbm_mode": 1,
    "rec_defer_promo_mode": 1,
}
BASE_ADAPT_SIMT16_CFG: Dict[str, int] = dict(BASE_SIMT16_CFG, bucket_policy=3)

HOLDOUT_REGIMES: List[Tuple[int, str, str]] = [
    (1, "massive_sparse_ipc_8ckpt", "massive_sparse"),
    (2, "hot_overwrite_ipc_8ckpt", "hot_overwrite"),
    (0, "mixed_skew_ipc_8ckpt", "mixed_skew"),
]

_ORD_STATS_V73: Dict[str, Tuple[float, float]] = {}
for _k, (_vals, _kind) in DOMAINS_V73.items():
    if _kind in ("lin", "log2", "log2_ad", "log2_ab16"):
        _xs = [math.log2(v) if _kind.startswith("log2") else float(v) for v in _vals]
        _mu = sum(_xs) / len(_xs)
        _sd = math.sqrt(sum((x - _mu) ** 2 for x in _xs) / len(_xs))
        _ORD_STATS_V73[_k] = (_mu, _sd)


PHI_PHYS_NAMES_V73: Tuple[str, ...] = (
    "intercept",
    "load_factor_pct",
    "bucket_policy_b8",
    "bucket_policy_b16",
    "bucket_policy_ab16",
    "hash_fn_fib",
    "prefetch_mode_on",
    "filter_gran_sec64",
    "cmpge_live_mode",
    "flat_root_mode",
    "parent_df_spec_mode",
    "rec_batch16_mode",
    "dense_opt_mode",
    "ipc_rec_opt_mode",
    "dense_hot_spec_mode",
    "rec_fast_opt_mode",
    "dense_ptr_mode",
    "rec_pf_decoupled_mode_1",
    "rec_pf_decoupled_mode_2",
    "lazy_dense_bm_mode",
    "epoch_slot_bm_mode",
    "pred_dense_exec_mode",
    "rec_pf_val_all_mode",
    "log1p_ovf",
)






def _encode_phi_phys_v75(cfg: Dict[str, int], ovf_per_kops: Optional[float] = None) -> List[float]:
    """24-dim v7.3 overflow-aware physical basis: v7.2's 22-dim + `pred_dense_exec_mode` + `rec_pf_val_all_mode`."""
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
        1.0 if cfg["lazy_dense_bm_mode"] else 0.0,
        1.0 if cfg["epoch_slot_bm_mode"] else 0.0,
        1.0 if cfg["pred_dense_exec_mode"] else 0.0,
        1.0 if cfg["rec_pf_val_all_mode"] else 0.0,
        math.log1p(ovf_val),
    ]


PHI_PHYS_DIM_V73 = len(_encode_phi_phys_v75(BASE_SIMT16_CFG))       # 24
PSI_PHYS_DIM_V73 = 3 + (PHI_PHYS_DIM_V73 - 1)                       # 26 (3 regime intercepts + 23 physical/ovf slopes)




def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES_V73)


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(SEARCH_SPACE_V73[p]) for p in PARAM_NAMES_V73}


def _sample_stratified_pool_v75(rng: random.Random, n_total: int = 512) -> List[Dict[str, int]]:
    pool = [dict(BASE_SIMT16_CFG), dict(BASE_ADAPT_SIMT16_CFG)]
    quotas = [(3, 200), (1, 160), (0, 75), (2, n_total - 2 - 200 - 160 - 75)]
    for hfn, count in quotas:
        for _ in range(count):
            c = _sample_random_cfg(rng)
            c["hash_fn"] = hfn
            pool.append(c)
    return pool


def _eval_v75(k: GnoV75NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_gt_bench(mode="v75_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)


















def _select_pdelta_knobs_v75(
    X1: np.ndarray,
    Y1: np.ndarray,
    phi_names: Sequence[str],
    frontier: Tuple[str, ...] = PDELTA_FRONTIER_V73,
    k_knobs: int = 4,
    reg: float = 4.0,
) -> Tuple[str, ...]:
    """Adaptive Ridge-Leverage knob selector for Stage-2 Paired-Delta coordinate refinement.

    Fits L2 ridge regression (`reg=4.0`, unpenalized intercept `reg[0]=1e-6`) on Stage-1
    observations `(X1, Y1)` and scores each knob in `frontier` by its total cross-regime
    leverage `sum_r |w_{knob,r}|` (summing across indicator columns for multi-level knobs
    such as `rec_pf_decoupled_mode`). Selects the top `k_knobs` distinct knobs with
    deterministic tie-breaking favoring the `frontier` order.
    """
    X = np.asarray(X1, dtype=np.float64)
    Y = np.asarray(Y1, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    d = X.shape[1]
    reg_vec = np.full(d, float(reg), dtype=np.float64)
    if d > 0:
        reg_vec[0] = 1e-6
    A = X.T @ X + np.diag(reg_vec)
    L = np.linalg.cholesky(A)
    W = np.linalg.solve(L.T, np.linalg.solve(L, X.T @ Y))

    scored: List[Tuple[float, int, str]] = []
    for pos, knob in enumerate(frontier):
        col_idxs = [
            idx for idx, name in enumerate(phi_names)
            if name == knob or name.startswith(f"{knob}_")
        ]
        lev = sum(float(np.sum(np.abs(W[idx]))) for idx in col_idxs)
        scored.append((-round(lev, 12), pos, knob))
    scored.sort()
    return tuple(knob for _, _, knob in scored[:k_knobs])





def _ordered_knob_flips(knob: str, cur_val: int) -> List[int]:
    dom = SEARCH_SPACE_V73[knob]
    if len(dom) <= 1:
        return []
    if knob == "bucket_policy":
        pref = [2, 1, 0]
        return [v for v in pref if v in dom and v != cur_val]
    if knob in (
        "perm_elide_pred_mode",
        "rec_phb_simd_pf_mode",
        "pred_dense_exec_mode",
        "rec_pf_val_all_mode",
        "lazy_dense_bm_mode",
        "epoch_slot_bm_mode",
        "dense_ptr_mode",
        "rec_fast_opt_mode",
        "hash_fn",
    ):
        return [v for v in reversed(dom) if v != cur_val]
    return sorted([v for v in dom if v != cur_val], key=lambda v: abs(v - cur_val))

def _generate_pdelta_neighbors_v75(
    center_cfg: Dict[str, int],
    seen_keys: set,
    knobs: Optional[Sequence[str]] = None,
    k_target: int = 4,
    backup_centers: Optional[List[Dict[str, int]]] = None,
    backfill_pool: Optional[List[Dict[str, int]]] = None,
) -> List[Dict[str, int]]:
    """Generates `k_target` (default 4) unique 1-flip Paired-Delta coordinate neighbors of `center_cfg`.

    Pass 1 produces 1 primary flip per knob across `knobs` (defaults to `PDELTA_FRONTIER_V73[:4]`).
    If any primary flip was already evaluated in `seen_keys`, remaining slots are filled from:
    Pass 2 (secondary flips on `knobs` and remaining `PDELTA_FRONTIER_V73` knobs of `center_cfg`),
    Pass 3 (1-flip neighbors of `backup_centers`),
    Pass 4 (unseen configs from `backfill_pool`).
    """
    active_knobs = tuple(knobs) if knobs is not None else PDELTA_FRONTIER_V73[:k_target]
    extended_knobs = active_knobs + tuple(k for k in PDELTA_FRONTIER_V73 if k not in active_knobs)

    local_seen = set(seen_keys)
    out: List[Dict[str, int]] = []

    def _try_add(cand: Dict[str, int]) -> bool:
        key = _cfg_key(cand)
        if key in local_seen:
            return False
        local_seen.add(key)
        out.append(cand)
        return True

    # Pass 1: 1 primary 1-flip neighbor per knob in active_knobs
    for knob in active_knobs:
        if len(out) >= k_target:
            break
        for alt in _ordered_knob_flips(knob, center_cfg[knob]):
            cand = dict(center_cfg)
            cand[knob] = alt
            if _try_add(cand):
                break

    # Pass 2: secondary alternatives on active_knobs + remaining frontier knobs
    for knob in extended_knobs:
        for alt in _ordered_knob_flips(knob, center_cfg[knob]):
            if len(out) >= k_target:
                break
            cand = dict(center_cfg)
            cand[knob] = alt
            _try_add(cand)

    # Pass 3: 1-flip neighbors of backup centers (e.g. 2nd/3rd-best Stage-1 arms)
    if backup_centers and len(out) < k_target:
        for bcfg in backup_centers:
            for knob in active_knobs:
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






class COMMTSPhysOptimizerV73:
    """Physical-Basis Hierarchical Bayesian TS on Psi_phys_v75 (d = 3 + 23 = 26)."""

    def __init__(self, candidates: List[Dict[str, int]], base_cfg: Dict[str, int], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.candidates = [dict(base_cfg)] + [c for c in candidates if c != base_cfg]
        phis_phys = [_encode_phi_phys_v75(c) for c in self.candidates]
        self.psis = {
            r: np.asarray([_encode_psi_phys_shared_3r(p, r) for p in phis_phys], dtype=np.float64)
            for r in TRAIN_REGIMES
        }
        self.d = PSI_PHYS_DIM_V73  # 26
        self.lam0 = np.asarray(
            [0.01, 0.01, 0.01] + [0.75] * (PHI_PHYS_DIM_V73 - 1),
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




def _emit_cuda_blueprint_v75(cu_path: str) -> str:
    """Emits the v7.3 CUDA megakernel blueprint to `cu_path` and returns its 12-char SHA-256 prefix."""
    res = emit_v75_cuda_megakernel(cu_path)
    if os.path.exists(cu_path):
        with open(cu_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    return str(res)[:12]


def run_policy_search_equal_ops(
    k: GnoV75NativeKernel, seeds: List[int],
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float], Dict[str, int]]:
    methods = (
        "oa_df_sh_pdelta_v75_multi",
        "oa_df_sh_v69_multi",
        "co_mm_ts_phys_v75_multi",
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
            rep = _eval_v75(k, BASE_SIMT16_CFG, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
            anchors_raw[r] = (rep["elapsed_us"], float(rep["written_bytes"]))
            anchors_struct[r] = (_struct_elapsed_us(rep, n_ops=TRAIN_N_OPS), float(rep["written_bytes"]))
            rep_h = _eval_v75(k, BASE_SIMT16_CFG, regime=r, n_ops=TRAIN_HALF_N_OPS, seed=train_seed)
            anchors_struct_half[r] = (_struct_elapsed_us(rep_h, n_ops=TRAIN_HALF_N_OPS), float(rep_h["written_bytes"]))

        pool_rng = random.Random(seed * 97 + 11)
        pool = _sample_stratified_pool_v75(pool_rng, n_total=512)
        Phi_phys_v75 = np.asarray([_encode_phi_phys_v75(c) for c in pool], dtype=np.float64)

        # 1) oa_df_sh_pdelta_v75_multi:
        #    Stage 1: D-optimal 6 * 3 * 15,360 = 276,480 ops (anchored at [0, 1])
        #    Stage 2: Adaptive Ridge-Leverage 4-knob 1-flip Paired-Delta 4 * 3 * 7,680 = 92,160 ops
        #    Stage 3: Top-2 from S1 U S2 in reverse ABBA order * 3 * 15,360 = 92,160 ops
        #             with _agg_same_arm_robust(tau_spike=0.35)
        #    Total = 460,800 ops/seed EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        pd_s1_idx = _select_d_optimal_np(Phi_phys_v75, k=6, seed=seed * 53 + 7, anchor_idxs=[0, 1])
        pd_s1_cfgs = [dict(pool[idx]) for idx in pd_s1_idx]
        t_opt += (time.perf_counter() - t0) * 1000.0

        pd_eval_cfgs: List[Dict[str, int]] = []
        pd_prev_obs: List[Dict[int, float]] = []
        pd_s1_ovf_kops: List[List[float]] = []
        seen_pd_keys = set()
        step = 0
        for cfg in pd_s1_cfgs:
            ymap: Dict[int, float] = {}
            ovfs: List[float] = []
            for r in TRAIN_REGIMES:
                rep = _eval_v75(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                ymap[r] = y
                ovfs.append(1000.0 * float(rep["bucket_overflows"]) / float(TRAIN_N_OPS))
                rows.append(_make_search_row(seed, "oa_df_sh_pdelta_v75_multi", step, "s1_15360", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_pdelta_v75_multi"] += TRAIN_N_OPS
            pd_eval_cfgs.append(cfg)
            pd_prev_obs.append(ymap)
            pd_s1_ovf_kops.append(ovfs)
            seen_pd_keys.add(_cfg_key(cfg))

        t0 = time.perf_counter()
        X1_pd = np.asarray(
            [
                _encode_phi_phys_v75(cfg, ovf_per_kops=statistics.mean(ovfs))
                for cfg, ovfs in zip(pd_s1_cfgs, pd_s1_ovf_kops)
            ],
            dtype=np.float64,
        )
        Y1_pd = np.asarray(
            [[pd_prev_obs[i][r] for r in TRAIN_REGIMES] for i in range(len(pd_s1_cfgs))],
            dtype=np.float64,
        )
        Y1_pd_w = _winsorize_y_matrix_3r(Y1_pd, tau_spike=TAU_SPIKE_DEFAULT)
        selected_knobs = _select_pdelta_knobs_v75(
            X1_pd,
            Y1_pd_w,
            PHI_PHYS_NAMES_V73,
            frontier=PDELTA_FRONTIER_V73,
            k_knobs=4,
            reg=4.0,
        )
        s1_ranked = sorted(
            range(len(pd_eval_cfgs)),
            key=lambda i: _robust_arm_score_3r([pd_prev_obs[i][r] for r in TRAIN_REGIMES], tau_spike=TAU_SPIKE_DEFAULT),
        )
        inc_cfg = pd_eval_cfgs[s1_ranked[0]]
        backup_cfgs = [pd_eval_cfgs[i] for i in s1_ranked[1:3]]
        pd_s2_cfgs = _generate_pdelta_neighbors_v75(
            inc_cfg,
            seen_keys=seen_pd_keys,
            knobs=selected_knobs,
            k_target=4,
            backup_centers=backup_cfgs,
            backfill_pool=pool,
        )
        t_opt += (time.perf_counter() - t0) * 1000.0

        for cfg in pd_s2_cfgs:
            ymap = {}
            for r in TRAIN_REGIMES:
                rep = _eval_v75(k, cfg, regime=r, n_ops=TRAIN_HALF_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_HALF_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct_half[r], n_ops=TRAIN_HALF_N_OPS)
                ymap[r] = y
                rows.append(_make_search_row(seed, "oa_df_sh_pdelta_v75_multi", step, "s2_pdelta_7680", r, TRAIN_HALF_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_pdelta_v75_multi"] += TRAIN_HALF_N_OPS
            pd_eval_cfgs.append(cfg)
            pd_prev_obs.append(ymap)
            seen_pd_keys.add(_cfg_key(cfg))

        t0 = time.perf_counter()
        all_ranked = sorted(
            range(len(pd_eval_cfgs)),
            key=lambda i: _robust_arm_score_3r([pd_prev_obs[i][r] for r in TRAIN_REGIMES], tau_spike=TAU_SPIKE_DEFAULT),
        )
        fin_pd = all_ranked[:2]
        abba_pd = sorted(fin_pd, key=lambda i: -i)
        t_opt += (time.perf_counter() - t0) * 1000.0

        pd_s3_obs: Dict[int, Dict[int, float]] = {i: {} for i in abba_pd}
        for i in abba_pd:
            cfg = pd_eval_cfgs[i]
            for r in TRAIN_REGIMES:
                rep = _eval_v75(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                pd_s3_obs[i][r] = y
                rows.append(_make_search_row(seed, "oa_df_sh_pdelta_v75_multi", step, "s3_abba_15360", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_pdelta_v75_multi"] += TRAIN_N_OPS

        t0 = time.perf_counter()
        best_pd_i = min(
            abba_pd,
            key=lambda i: _minimax_j_multi([
                _agg_same_arm_robust(pd_prev_obs[i][r], pd_s3_obs[i][r], tau_spike=TAU_SPIKE_DEFAULT)
                for r in TRAIN_REGIMES
            ]),
        )
        winners[(seed, "oa_df_sh_pdelta_v75_multi")] = dict(pd_eval_cfgs[best_pd_i])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["oa_df_sh_pdelta_v75_multi"] += t_opt
        distinct_cfgs["oa_df_sh_pdelta_v75_multi"].append(len(seen_pd_keys))

        # 2) oa_df_sh_v69_multi: v6.9 raw unweighted Stage-1 _promote_stage2_eb(alpha_eb=0.15)
        #    + unweighted Stage-1/2 mean on same pool.
        #    Stage-1 8*3*15,360 + Stage-2 ABBA 2*3*15,360 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        oa_s1 = _select_d_optimal_np(Phi_phys_v75, k=8, seed=seed * 53 + 7, anchor_idxs=[0, 1])
        t_opt += (time.perf_counter() - t0) * 1000.0

        oa_obs: Dict[int, Dict[int, List[float]]] = {idx: {r: [] for r in TRAIN_REGIMES} for idx in oa_s1}
        oa_ovf_kops: Dict[int, List[float]] = {idx: [] for idx in oa_s1}
        step = 0
        for idx in oa_s1:
            cfg = pool[idx]
            for r in TRAIN_REGIMES:
                rep = _eval_v75(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                oa_obs[idx][r].append(y)
                oa_ovf_kops[idx].append(1000.0 * float(rep["bucket_overflows"]) / float(TRAIN_N_OPS))
                rows.append(_make_search_row(seed, "oa_df_sh_v69_multi", step, "s1_15360", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_v69_multi"] += TRAIN_N_OPS

        t0 = time.perf_counter()
        X1_oa = np.asarray(
            [_encode_phi_phys_v75(pool[idx], ovf_per_kops=statistics.mean(oa_ovf_kops[idx])) for idx in oa_s1],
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
                rep = _eval_v75(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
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

        # 3) co_mm_ts_phys_v75_multi: Physical-Basis Hierarchical Bayesian TS (d = 3 + 23 = 26)
        #    6 * 3 * 15,360 + 12 * 15,360 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        opt_phys = COMMTSPhysOptimizerV73(pool, BASE_SIMT16_CFG, seed=seed * 67 + 5)
        t_opt += (time.perf_counter() - t0) * 1000.0
        seen_phys = set()
        for step in range(30):
            t0 = time.perf_counter()
            c_idx, r, stage = opt_phys.select_next(step)
            t_opt += (time.perf_counter() - t0) * 1000.0
            cfg = opt_phys.candidates[c_idx]
            rep = _eval_v75(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
            js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
            y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
            t0 = time.perf_counter()
            opt_phys.observe(c_idx, r, y)
            t_opt += (time.perf_counter() - t0) * 1000.0
            seen_phys.add(_cfg_key(cfg))
            rows.append(_make_search_row(seed, "co_mm_ts_phys_v75_multi", step, stage, r, TRAIN_N_OPS, cfg, rep, y, js))
            total_ops_used["co_mm_ts_phys_v75_multi"] += TRAIN_N_OPS
        t0 = time.perf_counter()
        winners[(seed, "co_mm_ts_phys_v75_multi")] = opt_phys.select_final()
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["co_mm_ts_phys_v75_multi"] += t_opt
        distinct_cfgs["co_mm_ts_phys_v75_multi"].append(len(seen_phys))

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
                rep = _eval_v75(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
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
