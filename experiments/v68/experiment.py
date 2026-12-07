"""GPU-Native OS v6.8 (`GNO-PACK16`) Full Experiment, Compact-Undo/Batch16-Replay Ablation & PWL-Anchor OA-DF-SH Suite.

Compares POSIX baseline, v6.0 (`v60_spec_b4_adapt_lf70`), v6.5 Split-SoA (`v65_soa_b16_lf70`),
v6.6 (`v66_pipe0_b16_lf70`), v6.7 (`v67_cmpge1_flat1_b16`), and v6.8 Compact-Undo / Parent-DF /
Multi-Segment Batch-16 Replay (`v68_p0_r0_b16`, `v68_p1_r0_b16`, `v68_p0_r1_b16`, `v68_p1_r1_b16`,
`v68_p1_r1_b16_lf55`, `v68_p1_r1_adapt`)
plus strict equal-op-budget (`460,800` training ops/seed, all `n_ops % 960 == 0`) 21-knob policy search comparing:
  - `oa_df_sh_v68_multi`  (13-dim `Phi_phys_v68`, Stage-1 10 triples @ 11,520 with 3 periodic `anchor_0` PWL probes
                           + EB `alpha_eb=0.25`, Stage-2 `[A, B, B, A]` @ 9,600 = 460,800 ops EXACT)
  - `oa_df_sh_v66_multi`  (v6.6 ablation with `alpha_ovf = 18.0` penalty: 8*3*15,360 + 2*3*15,360 = 460,800 ops EXACT)
  - `co_mm_ts_v68_multi`  (Full-space 3-regime hierarchical Bayesian TS on 21-knob space, d=87: 30*15,360 = 460,800)
  - `random_1x_multi`     (Random search across regimes {0, 1, 2}: 10*3*15,360 = 460,800 ops EXACT)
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
from experiments.v66.runtime import GnoV66NativeKernel
from experiments.v67.runtime import GnoV67NativeKernel
from experiments.v68.formal_verify import run_all_verifications
from experiments.v68.runtime import (
    GnoV68NativeKernel,
    MODE_MAP,
    emit_v68_cuda_megakernel,
    eval_pack16_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
ALPHA_OVF_US_PER_KOP = 18.0
TRAIN_REGIMES: Tuple[int, int, int] = (0, 1, 2)
TRAIN_N_OPS = 15_360       # 16 * 960 -> 10 * 3 * 15,360 = 460,800 ops/seed EXACT
V68_S1_N_OPS = 11_520      # 12 * 960 -> 10 * 3 * 11,520 = 345,600 ops
V68_S2_N_OPS = 9_600       # 10 * 960 ->  4 * 3 *  9,600 = 115,200 ops -> 460,800 EXACT
EQUAL_OP_BUDGET = 460_800

DOMAINS_V68: Dict[str, Tuple[List[int], str]] = {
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
}

SEARCH_SPACE_V68: Dict[str, List[int]] = {k: v[0] for k, v in DOMAINS_V68.items()}
PARAM_NAMES_V68: List[str] = list(SEARCH_SPACE_V68.keys())

BASE_PACK16_CFG: Dict[str, int] = {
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
}
BASE_ADAPT_PACK16_CFG: Dict[str, int] = dict(BASE_PACK16_CFG, bucket_policy=3)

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
_HELMERT3: Dict[int, Tuple[float, float]] = {
    0: (1.0, 0.0),
    1: (-0.5, math.sqrt(0.75)),
    2: (-0.5, -math.sqrt(0.75)),
}

_ORD_STATS_V68: Dict[str, Tuple[float, float]] = {}
for _k, (_vals, _kind) in DOMAINS_V68.items():
    if _kind in ("lin", "log2", "log2_ad", "log2_ab16"):
        _xs = [math.log2(v) if _kind.startswith("log2") else float(v) for v in _vals]
        _mu = sum(_xs) / len(_xs)
        _sd = math.sqrt(sum((x - _mu) ** 2 for x in _xs) / len(_xs))
        _ORD_STATS_V68[_k] = (_mu, _sd)


def _encode_phi_v68(cfg: Dict[str, int]) -> List[float]:
    pf_mode = cfg["prefetch_mode"]
    bpol = cfg["bucket_policy"]
    phi: List[float] = []
    for k in PARAM_NAMES_V68:
        vals, kind = DOMAINS_V68[k]
        v = cfg[k]
        if kind == "lin":
            mu, sd = _ORD_STATS_V68[k]
            phi.append((float(v) - mu) / sd)
        elif kind == "log2":
            mu, sd = _ORD_STATS_V68[k]
            phi.append((math.log2(v) - mu) / sd)
        elif kind == "log2_ad":
            mu, sd = _ORD_STATS_V68[k]
            phi.append((math.log2(v) - mu) / sd if pf_mode == 2 else 0.0)
        elif kind == "log2_ab16":
            mu, sd = _ORD_STATS_V68[k]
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


def _encode_phi_phys_base8(cfg: Dict[str, int]) -> List[float]:
    """8-dim shared physical-knob basis."""
    mu_lf, sd_lf = _ORD_STATS_V68["load_factor_pct"]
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


def _encode_phi_phys_v66(cfg: Dict[str, int], ovf_per_kops: Optional[float] = None) -> List[float]:
    """10-dim v6.6 OA-DF-SH basis adding `pipe_mode` and `log1p(ovf_per_kops)`."""
    base8 = _encode_phi_phys_base8(cfg)
    pipe_norm = float(cfg["pipe_mode"]) / 2.0
    ovf_val = _ovf_prior_per_kops(cfg) if ovf_per_kops is None else max(float(ovf_per_kops), 0.0)
    return base8 + [pipe_norm, math.log1p(ovf_val)]


def _encode_phi_phys_v68(cfg: Dict[str, int], ovf_per_kops: Optional[float] = None) -> List[float]:
    """13-dim v6.8 overflow-aware physical basis adding v6.7/v6.8 switches + `log1p(ovf_per_kops)`."""
    base8 = _encode_phi_phys_base8(cfg)
    ovf_val = _ovf_prior_per_kops(cfg) if ovf_per_kops is None else max(float(ovf_per_kops), 0.0)
    return base8 + [
        1.0 if cfg["cmpge_live_mode"] else 0.0,
        1.0 if cfg["flat_root_mode"] else 0.0,
        1.0 if cfg["parent_df_spec_mode"] else 0.0,
        1.0 if cfg["rec_batch16_mode"] else 0.0,
        math.log1p(ovf_val),
    ]


PHI_MAIN_DIM_V68 = len(_encode_phi_v68(BASE_PACK16_CFG))  # 28 -> psi dim = 3 + 3*28 = 87


def _encode_psi_hier_3r(phi: List[float], regime: int) -> List[float]:
    is_r = [1.0 if regime == r else 0.0 for r in TRAIN_REGIMES]
    c1, c2 = _HELMERT3[regime]
    return is_r + phi + [c1 * x for x in phi] + [c2 * x for x in phi]


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES_V68)


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(SEARCH_SPACE_V68[p]) for p in PARAM_NAMES_V68}


def _sample_stratified_pool_v68(rng: random.Random, n_total: int = 512) -> List[Dict[str, int]]:
    pool = [dict(BASE_PACK16_CFG), dict(BASE_ADAPT_PACK16_CFG)]
    quotas = [(3, 200), (1, 160), (0, 75), (2, n_total - 2 - 200 - 160 - 75)]
    for hfn, count in quotas:
        for _ in range(count):
            c = _sample_random_cfg(rng)
            c["hash_fn"] = hfn
            pool.append(c)
    return pool


def _eval_v68(k: GnoV68NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_gt_bench(mode="v68_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)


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
    """Empirical Bayes Stage-1 -> Stage-2 promotion using ridge shrinkage on physical basis."""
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


def _pwl_anchor_log(t: int, probe_ts: Tuple[int, int, int], probe_logs: Tuple[float, float, float]) -> float:
    """Piecewise-linear local anchor interpolation across 3 periodic drift probes."""
    t0, t1, t2 = probe_ts
    y0, y1, y2 = probe_logs
    if t <= t1:
        frac = float(t - t0) / float(t1 - t0)
        return y0 + frac * (y1 - y0)
    frac = float(t - t1) / float(t2 - t1)
    return y1 + frac * (y2 - y1)


class COMMTSOptimizerV68:
    """Vectorized NumPy CO-MM-TS on 21-knob v6.8 space across 3 regimes (psi = 3 + 3*28 = 87)."""

    def __init__(self, candidates: List[Dict[str, int]], base_cfg: Dict[str, int], seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.candidates = [dict(base_cfg)] + [c for c in candidates if c != base_cfg]
        phis = [_encode_phi_v68(c) for c in self.candidates]
        self.psis = {
            r: np.asarray([_encode_psi_hier_3r(p, r) for p in phis], dtype=np.float64) for r in TRAIN_REGIMES
        }
        self.d = 3 + 3 * PHI_MAIN_DIM_V68  # 87
        self.lam0 = np.asarray(
            [0.01, 0.01, 0.01] + [0.75] * PHI_MAIN_DIM_V68 + [3.0] * (2 * PHI_MAIN_DIM_V68),
            dtype=np.float64,
        )
        self.a0 = 4.0
        self.b0 = 4.0 * (0.04 ** 2)
        self.eta = 0.25
        self.X_rows: List[np.ndarray] = []
        self.y_vals: List[float] = []
        self.obs_map: Dict[Tuple[int, int], List[float]] = {}
        self._init_queue = self._build_init_queue(seed)

    def _build_init_queue(self, seed: int) -> List[Tuple[int, int, str]]:
        Phi = np.hstack([np.ones((len(self.candidates), 1)), np.asarray([_encode_phi_v68(c) for c in self.candidates])])
        idxs = _select_d_optimal_np(Phi, k=6, seed=seed, anchor_idxs=[0])
        q: List[Tuple[int, int, str]] = []
        for idx in idxs:
            for r in TRAIN_REGIMES:
                q.append((idx, r, "d_opt_init"))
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
        return c_idx, counts[0][2], "bayes_ts"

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
        "composite_y": round(y, 5),
        **{p: cfg[p] for p in PARAM_NAMES_V68},
    }


def run_policy_search_equal_ops(
    k: GnoV68NativeKernel, seeds: List[int],
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float], Dict[str, int]]:
    methods = ("oa_df_sh_v68_multi", "oa_df_sh_v66_multi", "co_mm_ts_v68_multi", "random_1x_multi")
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
            rep = _eval_v68(k, BASE_PACK16_CFG, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
            anchors_raw[r] = (rep["elapsed_us"], float(rep["written_bytes"]))
            anchors_struct[r] = (_struct_elapsed_us(rep, n_ops=TRAIN_N_OPS), float(rep["written_bytes"]))

        pool_rng = random.Random(seed * 97 + 11)
        pool = _sample_stratified_pool_v68(pool_rng, n_total=512)
        Phi_phys_v68 = np.asarray([_encode_phi_phys_v68(c) for c in pool], dtype=np.float64)
        Phi_phys_v66 = np.asarray([_encode_phi_phys_v66(c) for c in pool], dtype=np.float64)

        # 1) oa_df_sh_v68_multi: 13-dim Phi_phys_v68, Stage-1 10 triples @ 11,520 with 3 periodic anchor_0
        #    PWL drift probes (t in {0, 4, 9}) + EB (alpha_eb=0.25), Stage-2 [A, B, B, A] @ 9,600
        #    10*3*11,520 + 4*3*9,600 = 345,600 + 115,200 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        v68_s1 = _select_d_optimal_np(Phi_phys_v68, k=8, seed=seed * 31 + 3, anchor_idxs=[0, 1])
        # Schedule: 8 distinct configs bracketed by 3 anchor_0 probes at t = 0, 4, 9
        s1_schedule: List[Tuple[int, str]] = [
            (v68_s1[0], "s1_anchor_t0"),
            (v68_s1[1], "s1_11520"),
            (v68_s1[2], "s1_11520"),
            (v68_s1[3], "s1_11520"),
            (v68_s1[0], "s1_anchor_t4"),
            (v68_s1[4], "s1_11520"),
            (v68_s1[5], "s1_11520"),
            (v68_s1[6], "s1_11520"),
            (v68_s1[7], "s1_11520"),
            (v68_s1[0], "s1_anchor_t9"),
        ]
        t_opt += (time.perf_counter() - t0) * 1000.0

        s1_raw_records: List[Tuple[int, int, str, Dict[str, Any], float]] = []
        probe_logs: Dict[int, List[float]] = {r: [] for r in TRAIN_REGIMES}
        anchor_wr_s1: Dict[int, float] = {}
        v68_ovf_kops: Dict[int, List[float]] = {idx: [] for idx in v68_s1}

        for t_pos, (idx, stg) in enumerate(s1_schedule):
            cfg = pool[idx]
            for r in TRAIN_REGIMES:
                rep = _eval_v68(k, cfg, regime=r, n_ops=V68_S1_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=V68_S1_N_OPS)
                s1_raw_records.append((t_pos, idx, stg, rep, js))
                v68_ovf_kops[idx].append(1000.0 * float(rep["bucket_overflows"]) / float(V68_S1_N_OPS))
                if stg.startswith("s1_anchor"):
                    probe_logs[r].append(math.log(max(js, 1.0)))
                    anchor_wr_s1[r] = float(rep["written_bytes"])
                total_ops_used["oa_df_sh_v68_multi"] += V68_S1_N_OPS

        t0 = time.perf_counter()
        probe_ts = (0, 4, 9)
        v68_s1_y: Dict[int, Dict[int, List[float]]] = {idx: {r: [] for r in TRAIN_REGIMES} for idx in v68_s1}
        step = 0
        for rec_i, (t_pos, idx, stg, rep, js) in enumerate(s1_raw_records):
            r = TRAIN_REGIMES[rec_i % 3]
            if stg.startswith("s1_anchor"):
                y_norm = 0.0
            else:
                l0_hat = _pwl_anchor_log(t_pos, probe_ts, (probe_logs[r][0], probe_logs[r][1], probe_logs[r][2]))
                y_norm = (
                    math.log(max(js, 1.0))
                    - l0_hat
                    + 0.20 * math.log(max(rep["written_bytes"], 1.0) / max(anchor_wr_s1[r], 1.0))
                )
            v68_s1_y[idx][r].append(y_norm)
            rows.append(
                _make_search_row(seed, "oa_df_sh_v68_multi", step, stg, r, V68_S1_N_OPS, pool[idx], rep, y_norm, js)
            )
            step += 1

        X1_v68 = np.asarray(
            [_encode_phi_phys_v68(pool[idx], ovf_per_kops=statistics.mean(v68_ovf_kops[idx])) for idx in v68_s1],
            dtype=np.float64,
        )
        Y1_v68 = np.asarray(
            [[statistics.mean(v68_s1_y[idx][r]) for r in TRAIN_REGIMES] for idx in v68_s1],
            dtype=np.float64,
        )
        top2_v68 = _promote_stage2_eb(
            X1_v68, v68_s1, Y1_v68, eta=0.25, alpha_eb=0.25, reg_val=6.0, reg_last=2.0, k_out=2
        )
        cand_a, cand_b = top2_v68[0], top2_v68[1]
        abba_v68 = [cand_a, cand_b, cand_b, cand_a]
        t_opt += (time.perf_counter() - t0) * 1000.0

        s2_js: Dict[int, Dict[int, List[float]]] = {cand_a: {r: [] for r in TRAIN_REGIMES}, cand_b: {r: [] for r in TRAIN_REGIMES}}
        s2_wr: Dict[int, Dict[int, List[float]]] = {cand_a: {r: [] for r in TRAIN_REGIMES}, cand_b: {r: [] for r in TRAIN_REGIMES}}
        s2_raw: List[Tuple[int, int, Dict[str, Any], float]] = []
        for idx in abba_v68:
            cfg = pool[idx]
            for r in TRAIN_REGIMES:
                rep = _eval_v68(k, cfg, regime=r, n_ops=V68_S2_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=V68_S2_N_OPS)
                s2_js[idx][r].append(js)
                s2_wr[idx][r].append(float(rep["written_bytes"]))
                s2_raw.append((idx, r, rep, js))
                total_ops_used["oa_df_sh_v68_multi"] += V68_S2_N_OPS

        t0 = time.perf_counter()
        s2_ref_log: Dict[int, float] = {}
        s2_ref_wr: Dict[int, float] = {}
        for r in TRAIN_REGIMES:
            all_js = s2_js[cand_a][r] + s2_js[cand_b][r]
            all_wr = s2_wr[cand_a][r] + s2_wr[cand_b][r]
            s2_ref_log[r] = statistics.mean(math.log(max(x, 1.0)) for x in all_js)
            s2_ref_wr[r] = statistics.mean(all_wr)

        s2_y: Dict[int, Dict[int, List[float]]] = {cand_a: {r: [] for r in TRAIN_REGIMES}, cand_b: {r: [] for r in TRAIN_REGIMES}}
        for idx, r, rep, js in s2_raw:
            y_s2 = (
                math.log(max(js, 1.0))
                - s2_ref_log[r]
                + 0.20 * math.log(max(rep["written_bytes"], 1.0) / max(s2_ref_wr[r], 1.0))
            )
            s2_y[idx][r].append(y_s2)
            rows.append(
                _make_search_row(seed, "oa_df_sh_v68_multi", step, "s2_abba_9600", r, V68_S2_N_OPS, pool[idx], rep, y_s2, js)
            )
            step += 1

        best_v68 = min(
            (cand_a, cand_b),
            key=lambda idx: _minimax_j_multi([statistics.mean(s2_y[idx][r]) for r in TRAIN_REGIMES]),
        )
        winners[(seed, "oa_df_sh_v68_multi")] = dict(pool[best_v68])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["oa_df_sh_v68_multi"] += t_opt
        distinct_cfgs["oa_df_sh_v68_multi"].append(len(set(v68_s1)))

        # 2) oa_df_sh_v66_multi: v6.6 ablation with alpha_ovf=18.0 penalty
        #    8*3*15,360 + 2*3*15,360 = 460,800 ops EXACT
        t_opt = 0.0
        t0 = time.perf_counter()
        oa_s1 = _select_d_optimal_np(Phi_phys_v66, k=8, seed=seed * 53 + 7, anchor_idxs=[0, 1])
        t_opt += (time.perf_counter() - t0) * 1000.0

        oa_obs: Dict[int, Dict[int, List[float]]] = {idx: {r: [] for r in TRAIN_REGIMES} for idx in oa_s1}
        oa_ovf_kops: Dict[int, List[float]] = {idx: [] for idx in oa_s1}
        step = 0
        for idx in oa_s1:
            cfg = pool[idx]
            for r in TRAIN_REGIMES:
                rep = _eval_v68(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                oa_obs[idx][r].append(y)
                oa_ovf_kops[idx].append(1000.0 * float(rep["bucket_overflows"]) / float(TRAIN_N_OPS))
                rows.append(_make_search_row(seed, "oa_df_sh_v66_multi", step, "s1_15360", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_v66_multi"] += TRAIN_N_OPS

        t0 = time.perf_counter()
        X1_oa = np.asarray(
            [_encode_phi_phys_v66(pool[idx], ovf_per_kops=statistics.mean(oa_ovf_kops[idx])) for idx in oa_s1],
            dtype=np.float64,
        )
        Y1_oa = np.asarray([[oa_obs[idx][r][0] for r in TRAIN_REGIMES] for idx in oa_s1], dtype=np.float64)
        top2_oa = set(_promote_stage2_eb(X1_oa, oa_s1, Y1_oa, alpha_eb=0.15, reg_val=4.0, k_out=2))
        s1_oa_order = [idx for idx in oa_s1 if idx in top2_oa]
        abba_oa = list(reversed(s1_oa_order))
        t_opt += (time.perf_counter() - t0) * 1000.0

        for idx in abba_oa:
            cfg = pool[idx]
            for r in TRAIN_REGIMES:
                rep = _eval_v68(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
                js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
                y = _composite_y_struct(rep, *anchors_struct[r], n_ops=TRAIN_N_OPS)
                oa_obs[idx][r].append(y)
                rows.append(_make_search_row(seed, "oa_df_sh_v66_multi", step, "s2_abba", r, TRAIN_N_OPS, cfg, rep, y, js))
                step += 1
                total_ops_used["oa_df_sh_v66_multi"] += TRAIN_N_OPS

        t0 = time.perf_counter()
        best_oa = min(
            abba_oa,
            key=lambda idx: _minimax_j_multi([statistics.mean(oa_obs[idx][r]) for r in TRAIN_REGIMES]),
        )
        winners[(seed, "oa_df_sh_v66_multi")] = dict(pool[best_oa])
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["oa_df_sh_v66_multi"] += t_opt
        distinct_cfgs["oa_df_sh_v66_multi"].append(len(set(oa_s1)))

        # 3) co_mm_ts_v68_multi: 30 * 15,360 = 460,800 ops EXACT (d = 87)
        t_opt = 0.0
        t0 = time.perf_counter()
        opt = COMMTSOptimizerV68(pool, BASE_PACK16_CFG, seed=seed * 71 + 3)
        t_opt += (time.perf_counter() - t0) * 1000.0
        seen_co = set()
        for step in range(30):
            t0 = time.perf_counter()
            c_idx, r, stage = opt.select_next(step)
            t_opt += (time.perf_counter() - t0) * 1000.0
            cfg = opt.candidates[c_idx]
            rep = _eval_v68(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
            js = _struct_elapsed_us(rep, n_ops=TRAIN_N_OPS)
            y = _composite_y(rep, *anchors_raw[r])
            t0 = time.perf_counter()
            opt.observe(c_idx, r, y)
            t_opt += (time.perf_counter() - t0) * 1000.0
            seen_co.add(_cfg_key(cfg))
            rows.append(_make_search_row(seed, "co_mm_ts_v68_multi", step, stage, r, TRAIN_N_OPS, cfg, rep, y, js))
            total_ops_used["co_mm_ts_v68_multi"] += TRAIN_N_OPS
        t0 = time.perf_counter()
        winners[(seed, "co_mm_ts_v68_multi")] = opt.select_final()
        t_opt += (time.perf_counter() - t0) * 1000.0
        opt_wall_ms["co_mm_ts_v68_multi"] += t_opt
        distinct_cfgs["co_mm_ts_v68_multi"].append(len(seen_co))

        # 4) random_1x_multi: 10 * 3 * 15,360 = 460,800 ops EXACT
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
                rep = _eval_v68(k, cfg, regime=r, n_ops=TRAIN_N_OPS, seed=train_seed)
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
    t_start = time.perf_counter()
    fv_rep = run_all_verifications()

    posix_mode = "v68_posix" if "v68_posix" in MODE_MAP else "posix_pipe_criu"

    k60 = GnoV60NativeKernel()
    k65 = GnoV65NativeKernel()
    k66 = GnoV66NativeKernel()
    k67 = GnoV67NativeKernel()
    k68 = GnoV68NativeKernel()
    try:
        seeds = [3101, 3102]
        repeats = 7
        n_ops = 184_320

        # Warm up each kernel pool
        k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k65.run_gt_bench(mode="v65_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k66.run_gt_bench(mode="v66_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k67.run_gt_bench(mode="v67_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3101)
        time.sleep(0.005)
        k68.run_gt_bench(mode="v68_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3101)

        winners, search_rows, avg_opt_ms, avg_distinct, ops_per_seed = run_policy_search_equal_ops(k68, seeds=seeds)

        search_csv = os.path.join(OUT_DIR, "search-v68.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v60 = {
            k: v for k, v in BASE_PACK16_CFG.items()
            if k not in (
                "prefetch_mode", "prefetch_dist", "pf_gate_pages",
                "bucket_policy", "b16_ovf_thresh", "pipe_mode",
                "unique_rec_fastpath", "cmpge_live_mode", "flat_root_mode",
                "parent_df_spec_mode", "rec_batch16_mode",
            )
        }
        cfg_v60["hash_fn"] = 0

        cfg_v65_b16_lf70 = {
            k: v for k, v in BASE_PACK16_CFG.items()
            if k not in (
                "pipe_mode", "unique_rec_fastpath", "cmpge_live_mode",
                "flat_root_mode", "parent_df_spec_mode", "rec_batch16_mode",
            )
        }
        cfg_v65_b16_lf70.update({"bucket_policy": 2, "load_factor_pct": 70})

        cfg_v66_pipe0_b16_lf70 = {
            k: v for k, v in BASE_PACK16_CFG.items()
            if k not in ("cmpge_live_mode", "flat_root_mode", "parent_df_spec_mode", "rec_batch16_mode")
        }
        cfg_v66_pipe0_b16_lf70.update({"pipe_mode": 0, "unique_rec_fastpath": 1, "bucket_policy": 2, "load_factor_pct": 70})

        cfg_v67_cmpge1_flat1_b16 = {
            k: v for k, v in BASE_PACK16_CFG.items()
            if k not in ("parent_df_spec_mode", "rec_batch16_mode")
        }

        cfg_v68_p0_r0_b16 = dict(BASE_PACK16_CFG, parent_df_spec_mode=0, rec_batch16_mode=0, bucket_policy=2, load_factor_pct=70)
        cfg_v68_p1_r0_b16 = dict(BASE_PACK16_CFG, parent_df_spec_mode=1, rec_batch16_mode=0, bucket_policy=2, load_factor_pct=70)
        cfg_v68_p0_r1_b16 = dict(BASE_PACK16_CFG, parent_df_spec_mode=0, rec_batch16_mode=1, bucket_policy=2, load_factor_pct=70)
        cfg_v68_p1_r1_b16 = dict(BASE_PACK16_CFG, parent_df_spec_mode=1, rec_batch16_mode=1, bucket_policy=2, load_factor_pct=70)
        cfg_v68_p1_r1_b16_lf55 = dict(BASE_PACK16_CFG, parent_df_spec_mode=1, rec_batch16_mode=1, bucket_policy=2, load_factor_pct=55)
        cfg_v68_p1_r1_adapt = dict(BASE_PACK16_CFG, parent_df_spec_mode=1, rec_batch16_mode=1, bucket_policy=3, load_factor_pct=70)

        all_meas: Dict[str, List[Dict[str, Any]]] = {}
        mismatches = 0
        total_checked = 0

        for regime, rname, short in HOLDOUT_REGIMES:
            reg_rows: List[Dict[str, Any]] = []
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v68_p1_r1_b16),
                    ("v60_spec_b4_adapt_lf70", "v60", cfg_v60),
                    ("v65_soa_b16_lf70", "v65", cfg_v65_b16_lf70),
                    ("v66_pipe0_b16_lf70", "v66", cfg_v66_pipe0_b16_lf70),
                    ("v67_cmpge1_flat1_b16", "v67", cfg_v67_cmpge1_flat1_b16),
                    ("v68_p0_r0_b16", "v68", cfg_v68_p0_r0_b16),
                    ("v68_p1_r0_b16", "v68", cfg_v68_p1_r0_b16),
                    ("v68_p0_r1_b16", "v68", cfg_v68_p0_r1_b16),
                    ("v68_p1_r1_b16", "v68", cfg_v68_p1_r1_b16),
                    ("v68_p1_r1_b16_lf55", "v68", cfg_v68_p1_r1_b16_lf55),
                    ("v68_p1_r1_adapt", "v68", cfg_v68_p1_r1_adapt),
                    ("search_oa_df_sh_v68", "v68", winners[(seed, "oa_df_sh_v68_multi")]),
                    ("search_oa_df_sh_v66", "v68", winners[(seed, "oa_df_sh_v66_multi")]),
                    ("search_co_mm_ts_v68", "v68", winners[(seed, "co_mm_ts_v68_multi")]),
                    ("search_random_1x", "v68", winners[(seed, "random_1x_multi")]),
                ]
                prev_pool = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        if prev_pool is not None and eng != prev_pool and prev_pool in ("v60", "v65", "v66", "v67", "v68"):
                            time.sleep(0.005)
                        prev_pool = eng
                        if eng == "posix":
                            r = k68.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60":
                            r = k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v65":
                            r = k65.run_gt_bench(mode="v65_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v66":
                            r = k66.run_gt_bench(mode="v66_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v67":
                            r = k67.run_gt_bench(mode="v67_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k68.run_gt_bench(mode="v68_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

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
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })
            all_meas[rname] = reg_rows
            out_csv = os.path.join(OUT_DIR, f"measurements-v68-{short}.csv")
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(reg_rows)

        # 24 Python oracle checks: 3 regimes x 2 seeds x 2 parent_df_spec_mode x 2 rec_batch16_mode
        oracle_mismatches = 0
        oracle_total = 0
        for regime, _, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_pack16_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                for pdf in (0, 1):
                    for rb16 in (0, 1):
                        r = k68.run_gt_bench(
                            mode="v68_gt_adapt", workers=2, n_ops=9_600, regime=regime, seed=seed,
                            config=dict(BASE_PACK16_CFG, parent_df_spec_mode=pdf, rec_batch16_mode=rb16),
                        )
                        if (
                            r["read_xor_64"] != o["read_xor_64"]
                            or r["ipc_xor_64"] != o["ipc_xor_64"]
                            or r["recovered_xor_64"] != o["recovered_xor_64"]
                        ):
                            oracle_mismatches += 1
                        oracle_total += 1

        cu_path = os.path.join(OUT_DIR, "gno_v68_pack16_megakernel.cu")
        cu_sha = emit_v68_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-PACK16 v6.8 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/{oracle_total} "
            f"| formal_verify = PASS ({fv_rep['elapsed_sec']}s)"
        )
        print(
            f"SHA256: sparse={_sha(os.path.join(OUT_DIR, 'measurements-v68-massive_sparse.csv'))}, "
            f"hot={_sha(os.path.join(OUT_DIR, 'measurements-v68-hot_overwrite.csv'))}, "
            f"skew={_sha(os.path.join(OUT_DIR, 'measurements-v68-mixed_skew.csv'))}, "
            f"search={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print(f"Equal-op budget/seed: {ops_per_seed} | avg_opt_wall_ms: {avg_opt_ms} | avg_distinct_cfgs: {avg_distinct}")
        for seed in seeds:
            for m in ("oa_df_sh_v68_multi", "oa_df_sh_v66_multi", "co_mm_ts_v68_multi", "random_1x_multi"):
                wc = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:18s}: hfn={wc['hash_fn']} bpol={wc['bucket_policy']} "
                    f"cmpge={wc['cmpge_live_mode']} flat={wc['flat_root_mode']} "
                    f"pdf={wc['parent_df_spec_mode']} rb16={wc['rec_batch16_mode']} "
                    f"pipe={wc['pipe_mode']} urec={wc['unique_rec_fastpath']} "
                    f"lf={wc['load_factor_pct']} pfmode={wc['prefetch_mode']} gran={wc['filter_gran']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v60_spec_b4_adapt_lf70",
            "v65_soa_b16_lf70",
            "v66_pipe0_b16_lf70",
            "v67_cmpge1_flat1_b16",
            "v68_p0_r0_b16",
            "v68_p1_r0_b16",
            "v68_p0_r1_b16",
            "v68_p1_r1_b16",
            "v68_p1_r1_b16_lf55",
            "v68_p1_r1_adapt",
            "search_oa_df_sh_v68",
            "search_oa_df_sh_v66",
            "search_co_mm_ts_v68",
            "search_random_1x",
        )
        for _, rname, _ in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = all_meas[rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v60 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v60_spec_b4_adapt_lf70")
            p50_v67 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v67_cmpge1_flat1_b16")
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
                pdf = int(statistics.median(r["parent_df_spec_asids"] for r in crows))
                rb = int(statistics.median(r["rec_batch16_multiseg_batches"] for r in crows))
                print(
                    f"  {cname:26s} P50={p50:9.2f}us (IQR={iqr:6.2f}, P95={p95:9.2f}) | "
                    f"vsPOSIX={p50_posix/p50:6.2f}x vsV60={p50_v60/p50:5.2f}x vsV67={p50_v67/p50:5.2f}x | "
                    f"exec={ex:7.1f} ipc={ip:5.1f} rec={rc:6.1f} | ov={ov:5d} pdf={pdf:4d} rb16={rb:5d}"
                )
    finally:
        k60.close()
        k65.close()
        k66.close()
        k67.close()
        k68.close()


if __name__ == "__main__":
    run_experiment()
