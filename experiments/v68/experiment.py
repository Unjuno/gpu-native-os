"""GPU-Native OS v6.8 (`GNO-OPT16`) Experiment Harness:
- H1: Direct per-page dense pointer table (`dense_ptrs[1024]`) + adaptive per-page intrusive slot chain (`opt_promo_dense_mode`: `0=off`, `1=dense_ptr`, `2=dense_ptr+adapt_chain`).
- H2: Vectorized 16-wide AVX-512 / 8-wide AVX2 pre-hashed write batching (`vec_write_hash_mode`: `0=off`, `1=on`).
- H3: 4-Arm `S=12` paired bandit causal study at matched `B_total=32` runs/regime on pruned `|X|=108`, `d_qr=8`:
      `mm_nig_ts_confirm_cv_v68` (`6` periodic anchors + `22` TS + `4` ABBA top-2 playoff) vs
      `mm_nig_ts_periodic_cv_v67` (`7` periodic anchors + `25` TS), `mm_nig_ts_anchor_cv_v66` (`16` pairs), and `random_v68` (`32` uniform random).

NOTE: CPU-emulated timings only (`physical_gpu_ready = false` in this sandbox).
Single-active-pool discipline: all native evaluations run inside one `GnoV68NativeKernel` pool; POSIX sweep isolated first.
"""
import csv
import hashlib
import itertools
import math
import os
import platform
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import wilcoxon

from experiments.v65.experiment import AsymmetricHuberNigModelV65
from experiments.v66.experiment import PairedAnchorNigModelV66
from experiments.v68.runtime import GnoV68NativeKernel, eval_opt16_python_oracle

REGIME_NAMES = {
    0: "mixed_skew_ipc_8ckpt",
    1: "massive_sparse_ipc_8ckpt",
    2: "hot_overwrite_ipc_8ckpt",
}

ANCHOR_INDICES_V68: Tuple[int, ...] = (0, 5, 10, 15, 20, 25, 31)
ANCHOR_INDICES_V68_CONFIRM: Tuple[int, ...] = (0, 5, 10, 15, 20, 27)
PLAYOFF_START_V68: int = 28
B_TOTAL_V68: int = 32
K_INIT_V68: int = 8

FIXED_KNOBS_V68: Dict[str, int] = {
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "ipc_ring_bits": 8,
    "rec_m4_mode": 1,
    "adapt_pf_mode": 2,
    "union_filter_mode": 2,
    "read_hash_mode": 2,
    "ipc_ring_mode": 1,
    "filter_gran": 2,
    "hash_fn": 0,
    "rw_split_mode": 2,
    "rec_ver_pf_mode": 0,
    "opt_promo_dense_mode": 2,
    "vec_write_hash_mode": 1,
}

SEARCH_DOMAINS_V68: Dict[str, List[int]] = {
    "bucket_way": [8, 16],
    "load_factor_pct": [70, 80, 85],
    "probe_step_mode": [0, 2],
    "promote_thresh": [8, 16, 32],
    "skew_mult": [8, 12, 16],
}

ANCHOR_CONFIG_V68: Dict[str, int] = {
    **FIXED_KNOBS_V68,
    "bucket_way": 16,
    "load_factor_pct": 80,
    "probe_step_mode": 0,
    "promote_thresh": 16,
    "skew_mult": 12,
}


def enumerate_pruned_configs_v68() -> List[Dict[str, int]]:
    keys = list(SEARCH_DOMAINS_V68.keys())
    cfgs: List[Dict[str, int]] = []
    for vals in itertools.product(*(SEARCH_DOMAINS_V68[k] for k in keys)):
        c = dict(FIXED_KNOBS_V68)
        for k, v in zip(keys, vals):
            c[k] = v
        cfgs.append(c)
    return cfgs


def build_pruned_qr_features_v68(cfgs: List[Dict[str, int]]) -> Tuple[np.ndarray, Dict[str, float]]:
    n = len(cfgs)
    psi = np.zeros((n, 8), dtype=np.float64)
    lf_map = {70: -1.0, 80: 0.0, 85: 1.0}
    for i, c in enumerate(cfgs):
        way = 1.0 if c["bucket_way"] == 16 else -1.0
        step = 1.0 if c["probe_step_mode"] == 2 else -1.0
        lf_c = lf_map[int(c["load_factor_pct"])]
        lf_q = lf_c * lf_c - 1.0
        prom_c = math.log2(float(c["promote_thresh"]) / 16.0)
        prom_q = prom_c * prom_c - 1.0
        skew_c = (float(c["skew_mult"]) - 12.0) / 4.0
        psi[i] = [1.0, way, step, lf_c, lf_q, prom_c, prom_q, skew_c]

    q, _ = np.linalg.qr(psi, mode="reduced")
    if q[0, 0] < 0.0:
        q[:, 0] = -q[:, 0]
    phi_qr = math.sqrt(float(n)) * q

    gram = (phi_qr.T @ phi_qr) / float(n)
    orth_err = float(np.max(np.abs(gram - np.eye(phi_qr.shape[1]))))
    svals = np.linalg.svd(phi_qr, compute_uv=False)
    kappa2 = float(svals[0] / svals[-1])
    meta = {
        "n_configs": float(n),
        "d_qr": float(phi_qr.shape[1]),
        "orth_err": orth_err,
        "kappa2": kappa2,
    }
    return phi_qr, meta


def dopt_warm_start_v68(
    Phi: np.ndarray,
    rng: np.random.Generator,
    k_init: int = K_INIT_V68,
    lam0: float = 1.0,
) -> List[int]:
    """Sequential D-optimal warm-start with random tie-breaking."""
    d = Phi.shape[1]
    V = np.eye(d, dtype=np.float64) / lam0
    chosen: List[int] = []
    mask = np.ones(Phi.shape[0], dtype=bool)
    for _ in range(k_init):
        lev = np.einsum("ij,jk,ik->i", Phi, V, Phi)
        lev[~mask] = -np.inf
        max_lev = float(np.max(lev))
        ties = np.flatnonzero(np.isclose(lev, max_lev, rtol=0.0, atol=1e-9) & mask)
        idx = int(rng.choice(ties))
        chosen.append(idx)
        mask[idx] = False
        g = V @ Phi[idx]
        V -= np.outer(g, g) / (1.0 + float(Phi[idx] @ g))
    return chosen


class PeriodicCVRegimeBanditV68:
    """v6.8 H3 bandit for one training regime."""

    def __init__(
        self,
        Phi: np.ndarray,
        rng: np.random.Generator,
        warm_indices: List[int],
        anchor_indices: Tuple[int, ...] = ANCHOR_INDICES_V68,
        ewma_lambda: float = 0.75,
        lam0: float = 1.0,
        alpha0: float = 2.0,
        beta0: float = 0.02,
        huber_delta: float = 0.10,
        clip_bound: float = 0.50,
    ) -> None:
        self.Phi = np.asarray(Phi, dtype=np.float64)
        self.n, self.d = self.Phi.shape
        self.rng = rng
        self.anchor_set = set(anchor_indices)
        self.anchor_indices = anchor_indices
        self.ewma_lambda = ewma_lambda
        self.lam0 = lam0
        self.alpha0 = alpha0
        self.beta0 = beta0
        self.huber_delta = huber_delta
        self.clip_bound = clip_bound

        self.warm_queue = list(warm_indices)
        self.used = np.zeros(self.n, dtype=bool)

        self.Lambda = lam0 * np.eye(self.d, dtype=np.float64)
        self.eta = np.zeros(self.d, dtype=np.float64)
        self.mu = np.zeros(self.d, dtype=np.float64)
        self.alpha = float(alpha0)
        self.beta = float(beta0)

        self.a_online: Optional[float] = None
        self.anchor_log_lat: Dict[int, float] = {}
        self.cand_records: List[Tuple[int, int, float]] = []

    def is_anchor_step(self, t: int) -> bool:
        return t in self.anchor_set

    def sample_theta(self, tau: float = 0.75) -> np.ndarray:
        sigma2 = self.beta / max(float(self.rng.gamma(shape=self.alpha, scale=1.0)), 1e-12)
        L = np.linalg.cholesky(self.Lambda)
        z = self.rng.standard_normal(self.d)
        step = np.linalg.solve(L.T, z)
        return self.mu + (tau * math.sqrt(sigma2)) * step

    def observe_anchor(self, t: int, lat_us: float) -> None:
        a_t = math.log(max(float(lat_us), 1e-3))
        self.anchor_log_lat[t] = a_t
        if self.a_online is None:
            self.a_online = a_t
        else:
            self.a_online = self.ewma_lambda * a_t + (1.0 - self.ewma_lambda) * self.a_online

    def observe_candidate(self, t: int, cfg_idx: int, lat_us: float) -> float:
        assert self.a_online is not None, "Anchor at t=0 must precede candidates."
        ell_t = math.log(max(float(lat_us), 1e-3))
        self.cand_records.append((t, cfg_idx, ell_t))
        self.used[cfg_idx] = True

        y_online = float(np.clip(-(ell_t - self.a_online), -self.clip_bound, self.clip_bound))
        phi = self.Phi[cfg_idx]
        err = y_online - float(phi @ self.mu)
        w = min(1.0, self.huber_delta / max(abs(err), 1e-12))

        Lambda_inv_phi = np.linalg.solve(self.Lambda, phi)
        denom = 1.0 + w * float(phi @ Lambda_inv_phi)
        self.beta += 0.5 * w * (err * err) / denom
        self.alpha += 0.5 * w
        self.Lambda += w * np.outer(phi, phi)
        self.eta += w * y_online * phi
        self.mu = np.linalg.solve(self.Lambda, self.eta)
        return y_online

    def retroactive_pwl_refit(self, irls_iters: int = 5) -> Dict[str, Any]:
        """Exact piecewise-linear anchor interpolation + batch Huber-IRLS NIG refit."""
        anchors = sorted(self.anchor_log_lat.keys())
        assert anchors[0] == 0 and anchors[-1] >= 20, "Start and end of PWL window must be anchored."

        X_rows: List[np.ndarray] = []
        y_pwl: List[float] = []
        for t, cfg_idx, ell_t in self.cand_records:
            j = int(np.searchsorted(anchors, t)) - 1
            t_prev, t_next = anchors[j], anchors[j + 1]
            alpha_t = float(t - t_prev) / float(t_next - t_prev)
            a_hat = (1.0 - alpha_t) * self.anchor_log_lat[t_prev] + alpha_t * self.anchor_log_lat[t_next]
            y_t = float(np.clip(-(ell_t - a_hat), -self.clip_bound, self.clip_bound))
            X_rows.append(self.Phi[cfg_idx])
            y_pwl.append(y_t)

        Phi_C = np.vstack(X_rows)
        y_C = np.asarray(y_pwl, dtype=np.float64)
        w = np.ones(len(y_C), dtype=np.float64)
        I_d = np.eye(self.d, dtype=np.float64)

        for _ in range(irls_iters):
            Lambda = self.lam0 * I_d + (Phi_C.T * w) @ Phi_C
            mu = np.linalg.solve(Lambda, Phi_C.T @ (w * y_C))
            resid = y_C - Phi_C @ mu
            w = np.minimum(1.0, self.huber_delta / np.maximum(np.abs(resid), 1e-12))

        Lambda = self.lam0 * I_d + (Phi_C.T * w) @ Phi_C
        mu = np.linalg.solve(Lambda, Phi_C.T @ (w * y_C))
        resid = y_C - Phi_C @ mu
        alpha_refit = self.alpha0 + 0.5 * float(np.sum(w))
        beta_refit = self.beta0 + 0.5 * (
            float(np.sum(w * resid * resid)) + self.lam0 * float(mu @ mu)
        )
        return {"mu": mu, "Lambda": Lambda, "alpha": alpha_refit, "beta": beta_refit, "y_pwl": y_C}


def _eval_v68(
    k68: GnoV68NativeKernel,
    cfg: Dict[str, int],
    regime: int,
    n_ops: int,
    seed: int,
) -> Dict[str, Any]:
    return k68.run_opt16_bench(
        mode="v68_opt16_avx512",
        workers=2,
        n_ops=n_ops,
        regime=regime,
        seed=seed,
        config=cfg,
    )


def _run_confirm_cv_v68_arm(
    k68: GnoV68NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    warm_indices: List[int],
    seed: int,
    n_ops_train: int,
) -> Tuple[int, int]:
    """Arm 1 (v6.8 H3): `mm_nig_ts_confirm_cv_v68` — 6 periodic anchors (0..27) + 22 TS + 4 ABBA top-2 playoff = 32."""
    rng = np.random.default_rng(seed + 150)
    b0 = PeriodicCVRegimeBanditV68(Phi, rng, warm_indices, anchor_indices=ANCHOR_INDICES_V68_CONFIRM)
    b2 = PeriodicCVRegimeBanditV68(Phi, rng, warm_indices, anchor_indices=ANCHOR_INDICES_V68_CONFIRM)
    used = np.zeros(len(cfgs), dtype=bool)
    warm_q = list(warm_indices)

    for t in range(PLAYOFF_START_V68):
        if b0.is_anchor_step(t):
            r0 = _eval_v68(k68, ANCHOR_CONFIG_V68, 0, n_ops_train, seed + t)
            r2 = _eval_v68(k68, ANCHOR_CONFIG_V68, 2, n_ops_train, seed + t)
            b0.observe_anchor(t, r0["elapsed_us"])
            b2.observe_anchor(t, r2["elapsed_us"])
        else:
            if warm_q:
                idx = warm_q.pop(0)
            else:
                th0 = b0.sample_theta(tau=0.75)
                th2 = b2.sample_theta(tau=0.75)
                scores = np.minimum(Phi @ th0, Phi @ th2)
                scores[used] = -np.inf
                idx = int(np.argmax(scores))
            used[idx] = True
            cand_cfg = cfgs[idx]
            r0 = _eval_v68(k68, cand_cfg, 0, n_ops_train, seed + t)
            r2 = _eval_v68(k68, cand_cfg, 2, n_ops_train, seed + t)
            b0.observe_candidate(t, idx, r0["elapsed_us"])
            b2.observe_candidate(t, idx, r2["elapsed_us"])

    ref0 = b0.retroactive_pwl_refit(irls_iters=5)
    ref2 = b2.retroactive_pwl_refit(irls_iters=5)
    mm_score = np.minimum(Phi @ ref0["mu"], Phi @ ref2["mu"])
    top2 = np.argsort(mm_score)[-2:][::-1]
    a0, a1 = int(top2[0]), int(top2[1])

    # 4-run ABBA paired playoff (steps 28, 29, 30, 31) cancels linear drift exactly: (28+31)/2 == (29+30)/2
    playoff_order = (a0, a1, a1, a0)
    log_r0 = {a0: [], a1: []}
    log_r2 = {a0: [], a1: []}
    for k_step, arm_idx in enumerate(playoff_order):
        t = PLAYOFF_START_V68 + k_step
        c_cfg = cfgs[arm_idx]
        r0 = _eval_v68(k68, c_cfg, 0, n_ops_train, seed + t)
        r2 = _eval_v68(k68, c_cfg, 2, n_ops_train, seed + t)
        log_r0[arm_idx].append(math.log(max(float(r0["elapsed_us"]), 1e-6)))
        log_r2[arm_idx].append(math.log(max(float(r2["elapsed_us"]), 1e-6)))

    d_r0 = 0.5 * (log_r0[a0][0] + log_r0[a0][1]) - 0.5 * (log_r0[a1][0] + log_r0[a1][1])
    d_r2 = 0.5 * (log_r2[a0][0] + log_r2[a0][1]) - 0.5 * (log_r2[a1][0] + log_r2[a1][1])
    winner = a0 if max(d_r0, d_r2) <= max(-d_r0, -d_r2) else a1
    return winner, int(np.sum(used))


def _run_periodic_cv_v68_arm(
    k68: GnoV68NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    warm_indices: List[int],
    seed: int,
    n_ops_train: int,
) -> Tuple[int, int]:
    """Arm 2: `mm_nig_ts_periodic_cv_v67` (7 periodic anchors + 25 unique candidates = 32 runs/regime)."""
    rng = np.random.default_rng(seed + 100)
    b0 = PeriodicCVRegimeBanditV68(Phi, rng, warm_indices)
    b2 = PeriodicCVRegimeBanditV68(Phi, rng, warm_indices)
    used = np.zeros(len(cfgs), dtype=bool)
    warm_q = list(warm_indices)

    for t in range(B_TOTAL_V68):
        if b0.is_anchor_step(t):
            r0 = _eval_v68(k68, ANCHOR_CONFIG_V68, 0, n_ops_train, seed + t)
            r2 = _eval_v68(k68, ANCHOR_CONFIG_V68, 2, n_ops_train, seed + t)
            b0.observe_anchor(t, r0["elapsed_us"])
            b2.observe_anchor(t, r2["elapsed_us"])
        else:
            if warm_q:
                idx = warm_q.pop(0)
            else:
                th0 = b0.sample_theta(tau=0.75)
                th2 = b2.sample_theta(tau=0.75)
                scores = np.minimum(Phi @ th0, Phi @ th2)
                scores[used] = -np.inf
                idx = int(np.argmax(scores))
            used[idx] = True
            cand_cfg = cfgs[idx]
            r0 = _eval_v68(k68, cand_cfg, 0, n_ops_train, seed + t)
            r2 = _eval_v68(k68, cand_cfg, 2, n_ops_train, seed + t)
            b0.observe_candidate(t, idx, r0["elapsed_us"])
            b2.observe_candidate(t, idx, r2["elapsed_us"])

    ref0 = b0.retroactive_pwl_refit(irls_iters=5)
    ref2 = b2.retroactive_pwl_refit(irls_iters=5)
    mm_score = np.minimum(Phi @ ref0["mu"], Phi @ ref2["mu"])
    return int(np.argmax(mm_score)), int(np.sum(used))


def _run_anchor_cv_v66_arm(
    k68: GnoV68NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    warm_indices: List[int],
    seed: int,
    n_ops_train: int,
) -> Tuple[int, int]:
    """Arm 3: `mm_nig_ts_anchor_cv_v66` (16 paired = 32 runs/regime)."""
    rng = np.random.default_rng(seed + 200)
    d = Phi.shape[1]
    prior_diag = np.array([0.25] + [1.0] * (d - 1), dtype=np.float64)
    models = {
        0: PairedAnchorNigModelV66(d, prior_diag, a0=3.0, b0=0.005),
        2: PairedAnchorNigModelV66(d, prior_diag, a0=3.0, b0=0.005),
    }
    seen = set()
    for t in range(16):
        if t < len(warm_indices):
            idx = warm_indices[t]
        else:
            b0 = models[0].sample_beta(rng, tau=0.75)
            b2 = models[2].sample_beta(rng, tau=0.75)
            idx = int(np.argmax(np.minimum(Phi @ b0, Phi @ b2)))
        seen.add(idx)
        cand_cfg = cfgs[idx]
        for reg in (0, 2):
            if (t + reg) % 2 == 0:
                r_anc = _eval_v68(k68, ANCHOR_CONFIG_V68, reg, n_ops_train, seed + t)
                r_cnd = _eval_v68(k68, cand_cfg, reg, n_ops_train, seed + t)
            else:
                r_cnd = _eval_v68(k68, cand_cfg, reg, n_ops_train, seed + t)
                r_anc = _eval_v68(k68, ANCHOR_CONFIG_V68, reg, n_ops_train, seed + t)
            y_ratio = float(np.clip(-math.log(max(r_cnd["elapsed_us"], 1e-3) / max(r_anc["elapsed_us"], 1e-3)), -0.5, 0.5))
            models[reg].observe(Phi[idx], y_ratio)

    mm_score = np.minimum(models[0].mean_all(Phi), models[2].mean_all(Phi))
    return int(np.argmax(mm_score)), len(seen)


def _run_raw_v66_arm(
    k68: GnoV68NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    warm_indices: List[int],
    seed: int,
    n_ops_train: int,
) -> Tuple[int, int]:
    """Reference arm: `mm_nig_ts_raw_v66` (32 single-shot Huber-NIG-TS runs/regime)."""
    rng = np.random.default_rng(seed + 300)
    d = Phi.shape[1]
    prior_diag = np.array([0.25] + [1.0] * (d - 1), dtype=np.float64)
    models = {
        0: AsymmetricHuberNigModelV65(d, prior_diag, a0=2.5, b0=0.015),
        2: AsymmetricHuberNigModelV65(d, prior_diag, a0=2.5, b0=0.015),
    }
    seen = set()
    for t in range(B_TOTAL_V68):
        if t < len(warm_indices):
            idx = warm_indices[t]
        else:
            b0 = models[0].sample_beta(rng, tau=0.75)
            b2 = models[2].sample_beta(rng, tau=0.75)
            idx = int(np.argmax(np.minimum(Phi @ b0, Phi @ b2)))
        seen.add(idx)
        cand_cfg = cfgs[idx]
        for reg in (0, 2):
            r_cnd = _eval_v68(k68, cand_cfg, reg, n_ops_train, seed + t)
            models[reg].observe(Phi[idx], max(float(r_cnd["elapsed_us"]), 1e-3))

    mm_lcb = np.minimum(models[0].lcb_all(Phi, gamma=0.5), models[2].lcb_all(Phi, gamma=0.5))
    return int(np.argmax(mm_lcb)), len(seen)


def _run_random_v68_arm(
    k68: GnoV68NativeKernel,
    cfgs: List[Dict[str, int]],
    seed: int,
    n_ops_train: int,
) -> Tuple[int, int]:
    """Arm 4: `random_v68` (32 uniform random configs on |X|=108)."""
    rng = np.random.default_rng(seed + 400)
    picks = list(rng.choice(len(cfgs), size=B_TOTAL_V68, replace=False))
    obs: Dict[int, Dict[int, float]] = {}
    for t, idx in enumerate(picks):
        idx = int(idx)
        obs[idx] = {}
        for reg in (0, 2):
            r_cnd = _eval_v68(k68, cfgs[idx], reg, n_ops_train, seed + t)
            obs[idx][reg] = max(float(r_cnd["elapsed_us"]), 1e-3)
    med0 = float(np.median([v[0] for v in obs.values()]))
    med2 = float(np.median([v[2] for v in obs.values()]))
    best_idx = max(
        obs.keys(),
        key=lambda i: min(-math.log(obs[i][0] / med0), -math.log(obs[i][2] / med2)),
    )
    return int(best_idx), len(picks)


def paired_wilcoxon_and_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 202607,
) -> Dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    pct = 100.0 * (np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64) - 1.0)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) >= 1:
        try:
            p_val = float(wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p_val = 1.0
    else:
        p_val = 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_med_diff = np.median(diff[idx], axis=1)
    boot_mean_diff = np.mean(diff[idx], axis=1)
    boot_med_pct = np.median(pct[idx], axis=1)
    return {
        "n": float(len(diff)),
        "med_a": float(np.median(a)),
        "med_b": float(np.median(b)),
        "mean_diff": float(np.mean(diff)),
        "med_diff": float(np.median(diff)),
        "ci95_mean_lo": float(np.percentile(boot_mean_diff, 2.5)),
        "ci95_mean_hi": float(np.percentile(boot_mean_diff, 97.5)),
        "ci95_diff_lo": float(np.percentile(boot_med_diff, 2.5)),
        "ci95_diff_hi": float(np.percentile(boot_med_diff, 97.5)),
        "med_pct": float(np.median(pct)),
        "ci95_pct_lo": float(np.percentile(boot_med_pct, 2.5)),
        "ci95_pct_hi": float(np.percentile(boot_med_pct, 97.5)),
        "wins_a": float(np.sum(diff < 0.0)),
        "wilcoxon_p": p_val,
    }


def _sha256_prefix(path: str, n: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:n]


def run_v68_experiment() -> None:
    t0_all = time.perf_counter()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    k68 = GnoV68NativeKernel()

    print("=" * 80)
    print("GPU-Native OS v6.8 (`GNO-OPT16`) Experiment Harness")
    print(f"Host: {platform.platform()} | physical_gpu_ready = false")
    for fname in ("kernel_abi_v68.h", "v68_kernel_part3.inc", "v68_kernel_part4.inc", "gno_v68_opt16_megakernel.cu"):
        print(f"  SHA256[{fname}] = {_sha256_prefix(os.path.join(out_dir, fname))}")
    print("=" * 80)

    # 1. Pure-Python Scalar Oracle Verification (36 checks)
    print("\n[1/4] Pure-Python Scalar Oracle Verification (36 checks)...")
    oracle_checks = 0
    for reg in (0, 1, 2):
        for sd in (4301, 4302):
            orc = eval_opt16_python_oracle(n_ops=4096, regime=reg, seed=sd)
            for pm in (0, 1, 2):
                for vw in (0, 1):
                    r = k68.run_opt16_bench(
                        "v68_opt16_avx512", 2, 4096, reg, sd,
                        {**ANCHOR_CONFIG_V68, "opt_promo_dense_mode": pm, "vec_write_hash_mode": vw},
                    )
                    assert r["read_xor_64"] == orc["read_xor_64"], f"read_xor mismatch reg={reg} sd={sd} pm={pm} vw={vw}"
                    assert r["ipc_xor_64"] == orc["ipc_xor_64"], f"ipc_xor mismatch"
                    assert r["recovered_xor_64"] == orc["recovered_xor_64"], f"rec_xor mismatch"
                    assert r["fault_cnt"] == orc["fault_cnt"], f"fault_cnt mismatch"
                    assert r["cap_fault_cnt"] == orc["cap_fault_cnt"], f"cap_fault_cnt mismatch"
                    oracle_checks += 1
    print(f"  PASS: {oracle_checks}/{oracle_checks} bit-exact oracle checks (0 mismatches).")

    # 2. Pruned QR Feature Basis
    cfgs_v68 = enumerate_pruned_configs_v68()
    phi_v68, meta_v68 = build_pruned_qr_features_v68(cfgs_v68)
    print(
        f"\n[2/4] Pruned QR Basis: |X|={int(meta_v68['n_configs'])}, d_qr={int(meta_v68['d_qr'])}, "
        f"orth_err={meta_v68['orth_err']:.3e}, kappa2={meta_v68['kappa2']:.6f}"
    )

    for reg in (0, 1, 2):
        _eval_v68(k68, ANCHOR_CONFIG_V68, reg, 184_320, 4301)

    # 3. 4-Arm S=12 Paired Bandit Causal Study (seeds 4301..4312, cyclic Latin-square rotation)
    print("\n[3/4] Running 4-Arm S=12 Paired Bandit Causal Study (seeds 4301..4312)...")
    seeds = list(range(4301, 4313))
    n_ops_train = 46_080
    n_ops_ood = 184_320
    ood_rounds = 5

    arm_names = [
        "mm_nig_ts_confirm_cv_v68",
        "mm_nig_ts_periodic_cv_v67",
        "mm_nig_ts_anchor_cv_v66",
        "random_v68",
    ]
    arm_winners_cfg: Dict[str, List[Dict[str, int]]] = {a: [] for a in arm_names}
    arm_ood_log: Dict[str, List[float]] = {a: [] for a in arm_names}
    arm_ood_us: Dict[str, List[float]] = {a: [] for a in arm_names}
    multiseed_rows: List[Dict[str, Any]] = []

    for s_idx, sd in enumerate(seeds):
        t_s = time.perf_counter()
        warm_indices = dopt_warm_start_v68(phi_v68, np.random.default_rng(sd), k_init=K_INIT_V68, lam0=1.0)
        rot = s_idx % 4
        arm_order = arm_names[rot:] + arm_names[:rot]

        winners: Dict[str, Dict[str, int]] = {}
        n_uniq: Dict[str, int] = {}
        for a in arm_order:
            if a == "mm_nig_ts_confirm_cv_v68":
                idx, nu = _run_confirm_cv_v68_arm(k68, cfgs_v68, phi_v68, warm_indices, sd, n_ops_train)
            elif a == "mm_nig_ts_periodic_cv_v67":
                idx, nu = _run_periodic_cv_v68_arm(k68, cfgs_v68, phi_v68, warm_indices, sd, n_ops_train)
            elif a == "mm_nig_ts_anchor_cv_v66":
                idx, nu = _run_anchor_cv_v66_arm(k68, cfgs_v68, phi_v68, warm_indices, sd, n_ops_train)
            else:
                idx, nu = _run_random_v68_arm(k68, cfgs_v68, sd, n_ops_train)
            winners[a] = cfgs_v68[idx]
            n_uniq[a] = nu

        eval_rng = np.random.default_rng(sd + 99_000)
        eval_keys = list(arm_names) + ["anchor"]
        round_lat: Dict[str, List[float]] = {k: [] for k in eval_keys}
        for _ in range(ood_rounds):
            for ek in eval_rng.permutation(eval_keys):
                cfg_e = ANCHOR_CONFIG_V68 if ek == "anchor" else winners[ek]
                res_e = _eval_v68(k68, cfg_e, 1, n_ops_ood, 4301)
                round_lat[ek].append(float(res_e["elapsed_us"]))

        anc_arr = np.asarray(round_lat["anchor"], dtype=np.float64)
        for a in arm_names:
            a_arr = np.asarray(round_lat[a], dtype=np.float64)
            log_ratios = np.log(a_arr / anc_arr)
            med_log = float(np.median(log_ratios))
            med_us = float(np.median(a_arr))
            med_anc = float(np.median(anc_arr))
            sigma_eta = float(np.std(log_ratios, ddof=1)) if len(log_ratios) > 1 else 0.0
            arm_ood_log[a].append(med_log)
            arm_ood_us[a].append(med_us)
            arm_winners_cfg[a].append(winners[a])
            w = winners[a]
            multiseed_rows.append({
                "seed": sd,
                "arm": a,
                "n_unique_candidates": n_uniq[a],
                "ood_lat_us": round(med_us, 3),
                "anchor_lat_us": round(med_anc, 3),
                "ood_log_ratio": round(med_log, 6),
                "ood_pct_vs_anchor": round(100.0 * (math.exp(med_log) - 1.0), 3),
                "sigma_eta": round(sigma_eta, 6),
                "bucket_way": w["bucket_way"],
                "load_factor_pct": w["load_factor_pct"],
                "probe_step_mode": w["probe_step_mode"],
                "promote_thresh": w["promote_thresh"],
                "skew_mult": w["skew_mult"],
            })

        print(
            f"  seed={sd} ({time.perf_counter()-t_s:.1f}s) | "
            + " | ".join(f"{a.replace('mm_nig_ts_', '')}={arm_ood_log[a][-1]:+.4f}({arm_ood_us[a][-1]:.0f}us)" for a in arm_names)
        )

    # 4. Full 3-Regime Interleaved Kernel Ablation (N=184,320, 2 seeds x 7 repeats = 14 samples/cand)
    print("\n[4/4] Running Paired Interleaved Kernel Ablation (H1: dense_ptrs + adapt_slot_chain, H2: vec_write_hash)...")
    ablation_cands = [
        ("v67_equiv_pm0_vw0", {**ANCHOR_CONFIG_V68, "opt_promo_dense_mode": 0, "vec_write_hash_mode": 0}),
        ("v68_pm1_vw0",       {**ANCHOR_CONFIG_V68, "opt_promo_dense_mode": 1, "vec_write_hash_mode": 0}),
        ("v68_pm2_vw0",       {**ANCHOR_CONFIG_V68, "opt_promo_dense_mode": 2, "vec_write_hash_mode": 0}),
        ("v68_pm2_vw1",       {**ANCHOR_CONFIG_V68, "opt_promo_dense_mode": 2, "vec_write_hash_mode": 1}),
    ]
    reg_names = {0: "mixed_skew_ipc_8ckpt", 1: "massive_sparse_ipc_8ckpt", 2: "hot_overwrite_ipc_8ckpt"}
    ab_seeds = (4301, 4302)
    ab_reps = 7
    meas_rows: List[Dict[str, Any]] = []
    ab_rng = np.random.default_rng(6801)

    for reg in (0, 1, 2):
        posix_el: List[float] = []
        for sd in ab_seeds:
            for rep in range(ab_reps):
                rp = k68.run_opt16_bench("posix_pipe_criu", 1, n_ops_ood, reg, sd, ANCHOR_CONFIG_V68)
                posix_el.append(float(rp["elapsed_us"]))
                meas_rows.append({
                    "candidate": "posix_pipe_criu", "regime": reg, "regime_name": reg_names[reg],
                    "seed": sd, "repeat": rep,
                    "elapsed_us": round(rp["elapsed_us"], 3), "exec_us": round(rp["exec_us"], 3),
                    "ipc_us": round(rp["ipc_us"], 3), "ckpt_us": round(rp["ckpt_us"], 3),
                    "recover_us": round(rp["recover_us"], 3), "m_ops_per_sec": round(rp["m_ops_per_sec"], 4),
                    "opt_promo_dense_mode": 0, "vec_write_hash_mode": 0,
                    "promo_slot_scans": 0, "p1_slot_chain_asids": 0,
                    "vec_write_batches": 0, "vec_write_keys": 0,
                })

        cand_el: Dict[str, List[float]] = {c[0]: [] for c in ablation_cands}
        cand_ex: Dict[str, List[float]] = {c[0]: [] for c in ablation_cands}
        cand_meta: Dict[str, Tuple[int, int, int, int]] = {}
        for sd in ab_seeds:
            for rep in range(ab_reps):
                order = ab_rng.permutation(len(ablation_cands))
                for oi in order:
                    cname, ccfg = ablation_cands[int(oi)]
                    r = k68.run_opt16_bench("v68_opt16_avx512", 2, n_ops_ood, reg, sd, ccfg)
                    cand_el[cname].append(float(r["elapsed_us"]))
                    cand_ex[cname].append(float(r["exec_us"]))
                    cand_meta[cname] = (
                        int(r["promo_slot_scans"]), int(r["p1_slot_chain_asids"]),
                        int(r["vec_write_batches"]), int(r["vec_write_keys"]),
                    )
                    meas_rows.append({
                        "candidate": cname, "regime": reg, "regime_name": reg_names[reg],
                        "seed": sd, "repeat": rep,
                        "elapsed_us": round(r["elapsed_us"], 3), "exec_us": round(r["exec_us"], 3),
                        "ipc_us": round(r["ipc_us"], 3), "ckpt_us": round(r["ckpt_us"], 3),
                        "recover_us": round(r["recover_us"], 3), "m_ops_per_sec": round(r["m_ops_per_sec"], 4),
                        "opt_promo_dense_mode": int(r["opt_promo_dense_mode_used"]),
                        "vec_write_hash_mode": int(r["vec_write_hash_mode_used"]),
                        "promo_slot_scans": int(r["promo_slot_scans"]),
                        "p1_slot_chain_asids": int(r["p1_slot_chain_asids"]),
                        "vec_write_batches": int(r["vec_write_batches"]),
                        "vec_write_keys": int(r["vec_write_keys"]),
                    })

        p_med = float(np.median(posix_el))
        print(f"\n  Regime {reg} ({reg_names[reg]}) | POSIX med = {p_med:.1f} us:")
        for cname, _ in ablation_cands:
            c_arr = np.asarray(cand_el[cname], dtype=np.float64)
            c_med = float(np.median(c_arr))
            ex_med = float(np.median(cand_ex[cname]))
            scans, p1ch, vwb, vwk = cand_meta[cname]
            print(f"    {cname:20s}: med={c_med:8.1f} us (exec={ex_med:7.1f} us, {p_med/c_med:5.2f}x POSIX) | scans={scans} p1_chain={p1ch} vec_wb={vwb} vec_wk={vwk}")

        for label, num_name, den_name in [
            ("H1a (pm1_dense_ptr vs v67_equiv)", "v68_pm1_vw0", "v67_equiv_pm0_vw0"),
            ("H1b (pm2_ptr+chain vs v67_equiv)", "v68_pm2_vw0", "v67_equiv_pm0_vw0"),
            ("H2  (vw1_vechash   vs pm2_vw0)  ", "v68_pm2_vw1", "v68_pm2_vw0"),
            ("H1+H2 (pm2_vw1     vs v67_equiv)", "v68_pm2_vw1", "v67_equiv_pm0_vw0"),
        ]:
            st = paired_wilcoxon_and_bootstrap(
                np.asarray(cand_el[num_name], dtype=np.float64),
                np.asarray(cand_el[den_name], dtype=np.float64),
                seed=reg * 100 + 7,
            )
            print(f"      {label}: {st['med_pct']:+6.2f}% 95%CI [{st['ci95_pct_lo']:+6.2f}%, {st['ci95_pct_hi']:+6.2f}%], wins={int(st['wins_a'])}/{int(st['n'])}, p={st['wilcoxon_p']:.5g}")

    ms_path = os.path.join(out_dir, "multiseed-v68.csv")
    with open(ms_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(multiseed_rows[0].keys()))
        w.writeheader()
        w.writerows(multiseed_rows)
    meas_path = os.path.join(out_dir, "measurements-v68.csv")
    with open(meas_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    k68.close()
    print(f"\nSaved {ms_path} ({len(multiseed_rows)} rows) and {meas_path} ({len(meas_rows)} rows)")
    print(f"Total v6.8 experiment wall time: {time.perf_counter() - t0_all:.1f}s")


def main() -> None:
    run_v68_experiment()


if __name__ == "__main__":
    main()
