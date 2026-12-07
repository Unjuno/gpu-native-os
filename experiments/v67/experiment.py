"""GPU-Native OS v6.7 (`GNO-BATCH16`) Experiment Harness:
- H1: Hazard-Free Intra-Batch Read/Write Stream Separation (`rw_split_mode`: `0=off`, `1=always`, `2=adaptive`)
      with 2-stage 256-bit register bloom + exact SIMD confirm (0% FP, 0% FN) & 8-wide AVX-512DQ/AVX2 union-read gather.
- H2: Recovery Verification Lookahead Prefetch (`rec_ver_pf_mode`: `0=off`, `1=on`, dist=2 PREFETCHNTA).
- H3: 4-Arm `S=10` paired bandit causal study at matched `B_total=32` runs/regime on pruned `|X|=108`, `d_qr=8`:
      `mm_nig_ts_periodic_cv_v67` (`7` periodic anchors `0,5,10,15,20,25,31` + `25` unique candidates, causal EWMA online +
      retroactive piecewise-linear interpolation & 5-step batch Huber-IRLS NIG refit) vs
      `mm_nig_ts_anchor_cv_v66` (`16` pairs), `mm_nig_ts_raw_v66` (`32` single-shot), and `random_v67` (`32` uniform random).

NOTE: CPU-emulated timings only (`physical_gpu_ready = false` in this sandbox).
Single-active-pool discipline: all native evaluations run inside one `GnoV67NativeKernel` pool; POSIX sweep isolated first.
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
from experiments.v67.runtime import GnoV67NativeKernel, eval_batch16_python_oracle

REGIME_NAMES = {
    0: "mixed_skew_ipc_8ckpt",
    1: "massive_sparse_ipc_8ckpt",
    2: "hot_overwrite_ipc_8ckpt",
}

ANCHOR_INDICES_V67: Tuple[int, ...] = (0, 5, 10, 15, 20, 25, 31)
B_TOTAL_V67: int = 32
K_INIT_V67: int = 8

FIXED_KNOBS_V67: Dict[str, int] = {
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
    "rec_ver_pf_mode": 1,
}

SEARCH_DOMAINS_V67: Dict[str, List[int]] = {
    "bucket_way": [8, 16],
    "load_factor_pct": [70, 80, 85],
    "probe_step_mode": [0, 2],
    "promote_thresh": [8, 16, 32],
    "skew_mult": [8, 12, 16],
}

ANCHOR_CONFIG_V67: Dict[str, int] = {
    **FIXED_KNOBS_V67,
    "bucket_way": 16,
    "load_factor_pct": 80,
    "probe_step_mode": 0,
    "promote_thresh": 16,
    "skew_mult": 12,
}


def enumerate_pruned_configs_v67() -> List[Dict[str, int]]:
    keys = list(SEARCH_DOMAINS_V67.keys())
    cfgs: List[Dict[str, int]] = []
    for vals in itertools.product(*(SEARCH_DOMAINS_V67[k] for k in keys)):
        c = dict(FIXED_KNOBS_V67)
        for k, v in zip(keys, vals):
            c[k] = v
        cfgs.append(c)
    return cfgs


def build_pruned_qr_features_v67(cfgs: List[Dict[str, int]]) -> Tuple[np.ndarray, Dict[str, float]]:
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


def dopt_warm_start_v67(
    Phi: np.ndarray,
    rng: np.random.Generator,
    k_init: int = K_INIT_V67,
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


class PeriodicCVRegimeBanditV67:
    """v6.7 H3 bandit for one training regime (B_total=32: 7 periodic anchors + 25 unique candidates)."""

    def __init__(
        self,
        Phi: np.ndarray,
        rng: np.random.Generator,
        warm_indices: List[int],
        anchor_indices: Tuple[int, ...] = ANCHOR_INDICES_V67,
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
        assert anchors[0] == 0 and anchors[-1] == B_TOTAL_V67 - 1, "Endpoints 0 and 31 must be anchored."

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


def _eval_v67(
    k67: GnoV67NativeKernel,
    cfg: Dict[str, int],
    regime: int,
    n_ops: int,
    seed: int,
) -> Dict[str, Any]:
    return k67.run_batch16_bench(
        mode="v67_batch16_avx512",
        workers=2,
        n_ops=n_ops,
        regime=regime,
        seed=seed,
        config=cfg,
    )


def _run_periodic_cv_v67_arm(
    k67: GnoV67NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    warm_indices: List[int],
    seed: int,
    n_ops_train: int,
) -> Tuple[int, int]:
    """Arm 1: `mm_nig_ts_periodic_cv_v67` (7 periodic anchors + 25 unique candidates = 32 runs/regime)."""
    rng = np.random.default_rng(seed + 100)
    b0 = PeriodicCVRegimeBanditV67(Phi, rng, warm_indices)
    b2 = PeriodicCVRegimeBanditV67(Phi, rng, warm_indices)
    used = np.zeros(len(cfgs), dtype=bool)
    warm_q = list(warm_indices)

    for t in range(B_TOTAL_V67):
        if b0.is_anchor_step(t):
            r0 = _eval_v67(k67, ANCHOR_CONFIG_V67, 0, n_ops_train, seed + t)
            r2 = _eval_v67(k67, ANCHOR_CONFIG_V67, 2, n_ops_train, seed + t)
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
            r0 = _eval_v67(k67, cand_cfg, 0, n_ops_train, seed + t)
            r2 = _eval_v67(k67, cand_cfg, 2, n_ops_train, seed + t)
            b0.observe_candidate(t, idx, r0["elapsed_us"])
            b2.observe_candidate(t, idx, r2["elapsed_us"])

    ref0 = b0.retroactive_pwl_refit(irls_iters=5)
    ref2 = b2.retroactive_pwl_refit(irls_iters=5)
    mm_score = np.minimum(Phi @ ref0["mu"], Phi @ ref2["mu"])
    return int(np.argmax(mm_score)), int(np.sum(used))


def _run_anchor_cv_v66_arm(
    k67: GnoV67NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    warm_indices: List[int],
    seed: int,
    n_ops_train: int,
) -> Tuple[int, int]:
    """Arm 2: `mm_nig_ts_anchor_cv_v66` (16 paired = 32 runs/regime)."""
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
                r_anc = _eval_v67(k67, ANCHOR_CONFIG_V67, reg, n_ops_train, seed + t)
                r_cnd = _eval_v67(k67, cand_cfg, reg, n_ops_train, seed + t)
            else:
                r_cnd = _eval_v67(k67, cand_cfg, reg, n_ops_train, seed + t)
                r_anc = _eval_v67(k67, ANCHOR_CONFIG_V67, reg, n_ops_train, seed + t)
            y_ratio = float(np.clip(-math.log(max(r_cnd["elapsed_us"], 1e-3) / max(r_anc["elapsed_us"], 1e-3)), -0.5, 0.5))
            models[reg].observe(Phi[idx], y_ratio)

    mm_score = np.minimum(models[0].mean_all(Phi), models[2].mean_all(Phi))
    return int(np.argmax(mm_score)), len(seen)


def _run_raw_v66_arm(
    k67: GnoV67NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    warm_indices: List[int],
    seed: int,
    n_ops_train: int,
) -> Tuple[int, int]:
    """Arm 3: `mm_nig_ts_raw_v66` (32 single-shot Huber-NIG-TS runs/regime)."""
    rng = np.random.default_rng(seed + 300)
    d = Phi.shape[1]
    prior_diag = np.array([0.25] + [1.0] * (d - 1), dtype=np.float64)
    models = {
        0: AsymmetricHuberNigModelV65(d, prior_diag, a0=2.5, b0=0.015),
        2: AsymmetricHuberNigModelV65(d, prior_diag, a0=2.5, b0=0.015),
    }
    seen = set()
    for t in range(B_TOTAL_V67):
        if t < len(warm_indices):
            idx = warm_indices[t]
        else:
            b0 = models[0].sample_beta(rng, tau=0.75)
            b2 = models[2].sample_beta(rng, tau=0.75)
            idx = int(np.argmax(np.minimum(Phi @ b0, Phi @ b2)))
        seen.add(idx)
        cand_cfg = cfgs[idx]
        for reg in (0, 2):
            r_cnd = _eval_v67(k67, cand_cfg, reg, n_ops_train, seed + t)
            models[reg].observe(Phi[idx], max(float(r_cnd["elapsed_us"]), 1e-3))

    mm_lcb = np.minimum(models[0].lcb_all(Phi, gamma=0.5), models[2].lcb_all(Phi, gamma=0.5))
    return int(np.argmax(mm_lcb)), len(seen)


def _run_random_v67_arm(
    k67: GnoV67NativeKernel,
    cfgs: List[Dict[str, int]],
    seed: int,
    n_ops_train: int,
) -> Tuple[int, int]:
    """Arm 4: `random_v67` (32 uniform random configs on |X|=108)."""
    rng = np.random.default_rng(seed + 400)
    picks = list(rng.choice(len(cfgs), size=B_TOTAL_V67, replace=False))
    obs: Dict[int, Dict[int, float]] = {}
    for t, idx in enumerate(picks):
        idx = int(idx)
        obs[idx] = {}
        for reg in (0, 2):
            r_cnd = _eval_v67(k67, cfgs[idx], reg, n_ops_train, seed + t)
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


def run_v67_experiment() -> None:
    t0_all = time.perf_counter()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    k67 = GnoV67NativeKernel()

    print("=" * 80)
    print("GPU-Native OS v6.7 (`GNO-BATCH16`) Experiment Harness")
    print(f"Host: {platform.platform()} | physical_gpu_ready = false")
    for fname in ("kernel_abi_v67.h", "v67_kernel_part3.inc", "v67_kernel_part4.inc", "gno_v67_batch16_megakernel.cu"):
        print(f"  SHA256[{fname}] = {_sha256_prefix(os.path.join(out_dir, fname))}")
    print("=" * 80)

    # 1. Pure-Python Scalar Oracle Verification (36 checks: 3 regimes x 2 seeds x 3 rw_split x 2 rec_ver_pf)
    print("\n[1/4] Pure-Python Scalar Oracle Verification (36 checks)...")
    oracle_checks = 0
    for reg in (0, 1, 2):
        for sd in (4201, 4202):
            orc = eval_batch16_python_oracle(n_ops=4096, regime=reg, seed=sd)
            for rws in (0, 1, 2):
                for rpf in (0, 1):
                    r = k67.run_batch16_bench(
                        "v67_batch16_avx512", 2, 4096, reg, sd,
                        {**ANCHOR_CONFIG_V67, "rw_split_mode": rws, "rec_ver_pf_mode": rpf},
                    )
                    assert r["read_xor_64"] == orc["read_xor_64"], f"read_xor mismatch reg={reg} sd={sd} rws={rws} rpf={rpf}"
                    assert r["ipc_xor_64"] == orc["ipc_xor_64"], f"ipc_xor mismatch"
                    assert r["recovered_xor_64"] == orc["recovered_xor_64"], f"rec_xor mismatch"
                    assert r["fault_cnt"] == orc["fault_cnt"], f"fault_cnt mismatch"
                    assert r["cap_fault_cnt"] == orc["cap_fault_cnt"], f"cap_fault_cnt mismatch"
                    oracle_checks += 1
    print(f"  PASS: {oracle_checks}/{oracle_checks} bit-exact oracle checks (0 mismatches).")

    # 2. Pruned QR Feature Basis
    cfgs_v67 = enumerate_pruned_configs_v67()
    phi_v67, meta_v67 = build_pruned_qr_features_v67(cfgs_v67)
    print(
        f"\n[2/4] Pruned QR Basis: |X|={int(meta_v67['n_configs'])}, d_qr={int(meta_v67['d_qr'])}, "
        f"orth_err={meta_v67['orth_err']:.3e}, kappa2={meta_v67['kappa2']:.6f}"
    )

    # Warmup persistent pool & flat IPC ring / checkpoint slabs
    for reg in (0, 1, 2):
        _eval_v67(k67, ANCHOR_CONFIG_V67, reg, 184_320, 4201)

    # 3. 4-Arm S=10 Paired Bandit Causal Study (seeds 4201..4210, cyclic Latin-square rotation)
    print("\n[3/4] Running 4-Arm S=10 Paired Bandit Causal Study (seeds 4201..4210)...")
    seeds = list(range(4201, 4211))
    n_ops_train = 46_080
    n_ops_ood = 184_320
    ood_rounds = 5

    arm_names = [
        "mm_nig_ts_periodic_cv_v67",
        "mm_nig_ts_anchor_cv_v66",
        "mm_nig_ts_raw_v66",
        "random_v67",
    ]
    arm_winners_cfg: Dict[str, List[Dict[str, int]]] = {a: [] for a in arm_names}
    arm_ood_log: Dict[str, List[float]] = {a: [] for a in arm_names}
    arm_ood_us: Dict[str, List[float]] = {a: [] for a in arm_names}
    multiseed_rows: List[Dict[str, Any]] = []

    for s_idx, sd in enumerate(seeds):
        t_s = time.perf_counter()
        # Shared k_init=8 D-opt warm-start across all 3 NIG-TS arms for exact causal pairing
        warm_indices = dopt_warm_start_v67(phi_v67, np.random.default_rng(sd), k_init=K_INIT_V67, lam0=1.0)
        rot = s_idx % 4
        arm_order = arm_names[rot:] + arm_names[:rot]

        winners: Dict[str, Dict[str, int]] = {}
        n_uniq: Dict[str, int] = {}
        for a in arm_order:
            if a == "mm_nig_ts_periodic_cv_v67":
                idx, nu = _run_periodic_cv_v67_arm(k67, cfgs_v67, phi_v67, warm_indices, sd, n_ops_train)
            elif a == "mm_nig_ts_anchor_cv_v66":
                idx, nu = _run_anchor_cv_v66_arm(k67, cfgs_v67, phi_v67, warm_indices, sd, n_ops_train)
            elif a == "mm_nig_ts_raw_v66":
                idx, nu = _run_raw_v66_arm(k67, cfgs_v67, phi_v67, warm_indices, sd, n_ops_train)
            else:
                idx, nu = _run_random_v67_arm(k67, cfgs_v67, sd, n_ops_train)
            winners[a] = cfgs_v67[idx]
            n_uniq[a] = nu

        # Held-out OOD interleaved evaluation on massive_sparse (N=184,320, R=5 rounds including c_anchor)
        eval_rng = np.random.default_rng(sd + 99_000)
        eval_keys = list(arm_names) + ["anchor"]
        round_lat: Dict[str, List[float]] = {k: [] for k in eval_keys}
        for _ in range(ood_rounds):
            for ek in eval_rng.permutation(eval_keys):
                cfg_e = ANCHOR_CONFIG_V67 if ek == "anchor" else winners[ek]
                res_e = _eval_v67(k67, cfg_e, 1, n_ops_ood, 4201)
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

    ms_csv = os.path.join(out_dir, "multiseed-v67.csv")
    with open(ms_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(multiseed_rows[0].keys()))
        w.writeheader()
        w.writerows(multiseed_rows)

    rep_winners: Dict[str, Dict[str, int]] = {}
    for a in arm_names:
        order = np.argsort(arm_ood_log[a])
        rep_winners[a] = arm_winners_cfg[a][int(order[len(order) // 2])]

    # 4. Full 3-Regime Interleaved Kernel Ablation (N=184,320, 2 seeds x 7 repeats = 14 samples/cand)
    print("\n[4/4] Running Full 3-Regime Interleaved Kernel Ablation (N=184,320, 14 samples/cand)...")
    bench_seeds = [4201, 4202]
    repeats = 7
    meas_rows: List[Dict[str, Any]] = []

    posix_samples: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    for reg in (0, 1, 2):
        for sd in bench_seeds:
            for rep in range(repeats):
                r = k67.run_batch16_bench("posix_pipe_criu", 2, n_ops_ood, reg, sd, ANCHOR_CONFIG_V67)
                posix_samples[reg].append(r)
                meas_rows.append({
                    "candidate": "posix_pipe_criu",
                    "regime": reg,
                    "regime_name": REGIME_NAMES[reg],
                    "seed": sd,
                    "repeat": rep,
                    "elapsed_us": round(r["elapsed_us"], 3),
                    "exec_us": round(r["exec_us"], 3),
                    "ipc_us": round(r["ipc_us"], 3),
                    "ckpt_us": round(r["ckpt_us"], 3),
                    "recover_us": round(r["recover_us"], 3),
                    "m_ops_per_sec": round(r["m_ops_per_sec"], 4),
                    "rw_split_mode": r["rw_split_mode_used"],
                    "rec_ver_pf_mode": r["rec_ver_pf_mode_used"],
                    "rw_batches_total": r["rw_split_batches_total"],
                    "rw_batches_fast": r["rw_split_batches_fast"],
                    "rw_batches_hazard": r["rw_split_batches_hazard"],
                    "rw_vec8_reads": r["rw_split_vec8_reads"],
                    "ipc_malloc_calls": r["ipc_malloc_calls"],
                })

    for reg in (0, 1, 2):
        _eval_v67(k67, ANCHOR_CONFIG_V67, reg, n_ops_ood, 4201)

    native_cands: List[Tuple[str, Dict[str, int]]] = [
        ("v66_equiv_rw0_pf0", {**ANCHOR_CONFIG_V67, "rw_split_mode": 0, "rec_ver_pf_mode": 0}),
        ("v67_rw1_pf0", {**ANCHOR_CONFIG_V67, "rw_split_mode": 1, "rec_ver_pf_mode": 0}),
        ("v67_rw2_pf0", {**ANCHOR_CONFIG_V67, "rw_split_mode": 2, "rec_ver_pf_mode": 0}),
        ("v67_rw2_pf1", {**ANCHOR_CONFIG_V67, "rw_split_mode": 2, "rec_ver_pf_mode": 1}),
        ("win_periodic_cv_v67", rep_winners["mm_nig_ts_periodic_cv_v67"]),
        ("win_anchor_cv_v66", rep_winners["mm_nig_ts_anchor_cv_v66"]),
        ("win_raw_v66", rep_winners["mm_nig_ts_raw_v66"]),
        ("win_random_v67", rep_winners["random_v67"]),
    ]

    native_samples: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
        reg: {name: [] for name, _ in native_cands} for reg in (0, 1, 2)
    }
    rng_bench = np.random.default_rng(6700)
    for reg in (0, 1, 2):
        for sd in bench_seeds:
            for rep in range(repeats):
                for idx in rng_bench.permutation(len(native_cands)):
                    cname, ccfg = native_cands[int(idx)]
                    r = _eval_v67(k67, ccfg, reg, n_ops_ood, sd)
                    native_samples[reg][cname].append(r)
                    meas_rows.append({
                        "candidate": cname,
                        "regime": reg,
                        "regime_name": REGIME_NAMES[reg],
                        "seed": sd,
                        "repeat": rep,
                        "elapsed_us": round(r["elapsed_us"], 3),
                        "exec_us": round(r["exec_us"], 3),
                        "ipc_us": round(r["ipc_us"], 3),
                        "ckpt_us": round(r["ckpt_us"], 3),
                        "recover_us": round(r["recover_us"], 3),
                        "m_ops_per_sec": round(r["m_ops_per_sec"], 4),
                        "rw_split_mode": r["rw_split_mode_used"],
                        "rec_ver_pf_mode": r["rec_ver_pf_mode_used"],
                        "rw_batches_total": r["rw_split_batches_total"],
                        "rw_batches_fast": r["rw_split_batches_fast"],
                        "rw_batches_hazard": r["rw_split_batches_hazard"],
                        "rw_vec8_reads": r["rw_split_vec8_reads"],
                        "ipc_malloc_calls": r["ipc_malloc_calls"],
                    })

    meas_csv = os.path.join(out_dir, "measurements-v67.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    print("\n" + "=" * 80)
    print("SUMMARY: KERNEL ABLATION (H1: rw_split_mode=2 vs 0/1; H2: rec_ver_pf_mode=1 vs 0)")
    print("=" * 80)
    for reg in (0, 1, 2):
        rname = REGIME_NAMES[reg]
        p_med = float(np.median([x["elapsed_us"] for x in posix_samples[reg]]))
        base = np.array([x["elapsed_us"] for x in native_samples[reg]["v66_equiv_rw0_pf0"]])
        rw1 = np.array([x["elapsed_us"] for x in native_samples[reg]["v67_rw1_pf0"]])
        rw2 = np.array([x["elapsed_us"] for x in native_samples[reg]["v67_rw2_pf0"]])
        comb = np.array([x["elapsed_us"] for x in native_samples[reg]["v67_rw2_pf1"]])
        rec_pf0 = np.array([x["recover_us"] for x in native_samples[reg]["v67_rw2_pf0"]])
        rec_pf1 = np.array([x["recover_us"] for x in native_samples[reg]["v67_rw2_pf1"]])

        s_h1 = paired_wilcoxon_and_bootstrap(rw2, base)
        s_h1_always = paired_wilcoxon_and_bootstrap(rw1, base)
        s_h2_tot = paired_wilcoxon_and_bootstrap(comb, rw2)
        s_h2_rec = paired_wilcoxon_and_bootstrap(rec_pf1, rec_pf0)
        s_comb = paired_wilcoxon_and_bootstrap(comb, base)

        ex = native_samples[reg]["v67_rw2_pf1"][0]
        fast_pct = (100.0 * ex["rw_split_batches_fast"] / ex["rw_split_batches_total"]) if ex["rw_split_batches_total"] > 0 else 0.0
        print(f"\nRegime {reg} ({rname}):")
        print(f"  POSIX median={p_med:.1f} us | v67_rw2_pf1 median={np.median(comb):.1f} us ({p_med/np.median(comb):.2f}x vs POSIX)")
        print(
            f"  Telemetry (rw2_pf1): batches_fast={ex['rw_split_batches_fast']}/{ex['rw_split_batches_total']} ({fast_pct:.1f}%), "
            f"vec8_reads={ex['rw_split_vec8_reads']}, ipc_malloc={ex['ipc_malloc_calls']}"
        )
        print(
            f"  H1 (rw2_pf0 vs v66_equiv):  {s_h1['med_a']:.1f} vs {s_h1['med_b']:.1f} us "
            f"| pct={s_h1['med_pct']:+.2f}% 95%CI[{s_h1['ci95_pct_lo']:+.2f}%, {s_h1['ci95_pct_hi']:+.2f}%] "
            f"| wins={int(s_h1['wins_a'])}/14 | p={s_h1['wilcoxon_p']:.4g}"
        )
        print(
            f"  H1 (rw1_pf0 vs v66_equiv):  {s_h1_always['med_a']:.1f} vs {s_h1_always['med_b']:.1f} us "
            f"| pct={s_h1_always['med_pct']:+.2f}% | wins={int(s_h1_always['wins_a'])}/14 | p={s_h1_always['wilcoxon_p']:.4g}"
        )
        print(
            f"  H2 (rec_us pf1 vs pf0):     {s_h2_rec['med_a']:.1f} vs {s_h2_rec['med_b']:.1f} us "
            f"| pct={s_h2_rec['med_pct']:+.2f}% 95%CI[{s_h2_rec['ci95_pct_lo']:+.2f}%, {s_h2_rec['ci95_pct_hi']:+.2f}%] "
            f"| wins={int(s_h2_rec['wins_a'])}/14 | p={s_h2_rec['wilcoxon_p']:.4g}"
        )
        print(
            f"  Combined (rw2_pf1 vs v66):  {s_comb['med_a']:.1f} vs {s_comb['med_b']:.1f} us "
            f"| pct={s_comb['med_pct']:+.2f}% 95%CI[{s_comb['ci95_pct_lo']:+.2f}%, {s_comb['ci95_pct_hi']:+.2f}%] "
            f"| wins={int(s_comb['wins_a'])}/14 | p={s_comb['wilcoxon_p']:.4g}"
        )

    print("\n" + "=" * 80)
    print("SUMMARY: H3 4-ARM S=10 HELD-OUT OOD BANDIT CAUSAL STUDY (massive_sparse, N=184,320)")
    print("=" * 80)
    for a in arm_names:
        arr_l = np.array(arm_ood_log[a])
        arr_u = np.array(arm_ood_us[a])
        print(
            f"  {a:26s} | med_log={np.median(arr_l):+.4f} (IQR={np.percentile(arr_l,75)-np.percentile(arr_l,25):.4f}) "
            f"| med_us={np.median(arr_u):.1f}"
        )

    p_l = np.array(arm_ood_log["mm_nig_ts_periodic_cv_v67"])
    for other in ("mm_nig_ts_anchor_cv_v66", "mm_nig_ts_raw_v66", "random_v67"):
        o_l = np.array(arm_ood_log[other])
        st = paired_wilcoxon_and_bootstrap(p_l, o_l)
        print(
            f"  periodic_cv vs {other:22s} | med_delta_log={st['med_diff']:+.4f} "
            f"({100.0*(math.exp(st['med_diff'])-1.0):+.2f}%) "
            f"mean_CI[{st['ci95_mean_lo']:+.4f}, {st['ci95_mean_hi']:+.4f}] "
            f"| wins={int(st['wins_a'])}/10 | p={st['wilcoxon_p']:.4g}"
        )

    print(f"\nCompleted v6.7 experiment harness in {time.perf_counter() - t0_all:.1f}s.")


if __name__ == "__main__":
    run_v67_experiment()
