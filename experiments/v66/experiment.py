"""GPU-Native OS v6.6 (`GNO-SPEC16`) Experiment Harness:
- H1: Compile-time specialized `vec_rhash` (`read_hash_mode=2` adaptive_spec: `vec_rhash = use_union` in Phase 1, `0` in Phase 0)
      + single-compute hoisted `sbit` in `pa66_read_with_parent_impl`, eliminating v6.5 `+2.55%` hot_overwrite regression while
      preserving massive_sparse gain.
- H2: Zero-malloc persistent 64B-aligned flat IPC ring (`ipc_ring_mode=1` flat_pool) + persistent cap slabs inside `GnoSpec16Pool`.
- H3: 4-Arm `S=10` paired bandit causal study isolating pruned `|X|=108` `d_qr=8` paired-anchor control-variate NIG-TS
      (`mm_nig_ts_anchor_cv_v66`, B=16 pairs = 32 runs) vs raw single-shot (`mm_nig_ts_raw_v66`, B=32),
      uniform random (`random_v66`, B=32), and v6.5 control (`mm_nig_ts_iso_qr_v65`, |X|=648, B=18).

NOTE: CPU-emulated timings only (`physical_gpu_ready = false` in this sandbox).
Single-active-pool discipline: all native evaluations run inside one `GnoV66NativeKernel` pool; POSIX sweep runs isolated first.
"""
import csv
import hashlib
import itertools
import math
import os
import platform
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon

from experiments.v65.experiment import (
    AsymmetricHuberNigModelV65,
    _joint_stratified_d_opt_warmstart_v65,
    build_feature_matrices_v65,
    enumerate_configs_v65,
)
from experiments.v66.runtime import (
    GnoV66NativeKernel,
    eval_spec16_python_oracle,
)

REGIME_NAMES = {
    0: "mixed_skew_ipc_8ckpt",
    1: "massive_sparse_ipc_8ckpt",
    2: "hot_overwrite_ipc_8ckpt",
}

FIXED_KNOBS_V66: Dict[str, int] = {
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
}

SEARCH_DOMAINS_V66: Dict[str, List[int]] = {
    "bucket_way": [8, 16],
    "load_factor_pct": [70, 80, 85],
    "probe_step_mode": [0, 2],
    "promote_thresh": [8, 16, 32],
    "skew_mult": [8, 12, 16],
}

ANCHOR_CONFIG_V66: Dict[str, int] = {
    **FIXED_KNOBS_V66,
    "bucket_way": 16,
    "load_factor_pct": 80,
    "probe_step_mode": 0,
    "promote_thresh": 16,
    "skew_mult": 12,
}


def enumerate_pruned_configs_v66() -> List[Dict[str, int]]:
    keys = list(SEARCH_DOMAINS_V66.keys())
    cfgs: List[Dict[str, int]] = []
    for vals in itertools.product(*(SEARCH_DOMAINS_V66[k] for k in keys)):
        c = dict(FIXED_KNOBS_V66)
        for k, v in zip(keys, vals):
            c[k] = v
        cfgs.append(c)
    return cfgs


def build_pruned_qr_features_v66(cfgs: List[Dict[str, int]]) -> Tuple[np.ndarray, Dict[str, float]]:
    n = len(cfgs)
    # 8D design matrix: [1, way, step, lf_c, lf_c^2 - 1, prom_c, prom_c^2 - 1, skew_c]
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


class PairedAnchorNigModelV66:
    """Exact conjugate NIG Bayesian linear model on clipped paired-anchor log-ratios."""

    def __init__(self, d: int, prior_diag: np.ndarray, a0: float = 3.0, b0: float = 0.005):
        self.d = d
        self.prior_diag = prior_diag.astype(np.float64).copy()
        self.a0 = a0
        self.b0 = b0
        self.xs: List[np.ndarray] = []
        self.ys: List[float] = []
        self._mu = np.zeros(d, dtype=np.float64)
        self._L = np.diag(np.sqrt(self.prior_diag))
        self._a = a0
        self._b = b0

    def observe(self, phi: np.ndarray, y_ratio: float) -> None:
        self.xs.append(phi)
        self.ys.append(float(np.clip(y_ratio, -0.5, 0.5)))
        self._fit()

    def _fit(self) -> None:
        X = np.vstack(self.xs)
        y = np.asarray(self.ys, dtype=np.float64)
        lam0 = np.diag(self.prior_diag)
        A = lam0 + X.T @ X
        L = np.linalg.cholesky(A)
        b_rhs = X.T @ y
        mu = np.linalg.solve(L.T, np.linalg.solve(L, b_rhs))
        self._L = L
        self._mu = mu
        self._a = self.a0 + 0.5 * float(len(self.ys))
        quad_y = float(y @ y)
        quad_fit = float(b_rhs @ mu)
        self._b = max(1e-7, self.b0 + 0.5 * max(0.0, quad_y - quad_fit))

    def sample_beta(self, rng: np.random.Generator, tau: float = 0.75) -> np.ndarray:
        g = float(rng.gamma(self._a, 1.0 / self._b))
        sigma2 = 1.0 / max(g, 1e-12)
        z = rng.standard_normal(self.d)
        step = np.linalg.solve(self._L.T, z)
        return self._mu + (tau * math.sqrt(sigma2)) * step

    def mean_all(self, Phi: np.ndarray) -> np.ndarray:
        return Phi @ self._mu


def _d_opt_warmstart_v66(
    Phi: np.ndarray,
    prior_diag: np.ndarray,
    rng: np.random.Generator,
    k_init: int = 8,
) -> List[int]:
    """Sequential D-optimal warm-start over pruned |X|=108 QR feature matrix."""
    A_inv = np.diag(1.0 / prior_diag)
    chosen: List[int] = []
    n = Phi.shape[0]
    for _ in range(k_init):
        lev = np.einsum("ij,jk,ik->i", Phi, A_inv, Phi)
        for c_idx in chosen:
            lev[c_idx] = -1.0
        max_lev = float(np.max(lev))
        ties = np.flatnonzero(np.isclose(lev, max_lev, rtol=0.0, atol=1e-9))
        pick = int(rng.choice(ties))
        chosen.append(pick)
        vp = Phi[pick]
        Avp = A_inv @ vp
        A_inv = A_inv - np.outer(Avp, Avp) / (1.0 + float(vp @ Avp))
    return chosen


def _eval_v66(
    k66: GnoV66NativeKernel,
    cfg: Dict[str, int],
    regime: int,
    n_ops: int,
    seed: int,
) -> Dict[str, Any]:
    return k66.run_spec16_bench(
        mode="v66_spec16_avx512",
        workers=2,
        n_ops=n_ops,
        regime=regime,
        seed=seed,
        config=cfg,
    )


def _run_anchor_cv_arm(
    k66: GnoV66NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    seed: int,
    n_ops_train: int,
    budget_pairs: int = 16,
    k_init: int = 8,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Arm 1: `mm_nig_ts_anchor_cv_v66` (B=16 paired evaluations = 32 runs per regime)."""
    rng = np.random.default_rng(seed)
    d = Phi.shape[1]
    prior_diag = np.array([0.25] + [1.0] * (d - 1), dtype=np.float64)
    models = {
        0: PairedAnchorNigModelV66(d, prior_diag, a0=3.0, b0=0.005),
        2: PairedAnchorNigModelV66(d, prior_diag, a0=3.0, b0=0.005),
    }
    init_idx = _d_opt_warmstart_v66(Phi, prior_diag, rng, k_init=k_init)
    logs: List[Dict[str, Any]] = []

    for t in range(budget_pairs):
        if t < k_init:
            idx = init_idx[t]
        else:
            b0 = models[0].sample_beta(rng, tau=0.75)
            b2 = models[2].sample_beta(rng, tau=0.75)
            score = np.minimum(Phi @ b0, Phi @ b2)
            idx = int(np.argmax(score))

        cand_cfg = cfgs[idx]
        for reg in (0, 2):
            # Alternating (anchor, cand) / (cand, anchor) order cancels linear drift and multiplicative CFS throttling
            if (t + reg) % 2 == 0:
                r_anc = _eval_v66(k66, ANCHOR_CONFIG_V66, reg, n_ops_train, seed + t)
                r_cnd = _eval_v66(k66, cand_cfg, reg, n_ops_train, seed + t)
            else:
                r_cnd = _eval_v66(k66, cand_cfg, reg, n_ops_train, seed + t)
                r_anc = _eval_v66(k66, ANCHOR_CONFIG_V66, reg, n_ops_train, seed + t)
            lat_cnd = max(float(r_cnd["elapsed_us"]), 1e-3)
            lat_anc = max(float(r_anc["elapsed_us"]), 1e-3)
            y_ratio = float(np.clip(-math.log(lat_cnd / lat_anc), -0.5, 0.5))
            models[reg].observe(Phi[idx], y_ratio)
            logs.append({
                "arm": "mm_nig_ts_anchor_cv_v66",
                "seed": seed,
                "step": t,
                "regime": reg,
                "cfg_idx": idx,
                "lat_us": lat_cnd,
                "anchor_lat_us": lat_anc,
                "y_ratio": y_ratio,
                "bw": cand_cfg["bucket_way"],
                "lf": cand_cfg["load_factor_pct"],
                "step_m": cand_cfg["probe_step_mode"],
                "prom": cand_cfg["promote_thresh"],
                "skew": cand_cfg["skew_mult"],
                "fg": cand_cfg["filter_gran"],
                "hf": cand_cfg["hash_fn"],
            })

    # Posterior mean minimax recommendation
    mm_score = np.minimum(models[0].mean_all(Phi), models[2].mean_all(Phi))
    best_idx = int(np.argmax(mm_score))
    return best_idx, logs


def _run_raw_nig_ts_arm(
    k66: GnoV66NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    seed: int,
    n_ops_train: int,
    budget_runs: int = 32,
    k_init: int = 8,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Arm 2: `mm_nig_ts_raw_v66` (B=32 single-shot runs per regime, exact run-matched control on |X|=108)."""
    rng = np.random.default_rng(seed + 10_000)
    d = Phi.shape[1]
    prior_diag = np.array([0.25] + [1.0] * (d - 1), dtype=np.float64)
    models = {
        0: AsymmetricHuberNigModelV65(d, prior_diag, a0=2.5, b0=0.015),
        2: AsymmetricHuberNigModelV65(d, prior_diag, a0=2.5, b0=0.015),
    }
    init_idx = _d_opt_warmstart_v66(Phi, prior_diag, rng, k_init=k_init)
    logs: List[Dict[str, Any]] = []

    for t in range(budget_runs):
        if t < k_init:
            idx = init_idx[t]
        else:
            b0 = models[0].sample_beta(rng, tau=0.75)
            b2 = models[2].sample_beta(rng, tau=0.75)
            score = np.minimum(Phi @ b0, Phi @ b2)
            idx = int(np.argmax(score))

        cand_cfg = cfgs[idx]
        for reg in (0, 2):
            r_cnd = _eval_v66(k66, cand_cfg, reg, n_ops_train, seed + t)
            lat_cnd = max(float(r_cnd["elapsed_us"]), 1e-3)
            models[reg].observe(Phi[idx], lat_cnd)
            logs.append({
                "arm": "mm_nig_ts_raw_v66",
                "seed": seed,
                "step": t,
                "regime": reg,
                "cfg_idx": idx,
                "lat_us": lat_cnd,
                "anchor_lat_us": float("nan"),
                "y_ratio": float("nan"),
                "bw": cand_cfg["bucket_way"],
                "lf": cand_cfg["load_factor_pct"],
                "step_m": cand_cfg["probe_step_mode"],
                "prom": cand_cfg["promote_thresh"],
                "skew": cand_cfg["skew_mult"],
                "fg": cand_cfg["filter_gran"],
                "hf": cand_cfg["hash_fn"],
            })

    mm_lcb = np.minimum(models[0].lcb_all(Phi, gamma=0.5), models[2].lcb_all(Phi, gamma=0.5))
    best_idx = int(np.argmax(mm_lcb))
    return best_idx, logs


def _run_random_v66_arm(
    k66: GnoV66NativeKernel,
    cfgs: List[Dict[str, int]],
    seed: int,
    n_ops_train: int,
    budget_runs: int = 32,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Arm 3: `random_v66` (B=32 uniform random configs on |X|=108, exact run-matched control)."""
    rng = np.random.default_rng(seed + 20_000)
    picks = list(rng.choice(len(cfgs), size=budget_runs, replace=False))
    logs: List[Dict[str, Any]] = []
    obs_by_idx: Dict[int, Dict[int, float]] = {}

    for t, idx in enumerate(picks):
        idx = int(idx)
        cand_cfg = cfgs[idx]
        obs_by_idx[idx] = {}
        for reg in (0, 2):
            r_cnd = _eval_v66(k66, cand_cfg, reg, n_ops_train, seed + t)
            lat_cnd = max(float(r_cnd["elapsed_us"]), 1e-3)
            obs_by_idx[idx][reg] = lat_cnd
            logs.append({
                "arm": "random_v66",
                "seed": seed,
                "step": t,
                "regime": reg,
                "cfg_idx": idx,
                "lat_us": lat_cnd,
                "anchor_lat_us": float("nan"),
                "y_ratio": float("nan"),
                "bw": cand_cfg["bucket_way"],
                "lf": cand_cfg["load_factor_pct"],
                "step_m": cand_cfg["probe_step_mode"],
                "prom": cand_cfg["promote_thresh"],
                "skew": cand_cfg["skew_mult"],
                "fg": cand_cfg["filter_gran"],
                "hf": cand_cfg["hash_fn"],
            })

    # Normalize each regime by median observed latency and pick minimax best observed
    med0 = float(np.median([v[0] for v in obs_by_idx.values()]))
    med2 = float(np.median([v[2] for v in obs_by_idx.values()]))
    best_idx = max(
        obs_by_idx.keys(),
        key=lambda i: min(-math.log(obs_by_idx[i][0] / med0), -math.log(obs_by_idx[i][2] / med2)),
    )
    return int(best_idx), logs


def _run_v65_iso_qr_arm(
    k66: GnoV66NativeKernel,
    cfgs_v65: List[Dict[str, int]],
    Phi_v65: np.ndarray,
    seed: int,
    n_ops_train: int,
    budget_runs: int = 18,
    k_init: int = 4,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Arm 4: `mm_nig_ts_iso_qr_v65` (v6.5 control on |X|=648, d_qr=11, B=18 runs/regime, kernel-matched on v6.6)."""
    rng = np.random.default_rng(seed + 30_000)
    d = Phi_v65.shape[1]
    prior_diag = np.array([0.25] + [1.0] * (d - 1), dtype=np.float64)
    models = {
        0: AsymmetricHuberNigModelV65(d, prior_diag, a0=2.5, b0=0.015),
        2: AsymmetricHuberNigModelV65(d, prior_diag, a0=2.5, b0=0.015),
    }
    init_idx = _joint_stratified_d_opt_warmstart_v65(cfgs_v65, Phi_v65, prior_diag, rng, k_init=k_init)
    logs: List[Dict[str, Any]] = []

    for t in range(budget_runs):
        if t < k_init:
            idx = init_idx[t]
        else:
            b0 = models[0].sample_beta(rng, tau=0.75)
            b2 = models[2].sample_beta(rng, tau=0.75)
            score = np.minimum(Phi_v65 @ b0, Phi_v65 @ b2)
            idx = int(np.argmax(score))

        # Keep kernel flags matched to v6.6 (read_hash_mode=2, ipc_ring_mode=1) so bandit comparison is causal
        cand_cfg = {**cfgs_v65[idx], "read_hash_mode": 2, "ipc_ring_mode": 1}
        for reg in (0, 2):
            r_cnd = _eval_v66(k66, cand_cfg, reg, n_ops_train, seed + t)
            lat_cnd = max(float(r_cnd["elapsed_us"]), 1e-3)
            models[reg].observe(Phi_v65[idx], lat_cnd)
            logs.append({
                "arm": "mm_nig_ts_iso_qr_v65",
                "seed": seed,
                "step": t,
                "regime": reg,
                "cfg_idx": idx,
                "lat_us": lat_cnd,
                "anchor_lat_us": float("nan"),
                "y_ratio": float("nan"),
                "bw": cand_cfg["bucket_way"],
                "lf": cand_cfg["load_factor_pct"],
                "step_m": cand_cfg["probe_step_mode"],
                "prom": cand_cfg["promote_thresh"],
                "skew": cand_cfg["skew_mult"],
                "fg": cand_cfg["filter_gran"],
                "hf": cand_cfg["hash_fn"],
            })

    mm_lcb = np.minimum(models[0].lcb_all(Phi_v65, gamma=0.5), models[2].lcb_all(Phi_v65, gamma=0.5))
    best_idx = int(np.argmax(mm_lcb))
    return best_idx, logs


def paired_wilcoxon_and_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compare paired samples a vs b (negative delta = a faster/lower than b)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    pct = 100.0 * (np.asarray(a, dtype=np.float64) / np.asarray(b, dtype=np.float64) - 1.0)
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) >= 1:
        try:
            stat = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
            p_val = float(stat.pvalue)
        except Exception:
            p_val = 1.0
    else:
        p_val = 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_med_diff = np.median(diff[idx], axis=1)
    boot_med_pct = np.median(pct[idx], axis=1)
    return {
        "n": float(len(diff)),
        "med_a": float(np.median(a)),
        "med_b": float(np.median(b)),
        "med_diff": float(np.median(diff)),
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


def run_v66_experiment() -> None:
    t0_all = time.perf_counter()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    k66 = GnoV66NativeKernel()

    print("=" * 80)
    print("GPU-Native OS v6.6 (`GNO-SPEC16`) Experiment Harness")
    print(f"Host: {platform.platform()} | CPU: {platform.processor()} | physical_gpu_ready = false")
    for fname in ("v66_kernel.c", "kernel_abi_v66.h", "gno_v66_spec16_megakernel.cu"):
        p = os.path.join(out_dir, fname)
        print(f"  SHA256[{fname}] = {_sha256_prefix(p)}")
    print("=" * 80)

    # 1. Pure-Python Scalar Oracle Verification (36 checks: 3 regimes x 2 seeds x 3 rh x 2 ipc)
    print("\n[1/4] Pure-Python Scalar Oracle Verification (36 checks)...")
    oracle_checks = 0
    for reg in (0, 1, 2):
        for sd in (4101, 4102):
            orc = eval_spec16_python_oracle(n_ops=4096, regime=reg, seed=sd)
            for rh in (0, 1, 2):
                for ipc_m in (0, 1):
                    r = k66.run_spec16_bench(
                        "v66_spec16_avx512", 2, 4096, reg, sd,
                        {**ANCHOR_CONFIG_V66, "read_hash_mode": rh, "ipc_ring_mode": ipc_m},
                    )
                    assert r["read_xor_64"] == orc["read_xor_64"], f"read_xor mismatch reg={reg} sd={sd} rh={rh} ipc={ipc_m}"
                    assert r["ipc_xor_64"] == orc["ipc_xor_64"], f"ipc_xor mismatch reg={reg} sd={sd} rh={rh} ipc={ipc_m}"
                    assert r["recovered_xor_64"] == orc["recovered_xor_64"], f"rec_xor mismatch reg={reg} sd={sd} rh={rh} ipc={ipc_m}"
                    assert r["fault_cnt"] == orc["fault_cnt"], f"fault_cnt mismatch"
                    assert r["cap_fault_cnt"] == orc["cap_fault_cnt"], f"cap_fault_cnt mismatch"
                    oracle_checks += 1
    print(f"  PASS: {oracle_checks}/{oracle_checks} bit-exact oracle checks (0 mismatches).")

    # 2. Pruned Feature Matrix Verification
    cfgs_v66 = enumerate_pruned_configs_v66()
    phi_v66, meta_v66 = build_pruned_qr_features_v66(cfgs_v66)
    cfgs_v65 = enumerate_configs_v65()
    phi_v65, _, meta_v65 = build_feature_matrices_v65(cfgs_v65)
    print(
        f"\n[2/4] Pruned QR Basis: |X|={int(meta_v66['n_configs'])}, d_qr={int(meta_v66['d_qr'])}, "
        f"orth_err={meta_v66['orth_err']:.3e}, kappa2={meta_v66['kappa2']:.6f} "
        f"(v6.5 control: |X|={int(meta_v65['n_configs'])}, d_qr={int(meta_v65['d_qr'])})"
    )

    # Warm up pool & persistent flat IPC ring / cap slabs before timed experiments
    for reg in (0, 1, 2):
        _eval_v66(k66, ANCHOR_CONFIG_V66, reg, 184_320, 4101)

    # 3. 4-Arm S=10 Paired Bandit Causal Study (seeds 4101..4110)
    print("\n[3/4] Running 4-Arm S=10 Paired Bandit Causal Study (seeds 4101..4110)...")
    seeds = list(range(4101, 4111))
    n_ops_train = 46_080
    n_ops_ood = 184_320
    ood_rounds = 5

    search_rows: List[Dict[str, Any]] = []
    multiseed_rows: List[Dict[str, Any]] = []
    arm_names = [
        "mm_nig_ts_anchor_cv_v66",
        "mm_nig_ts_raw_v66",
        "random_v66",
        "mm_nig_ts_iso_qr_v65",
    ]
    arm_winners_cfg: Dict[str, List[Dict[str, int]]] = {a: [] for a in arm_names}
    arm_ood_log: Dict[str, List[float]] = {a: [] for a in arm_names}
    arm_ood_us: Dict[str, List[float]] = {a: [] for a in arm_names}
    arm_sigma_eta: Dict[str, List[float]] = {a: [] for a in arm_names}

    for s_idx, sd in enumerate(seeds):
        t_s = time.perf_counter()
        idx_cv, logs_cv = _run_anchor_cv_arm(k66, cfgs_v66, phi_v66, sd, n_ops_train, budget_pairs=16, k_init=8)
        idx_raw, logs_raw = _run_raw_nig_ts_arm(k66, cfgs_v66, phi_v66, sd, n_ops_train, budget_runs=32, k_init=8)
        idx_rnd, logs_rnd = _run_random_v66_arm(k66, cfgs_v66, sd, n_ops_train, budget_runs=32)
        idx_v65, logs_v65 = _run_v65_iso_qr_arm(k66, cfgs_v65, phi_v65, sd, n_ops_train, budget_runs=18, k_init=4)

        search_rows.extend(logs_cv)
        search_rows.extend(logs_raw)
        search_rows.extend(logs_rnd)
        search_rows.extend(logs_v65)

        winners = {
            "mm_nig_ts_anchor_cv_v66": cfgs_v66[idx_cv],
            "mm_nig_ts_raw_v66": cfgs_v66[idx_raw],
            "random_v66": cfgs_v66[idx_rnd],
            "mm_nig_ts_iso_qr_v65": {**cfgs_v65[idx_v65], "read_hash_mode": 2, "ipc_ring_mode": 1},
        }

        # Held-out OOD interleaved evaluation on massive_sparse (N=184,320, R=5 rounds including c_anchor)
        eval_rng = np.random.default_rng(sd + 99_000)
        eval_keys = list(arm_names) + ["anchor"]
        round_lat: Dict[str, List[float]] = {k: [] for k in eval_keys}
        for r_i in range(ood_rounds):
            order = list(eval_rng.permutation(eval_keys))
            for ek in order:
                cfg_e = ANCHOR_CONFIG_V66 if ek == "anchor" else winners[ek]
                res_e = _eval_v66(k66, cfg_e, 1, n_ops_ood, 4101)
                round_lat[ek].append(float(res_e["elapsed_us"]))

        anc_arr = np.asarray(round_lat["anchor"], dtype=np.float64)
        for a in arm_names:
            a_arr = np.asarray(round_lat[a], dtype=np.float64)
            log_ratios = np.log(a_arr / anc_arr)  # negative = faster than anchor
            med_log = float(np.median(log_ratios))
            med_us = float(np.median(a_arr))
            med_anc = float(np.median(anc_arr))
            sigma_eta = float(np.std(log_ratios, ddof=1)) if len(log_ratios) > 1 else 0.0
            arm_ood_log[a].append(med_log)
            arm_ood_us[a].append(med_us)
            arm_sigma_eta[a].append(sigma_eta)
            arm_winners_cfg[a].append(winners[a])
            w = winners[a]
            multiseed_rows.append({
                "seed": sd,
                "arm": a,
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
                "filter_gran": w["filter_gran"],
                "hash_fn": w["hash_fn"],
            })

        print(
            f"  seed={sd} ({time.perf_counter()-t_s:.1f}s) | "
            + " | ".join(f"{a.replace('mm_nig_ts_', '')}={arm_ood_log[a][-1]:+.4f}({arm_ood_us[a][-1]:.0f}us)" for a in arm_names)
        )

    # Save search-v66.csv & multiseed-v66.csv
    search_csv = os.path.join(out_dir, "search-v66.csv")
    with open(search_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    ms_csv = os.path.join(out_dir, "multiseed-v66.csv")
    with open(ms_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(multiseed_rows[0].keys()))
        w.writeheader()
        w.writerows(multiseed_rows)

    # Pick each arm's median-performing seed winner for full 3-regime benchmark
    rep_winners: Dict[str, Dict[str, int]] = {}
    for a in arm_names:
        order = np.argsort(arm_ood_log[a])
        rep_winners[a] = arm_winners_cfg[a][int(order[len(order) // 2])]

    # 4. Full 3-Regime Interleaved Kernel Benchmark (N=184,320, 2 seeds x 7 repeats = 14 samples/candidate)
    print("\n[4/4] Running Full 3-Regime Interleaved Kernel Benchmark (N=184,320, 14 samples/cand)...")
    bench_seeds = [4101, 4102]
    repeats = 7
    meas_rows: List[Dict[str, Any]] = []

    # 4a. Isolate POSIX CRIU baseline sweep first (avoid L3/TLB contamination of native interleaved runs)
    posix_samples: Dict[int, List[Dict[str, Any]]] = {0: [], 1: [], 2: []}
    for reg in (0, 1, 2):
        for sd in bench_seeds:
            for rep in range(repeats):
                r = k66.run_spec16_bench("posix_pipe_criu", 2, n_ops_ood, reg, sd, ANCHOR_CONFIG_V66)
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
                    "read_hash_mode": r["read_hash_mode_used"],
                    "ipc_ring_mode": r["ipc_ring_mode_used"],
                    "asid_union_enabled_p1": r["asid_union_enabled_p1"],
                    "asid_vec_rhash_p1": r["asid_vec_rhash_p1"],
                    "ipc_malloc_calls": r["ipc_malloc_calls"],
                    "ckpt_malloc_calls": r["ckpt_malloc_calls"],
                    "union_read_fast_hits": r["union_read_fast_hits"],
                })

    # Re-warm native pool after POSIX sweep
    for reg in (0, 1, 2):
        _eval_v66(k66, ANCHOR_CONFIG_V66, reg, n_ops_ood, 4101)

    native_cands: List[Tuple[str, Dict[str, int]]] = [
        ("v66_rh0_ipc0", {**ANCHOR_CONFIG_V66, "read_hash_mode": 0, "ipc_ring_mode": 0}),
        ("v66_rh1_ipc0_v65equiv", {**ANCHOR_CONFIG_V66, "read_hash_mode": 1, "ipc_ring_mode": 0}),
        ("v66_rh2_ipc0", {**ANCHOR_CONFIG_V66, "read_hash_mode": 2, "ipc_ring_mode": 0}),
        ("v66_rh2_ipc1", {**ANCHOR_CONFIG_V66, "read_hash_mode": 2, "ipc_ring_mode": 1}),
        ("win_anchor_cv_v66", rep_winners["mm_nig_ts_anchor_cv_v66"]),
        ("win_raw_v66", rep_winners["mm_nig_ts_raw_v66"]),
        ("win_random_v66", rep_winners["random_v66"]),
        ("win_iso_qr_v65", rep_winners["mm_nig_ts_iso_qr_v65"]),
    ]

    native_samples: Dict[int, Dict[str, List[Dict[str, Any]]]] = {
        reg: {name: [] for name, _ in native_cands} for reg in (0, 1, 2)
    }
    rng_bench = np.random.default_rng(6600)
    for reg in (0, 1, 2):
        for sd in bench_seeds:
            for rep in range(repeats):
                perm = list(rng_bench.permutation(len(native_cands)))
                for idx in perm:
                    cname, ccfg = native_cands[int(idx)]
                    r = _eval_v66(k66, ccfg, reg, n_ops_ood, sd)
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
                        "read_hash_mode": r["read_hash_mode_used"],
                        "ipc_ring_mode": r["ipc_ring_mode_used"],
                        "asid_union_enabled_p1": r["asid_union_enabled_p1"],
                        "asid_vec_rhash_p1": r["asid_vec_rhash_p1"],
                        "ipc_malloc_calls": r["ipc_malloc_calls"],
                        "ckpt_malloc_calls": r["ckpt_malloc_calls"],
                        "union_read_fast_hits": r["union_read_fast_hits"],
                    })

    meas_csv = os.path.join(out_dir, "measurements-v66.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    # Print Full Statistical Summary
    print("\n" + "=" * 80)
    print("SUMMARY: KERNEL ABLATION (H1: read_hash_mode=2 vs 1/0; H2: ipc_ring_mode=1 vs 0)")
    print("=" * 80)
    for reg in (0, 1, 2):
        rname = REGIME_NAMES[reg]
        p_med = float(np.median([x["elapsed_us"] for x in posix_samples[reg]]))
        rh0 = np.array([x["elapsed_us"] for x in native_samples[reg]["v66_rh0_ipc0"]])
        rh1 = np.array([x["elapsed_us"] for x in native_samples[reg]["v66_rh1_ipc0_v65equiv"]])
        rh2 = np.array([x["elapsed_us"] for x in native_samples[reg]["v66_rh2_ipc0"]])
        ipc1 = np.array([x["elapsed_us"] for x in native_samples[reg]["v66_rh2_ipc1"]])

        s_h1_vs_rh1 = paired_wilcoxon_and_bootstrap(rh2, rh1)
        s_h1_vs_rh0 = paired_wilcoxon_and_bootstrap(rh2, rh0)
        s_h2 = paired_wilcoxon_and_bootstrap(ipc1, rh2)
        s_comb = paired_wilcoxon_and_bootstrap(ipc1, rh1)

        s0_ipc = [x["ipc_malloc_calls"] for x in native_samples[reg]["v66_rh2_ipc0"]]
        s1_ipc = [x["ipc_malloc_calls"] for x in native_samples[reg]["v66_rh2_ipc1"]]
        s1_ckpt = [x["ckpt_malloc_calls"] for x in native_samples[reg]["v66_rh2_ipc1"]]
        vrh = native_samples[reg]["v66_rh2_ipc1"][0]["asid_vec_rhash_p1"]
        uon = native_samples[reg]["v66_rh2_ipc1"][0]["asid_union_enabled_p1"]
        print(f"\nRegime {reg} ({rname}):")
        print(f"  POSIX median={p_med:.1f} us | v66_rh2_ipc1 median={np.median(ipc1):.1f} us ({p_med/np.median(ipc1):.2f}x vs POSIX)")
        print(f"  Telemetry: asid_union_p1={uon}/15, asid_vec_rhash_p1={vrh}/15, ipc_malloc: {int(np.median(s0_ipc))} -> {int(np.max(s1_ipc))}, ckpt_malloc={int(np.max(s1_ckpt))}")
        print(
            f"  H1 (rh2_ipc0 vs rh1_ipc0/v65): {s_h1_vs_rh1['med_a']:.1f} vs {s_h1_vs_rh1['med_b']:.1f} us "
            f"| pct={s_h1_vs_rh1['med_pct']:+.2f}% 95%CI[{s_h1_vs_rh1['ci95_pct_lo']:+.2f}%, {s_h1_vs_rh1['ci95_pct_hi']:+.2f}%] "
            f"| wins={int(s_h1_vs_rh1['wins_a'])}/14 | p={s_h1_vs_rh1['wilcoxon_p']:.4g}"
        )
        print(
            f"  H1 (rh2_ipc0 vs rh0_ipc0):     {s_h1_vs_rh0['med_a']:.1f} vs {s_h1_vs_rh0['med_b']:.1f} us "
            f"| pct={s_h1_vs_rh0['med_pct']:+.2f}% 95%CI[{s_h1_vs_rh0['ci95_pct_lo']:+.2f}%, {s_h1_vs_rh0['ci95_pct_hi']:+.2f}%] "
            f"| wins={int(s_h1_vs_rh0['wins_a'])}/14 | p={s_h1_vs_rh0['wilcoxon_p']:.4g}"
        )
        print(
            f"  H2 (rh2_ipc1 vs rh2_ipc0):     {s_h2['med_a']:.1f} vs {s_h2['med_b']:.1f} us "
            f"| pct={s_h2['med_pct']:+.2f}% 95%CI[{s_h2['ci95_pct_lo']:+.2f}%, {s_h2['ci95_pct_hi']:+.2f}%] "
            f"| wins={int(s_h2['wins_a'])}/14 | p={s_h2['wilcoxon_p']:.4g}"
        )
        print(
            f"  Combined (rh2_ipc1 vs v65eq):  {s_comb['med_a']:.1f} vs {s_comb['med_b']:.1f} us "
            f"| pct={s_comb['med_pct']:+.2f}% 95%CI[{s_comb['ci95_pct_lo']:+.2f}%, {s_comb['ci95_pct_hi']:+.2f}%] "
            f"| wins={int(s_comb['wins_a'])}/14 | p={s_comb['wilcoxon_p']:.4g}"
        )

    print("\n" + "=" * 80)
    print("SUMMARY: H3 4-ARM S=10 HELD-OUT OOD BANDIT CAUSAL STUDY (massive_sparse, N=184,320)")
    print("=" * 80)
    for a in arm_names:
        arr_l = np.array(arm_ood_log[a])
        arr_u = np.array(arm_ood_us[a])
        arr_s = np.array(arm_sigma_eta[a])
        print(
            f"  {a:26s} | med_log={np.median(arr_l):+.4f} (IQR={np.percentile(arr_l,75)-np.percentile(arr_l,25):.4f}) "
            f"| med_us={np.median(arr_u):.1f} | med_sigma_eta={np.median(arr_s):.4f}"
        )

    cv_l = np.array(arm_ood_log["mm_nig_ts_anchor_cv_v66"])
    for other in ("mm_nig_ts_raw_v66", "random_v66", "mm_nig_ts_iso_qr_v65"):
        o_l = np.array(arm_ood_log[other])
        diff = cv_l - o_l  # negative = anchor_cv faster
        nz = diff[np.abs(diff) > 1e-12]
        p_val = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 1 else 1.0
        rng = np.random.default_rng(2026)
        b_idx = rng.integers(0, len(diff), size=(10_000, len(diff)))
        b_med = np.median(diff[b_idx], axis=1)
        print(
            f"  anchor_cv vs {other:22s} | med_delta_log={np.median(diff):+.4f} "
            f"({100.0*(math.exp(float(np.median(diff)))-1.0):+.2f}%) "
            f"95%CI[{np.percentile(b_med,2.5):+.4f}, {np.percentile(b_med,97.5):+.4f}] "
            f"| wins={int(np.sum(diff < 0.0))}/10 | p={p_val:.4g}"
        )

    print(f"\nCompleted v6.6 experiment harness in {time.perf_counter() - t0_all:.1f}s.")


if __name__ == "__main__":
    run_v66_experiment()
