"""GPU-Native OS v6.3 (`GNO-FUSE16`) Experiment Harness:
Compact SoA Op Stream (`key_op` + `vals`), Contiguous 4 MiB `root_flat`,
Universal 2-Page AVX-512DQ Recovery + 4-Sample `m4` Sector-Mask Fast-Path,
and QR-Orthonormalized Huber-IRLS Annealed Minimax NIG-TS Bandit (`mm_nig_ts_v63`)
with S = 10 Paired Multi-Seed Statistical Evaluation (Wilcoxon + Bootstrap 95% CI).
"""
import csv
import hashlib
import math
import os
import platform
import subprocess
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import wilcoxon

from experiments.v62.runtime import GnoV62NativeKernel
from experiments.v63.runtime import (
    GnoV63NativeKernel,
    emit_v63_cuda_megakernel,
    eval_fuse16_python_oracle,
)

REGIME_NAMES = {
    1: "massive_sparse_ipc_8ckpt",
    2: "hot_overwrite_ipc_8ckpt",
    0: "mixed_skew_ipc_8ckpt",
}

FIXED_KNOBS = {
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "ipc_ring_bits": 8,
    "rec_m4_mode": 1,
}

# Pruned high-signal search space: drops weak parent_pf_mode (|X| = 1,944 vs 3,888 in v6.2)
SEARCH_DOMAINS = {
    "bucket_way": [8, 16],
    "load_factor_pct": [70, 80, 85],
    "prefetch_dist": [0, 4, 8],
    "probe_step_mode": [0, 2],
    "filter_gran": [1, 2],
    "promote_thresh": [8, 16, 32],
    "skew_mult": [8, 12, 16],
    "hash_fn": [0, 1, 2],
}


def enumerate_space_v63() -> List[Dict[str, int]]:
    out: List[Dict[str, int]] = []
    for bw in SEARCH_DOMAINS["bucket_way"]:
        for lf in SEARCH_DOMAINS["load_factor_pct"]:
            for pf in SEARCH_DOMAINS["prefetch_dist"]:
                for psm in SEARCH_DOMAINS["probe_step_mode"]:
                    for fg in SEARCH_DOMAINS["filter_gran"]:
                        for pt in SEARCH_DOMAINS["promote_thresh"]:
                            for sm in SEARCH_DOMAINS["skew_mult"]:
                                for hf in SEARCH_DOMAINS["hash_fn"]:
                                    c = dict(FIXED_KNOBS)
                                    c.update({
                                        "bucket_way": bw,
                                        "load_factor_pct": lf,
                                        "prefetch_dist": pf,
                                        "probe_step_mode": psm,
                                        "filter_gran": fg,
                                        "promote_thresh": pt,
                                        "skew_mult": sm,
                                        "hash_fn": hf,
                                    })
                                    out.append(c)
    return out


def _raw_ord12(c: Dict[str, int]) -> np.ndarray:
    z_way = -1.0 if c["bucket_way"] == 8 else 1.0
    alpha = c["load_factor_pct"] / 100.0
    z_lf = 1.0 / (1.0 - alpha)
    z_pf = (c["prefetch_dist"] - 4.0) / 4.0
    z_step = float(c["probe_step_mode"] - 1)
    z_fg = float(2 * c["filter_gran"] - 3)
    z_prom = math.log2(c["promote_thresh"] / 16.0)
    z_prom2 = (3.0 * z_prom * z_prom - 2.0) / math.sqrt(2.0)
    z_skew = (c["skew_mult"] - 12.0) / 4.0
    hf = c["hash_fn"]
    if hf == 0:
        zh1, zh2 = -1.0, -1.0 / math.sqrt(3.0)
    elif hf == 1:
        zh1, zh2 = 1.0, -1.0 / math.sqrt(3.0)
    else:
        zh1, zh2 = 0.0, 2.0 / math.sqrt(3.0)
    z_way_lf = z_way * z_lf
    return np.array(
        [1.0, z_way, z_lf, z_pf, z_step, z_fg, z_prom, z_prom2, z_skew, zh1, zh2, z_way_lf],
        dtype=np.float64,
    )


def build_qr_orthonormal_features(space: List[Dict[str, int]]) -> Tuple[np.ndarray, float, float]:
    """Build exact QR-orthonormalized Phi in R^{N x 12} with Phi^T Phi / N = I_d and kappa_2 = 1.0."""
    psi = np.vstack([_raw_ord12(c) for c in space])
    n = psi.shape[0]
    q, _ = np.linalg.qr(psi, mode="reduced")
    if q[0, 0] < 0.0:
        q[:, 0] = -q[:, 0]
    phi = np.ascontiguousarray(math.sqrt(float(n)) * q, dtype=np.float64)
    gram = (phi.T @ phi) / float(n)
    orth_err = float(np.max(np.abs(gram - np.eye(phi.shape[1]))))
    svals = np.linalg.svd(phi, compute_uv=False)
    kappa2 = float(svals[0] / svals[-1])
    return phi, orth_err, kappa2


def encode_onehot_v63(space: List[Dict[str, int]]) -> np.ndarray:
    rows = []
    for c in space:
        feats = [1.0]
        for k, dom in SEARCH_DOMAINS.items():
            v = c[k]
            for dv in dom:
                feats.append(1.0 if v == dv else 0.0)
        rows.append(feats)
    return np.ascontiguousarray(np.array(rows, dtype=np.float64))


class HuberNigModelV63:
    """1-step Huber-IRLS weighted NIG linear model with Cholesky solver."""

    def __init__(self, d: int, lam0: float = 1.0, a0: float = 2.0, b0: float = 0.02,
                 huber_delta: float = 1.345, s_min: float = 0.015):
        self.d = d
        self.lam0 = lam0
        self.a0 = a0
        self.b0 = b0
        self.delta = huber_delta
        self.s_min = s_min
        self.xs: List[np.ndarray] = []
        self.ys: List[float] = []
        self._mu = np.zeros(d, dtype=np.float64)
        self._cho = cho_factor(lam0 * np.eye(d, dtype=np.float64), lower=True)
        self._a = a0
        self._b = b0
        self._dirty = False

    def add(self, x: np.ndarray, y: float) -> None:
        self.xs.append(x)
        self.ys.append(float(y))
        self._dirty = True

    def _fit(self) -> None:
        if not self._dirty or not self.xs:
            return
        X = np.vstack(self.xs)
        y = np.array(self.ys, dtype=np.float64)
        n = len(y)
        # Unweighted ridge pass first (or use previous mu if n > 4)
        if n <= 4:
            lam_mat = self.lam0 * np.eye(self.d, dtype=np.float64) + X.T @ X
            cho = cho_factor(lam_mat, lower=True)
            mu = cho_solve(cho, X.T @ y)
            w = np.ones(n, dtype=np.float64)
        else:
            resid0 = y - X @ self._mu
            mad = float(np.median(np.abs(resid0 - np.median(resid0))))
            scale = max(1.4826 * mad, self.s_min)
            w = np.minimum(1.0, (self.delta * scale) / np.maximum(np.abs(resid0), 1e-12))
            Xw = X * w[:, None]
            lam_mat = self.lam0 * np.eye(self.d, dtype=np.float64) + Xw.T @ X
            cho = cho_factor(lam_mat, lower=True)
            mu = cho_solve(cho, Xw.T @ y)
        self._cho = cho
        self._mu = mu
        self._a = self.a0 + 0.5 * float(np.sum(w))
        wy = w * y
        quad = float(y @ wy) - float((X.T @ wy) @ mu)
        self._b = max(1e-6, self.b0 + 0.5 * max(0.0, quad))
        self._dirty = False

    def sample_beta(self, rng: np.random.Generator, tau: float) -> np.ndarray:
        self._fit()
        sigma2 = self._b / rng.gamma(self._a, 1.0)
        z = rng.standard_normal(self.d)
        L = np.tril(self._cho[0])
        # Solve L^T v = z
        v = np.linalg.solve(L.T, z)
        return self._mu + tau * math.sqrt(sigma2) * v

    def lcb_scores(self, Phi: np.ndarray, gamma: float = 0.5) -> np.ndarray:
        self._fit()
        means = Phi @ self._mu
        L = np.tril(self._cho[0])
        # Solve L V = Phi^T -> ||V||_2^2 per arm
        V = np.linalg.solve(L, Phi.T)
        quad = np.sum(V * V, axis=0)
        var_scale = self._b / max(self._a - 1.0, 0.5)
        return means - gamma * np.sqrt(var_scale * quad)


def _d_optimal_warmstart(Phi: np.ndarray, k_init: int, rng: np.random.Generator, lam0: float = 1.0) -> List[int]:
    n, d = Phi.shape
    chosen = [int(rng.integers(0, n))]
    lam_inv = np.eye(d, dtype=np.float64) / lam0
    for _ in range(1, k_init):
        x_prev = Phi[chosen[-1]]
        # Sherman-Morrison rank-1 update
        lv = lam_inv @ x_prev
        lam_inv -= np.outer(lv, lv) / (1.0 + float(x_prev @ lv))
        # Leverage score for all arms: diag(Phi @ lam_inv @ Phi^T)
        lev = np.einsum("ij,jk,ik->i", Phi, lam_inv, Phi)
        lev[chosen] = -1.0
        chosen.append(int(np.argmax(lev)))
    return chosen


def run_policy_search_v63(
    k63: GnoV63NativeKernel,
    method: str,
    seed: int,
    space: List[Dict[str, int]],
    Phi_qr: np.ndarray,
    Phi_oh: np.ndarray,
    budget: int = 18,
    n_train: int = 46_080,
) -> Tuple[int, List[Dict[str, Any]], float, int]:
    """Run B = 18 policy search on (r0=mixed_skew, r2=hot_overwrite) at N=46,080."""
    offset = 11 if method == "mm_nig_ts_v63" else (23 if method == "mm_nig_ts_onehot_v63" else 37)
    rng = np.random.default_rng(seed * 97 + offset)
    t0 = time.perf_counter()
    trace: List[Dict[str, Any]] = []
    obs_r0: Dict[int, float] = {}
    obs_r2: Dict[int, float] = {}
    rem = budget
    step = 0

    def eval_one(idx: int, reg: int) -> float:
        nonlocal rem, step
        r = k63.run_fuse16_bench(
            mode="v63_fuse16_avx512", workers=2, n_ops=n_train, regime=reg, seed=seed, config=space[idx]
        )
        rem -= 1
        step += 1
        trace.append({
            "seed": seed, "method": method, "step": step, "regime": reg,
            "n_ops": n_train, "cfg_idx": idx,
            "bucket_way": space[idx]["bucket_way"],
            "load_factor_pct": space[idx]["load_factor_pct"],
            "prefetch_dist": space[idx]["prefetch_dist"],
            "probe_step_mode": space[idx]["probe_step_mode"],
            "filter_gran": space[idx]["filter_gran"],
            "promote_thresh": space[idx]["promote_thresh"],
            "skew_mult": space[idx]["skew_mult"],
            "hash_fn": space[idx]["hash_fn"],
            "elapsed_us": round(r["elapsed_us"], 3),
        })
        return float(r["elapsed_us"])

    if method == "random_1x_multi_v63":
        pairs = budget // 2
        idxs = rng.choice(len(space), size=pairs, replace=False)
        for idx in idxs:
            ii = int(idx)
            obs_r0[ii] = eval_one(ii, 0)
            obs_r2[ii] = eval_one(ii, 2)
        base0 = float(np.median(list(obs_r0.values())))
        base2 = float(np.median(list(obs_r2.values())))
        best_idx = max(
            obs_r0.keys(),
            key=lambda i: min(-math.log(obs_r0[i] / base0), -math.log(obs_r2[i] / base2)),
        )
        wall_ms = (time.perf_counter() - t0) * 1e3
        return best_idx, trace, wall_ms, len(obs_r0)

    is_qr = (method == "mm_nig_ts_v63")
    Phi = Phi_qr if is_qr else Phi_oh
    d = Phi.shape[1]
    k_init = 3
    if is_qr:
        init_idxs = _d_optimal_warmstart(Phi, k_init, rng, lam0=1.0)
        m0 = HuberNigModelV63(d, lam0=1.0, a0=2.0, b0=0.02, huber_delta=1.345, s_min=0.015)
        m2 = HuberNigModelV63(d, lam0=1.0, a0=2.0, b0=0.02, huber_delta=1.345, s_min=0.015)
    else:
        init_idxs = [int(i) for i in rng.choice(len(space), size=k_init, replace=False)]
        m0 = HuberNigModelV63(d, lam0=1.0, a0=2.0, b0=0.02, huber_delta=1e6, s_min=0.015)
        m2 = HuberNigModelV63(d, lam0=1.0, a0=2.0, b0=0.02, huber_delta=1e6, s_min=0.015)

    for ii in init_idxs:
        obs_r0[ii] = eval_one(ii, 0)
        obs_r2[ii] = eval_one(ii, 2)

    base0 = float(np.median(list(obs_r0.values())))
    base2 = float(np.median(list(obs_r2.values())))
    for ii in init_idxs:
        m0.add(Phi[ii], -math.log(obs_r0[ii] / base0))
        m2.add(Phi[ii], -math.log(obs_r2[ii] / base2))

    adapt_rounds = rem // 2
    for rd in range(adapt_rounds):
        frac = float(rd) / max(1.0, float(adapt_rounds - 1))
        tau = (0.85 * ((0.25 / 0.85) ** frac)) if is_qr else 1.0
        b0 = m0.sample_beta(rng, tau)
        b2 = m2.sample_beta(rng, tau)
        B_tilde = np.column_stack([b0, b2])  # (d, 2)
        scores = np.min(Phi @ B_tilde, axis=1)
        cand_idx = int(np.argmax(scores))
        lat0 = eval_one(cand_idx, 0)
        lat2 = eval_one(cand_idx, 2)
        obs_r0[cand_idx] = lat0
        obs_r2[cand_idx] = lat2
        m0.add(Phi[cand_idx], -math.log(lat0 / base0))
        m2.add(Phi[cand_idx], -math.log(lat2 / base2))

    # Final recommendation: conservative posterior-LCB minimax (gamma=0.5) for v63, posterior mean for onehot
    gamma = 0.5 if is_qr else 0.0
    lcb0 = m0.lcb_scores(Phi, gamma=gamma)
    lcb2 = m2.lcb_scores(Phi, gamma=gamma)
    best_idx = int(np.argmax(np.minimum(lcb0, lcb2)))
    wall_ms = (time.perf_counter() - t0) * 1e3
    return best_idx, trace, wall_ms, len(obs_r0)


def paired_bootstrap_ci(diffs: np.ndarray, n_boot: int = 10_000, seed: int = 20260603) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(diffs[idx], axis=1)
    return float(np.median(diffs)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    cuda_path = emit_v63_cuda_megakernel(os.path.join(out_dir, "gno_v63_fuse16_megakernel.cu"))
    k62 = GnoV62NativeKernel()
    k63 = GnoV63NativeKernel()

    print("=== GPU-Native OS v6.3 (GNO-FUSE16) Experiment Harness ===")
    print(f"Host: {platform.platform()} | physical_gpu_ready = false")
    print(f"Emitted CUDA spec: {cuda_path}")

    # 1. Pure-Python Scalar Oracle Verification (0/6 mismatches required)
    oracle_mismatches = 0
    for reg in (1, 2, 0):
        for seed in (4001, 4002):
            ref = eval_fuse16_python_oracle(n_ops=960, regime=reg, seed=seed)
            for m4_mode in (0, 1):
                got = k63.run_fuse16_bench(
                    mode="v63_fuse16_avx512", workers=2, n_ops=960, regime=reg, seed=seed,
                    config={"bucket_way": 16, "prefetch_dist": 4, "rec_m4_mode": m4_mode},
                )
                for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "fault_cnt", "cap_fault_cnt"):
                    if int(got[key]) != int(ref[key]):
                        oracle_mismatches += 1
                        print(f"[ORACLE MISMATCH] reg={reg} seed={seed} m4={m4_mode} {key}: got={got[key]} ref={ref[key]}")
    print(f"Pure-Python Oracle Check (3 regimes x 2 seeds x m4={{0,1}}): {oracle_mismatches} mismatches")
    assert oracle_mismatches == 0, "Oracle mismatch detected!"

    # 2. Build QR-Orthonormalized Feature Matrix & Verify Spectral Properties
    space = enumerate_space_v63()
    Phi_qr, orth_err, kappa2 = build_qr_orthonormal_features(space)
    Phi_oh = encode_onehot_v63(space)
    print(f"Search Space |X| = {len(space)}, d_qr = {Phi_qr.shape[1]}, d_oh = {Phi_oh.shape[1]}, "
          f"orth_err = {orth_err:.2e}, kappa_2 = {kappa2:.6f}")

    # 3. Rigorous S = 10 Multi-Seed Paired Bandit Evaluation (seeds 4001..4010)
    seeds_10 = list(range(4001, 4011))
    methods = ["mm_nig_ts_v63", "mm_nig_ts_onehot_v63", "random_1x_multi_v63"]
    all_trace: List[Dict[str, Any]] = []
    rec_by_method_seed: Dict[Tuple[str, int], int] = {}
    wall_by_method: Dict[str, List[float]] = {m: [] for m in methods}
    dist_by_method: Dict[str, List[int]] = {m: [] for m in methods}

    for s_idx, s in enumerate(seeds_10):
        # Balanced cyclic permutation per seed to cancel thermal drift
        order = methods[s_idx % 3:] + methods[:s_idx % 3]
        for m in order:
            best_idx, tr, w_ms, n_dist = run_policy_search_v63(
                k63, m, s, space, Phi_qr, Phi_oh, budget=18, n_train=46_080
            )
            rec_by_method_seed[(m, s)] = best_idx
            wall_by_method[m].append(w_ms)
            dist_by_method[m].append(n_dist)
            all_trace.extend(tr)

    # Phase 2: High-precision held-out OOD massive_sparse evaluation (R_eval = 9 repeats)
    unique_cfgs = sorted(set(rec_by_method_seed.values()))
    ood_eval_lats: Dict[int, List[float]] = {idx: [] for idx in unique_cfgs}
    rng_eval = np.random.default_rng(20260603)
    for rep in range(9):
        perm = list(rng_eval.permutation(unique_cfgs))
        for idx in perm:
            r = k63.run_fuse16_bench(
                mode="v63_fuse16_avx512", workers=2, n_ops=184_320, regime=1,
                seed=4001 + (rep % 2), config=space[int(idx)],
            )
            ood_eval_lats[int(idx)].append(float(r["elapsed_us"]))
    ood_med = {idx: float(np.median(vals)) for idx, vals in ood_eval_lats.items()}

    multiseed_rows: List[Dict[str, Any]] = []
    ood_vec: Dict[str, np.ndarray] = {}
    for m in methods:
        arr = np.array([ood_med[rec_by_method_seed[(m, s)]] for s in seeds_10], dtype=np.float64)
        ood_vec[m] = arr
        for si, s in enumerate(seeds_10):
            idx = rec_by_method_seed[(m, s)]
            multiseed_rows.append({
                "seed": s, "method": m, "cfg_idx": idx,
                "ood_sparse_p50_us": round(float(arr[si]), 3),
                "wall_ms": round(wall_by_method[m][si], 2),
                "distinct_arms": dist_by_method[m][si],
                "bucket_way": space[idx]["bucket_way"],
                "load_factor_pct": space[idx]["load_factor_pct"],
                "prefetch_dist": space[idx]["prefetch_dist"],
                "probe_step_mode": space[idx]["probe_step_mode"],
                "filter_gran": space[idx]["filter_gran"],
                "promote_thresh": space[idx]["promote_thresh"],
            })

    print("\n=== S = 10 Multi-Seed Paired OOD Evaluation (massive_sparse, N=184,320, R_eval=9) ===")
    for m in methods:
        arr = ood_vec[m]
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        print(f"  {m:24s} | med={q50:7.2f} us | IQR={q75-q25:6.2f} us | "
              f"avg_wall={np.mean(wall_by_method[m]):5.1f} ms | avg_dist={np.mean(dist_by_method[m]):4.1f}")

    for base_m in ("mm_nig_ts_onehot_v63", "random_1x_multi_v63"):
        d_vec = ood_vec["mm_nig_ts_v63"] - ood_vec[base_m]
        win_rate = float(np.mean((d_vec < 0.0).astype(float) + 0.5 * (d_vec == 0.0).astype(float)))
        if np.all(d_vec == 0.0):
            w_stat, p_val = 0.0, 1.0
        else:
            w_res = wilcoxon(d_vec, alternative="less", zero_method="wilcox", method="exact")
            w_stat, p_val = float(w_res.statistic), float(w_res.pvalue)
        d_med, ci_lo, ci_hi = paired_bootstrap_ci(d_vec)
        print(f"  v63 vs {base_m:22s} | delta_med={d_med:+7.2f} us | 95% CI=[{ci_lo:+7.2f}, {ci_hi:+7.2f}] | "
              f"win={win_rate:.2f} | Wilcoxon W={w_stat:.1f}, p={p_val:.4f}")

    # Pick representative median-seed winning config for each search method for full 3-regime table
    search_cfgs = {}
    for m in methods:
        med_val = float(np.median(ood_vec[m]))
        best_s_i = int(np.argmin(np.abs(ood_vec[m] - med_val)))
        search_cfgs[m] = space[rec_by_method_seed[(m, seeds_10[best_s_i])]]

    # 4. Full 3-Regime Interleaved Benchmark (N = 184,320, E = 8, seeds 4001/4002, 7 repeats = 14 samples)
    candidates: List[Tuple[str, str, Dict[str, int]]] = [
        ("posix_pipe_criu", "posix", {}),
        ("v62_w16_vec_pf4_ppf0_lf80", "v62", {
            "bucket_way": 16, "prefetch_dist": 4, "parent_pf_mode": 0, "load_factor_pct": 80,
            "probe_step_mode": 0, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
        }),
        ("v63_w16_soa_m4off_pf4_lf80", "v63", {
            **FIXED_KNOBS, "bucket_way": 16, "prefetch_dist": 4, "rec_m4_mode": 0, "load_factor_pct": 80,
            "probe_step_mode": 0, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
        }),
        ("v63_w16_fuse_m4on_pf4_lf80", "v63", {
            **FIXED_KNOBS, "bucket_way": 16, "prefetch_dist": 4, "rec_m4_mode": 1, "load_factor_pct": 80,
            "probe_step_mode": 0, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
        }),
        ("v63_w16_fuse_m4on_pf0_lf80", "v63", {
            **FIXED_KNOBS, "bucket_way": 16, "prefetch_dist": 0, "rec_m4_mode": 1, "load_factor_pct": 80,
            "probe_step_mode": 0, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
        }),
        ("v63_w16_fuse_m4on_pf4_lf85", "v63", {
            **FIXED_KNOBS, "bucket_way": 16, "prefetch_dist": 4, "rec_m4_mode": 1, "load_factor_pct": 85,
            "probe_step_mode": 0, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
        }),
        ("search_mm_nig_ts_v63", "v63", search_cfgs["mm_nig_ts_v63"]),
        ("search_mm_nig_ts_onehot_v63", "v63", search_cfgs["mm_nig_ts_onehot_v63"]),
        ("search_random_1x_multi_v63", "v63", search_cfgs["random_1x_multi_v63"]),
    ]

    # Warmup slabs & arenas
    for reg in (1, 2, 0):
        k63.run_fuse16_bench(mode="v63_fuse16_avx512", workers=2, n_ops=184_320, regime=reg, seed=4001)
        k62.run_vec16_bench(mode="v62_vec16_avx512", workers=2, n_ops=184_320, regime=reg, seed=4001)

    meas_rows: List[Dict[str, Any]] = []
    cross_mismatches = 0
    steady_mallocs = 0

    for reg in (1, 2, 0):
        print(f"\n=== Regime {reg}: {REGIME_NAMES[reg]} (N = 184,320, E = 8, 14 samples/cand) ===")
        ref_xors: Dict[int, Tuple[int, int, int]] = {}
        by_cand: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _, _ in candidates}

        for seed in (4001, 4002):
            for rep in range(7):
                for name, kind, cfg in candidates:
                    if kind == "posix":
                        r = k63.run_fuse16_bench(mode="posix_pipe_criu", workers=1, n_ops=184_320, regime=reg, seed=seed)
                    elif kind == "v62":
                        r = k62.run_vec16_bench(mode="v62_vec16_avx512", workers=2, n_ops=184_320, regime=reg, seed=seed, config=cfg)
                    else:
                        r = k63.run_fuse16_bench(mode="v63_fuse16_avx512", workers=2, n_ops=184_320, regime=reg, seed=seed, config=cfg)
                        steady_mallocs += int(r["ckpt_malloc_calls"])
                    xors = (int(r["read_xor_64"]), int(r["ipc_xor_64"]), int(r["recovered_xor_64"]))
                    if seed not in ref_xors:
                        ref_xors[seed] = xors
                    elif xors != ref_xors[seed]:
                        cross_mismatches += 1
                    by_cand[name].append(r)
                    meas_rows.append({
                        "regime": reg, "regime_name": REGIME_NAMES[reg], "seed": seed, "rep": rep,
                        "candidate": name, "elapsed_us": round(r["elapsed_us"], 3),
                        "exec_us": round(r["exec_us"], 3), "ipc_us": round(r["ipc_us"], 3),
                        "ckpt_us": round(r["ckpt_us"], 3), "recover_us": round(r["recover_us"], 3),
                        "rec_fast_pairs": int(r.get("rec_fast_pairs", 0)),
                        "rec_m4_fast_pages": int(r.get("rec_m4_fast_pages", 0)),
                        "ckpt_malloc_calls": int(r.get("ckpt_malloc_calls", 0)),
                        "bucket_overflows": int(r.get("bucket_overflows", 0)),
                        "read_xor_64": f"{xors[0]:016x}", "ipc_xor_64": f"{xors[1]:016x}", "recovered_xor_64": f"{xors[2]:016x}",
                    })

        p50_posix = float(np.median([x["elapsed_us"] for x in by_cand["posix_pipe_criu"]]))
        p50_v62 = float(np.median([x["elapsed_us"] for x in by_cand["v62_w16_vec_pf4_ppf0_lf80"]]))
        for name, _, _ in candidates:
            rs = by_cand[name]
            el = [x["elapsed_us"] for x in rs]
            p50 = float(np.median(el))
            p95 = float(np.percentile(el, 95))
            ex = float(np.median([x["exec_us"] for x in rs]))
            ip = float(np.median([x["ipc_us"] for x in rs]))
            ck = float(np.median([x["ckpt_us"] for x in rs]))
            rc = float(np.median([x["recover_us"] for x in rs]))
            fp = int(np.median([x.get("rec_m4_fast_pages", 0) for x in rs]))
            cov = 100.0 * fp / (15.0 * 1024.0)
            print(f"  {name:28s} | P50={p50:9.2f} | P95={p95:9.2f} | vs_POSIX={p50_posix/p50:5.2f}x | "
                  f"vs_v62={p50_v62/p50:4.2f}x | ex={ex:6.1f} ipc={ip:5.1f} ck={ck:5.1f} rec={rc:6.1f} | m4_cov={cov:5.1f}%")

    print(f"\nCross-kernel mismatches: {cross_mismatches} / {len(meas_rows)} | Steady-state ckpt_malloc_calls: {steady_mallocs}")
    assert cross_mismatches == 0, "Cross-kernel mismatch detected!"

    # Save CSV artifacts
    def _write_csv(path: str, rows: List[Dict[str, Any]]) -> str:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]

    h_meas = _write_csv(os.path.join(out_dir, "measurements-v63.csv"), meas_rows)
    h_srch = _write_csv(os.path.join(out_dir, "search-v63.csv"), all_trace)
    h_ms   = _write_csv(os.path.join(out_dir, "multiseed-v63.csv"), multiseed_rows)
    with open(cuda_path, "rb") as f:
        h_cuda = hashlib.sha256(f.read()).hexdigest()[:12]
    print(f"SHA-256 prefixes: measurements={h_meas} ({len(meas_rows)} rows), "
          f"search={h_srch} ({len(all_trace)} rows), multiseed={h_ms} ({len(multiseed_rows)} rows), cuda={h_cuda}")


if __name__ == "__main__":
    main()
