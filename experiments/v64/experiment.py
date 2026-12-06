"""GPU-Native OS v6.4 (`GNO-ADAPT16`) Experiment Harness:
- H1: Per-ASID Runtime Adaptive Prefetch Gating (`adapt_pf_mode=2`) eliminating the v6.3 static `prefetch_dist` minimax conflict.
- H2: 12B/rec SoA Checkpoint Slab (25% smaller) + 100%-Vectorized Dirty-Sector IPC + Buffered 8-Wide AVX-512DQ `m4`-Fallback Recovery.
- H3: Pruned (|X|=648, d_qr=11) Stratified-Balanced QR Asymmetric Huber-IRLS Minimax TS (`mm_nig_ts_v64`) on S=10 paired seeds.

NOTE: CPU-emulated timings only (`physical_gpu_ready = false` in this sandbox).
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

from experiments.v63.runtime import GnoV63NativeKernel
from experiments.v64.runtime import (
    GnoV64NativeKernel,
    emit_v64_cuda_megakernel,
    eval_adapt16_python_oracle,
)

REGIME_NAMES = {
    0: "mixed_skew_ipc_8ckpt",
    1: "massive_sparse_ipc_8ckpt",
    2: "hot_overwrite_ipc_8ckpt",
}

FIXED_KNOBS_V64: Dict[str, int] = {
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "ipc_ring_bits": 8,
    "rec_m4_mode": 1,
    "adapt_pf_mode": 2,
}

SEARCH_DOMAINS_V64: Dict[str, List[int]] = {
    "bucket_way": [8, 16],
    "load_factor_pct": [70, 80, 85],
    "probe_step_mode": [0, 2],
    "filter_gran": [1, 2],
    "promote_thresh": [8, 16, 32],
    "skew_mult": [8, 12, 16],
    "hash_fn": [0, 1, 2],
}


def enumerate_configs_v64() -> List[Dict[str, int]]:
    keys = list(SEARCH_DOMAINS_V64.keys())
    cfgs: List[Dict[str, int]] = []
    for vals in itertools.product(*(SEARCH_DOMAINS_V64[k] for k in keys)):
        c = dict(FIXED_KNOBS_V64)
        for k, v in zip(keys, vals):
            c[k] = v
        cfgs.append(c)
    return cfgs


def build_feature_matrices_v64(cfgs: List[Dict[str, int]]) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    n = len(cfgs)
    # Raw 11D design matrix: [1, z_way, z_lf, z_way*z_lf, z_step, z_fg, z_prom, z_prom2, z_skew, zh1, zh2]
    psi = np.zeros((n, 11), dtype=np.float64)
    oh_cols: List[np.ndarray] = [np.ones((n, 1), dtype=np.float64)]

    for i, c in enumerate(cfgs):
        z_way = 1.0 if c["bucket_way"] == 16 else -1.0
        alpha = float(c["load_factor_pct"]) / 100.0
        z_lf = 1.0 / (1.0 - alpha)
        z_way_lf = z_way * z_lf
        z_step = float(c["probe_step_mode"] - 1)  # -1 or +1
        z_fg = float(2 * c["filter_gran"] - 3)    # -1 or +1
        z_prom = math.log2(float(c["promote_thresh"]) / 16.0)
        z_prom2 = (3.0 * z_prom * z_prom - 2.0) / math.sqrt(2.0)
        z_skew = (float(c["skew_mult"]) - 12.0) / 4.0
        h = c["hash_fn"]
        zh1 = -1.0 if h == 0 else (1.0 if h == 1 else 0.0)
        zh2 = (-1.0 / math.sqrt(3.0)) if h in (0, 1) else (2.0 / math.sqrt(3.0))
        psi[i] = [1.0, z_way, z_lf, z_way_lf, z_step, z_fg, z_prom, z_prom2, z_skew, zh1, zh2]

    q, _ = np.linalg.qr(psi, mode="reduced")
    if q[0, 0] < 0.0:
        q[:, 0] = -q[:, 0]
    phi_qr = math.sqrt(float(n)) * q

    gram = (phi_qr.T @ phi_qr) / float(n)
    orth_err = float(np.max(np.abs(gram - np.eye(phi_qr.shape[1]))))
    svals = np.linalg.svd(phi_qr, compute_uv=False)
    kappa2 = float(svals[0] / svals[-1])

    for k, dom in SEARCH_DOMAINS_V64.items():
        mat = np.zeros((n, len(dom)), dtype=np.float64)
        for j, v in enumerate(dom):
            for i, c in enumerate(cfgs):
                if c[k] == v:
                    mat[i, j] = 1.0
        oh_cols.append(mat)
    phi_oh = np.hstack(oh_cols)

    meta = {
        "n_configs": float(n),
        "d_qr": float(phi_qr.shape[1]),
        "d_oh": float(phi_oh.shape[1]),
        "orth_err": orth_err,
        "kappa2": kappa2,
    }
    return phi_qr, phi_oh, meta


class AsymmetricHuberNigModelV64:
    """Anisotropic NIG Bayesian linear model with running-median re-centering & fresh-anchor 2-step asymmetric Huber-IRLS."""

    def __init__(
        self,
        d: int,
        prior_diag: np.ndarray,
        a0: float = 2.5,
        b0: float = 0.015,
        delta_neg: float = 1.345,
        delta_pos: float = 2.50,
    ):
        self.d = d
        self.prior_diag = prior_diag.astype(np.float64).copy()
        self.a0 = a0
        self.b0 = b0
        self.delta_neg = delta_neg
        self.delta_pos = delta_pos
        self.xs: List[np.ndarray] = []
        self.raw_lat: List[float] = []
        self._mu = np.zeros(d, dtype=np.float64)
        self._L = np.diag(np.sqrt(self.prior_diag))
        self._a = a0
        self._b = b0

    def observe(self, phi: np.ndarray, lat_us: float) -> None:
        self.xs.append(phi)
        self.raw_lat.append(max(float(lat_us), 1e-3))
        self._fit()

    def _fit(self) -> None:
        t = len(self.raw_lat)
        X = np.vstack(self.xs)
        med = float(np.median(self.raw_lat))
        y = -np.log(np.asarray(self.raw_lat, dtype=np.float64) / med)
        lam0 = np.diag(self.prior_diag)

        # Fresh anchor unweighted anisotropic ridge
        A0 = lam0 + X.T @ X
        L = np.linalg.cholesky(A0)
        b_rhs = X.T @ y
        mu = np.linalg.solve(L.T, np.linalg.solve(L, b_rhs))
        w = np.ones(t, dtype=np.float64)

        if t >= 4:
            for _ in range(2):
                e = y - X @ mu
                mad = float(np.median(np.abs(e - np.median(e))))
                scale = max(1.4826 * mad, 0.015)
                w = np.ones(t, dtype=np.float64)
                for i in range(t):
                    ae = abs(float(e[i]))
                    if ae > 1e-12:
                        thr = (self.delta_neg if e[i] < 0.0 else self.delta_pos) * scale
                        if ae > thr:
                            w[i] = thr / ae
                WX = X * w[:, None]
                Aw = lam0 + X.T @ WX
                L = np.linalg.cholesky(Aw)
                b_rhs = WX.T @ y
                mu = np.linalg.solve(L.T, np.linalg.solve(L, b_rhs))

        self._L = L
        self._mu = mu
        self._a = self.a0 + 0.5 * float(np.sum(w))
        quad_y = float(np.sum(w * y * y))
        quad_fit = float(b_rhs @ mu)
        self._b = max(1e-6, self.b0 + 0.5 * max(0.0, quad_y - quad_fit))

    def sample_beta(self, rng: np.random.Generator, tau: float) -> np.ndarray:
        # sigma^2 ~ Inv-Gamma(a, b) => 1 / Gamma(a, 1/b)
        g = float(rng.gamma(self._a, 1.0 / self._b))
        sigma2 = 1.0 / max(g, 1e-12)
        z = rng.standard_normal(self.d)
        step = np.linalg.solve(self._L.T, z)
        return self._mu + (tau * math.sqrt(sigma2)) * step

    def lcb_all(self, Phi: np.ndarray, gamma: float) -> np.ndarray:
        mean = Phi @ self._mu
        # Solve L V = Phi^T => diag(Phi Lambda^-1 Phi^T) = sum(V^2, axis=0)
        V = np.linalg.solve(self._L, Phi.T)
        lev = np.sum(V * V, axis=0)
        s2 = self._b / max(self._a - 1.0, 0.5)
        return mean - gamma * np.sqrt(s2 * lev)


def _stratified_d_opt_warmstart_v64(
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    prior_diag: np.ndarray,
    rng: np.random.Generator,
    k_init: int = 4,
) -> List[int]:
    """Stratified balanced D-optimal warm-start: exact 2 bw=8 + 2 bw=16 arms."""
    s8 = [i for i, c in enumerate(cfgs) if c["bucket_way"] == 8]
    s16 = [i for i, c in enumerate(cfgs) if c["bucket_way"] == 16]
    start_s16 = bool(rng.integers(0, 2))
    strata_order = [s16, s8, s16, s8] if start_s16 else [s8, s16, s8, s16]
    strata_order = strata_order[:k_init]

    first_pool = [i for i in strata_order[0] if cfgs[i]["load_factor_pct"] in (70, 85)]
    first = int(first_pool[int(rng.integers(0, len(first_pool)))])
    chosen = [first]

    A_inv = np.diag(1.0 / prior_diag)
    v0 = Phi[first]
    Av0 = A_inv @ v0
    A_inv = A_inv - np.outer(Av0, Av0) / (1.0 + float(v0 @ Av0))

    for stratum in strata_order[1:]:
        sub_idx = [i for i in stratum if i not in chosen]
        P_sub = Phi[sub_idx]
        # leverage_i = p_i^T A_inv p_i
        lev = np.einsum("ij,jk,ik->i", P_sub, A_inv, P_sub)
        best_pos = int(np.argmax(lev))
        pick = sub_idx[best_pos]
        chosen.append(pick)
        vp = Phi[pick]
        Avp = A_inv @ vp
        A_inv = A_inv - np.outer(Avp, Avp) / (1.0 + float(vp @ Avp))
    return chosen


def run_bandit_search_v64(
    kernel: GnoV64NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    method: str,
    seed: int,
    workers: int = 2,
    n_train: int = 46_080,
    budget: int = 18,
) -> Tuple[int, float, int, List[Dict[str, Any]]]:
    offsets = {"mm_nig_ts_v64": 11, "mm_nig_ts_onehot_v64": 23, "random_1x_multi_v64": 37}
    rng = np.random.default_rng(seed * 97 + offsets[method])
    n_pairs = budget // 2
    d = Phi.shape[1]

    t0 = time.perf_counter()
    trace: List[Dict[str, Any]] = []
    evaluated: List[int] = []
    step = 0

    if method == "random_1x_multi_v64":
        picks = rng.choice(len(cfgs), size=n_pairs, replace=False).tolist()
        lat0_list: List[float] = []
        lat2_list: List[float] = []
        for idx in picks:
            c = cfgs[idx]
            r0 = kernel.run_adapt16_bench("v64_adapt16_avx512", workers, n_train, 0, seed, c)
            step += 1
            trace.append(_trace_row(seed, method, step, 0, n_train, idx, c, r0["elapsed_us"]))
            r2 = kernel.run_adapt16_bench("v64_adapt16_avx512", workers, n_train, 2, seed, c)
            step += 1
            trace.append(_trace_row(seed, method, step, 2, n_train, idx, c, r2["elapsed_us"]))
            evaluated.append(idx)
            lat0_list.append(r0["elapsed_us"])
            lat2_list.append(r2["elapsed_us"])
        med0 = float(np.median(lat0_list))
        med2 = float(np.median(lat2_list))
        best_score = -1e18
        best_idx = evaluated[0]
        for idx, l0, l2 in zip(evaluated, lat0_list, lat2_list):
            sc = min(-math.log(max(l0, 1e-3) / med0), -math.log(max(l2, 1e-3) / med2))
            if sc > best_score:
                best_score = sc
                best_idx = idx
        wall_ms = (time.perf_counter() - t0) * 1000.0
        return best_idx, wall_ms, len(set(evaluated)), trace

    if method == "mm_nig_ts_v64":
        prior_diag = np.array([0.25, 0.75, 0.75, 0.75] + [2.50] * (d - 4), dtype=np.float64)
        init_picks = _stratified_d_opt_warmstart_v64(cfgs, Phi, prior_diag, rng, k_init=4)
        m0 = AsymmetricHuberNigModelV64(d, prior_diag, a0=2.5, b0=0.015, delta_neg=1.345, delta_pos=2.50)
        m2 = AsymmetricHuberNigModelV64(d, prior_diag, a0=2.5, b0=0.015, delta_neg=1.345, delta_pos=2.50)
        gamma_lcb = 0.35
    else:
        prior_diag = np.ones(d, dtype=np.float64)
        init_picks = rng.choice(len(cfgs), size=4, replace=False).tolist()
        m0 = AsymmetricHuberNigModelV64(d, prior_diag, a0=2.5, b0=0.015, delta_neg=1.345, delta_pos=2.50)
        m2 = AsymmetricHuberNigModelV64(d, prior_diag, a0=2.5, b0=0.015, delta_neg=1.345, delta_pos=2.50)
        gamma_lcb = 0.35

    for idx in init_picks:
        c = cfgs[idx]
        r0 = kernel.run_adapt16_bench("v64_adapt16_avx512", workers, n_train, 0, seed, c)
        step += 1
        trace.append(_trace_row(seed, method, step, 0, n_train, idx, c, r0["elapsed_us"]))
        r2 = kernel.run_adapt16_bench("v64_adapt16_avx512", workers, n_train, 2, seed, c)
        step += 1
        trace.append(_trace_row(seed, method, step, 2, n_train, idx, c, r2["elapsed_us"]))
        m0.observe(Phi[idx], r0["elapsed_us"])
        m2.observe(Phi[idx], r2["elapsed_us"])
        evaluated.append(idx)

    n_adapt = n_pairs - len(init_picks)
    for rd in range(n_adapt):
        tau = 0.70 * ((0.20 / 0.70) ** (float(rd) / max(float(n_adapt - 1), 1.0)))
        b0_s = m0.sample_beta(rng, tau)
        b2_s = m2.sample_beta(rng, tau)
        scores = np.minimum(Phi @ b0_s, Phi @ b2_s)
        for prev in evaluated:
            scores[prev] = -1e18
        idx = int(np.argmax(scores))
        c = cfgs[idx]
        r0 = kernel.run_adapt16_bench("v64_adapt16_avx512", workers, n_train, 0, seed, c)
        step += 1
        trace.append(_trace_row(seed, method, step, 0, n_train, idx, c, r0["elapsed_us"]))
        r2 = kernel.run_adapt16_bench("v64_adapt16_avx512", workers, n_train, 2, seed, c)
        step += 1
        trace.append(_trace_row(seed, method, step, 2, n_train, idx, c, r2["elapsed_us"]))
        m0.observe(Phi[idx], r0["elapsed_us"])
        m2.observe(Phi[idx], r2["elapsed_us"])
        evaluated.append(idx)

    final_scores = np.minimum(m0.lcb_all(Phi, gamma_lcb), m2.lcb_all(Phi, gamma_lcb))
    best_idx = int(np.argmax(final_scores))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return best_idx, wall_ms, len(set(evaluated)), trace


def _trace_row(
    seed: int, method: str, step: int, regime: int, n_ops: int, idx: int, c: Dict[str, int], elapsed_us: float
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "method": method,
        "step": step,
        "regime": regime,
        "n_ops": n_ops,
        "cfg_idx": idx,
        "bucket_way": c["bucket_way"],
        "load_factor_pct": c["load_factor_pct"],
        "probe_step_mode": c["probe_step_mode"],
        "filter_gran": c["filter_gran"],
        "promote_thresh": c["promote_thresh"],
        "skew_mult": c["skew_mult"],
        "hash_fn": c["hash_fn"],
        "elapsed_us": round(float(elapsed_us), 3),
    }


def paired_bootstrap_ci(d: np.ndarray, n_resamples: int = 10_000, seed: int = 20260604) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(d)
    idx = rng.integers(0, n, size=(n_resamples, n))
    meds = np.median(d[idx], axis=1)
    return float(np.median(d)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def sha256_prefix(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:12]


def run_v64_experiment() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    cu_path = emit_v64_cuda_megakernel(os.path.join(out_dir, "gno_v64_adapt16_megakernel.cu"))

    k64 = GnoV64NativeKernel()
    k63 = GnoV63NativeKernel()
    workers = 2

    print(f"=== GPU-Native OS v6.4 (GNO-ADAPT16) Experiment ({platform.platform()}, physical_gpu_ready=false) ===")

    # 1. Pure-Python scalar oracle verification (3 regimes x 2 seeds x adapt_pf_mode in {0, 1, 2})
    oracle_mismatches = 0
    for reg in (0, 1, 2):
        for seed in (4001, 4002):
            orc = eval_adapt16_python_oracle(n_ops=4096, regime=reg, seed=seed)
            for pf_mode in (0, 1, 2):
                cfg = dict(FIXED_KNOBS_V64, bucket_way=16, load_factor_pct=80, adapt_pf_mode=pf_mode)
                r = k64.run_adapt16_bench("v64_adapt16_avx512", workers, 4096, reg, seed, cfg)
                ok = (
                    r["read_xor_64"] == orc["read_xor_64"]
                    and r["ipc_xor_64"] == orc["ipc_xor_64"]
                    and r["recovered_xor_64"] == orc["recovered_xor_64"]
                    and r["fault_cnt"] == orc["fault_cnt"]
                    and r["cap_fault_cnt"] == orc["cap_fault_cnt"]
                )
                if not ok:
                    oracle_mismatches += 1
                    print(f"[ORACLE MISMATCH] reg={reg} seed={seed} pf_mode={pf_mode}")
    print(f"[Oracle] 18 checks (3 regimes x 2 seeds x adapt_pf_mode={{0,1,2}}): mismatches = {oracle_mismatches}")
    assert oracle_mismatches == 0, "Oracle verification failed!"

    # Warmup pool slabs so steady-state ckpt_malloc_calls == 0
    for reg in (0, 1, 2):
        k64.run_adapt16_bench("v64_adapt16_avx512", workers, 184_320, reg, 4001, dict(FIXED_KNOBS_V64, bucket_way=16, load_factor_pct=85))
        k63.run_fuse16_bench("v63_fuse16_avx512", workers, 184_320, reg, 4001, {"bucket_way": 16, "load_factor_pct": 85, "prefetch_dist": 4, "rec_m4_mode": 1})

    # 2. Build search space & QR feature matrices
    cfgs = enumerate_configs_v64()
    phi_qr, phi_oh, feat_meta = build_feature_matrices_v64(cfgs)
    print(
        f"[Features] |X|={int(feat_meta['n_configs'])}, d_qr={int(feat_meta['d_qr'])}, "
        f"d_oh={int(feat_meta['d_oh'])}, orth_err={feat_meta['orth_err']:.2e}, kappa2={feat_meta['kappa2']:.6f}"
    )

    # 3. S=10 Paired Multi-Seed Bandit Evaluation (seeds 4001..4010, cyclic order)
    seeds_10 = list(range(4001, 4011))
    methods = ["mm_nig_ts_v64", "mm_nig_ts_onehot_v64", "random_1x_multi_v64"]
    search_rows: List[Dict[str, Any]] = []
    rec_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    unique_cfgs: set = set()

    for i, seed in enumerate(seeds_10):
        order = methods[i % 3:] + methods[:i % 3]
        for m in order:
            Phi = phi_qr if m == "mm_nig_ts_v64" else phi_oh
            best_idx, wall_ms, dist, trace = run_bandit_search_v64(
                k64, cfgs, Phi, m, seed, workers=workers, n_train=46_080, budget=18
            )
            search_rows.extend(trace)
            rec_map[(m, seed)] = {"cfg_idx": best_idx, "wall_ms": wall_ms, "distinct": dist}
            unique_cfgs.add(best_idx)

    # Held-out OOD evaluation of deduplicated recommendations (R_eval = 9 randomized interleaved permutations)
    unique_list = sorted(unique_cfgs)
    ood_samples: Dict[int, List[float]] = {u: [] for u in unique_list}
    perm_rng = np.random.default_rng(20260604)
    for rep in range(9):
        perm = perm_rng.permutation(unique_list).tolist()
        wseed = 4001 + (rep % 2)
        for u in perm:
            r = k64.run_adapt16_bench("v64_adapt16_avx512", workers, 184_320, 1, wseed, cfgs[u])
            ood_samples[u].append(r["elapsed_us"])
    ood_med = {u: float(np.median(v)) for u, v in ood_samples.items()}

    multiseed_rows: List[Dict[str, Any]] = []
    for m in methods:
        for seed in seeds_10:
            info = rec_map[(m, seed)]
            u = info["cfg_idx"]
            c = cfgs[u]
            multiseed_rows.append({
                "seed": seed,
                "method": m,
                "cfg_idx": u,
                "bucket_way": c["bucket_way"],
                "load_factor_pct": c["load_factor_pct"],
                "probe_step_mode": c["probe_step_mode"],
                "filter_gran": c["filter_gran"],
                "promote_thresh": c["promote_thresh"],
                "skew_mult": c["skew_mult"],
                "hash_fn": c["hash_fn"],
                "wall_ms": round(info["wall_ms"], 2),
                "distinct": info["distinct"],
                "ood_med_us": round(ood_med[u], 3),
            })

    # Write search-v64.csv and multiseed-v64.csv
    search_csv = os.path.join(out_dir, "search-v64.csv")
    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    multiseed_csv = os.path.join(out_dir, "multiseed-v64.csv")
    with open(multiseed_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(multiseed_rows[0].keys()))
        w.writeheader()
        w.writerows(multiseed_rows)

    print("\n=== S=10 Paired Multi-Seed OOD Summary (massive_sparse, N=184,320, R_eval=9) ===")
    vec_by_m: Dict[str, np.ndarray] = {}
    median_winner_cfg: Dict[str, Dict[str, int]] = {}
    for m in methods:
        vals = np.array([ood_med[rec_map[(m, s)]["cfg_idx"]] for s in seeds_10], dtype=np.float64)
        walls = [rec_map[(m, s)]["wall_ms"] for s in seeds_10]
        dists = [rec_map[(m, s)]["distinct"] for s in seeds_10]
        bws = [cfgs[rec_map[(m, s)]["cfg_idx"]]["bucket_way"] for s in seeds_10]
        lfs = [cfgs[rec_map[(m, s)]["cfg_idx"]]["load_factor_pct"] for s in seeds_10]
        vec_by_m[m] = vals
        med = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        bw_counts = {8: bws.count(8), 16: bws.count(16)}
        lf_counts = {70: lfs.count(70), 80: lfs.count(80), 85: lfs.count(85)}
        # Pick median-performing seed's config for the 3-regime benchmark
        med_seed_idx = int(np.argsort(vals)[len(vals) // 2])
        median_winner_cfg[m] = cfgs[rec_map[(m, seeds_10[med_seed_idx])]["cfg_idx"]]
        print(
            f"  {m:24s}: med={med:8.2f} us | IQR={iqr:6.2f} us | avg_wall={np.mean(walls):5.1f} ms "
            f"| avg_dist={np.mean(dists):.1f} | bw={bw_counts} | lf={lf_counts}"
        )

    for base in ("mm_nig_ts_onehot_v64", "random_1x_multi_v64"):
        d_vec = vec_by_m["mm_nig_ts_v64"] - vec_by_m[base]
        d_med, ci_lo, ci_hi = paired_bootstrap_ci(d_vec)
        wr = float(np.mean((d_vec < 0).astype(np.float64) + 0.5 * (d_vec == 0).astype(np.float64)))
        if np.all(d_vec == 0):
            w_stat, p_val = 0.0, 1.0
        else:
            res_w = wilcoxon(d_vec, alternative="less", zero_method="wilcox", method="exact")
            w_stat, p_val = float(res_w.statistic), float(res_w.pvalue)
        print(
            f"  v64 vs {base:20s}: delta_med={d_med:+8.2f} us | 95% CI=[{ci_lo:+8.2f}, {ci_hi:+8.2f}] "
            f"| win={wr:.2f} | Wilcoxon W={w_stat:.1f}, p={p_val:.4f}"
        )

    # 4. Full 3-Regime Interleaved Benchmark (N=184,320, E=8, seeds 4001/4002, 7 repeats = 14 samples/cand)
    candidates: List[Tuple[str, str, Dict[str, int]]] = [
        ("posix_pipe_criu", "posix", {}),
        ("v63_w16_fuse_m4on_pf4_lf85", "v63", {"bucket_way": 16, "load_factor_pct": 85, "prefetch_dist": 4, "rec_m4_mode": 1, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "probe_step_mode": 0, "hash_fn": 0}),
        ("v64_w16_pf0_lf80", "v64", dict(FIXED_KNOBS_V64, bucket_way=16, load_factor_pct=80, adapt_pf_mode=0, filter_gran=2, promote_thresh=16, skew_mult=12, probe_step_mode=0, hash_fn=0)),
        ("v64_w16_pf4_lf80", "v64", dict(FIXED_KNOBS_V64, bucket_way=16, load_factor_pct=80, adapt_pf_mode=1, filter_gran=2, promote_thresh=16, skew_mult=12, probe_step_mode=0, hash_fn=0)),
        ("v64_w16_adapt_lf80", "v64", dict(FIXED_KNOBS_V64, bucket_way=16, load_factor_pct=80, adapt_pf_mode=2, filter_gran=2, promote_thresh=16, skew_mult=12, probe_step_mode=0, hash_fn=0)),
        ("v64_w16_adapt_lf85", "v64", dict(FIXED_KNOBS_V64, bucket_way=16, load_factor_pct=85, adapt_pf_mode=2, filter_gran=2, promote_thresh=16, skew_mult=12, probe_step_mode=0, hash_fn=0)),
        ("search_mm_nig_ts_v64", "v64", median_winner_cfg["mm_nig_ts_v64"]),
        ("search_mm_nig_ts_onehot_v64", "v64", median_winner_cfg["mm_nig_ts_onehot_v64"]),
        ("search_random_1x_multi_v64", "v64", median_winner_cfg["random_1x_multi_v64"]),
    ]

    meas_rows: List[Dict[str, Any]] = []
    cross_mismatches = 0
    total_ckpt_mallocs = 0

    for reg in (1, 2, 0):
        for seed in (4001, 4002):
            ref_hashes = None
            for rep in range(7):
                for cname, kind, cfg in candidates:
                    if kind == "posix":
                        r = k64.run_adapt16_bench("posix_pipe_criu", workers, 184_320, reg, seed, cfg)
                    elif kind == "v63":
                        r = k63.run_fuse16_bench("v63_fuse16_avx512", workers, 184_320, reg, seed, cfg)
                    else:
                        r = k64.run_adapt16_bench("v64_adapt16_avx512", workers, 184_320, reg, seed, cfg)
                        total_ckpt_mallocs += r["ckpt_malloc_calls"]
                    hashes = (r["read_xor_64"], r["ipc_xor_64"], r["recovered_xor_64"])
                    if ref_hashes is None:
                        ref_hashes = hashes
                    elif hashes != ref_hashes:
                        cross_mismatches += 1
                    meas_rows.append({
                        "regime": reg,
                        "regime_name": REGIME_NAMES[reg],
                        "seed": seed,
                        "rep": rep,
                        "candidate": cname,
                        "elapsed_us": round(r["elapsed_us"], 3),
                        "exec_us": round(r["exec_us"], 3),
                        "ipc_us": round(r["ipc_us"], 3),
                        "ckpt_us": round(r["ckpt_us"], 3),
                        "recover_us": round(r["recover_us"], 3),
                        "written_bytes": r["written_bytes"],
                        "retained_bytes": r["retained_bytes"],
                        "ckpt_malloc_calls": r["ckpt_malloc_calls"],
                        "pf_p0": r.get("asid_pf_enabled_p0", 0),
                        "pf_p1": r.get("asid_pf_enabled_p1", 0),
                        "pf_rec": r.get("asid_pf_enabled_rec", 0),
                        "read_xor_64": f"{r['read_xor_64']:016x}",
                        "ipc_xor_64": f"{r['ipc_xor_64']:016x}",
                        "recovered_xor_64": f"{r['recovered_xor_64']:016x}",
                    })

    meas_csv = os.path.join(out_dir, "measurements-v64.csv")
    with open(meas_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    print(f"\n[Invariants] cross_kernel_mismatches = {cross_mismatches} / {len(meas_rows)}, steady_state ckpt_malloc_calls = {total_ckpt_mallocs}")
    assert cross_mismatches == 0, "Cross-kernel hash mismatch!"

    for reg in (1, 2, 0):
        print(f"\n=== Regime {reg}: {REGIME_NAMES[reg]} (N=184,320, 14 samples/cand) ===")
        sub = [row for row in meas_rows if row["regime"] == reg]
        posix_p50 = float(np.median([row["elapsed_us"] for row in sub if row["candidate"] == "posix_pipe_criu"]))
        v63_p50 = float(np.median([row["elapsed_us"] for row in sub if row["candidate"] == "v63_w16_fuse_m4on_pf4_lf85"]))
        for cname, _, _ in candidates:
            crows = [row for row in sub if row["candidate"] == cname]
            el = [row["elapsed_us"] for row in crows]
            p50 = float(np.median(el))
            p95 = float(np.percentile(el, 95))
            ex = float(np.median([row["exec_us"] for row in crows]))
            ipc = float(np.median([row["ipc_us"] for row in crows]))
            ck = float(np.median([row["ckpt_us"] for row in crows]))
            rec = float(np.median([row["recover_us"] for row in crows]))
            wb = int(np.median([row["written_bytes"] for row in crows]))
            pf0, pf1, pfr = crows[0]["pf_p0"], crows[0]["pf_p1"], crows[0]["pf_rec"]
            print(
                f"  {cname:28s}: P50={p50:9.2f} (P95={p95:9.2f}) | {posix_p50/p50:5.2f}x POSIX | {v63_p50/p50:4.2f}x v6.3 "
                f"| ex={ex:7.1f} ipc={ipc:5.1f} ck={ck:5.1f} rec={rec:6.1f} | wb={wb:7d} | pf={pf0}/5,{pf1}/15,{pfr}/15"
            )

    # Explicit H1 Dual-Regime Paired Wilcoxon Tests (n=14)
    print("\n=== H1 Dual-Regime Adaptive Prefetch Paired Wilcoxon Tests (lf=80, n=14) ===")
    for reg, comp_vs_opt, comp_vs_bad in [(2, "v64_w16_pf0_lf80", "v64_w16_pf4_lf80"), (1, "v64_w16_pf4_lf80", "v64_w16_pf0_lf80")]:
        adapt_v = np.array([row["elapsed_us"] for row in meas_rows if row["regime"] == reg and row["candidate"] == "v64_w16_adapt_lf80"])
        opt_v = np.array([row["elapsed_us"] for row in meas_rows if row["regime"] == reg and row["candidate"] == comp_vs_opt])
        bad_v = np.array([row["elapsed_us"] for row in meas_rows if row["regime"] == reg and row["candidate"] == comp_vs_bad])
        delta_opt_pct = 100.0 * (float(np.median(adapt_v)) - float(np.median(opt_v))) / float(np.median(opt_v))
        delta_bad_pct = 100.0 * (float(np.median(adapt_v)) - float(np.median(bad_v))) / float(np.median(bad_v))
        w_res = wilcoxon(adapt_v - bad_v, alternative="less", method="exact")
        print(
            f"  {REGIME_NAMES[reg]:26s}: adapt vs {comp_vs_opt} = {delta_opt_pct:+.2f}% | "
            f"adapt vs {comp_vs_bad} = {delta_bad_pct:+.2f}% (Wilcoxon W={w_res.statistic:.1f}, p={w_res.pvalue:.6f})"
        )

    print("\n=== Artifact SHA-256 Prefixes ===")
    for p in (meas_csv, search_csv, multiseed_csv, cu_path):
        print(f"  {os.path.basename(p):34s}: {sha256_prefix(p)}")


if __name__ == "__main__":
    run_v64_experiment()
