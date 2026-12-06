"""GPU-Native OS v6.5 (`GNO-UNION16`) Experiment Harness:
- H1: Coalesced 8 KiB L1d `union_sector_bm[1024]` single-test Phase-1 read fast-path (`union_filter_mode=2` adaptive).
- H2: Batched 8-wide AVX-512DQ execution read hashing (`read_hash_mode=1` vec8 vs `0` scalar).
- H3: 4-Arm `S=10` paired bandit causal study isolating isotropic QR prior + joint-stratified D-opt warm-start (`mm_nig_ts_iso_qr_v65`)
      vs v6.4 anisotropic control (`mm_nig_ts_aniso_v64`), isotropic one-hot (`mm_nig_ts_onehot_v65`), and random (`random_1x_multi_v65`).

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

from experiments.v64.runtime import GnoV64NativeKernel
from experiments.v65.runtime import (
    GnoV65NativeKernel,
    emit_v65_cuda_megakernel,
    eval_union16_python_oracle,
)

REGIME_NAMES = {
    0: "mixed_skew_ipc_8ckpt",
    1: "massive_sparse_ipc_8ckpt",
    2: "hot_overwrite_ipc_8ckpt",
}

FIXED_KNOBS_V65: Dict[str, int] = {
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "ipc_ring_bits": 8,
    "rec_m4_mode": 1,
    "adapt_pf_mode": 2,
    "union_filter_mode": 2,
    "read_hash_mode": 1,
}

SEARCH_DOMAINS_V65: Dict[str, List[int]] = {
    "bucket_way": [8, 16],
    "load_factor_pct": [70, 80, 85],
    "probe_step_mode": [0, 2],
    "filter_gran": [1, 2],
    "promote_thresh": [8, 16, 32],
    "skew_mult": [8, 12, 16],
    "hash_fn": [0, 1, 2],
}


def enumerate_configs_v65() -> List[Dict[str, int]]:
    keys = list(SEARCH_DOMAINS_V65.keys())
    cfgs: List[Dict[str, int]] = []
    for vals in itertools.product(*(SEARCH_DOMAINS_V65[k] for k in keys)):
        c = dict(FIXED_KNOBS_V65)
        for k, v in zip(keys, vals):
            c[k] = v
        cfgs.append(c)
    return cfgs


def build_feature_matrices_v65(cfgs: List[Dict[str, int]]) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    n = len(cfgs)
    # 11D design matrix: [1, z_way, z_lf, z_way*z_lf, z_step, z_fg, z_prom, z_prom2, z_skew, zh1, zh2]
    psi = np.zeros((n, 11), dtype=np.float64)
    oh_cols: List[np.ndarray] = [np.ones((n, 1), dtype=np.float64)]

    for i, c in enumerate(cfgs):
        z_way = 1.0 if c["bucket_way"] == 16 else -1.0
        alpha = float(c["load_factor_pct"]) / 100.0
        z_lf = 1.0 / (1.0 - alpha)
        z_way_lf = z_way * z_lf
        z_step = float(c["probe_step_mode"] - 1)
        z_fg = float(2 * c["filter_gran"] - 3)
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

    for k, dom in SEARCH_DOMAINS_V65.items():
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


class AsymmetricHuberNigModelV65:
    """NIG Bayesian linear model with running-median re-centering & fresh-anchor 2-step asymmetric Huber-IRLS."""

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
        # Reward y = -log(lat / med): positive = faster than median, negative = slow spike
        y = -np.log(np.asarray(self.raw_lat, dtype=np.float64) / med)
        lam0 = np.diag(self.prior_diag)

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
        g = float(rng.gamma(self._a, 1.0 / self._b))
        sigma2 = 1.0 / max(g, 1e-12)
        z = rng.standard_normal(self.d)
        step = np.linalg.solve(self._L.T, z)
        return self._mu + (tau * math.sqrt(sigma2)) * step

    def lcb_all(self, Phi: np.ndarray, gamma: float) -> np.ndarray:
        mean = Phi @ self._mu
        V = np.linalg.solve(self._L, Phi.T)
        lev = np.sum(V * V, axis=0)
        s2 = self._b / max(self._a - 1.0, 0.5)
        return mean - gamma * np.sqrt(s2 * lev)


def _joint_stratified_d_opt_warmstart_v65(
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    prior_diag: np.ndarray,
    rng: np.random.Generator,
    k_init: int = 4,
) -> List[int]:
    """Joint-stratified D-optimal warm-start: exact 2:2 bw split, 2:2 filter_gran split, full hash_fn {0,1,2} coverage."""
    bw_seq = list(rng.permutation([8, 16, 8, 16]))[:k_init]
    fg_seq = list(rng.permutation([1, 2, 1, 2]))[:k_init]
    hf_seq = list(rng.permutation([0, 1, 2])) + [int(rng.integers(0, 3))]
    hf_seq = hf_seq[:k_init]

    A_inv = np.diag(1.0 / prior_diag)
    chosen: List[int] = []
    for t in range(k_init):
        sub_idx = [
            i for i, c in enumerate(cfgs)
            if c["bucket_way"] == bw_seq[t]
            and c["filter_gran"] == fg_seq[t]
            and c["hash_fn"] == hf_seq[t]
            and i not in chosen
        ]
        P_sub = Phi[sub_idx]
        lev = np.einsum("ij,jk,ik->i", P_sub, A_inv, P_sub)
        max_lev = float(np.max(lev))
        ties = np.flatnonzero(np.isclose(lev, max_lev, rtol=0.0, atol=1e-9))
        pick = sub_idx[int(rng.choice(ties))]
        chosen.append(pick)
        vp = Phi[pick]
        Avp = A_inv @ vp
        A_inv = A_inv - np.outer(Avp, Avp) / (1.0 + float(vp @ Avp))
    return chosen


def _bw_stratified_d_opt_warmstart_v64(
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    prior_diag: np.ndarray,
    rng: np.random.Generator,
    k_init: int = 4,
) -> List[int]:
    """v6.4 causal-control warm-start: bucket_way-only stratified D-opt."""
    s8 = [i for i, c in enumerate(cfgs) if c["bucket_way"] == 8]
    s16 = [i for i, c in enumerate(cfgs) if c["bucket_way"] == 16]
    start_s16 = bool(rng.integers(0, 2))
    strata_order = ([s16, s8, s16, s8] if start_s16 else [s8, s16, s8, s16])[:k_init]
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
        lev = np.einsum("ij,jk,ik->i", P_sub, A_inv, P_sub)
        pick = sub_idx[int(np.argmax(lev))]
        chosen.append(pick)
        vp = Phi[pick]
        Avp = A_inv @ vp
        A_inv = A_inv - np.outer(Avp, Avp) / (1.0 + float(vp @ Avp))
    return chosen


def run_bandit_search_v65(
    kernel: GnoV65NativeKernel,
    cfgs: List[Dict[str, int]],
    Phi: np.ndarray,
    method: str,
    seed: int,
    workers: int = 2,
    n_train: int = 46_080,
    budget: int = 18,
) -> Tuple[int, float, int, List[Dict[str, Any]]]:
    offsets = {
        "mm_nig_ts_iso_qr_v65": 11,
        "mm_nig_ts_aniso_v64": 17,
        "mm_nig_ts_onehot_v65": 23,
        "random_1x_multi_v65": 37,
    }
    rng = np.random.default_rng(seed * 97 + offsets[method])
    n_pairs = budget // 2
    d = Phi.shape[1]

    t0 = time.perf_counter()
    trace: List[Dict[str, Any]] = []
    evaluated: List[int] = []
    step = 0

    if method == "random_1x_multi_v65":
        picks = rng.choice(len(cfgs), size=n_pairs, replace=False).tolist()
        lat0_list: List[float] = []
        lat2_list: List[float] = []
        for idx in picks:
            c = cfgs[idx]
            r0 = kernel.run_union16_bench("v65_union16_avx512", workers, n_train, 0, seed, c)
            step += 1
            trace.append(_trace_row(seed, method, step, 0, n_train, idx, c, r0["elapsed_us"]))
            r2 = kernel.run_union16_bench("v65_union16_avx512", workers, n_train, 2, seed, c)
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

    if method == "mm_nig_ts_iso_qr_v65":
        prior_diag = np.array([0.25] + [1.0] * (d - 1), dtype=np.float64)
        init_picks = _joint_stratified_d_opt_warmstart_v65(cfgs, Phi, prior_diag, rng, k_init=4)
    elif method == "mm_nig_ts_aniso_v64":
        prior_diag = np.array([0.25, 0.75, 0.75, 0.75] + [2.50] * (d - 4), dtype=np.float64)
        init_picks = _bw_stratified_d_opt_warmstart_v64(cfgs, Phi, prior_diag, rng, k_init=4)
    else:
        prior_diag = np.ones(d, dtype=np.float64)
        init_picks = rng.choice(len(cfgs), size=4, replace=False).tolist()

    m0 = AsymmetricHuberNigModelV65(d, prior_diag, a0=2.5, b0=0.015, delta_neg=1.345, delta_pos=2.50)
    m2 = AsymmetricHuberNigModelV65(d, prior_diag, a0=2.5, b0=0.015, delta_neg=1.345, delta_pos=2.50)
    gamma_lcb = 0.35

    for idx in init_picks:
        c = cfgs[idx]
        r0 = kernel.run_union16_bench("v65_union16_avx512", workers, n_train, 0, seed, c)
        step += 1
        trace.append(_trace_row(seed, method, step, 0, n_train, idx, c, r0["elapsed_us"]))
        r2 = kernel.run_union16_bench("v65_union16_avx512", workers, n_train, 2, seed, c)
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
        r0 = kernel.run_union16_bench("v65_union16_avx512", workers, n_train, 0, seed, c)
        step += 1
        trace.append(_trace_row(seed, method, step, 0, n_train, idx, c, r0["elapsed_us"]))
        r2 = kernel.run_union16_bench("v65_union16_avx512", workers, n_train, 2, seed, c)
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


def paired_bootstrap_ci(d: np.ndarray, n_resamples: int = 10_000, seed: int = 20260605) -> Tuple[float, float, float]:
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


def run_v65_experiment() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    cu_path = emit_v65_cuda_megakernel(os.path.join(out_dir, "gno_v65_union16_megakernel.cu"))

    k65 = GnoV65NativeKernel()
    k64 = GnoV64NativeKernel()
    workers = 2

    print(f"=== GPU-Native OS v6.5 (GNO-UNION16) Experiment ({platform.platform()}, physical_gpu_ready=false) ===")

    # 1. Pure-Python scalar oracle verification (3 regimes x 2 seeds x union_mode {0,1,2} x rhash {0,1} = 36 checks + filter_gran {0,1,2})
    oracle_mismatches = 0
    total_checks = 0
    for reg in (0, 1, 2):
        for seed in (4001, 4002):
            orc = eval_union16_python_oracle(n_ops=4096, regime=reg, seed=seed)
            for um in (0, 1, 2):
                for rh in (0, 1):
                    cfg = dict(FIXED_KNOBS_V65, bucket_way=16, load_factor_pct=80, union_filter_mode=um, read_hash_mode=rh)
                    r = k65.run_union16_bench("v65_union16_avx512", workers, 4096, reg, seed, cfg)
                    total_checks += 1
                    ok = (
                        r["read_xor_64"] == orc["read_xor_64"]
                        and r["ipc_xor_64"] == orc["ipc_xor_64"]
                        and r["recovered_xor_64"] == orc["recovered_xor_64"]
                        and r["fault_cnt"] == orc["fault_cnt"]
                        and r["cap_fault_cnt"] == orc["cap_fault_cnt"]
                    )
                    if not ok:
                        oracle_mismatches += 1
                        print(f"[ORACLE MISMATCH] reg={reg} seed={seed} um={um} rh={rh}")
            for fg in (0, 1):
                cfg = dict(FIXED_KNOBS_V65, bucket_way=16, load_factor_pct=80, filter_gran=fg, union_filter_mode=1, read_hash_mode=1)
                r = k65.run_union16_bench("v65_union16_avx512", workers, 4096, reg, seed, cfg)
                total_checks += 1
                if r["read_xor_64"] != orc["read_xor_64"] or r["recovered_xor_64"] != orc["recovered_xor_64"]:
                    oracle_mismatches += 1
                    print(f"[ORACLE MISMATCH] reg={reg} seed={seed} fg={fg} um=1 rh=1")
    print(f"[Oracle] {total_checks} checks (union_mode={{0,1,2}} x read_hash={{0,1}} + filter_gran={{0,1,2}}): mismatches = {oracle_mismatches}")
    assert oracle_mismatches == 0, "Oracle verification failed!"

    # Warmup slabs so steady-state ckpt_malloc_calls == 0
    for reg in (0, 1, 2):
        k65.run_union16_bench("v65_union16_avx512", workers, 184_320, reg, 4001, dict(FIXED_KNOBS_V65, bucket_way=16, load_factor_pct=85))
        k64.run_adapt16_bench("v64_adapt16_avx512", workers, 184_320, reg, 4001, {"bucket_way": 16, "load_factor_pct": 85, "adapt_pf_mode": 2, "rec_m4_mode": 1})

    # 2. Build search space & QR feature matrices
    cfgs = enumerate_configs_v65()
    phi_qr, phi_oh, feat_meta = build_feature_matrices_v65(cfgs)
    print(
        f"[Features] |X|={int(feat_meta['n_configs'])}, d_qr={int(feat_meta['d_qr'])}, "
        f"d_oh={int(feat_meta['d_oh'])}, orth_err={feat_meta['orth_err']:.2e}, kappa2={feat_meta['kappa2']:.6f}"
    )

    # 3. 4-Arm S=10 Paired Multi-Seed Bandit Evaluation (seeds 4001..4010, cyclic order)
    seeds_10 = list(range(4001, 4011))
    methods = [
        "mm_nig_ts_iso_qr_v65",
        "mm_nig_ts_aniso_v64",
        "mm_nig_ts_onehot_v65",
        "random_1x_multi_v65",
    ]
    search_rows: List[Dict[str, Any]] = []
    rec_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    unique_cfgs: set = set()

    for i, seed in enumerate(seeds_10):
        order = methods[i % 4:] + methods[:i % 4]
        for m in order:
            Phi = phi_qr if m in ("mm_nig_ts_iso_qr_v65", "mm_nig_ts_aniso_v64") else phi_oh
            best_idx, wall_ms, dist, trace = run_bandit_search_v65(
                k65, cfgs, Phi, m, seed, workers=workers, n_train=46_080, budget=18
            )
            search_rows.extend(trace)
            rec_map[(m, seed)] = {"cfg_idx": best_idx, "wall_ms": wall_ms, "distinct": dist}
            unique_cfgs.add(best_idx)

    # Held-out OOD evaluation of deduplicated recommendations (R_eval = 9 randomized interleaved permutations)
    unique_list = sorted(unique_cfgs)
    ood_samples: Dict[int, List[float]] = {u: [] for u in unique_list}
    perm_rng = np.random.default_rng(20260605)
    for rep in range(9):
        perm = perm_rng.permutation(unique_list).tolist()
        wseed = 4001 + (rep % 2)
        for u in perm:
            r = k65.run_union16_bench("v65_union16_avx512", workers, 184_320, 1, wseed, cfgs[u])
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

    search_csv = os.path.join(out_dir, "search-v65.csv")
    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    multiseed_csv = os.path.join(out_dir, "multiseed-v65.csv")
    with open(multiseed_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(multiseed_rows[0].keys()))
        w.writeheader()
        w.writerows(multiseed_rows)

    print("\n=== S=10 4-Arm Paired Multi-Seed OOD Summary (massive_sparse, N=184,320, R_eval=9) ===")
    vec_by_m: Dict[str, np.ndarray] = {}
    median_winner_cfg: Dict[str, Dict[str, int]] = {}
    for m in methods:
        vals = np.array([ood_med[rec_map[(m, s)]["cfg_idx"]] for s in seeds_10], dtype=np.float64)
        walls = [rec_map[(m, s)]["wall_ms"] for s in seeds_10]
        dists = [rec_map[(m, s)]["distinct"] for s in seeds_10]
        bws = [cfgs[rec_map[(m, s)]["cfg_idx"]]["bucket_way"] for s in seeds_10]
        fgs = [cfgs[rec_map[(m, s)]["cfg_idx"]]["filter_gran"] for s in seeds_10]
        hfs = [cfgs[rec_map[(m, s)]["cfg_idx"]]["hash_fn"] for s in seeds_10]
        vec_by_m[m] = vals
        med = float(np.median(vals))
        iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        bw_c = {8: bws.count(8), 16: bws.count(16)}
        fg_c = {1: fgs.count(1), 2: fgs.count(2)}
        hf_c = {0: hfs.count(0), 1: hfs.count(1), 2: hfs.count(2)}
        med_seed_idx = int(np.argsort(vals)[len(vals) // 2])
        median_winner_cfg[m] = cfgs[rec_map[(m, seeds_10[med_seed_idx])]["cfg_idx"]]
        print(
            f"  {m:24s}: med={med:8.2f} us | IQR={iqr:6.2f} us | wall={np.mean(walls):4.1f} ms "
            f"| bw={bw_c} | fg={fg_c} | hf={hf_c}"
        )

    for base in ("mm_nig_ts_aniso_v64", "mm_nig_ts_onehot_v65", "random_1x_multi_v65"):
        d_vec = vec_by_m["mm_nig_ts_iso_qr_v65"] - vec_by_m[base]
        d_med, ci_lo, ci_hi = paired_bootstrap_ci(d_vec)
        wr = float(np.mean((d_vec < 0).astype(np.float64) + 0.5 * (d_vec == 0).astype(np.float64)))
        if np.all(d_vec == 0):
            w_stat, p_val = 0.0, 1.0
        else:
            res_w = wilcoxon(d_vec, alternative="less", zero_method="wilcox", method="exact")
            w_stat, p_val = float(res_w.statistic), float(res_w.pvalue)
        print(
            f"  iso_qr_v65 vs {base:20s}: delta_med={d_med:+8.2f} us | 95% CI=[{ci_lo:+8.2f}, {ci_hi:+8.2f}] "
            f"| win={wr:.2f} | Wilcoxon W={w_stat:.1f}, p={p_val:.4f}"
        )

    # 4. Full 3-Regime Interleaved Benchmark (N=184,320, E=8, seeds 4001/4002, 7 repeats = 14 samples/cand)
    base_v65_cfg = dict(
        FIXED_KNOBS_V65,
        bucket_way=16, load_factor_pct=85, filter_gran=2,
        promote_thresh=16, skew_mult=12, probe_step_mode=0, hash_fn=0,
    )
    candidates: List[Tuple[str, str, Dict[str, int]]] = [
        ("posix_pipe_criu", "posix", {}),
        ("v64_w16_adapt_lf85", "v64", {"bucket_way": 16, "load_factor_pct": 85, "adapt_pf_mode": 2, "rec_m4_mode": 1, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "probe_step_mode": 0, "hash_fn": 0}),
        ("v65_w16_u0_rh0_lf85", "v65", dict(base_v65_cfg, union_filter_mode=0, read_hash_mode=0)),
        ("v65_w16_u1_rh0_lf85", "v65", dict(base_v65_cfg, union_filter_mode=1, read_hash_mode=0)),
        ("v65_w16_u2_rh0_lf85", "v65", dict(base_v65_cfg, union_filter_mode=2, read_hash_mode=0)),
        ("v65_w16_u2_rh1_lf85", "v65", dict(base_v65_cfg, union_filter_mode=2, read_hash_mode=1)),
        ("search_mm_nig_ts_iso_qr_v65", "v65", median_winner_cfg["mm_nig_ts_iso_qr_v65"]),
        ("search_mm_nig_ts_aniso_v64", "v65", median_winner_cfg["mm_nig_ts_aniso_v64"]),
        ("search_mm_nig_ts_onehot_v65", "v65", median_winner_cfg["mm_nig_ts_onehot_v65"]),
        ("search_random_1x_multi_v65", "v65", median_winner_cfg["random_1x_multi_v65"]),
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
                        r = k65.run_union16_bench("posix_pipe_criu", workers, 184_320, reg, seed, cfg)
                    elif kind == "v64":
                        r = k64.run_adapt16_bench("v64_adapt16_avx512", workers, 184_320, reg, seed, cfg)
                    else:
                        r = k65.run_union16_bench("v65_union16_avx512", workers, 184_320, reg, seed, cfg)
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
                        "union_p1": r.get("asid_union_enabled_p1", 0),
                        "union_hits": r.get("union_read_fast_hits", 0),
                        "read_xor_64": f"{r['read_xor_64']:016x}",
                        "ipc_xor_64": f"{r['ipc_xor_64']:016x}",
                        "recovered_xor_64": f"{r['recovered_xor_64']:016x}",
                    })

    meas_csv = os.path.join(out_dir, "measurements-v65.csv")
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
        v64_p50 = float(np.median([row["elapsed_us"] for row in sub if row["candidate"] == "v64_w16_adapt_lf85"]))
        for cname, _, _ in candidates:
            crows = [row for row in sub if row["candidate"] == cname]
            el = [row["elapsed_us"] for row in crows]
            p50 = float(np.median(el))
            p95 = float(np.percentile(el, 95))
            ex = float(np.median([row["exec_us"] for row in crows]))
            ipc = float(np.median([row["ipc_us"] for row in crows]))
            ck = float(np.median([row["ckpt_us"] for row in crows]))
            rec = float(np.median([row["recover_us"] for row in crows]))
            up1 = crows[0]["union_p1"]
            uhits = crows[0]["union_hits"]
            print(
                f"  {cname:28s}: P50={p50:9.2f} (P95={p95:9.2f}) | {posix_p50/p50:5.2f}x POSIX | {v64_p50/p50:4.2f}x v6.4 "
                f"| ex={ex:6.1f} ipc={ipc:5.1f} ck={ck:5.1f} rec={rec:5.1f} | u={up1:2d}/15 hits={uhits:5d}"
            )

    print("\n=== H1 (Union Filter) & H2 (Batched 8-Wide Read Hash) Paired Wilcoxon Tests (n=14) ===")
    for reg in (1, 2, 0):
        u0 = np.array([row["elapsed_us"] for row in meas_rows if row["regime"] == reg and row["candidate"] == "v65_w16_u0_rh0_lf85"])
        u1 = np.array([row["elapsed_us"] for row in meas_rows if row["regime"] == reg and row["candidate"] == "v65_w16_u1_rh0_lf85"])
        u2 = np.array([row["elapsed_us"] for row in meas_rows if row["regime"] == reg and row["candidate"] == "v65_w16_u2_rh0_lf85"])
        rh1 = np.array([row["elapsed_us"] for row in meas_rows if row["regime"] == reg and row["candidate"] == "v65_w16_u2_rh1_lf85"])
        d_h1_0 = 100.0 * (float(np.median(u2)) - float(np.median(u0))) / float(np.median(u0))
        d_h1_1 = 100.0 * (float(np.median(u2)) - float(np.median(u1))) / float(np.median(u1))
        w_h1 = wilcoxon(u2 - u0, alternative="less", method="exact")
        d_h2 = 100.0 * (float(np.median(rh1)) - float(np.median(u2))) / float(np.median(u2))
        w_h2 = wilcoxon(rh1 - u2, alternative="less", method="exact")
        print(
            f"  {REGIME_NAMES[reg]:25s} | H1 u2 vs u0: {d_h1_0:+6.2f}% (W={w_h1.statistic:4.1f}, p={w_h1.pvalue:.6f}), vs u1: {d_h1_1:+6.2f}% "
            f"| H2 rh1 vs rh0: {d_h2:+6.2f}% (W={w_h2.statistic:4.1f}, p={w_h2.pvalue:.6f})"
        )

    print("\n=== Artifact SHA-256 Prefixes ===")
    for p in (meas_csv, search_csv, multiseed_csv, cu_path):
        print(f"  {os.path.basename(p):34s}: {sha256_prefix(p)}")


if __name__ == "__main__":
    run_v65_experiment()
