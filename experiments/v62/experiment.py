"""GPU-Native OS v6.2 (`GNO-VEC16`) Experiment Harness:
AVX-512DQ 8-Wide mix64, Zero-Malloc CkptSlab62, Bitmap-Gated Dual-Arena Prefetch
& Calibrated Early-Pruning Structured Bandit (`mm_nig_ts_v62`, d = 13, |X| = 3,888).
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

from experiments.v61.runtime import GnoV61NativeKernel
from experiments.v62.runtime import (
    GnoV62NativeKernel,
    emit_v62_cuda_megakernel,
    eval_vec16_python_oracle,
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
}

SEARCH_DOMAINS = {
    "bucket_way": [8, 16],
    "load_factor_pct": [70, 80, 85],
    "prefetch_dist": [0, 4, 8],
    "probe_step_mode": [0, 2],
    "filter_gran": [1, 2],
    "promote_thresh": [8, 16, 32],
    "skew_mult": [8, 12, 16],
    "hash_fn": [0, 1, 2],
    "parent_pf_mode": [0, 1],
}


def enumerate_space_v62() -> List[Dict[str, int]]:
    out: List[Dict[str, int]] = []
    for bw in SEARCH_DOMAINS["bucket_way"]:
        for lf in SEARCH_DOMAINS["load_factor_pct"]:
            for pf in SEARCH_DOMAINS["prefetch_dist"]:
                for psm in SEARCH_DOMAINS["probe_step_mode"]:
                    for fg in SEARCH_DOMAINS["filter_gran"]:
                        for pt in SEARCH_DOMAINS["promote_thresh"]:
                            for sm in SEARCH_DOMAINS["skew_mult"]:
                                for hf in SEARCH_DOMAINS["hash_fn"]:
                                    for ppf in SEARCH_DOMAINS["parent_pf_mode"]:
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
                                            "parent_pf_mode": ppf,
                                        })
                                        out.append(c)
    return out


def encode_ord13(c: Dict[str, int]) -> np.ndarray:
    """Compact-ordinal + orthogonal quadratic + Helmert + way*lf + zero-mean parent_pf contrast (d = 13)."""
    z_way = -1.0 if c["bucket_way"] == 8 else 1.0
    alpha = c["load_factor_pct"] / 100.0
    z_lf = 0.6 * (1.0 / (1.0 - alpha) - 5.0)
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
    z_ppf = (2.0 * float(c["parent_pf_mode"]) - 1.0) if c["prefetch_dist"] > 0 else 0.0  # active-only contrast, exact 0 orth
    return np.array(
        [1.0, z_way, z_lf, z_pf, z_step, z_fg, z_prom, z_prom2, z_skew, zh1, zh2, z_way_lf, z_ppf],
        dtype=np.float64,
    )


def encode_onehot_v62(c: Dict[str, int]) -> np.ndarray:
    feats = [1.0]
    for k, dom in SEARCH_DOMAINS.items():
        v = c[k]
        for dv in dom:
            feats.append(1.0 if v == dv else 0.0)
    return np.array(feats, dtype=np.float64)


class NigModelV62:
    """Fast O(d^3) lazy-Cholesky NIG linear model with calibrated noise prior (a0=2.5, b0=0.005)."""

    def __init__(self, lambdas: np.ndarray, a0: float = 2.5, b0: float = 0.005):
        self.d = len(lambdas)
        self.lam = np.diag(lambdas.astype(np.float64))
        self.eta = np.zeros(self.d, dtype=np.float64)
        self.yy = 0.0
        self.n = 0
        self.a0 = a0
        self.b0 = b0
        self._dirty = True
        self._L = np.diag(np.sqrt(lambdas.astype(np.float64)))
        self._mu = np.zeros(self.d, dtype=np.float64)
        self._a = a0
        self._b = b0

    def update(self, x: np.ndarray, y: float) -> None:
        self.lam += np.outer(x, x)
        self.eta += x * y
        self.yy += y * y
        self.n += 1
        self._dirty = True

    def _refresh(self) -> None:
        if not self._dirty:
            return
        L = np.linalg.cholesky(self.lam)
        z = np.linalg.solve(L, self.eta)
        mu = np.linalg.solve(L.T, z)
        self._L = L
        self._mu = mu
        self._a = self.a0 + 0.5 * self.n
        resid = max(0.0, self.yy - float(self.eta @ mu))
        self._b = max(1e-6, self.b0 + 0.5 * resid)
        self._dirty = False

    def sample_theta(self, rng: np.random.Generator) -> np.ndarray:
        self._refresh()
        sigma2 = self._b / rng.gamma(self._a, 1.0)
        eps = rng.standard_normal(self.d)
        return self._mu + math.sqrt(sigma2) * np.linalg.solve(self._L.T, eps)

    def mean_and_epistemic_std(self, x: np.ndarray) -> Tuple[float, float]:
        self._refresh()
        mean = float(x @ self._mu)
        v = np.linalg.solve(self._L, x)
        sh = math.sqrt(self._b / self._a)
        return mean, sh * math.sqrt(float(v @ v))

    def sigma_hat(self) -> float:
        self._refresh()
        return math.sqrt(self._b / self._a)


def _select_stratified_maximin_3_fast(
    space: List[Dict[str, int]], X_no_int: np.ndarray, rng: np.random.Generator, trials: int = 128
) -> List[int]:
    """Fast O(trials * d) stratified maximin warm-start (eliminates v6.1's 45ms slogdet loop)."""
    idx_map = {
        (c["bucket_way"], c["load_factor_pct"], c["prefetch_dist"], c["probe_step_mode"],
         c["filter_gran"], c["promote_thresh"], c["skew_mult"], c["hash_fn"], c["parent_pf_mode"]): i
        for i, c in enumerate(space)
    }
    best_trip = [0, 1, 2]
    best_score = -1.0
    for _ in range(trials):
        lfs = list(rng.permutation([70, 80, 85]))
        pfs = list(rng.permutation([0, 4, 8]))
        pts = list(rng.permutation([8, 16, 32]))
        sms = list(rng.permutation([8, 12, 16]))
        hfs = list(rng.permutation([0, 1, 2]))
        bws = list(rng.permutation([8, 8, 16] if rng.random() < 0.5 else [8, 16, 16]))
        psms = list(rng.permutation([0, 2, 2] if rng.random() < 0.5 else [0, 0, 2]))
        fgs = list(rng.permutation([1, 2, 2] if rng.random() < 0.5 else [1, 1, 2]))
        ppfs = list(rng.permutation([0, 1, 1] if rng.random() < 0.5 else [0, 0, 1]))
        if not (any(bws[j] == 8 and lfs[j] <= 80 for j in range(3)) and any(bws[j] == 16 and lfs[j] == 85 for j in range(3))):
            continue
        trip = [
            idx_map[(int(bws[j]), int(lfs[j]), int(pfs[j]), int(psms[j]), int(fgs[j]),
                     int(pts[j]), int(sms[j]), int(hfs[j]), int(ppfs[j]))]
            for j in range(3)
        ]
        M = X_no_int[trip]
        d01 = float(np.sum((M[0] - M[1]) ** 2))
        d02 = float(np.sum((M[0] - M[2]) ** 2))
        d12 = float(np.sum((M[1] - M[2]) ** 2))
        sc = min(d01, d02, d12) + 0.05 * (d01 + d02 + d12)
        if sc > best_score:
            best_score = sc
            best_trip = trip
    return best_trip


def run_policy_search_v62(
    k62: GnoV62NativeKernel,
    method: str,
    seed: int,
    space: List[Dict[str, int]],
    X_ord: np.ndarray,
    X_oh: np.ndarray,
    budget: int = 18,
    n_train_r0: int = 46_080,
    n_train_r2: int = 46_080,
) -> Tuple[Dict[str, int], List[Dict[str, Any]], float, int, int]:
    """Run B = 18 policy search on 2-scale training proxy (r0=mixed_skew 46k, r2=hot_overwrite 46k)."""
    offset = 11 if method == "mm_nig_ts_v62" else (23 if method == "mm_nig_ts_onehot_v62" else 37)
    rng = np.random.default_rng(seed * 97 + offset)
    t0 = time.perf_counter()
    trace: List[Dict[str, Any]] = []
    obs_r0: Dict[int, float] = {}
    obs_r2: Dict[int, float] = {}
    visited = np.zeros(len(space), dtype=bool)
    rem = budget
    step = 0
    pruned = 0

    def eval_one(idx: int, reg: int) -> float:
        nonlocal rem, step
        n_ops = n_train_r0 if reg == 0 else n_train_r2
        r = k62.run_vec16_bench(
            mode="v62_vec16_avx512", workers=2, n_ops=n_ops, regime=reg, seed=seed, config=space[idx]
        )
        rem -= 1
        step += 1
        trace.append({
            "seed": seed,
            "method": method,
            "step": step,
            "regime": reg,
            "n_ops": n_ops,
            "cfg_idx": idx,
            "bucket_way": space[idx]["bucket_way"],
            "load_factor_pct": space[idx]["load_factor_pct"],
            "prefetch_dist": space[idx]["prefetch_dist"],
            "probe_step_mode": space[idx]["probe_step_mode"],
            "filter_gran": space[idx]["filter_gran"],
            "promote_thresh": space[idx]["promote_thresh"],
            "skew_mult": space[idx]["skew_mult"],
            "hash_fn": space[idx]["hash_fn"],
            "parent_pf_mode": space[idx]["parent_pf_mode"],
            "elapsed_us": round(r["elapsed_us"], 3),
            "bucket_overflows": r["bucket_overflows"],
        })
        return r["elapsed_us"]

    if method == "random_1x_multi_v62":
        picks = rng.choice(len(space), size=budget // 2, replace=False)
        for idx in picks:
            i = int(idx)
            visited[i] = True
            obs_r0[i] = eval_one(i, 0)
            obs_r2[i] = eval_one(i, 2)
        m0 = float(np.median(list(obs_r0.values())))
        m2 = float(np.median(list(obs_r2.values())))
        best_i = min(obs_r0.keys(), key=lambda i: max(math.log(obs_r0[i] / m0), math.log(obs_r2[i] / m2)))
        return space[best_i], trace, (time.perf_counter() - t0) * 1000.0, int(visited.sum()), 0

    is_ord = (method == "mm_nig_ts_v62")
    X = np.ascontiguousarray(X_ord if is_ord else X_oh, dtype=np.float64)
    if is_ord:
        lambdas = np.array([0.01, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0, 1.0], dtype=np.float64)
        init_idxs = _select_stratified_maximin_3_fast(space, X_ord[:, 1:], rng)
        m0_model = NigModelV62(lambdas, a0=2.5, b0=0.005)
        m2_model = NigModelV62(lambdas, a0=2.5, b0=0.005)
    else:
        lambdas = np.ones(X.shape[1], dtype=np.float64)
        lambdas[0] = 0.01
        init_idxs = [int(i) for i in rng.choice(len(space), size=3, replace=False)]
        m0_model = NigModelV62(lambdas, a0=2.0, b0=0.02)
        m2_model = NigModelV62(lambdas, a0=2.0, b0=0.02)

    for idx in init_idxs:
        visited[idx] = True
        obs_r0[idx] = eval_one(idx, 0)
        obs_r2[idx] = eval_one(idx, 2)

    med0 = float(np.median([obs_r0[i] for i in init_idxs]))
    med2 = float(np.median([obs_r2[i] for i in init_idxs]))

    for idx in init_idxs:
        m0_model.update(X[idx], math.log(obs_r0[idx] / med0))
        m2_model.update(X[idx], math.log(obs_r2[idx] / med2))

    def j_score(i: int) -> float:
        return max(math.log(obs_r0[i] / med0), math.log(obs_r2[i] / med2))

    both_idxs = list(init_idxs)
    j_star = min(j_score(i) for i in both_idxs)

    # Adaptive loop: evaluate high-SNR R0 (mixed_skew) first, prune dominated R2 (hot_overwrite)
    while rem >= 1:
        th0 = m0_model.sample_theta(rng)
        th2 = m2_model.sample_theta(rng)
        preds = np.maximum(X @ th0, X @ th2)
        preds[visited] = np.inf
        cand = int(np.argmin(preds))
        visited[cand] = True

        lat0 = eval_one(cand, 0)
        obs_r0[cand] = lat0
        y0 = math.log(lat0 / med0)
        m0_model.update(X[cand], y0)
        if rem == 0:
            break

        if is_ord:
            lb_r0 = y0 - 0.35 * m0_model.sigma_hat()
            mu_r2, epi_r2 = m2_model.mean_and_epistemic_std(X[cand])
            lb_r2 = mu_r2 - 1.0 * epi_r2
            if max(lb_r0, lb_r2) > j_star + 0.005:
                pruned += 1
                continue

        lat2 = eval_one(cand, 2)
        obs_r2[cand] = lat2
        y2 = math.log(lat2 / med2)
        m2_model.update(X[cand], y2)
        both_idxs.append(cand)
        j_star = min(j_star, max(y0, y2))

    best_i = min(both_idxs, key=j_score)
    return space[best_i], trace, (time.perf_counter() - t0) * 1000.0, int(visited.sum()), pruned


def _cfg_str(c: Dict[str, int]) -> str:
    return (
        f"way{c['bucket_way']}_lf{c['load_factor_pct']}_pf{c['prefetch_dist']}"
        f"_ppf{c['parent_pf_mode']}_pt{c['promote_thresh']}_psm{c['probe_step_mode']}"
        f"_fg{c['filter_gran']}_sm{c['skew_mult']}_hf{c['hash_fn']}"
    )


def _sha12(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:12]


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    cuda_path = emit_v62_cuda_megakernel(os.path.join(out_dir, "gno_v62_vec16_megakernel.cu"))

    k61 = GnoV61NativeKernel()
    k62 = GnoV62NativeKernel()

    # 1. Independent pure-Python oracle bit-exactness verification across all 3 regimes x 2 modes
    print("=== Step 1: Pure-Python Oracle Bit-Exactness Gate (N=3,840, 3 Regimes x 2 Modes) ===")
    oracle_mismatches = 0
    for reg in (1, 2, 0):
        o = eval_vec16_python_oracle(n_ops=3840, regime=reg, seed=707)
        for ppf in (0, 1):
            r = k62.run_vec16_bench(
                mode="v62_vec16_avx512", workers=2, n_ops=3840, regime=reg, seed=707,
                config={"bucket_way": 16, "prefetch_dist": 4, "parent_pf_mode": ppf, "load_factor_pct": 85},
            )
            ok = (
                r["read_xor_64"] == o["read_xor_64"]
                and r["ipc_xor_64"] == o["ipc_xor_64"]
                and r["recovered_xor_64"] == o["recovered_xor_64"]
            )
            if not ok:
                oracle_mismatches += 1
            print(f"  regime={reg} ({REGIME_NAMES[reg]:24s}) ppf={ppf}: {'PASS' if ok else 'FAIL'} "
                  f"slab_allocs={r['ckpt_slab_allocs']} ckpt_mallocs={r['ckpt_malloc_calls']}")
    assert oracle_mismatches == 0, f"Oracle mismatches: {oracle_mismatches}"

    # 2. Policy Search (B = 18, |X| = 3,888, d = 13) across seeds 3001 & 3002
    space = enumerate_space_v62()
    X_ord = np.stack([encode_ord13(c) for c in space])
    X_oh = np.stack([encode_onehot_v62(c) for c in space])
    # Verify exact orthogonality of col 12 against cols 0..11
    orth_err = float(np.max(np.abs(X_ord[:, :12].T @ X_ord[:, 12])))
    print(f"\n=== Step 2: Policy Search (|X|={len(space)}, d={X_ord.shape[1]}, col12 orth_err={orth_err:.2e}, B=18) ===")
    assert orth_err < 1e-12

    seeds = [3001, 3002]
    search_methods = ["mm_nig_ts_v62", "mm_nig_ts_onehot_v62", "random_1x_multi_v62"]
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    all_search_rows: List[Dict[str, Any]] = []
    search_stats: Dict[str, List[Tuple[float, int, int]]] = {m: [] for m in search_methods}

    for sd in seeds:
        for m in search_methods:
            cfg, tr, wall_ms, distinct, pruned = run_policy_search_v62(k62, m, sd, space, X_ord, X_oh, budget=18)
            winners[(sd, m)] = cfg
            all_search_rows.extend(tr)
            search_stats[m].append((wall_ms, distinct, pruned))
            print(f"  seed={sd} {m:22s}: wall={wall_ms:5.1f}ms distinct={distinct:2d} pruned={pruned:2d} -> {_cfg_str(cfg)}")

    search_csv = os.path.join(out_dir, "search-v62.csv")
    with open(search_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_search_rows[0].keys()))
        w.writeheader()
        w.writerows(all_search_rows)

    for m in search_methods:
        avg_w = float(np.mean([x[0] for x in search_stats[m]]))
        avg_d = float(np.mean([x[1] for x in search_stats[m]]))
        avg_p = float(np.mean([x[2] for x in search_stats[m]]))
        print(f"  SUMMARY {m:22s}: avg_wall_ms={avg_w:5.1f} avg_distinct={avg_d:4.1f} avg_pruned={avg_p:4.1f}")

    # 3. Interleaved Holdout Evaluation (N = 184,320, E = 8, 7 interleaved repeats x 2 seeds = 14 samples/cand)
    print("\n=== Step 3: Interleaved Holdout Evaluation (N=184,320, 7 repeats x 2 seeds = 14 samples/cand) ===")
    n_hold = 184_320
    repeats = 7
    meas_rows: List[Dict[str, Any]] = []
    cross_mismatches = 0
    steady_mallocs = 0

    for reg in (1, 2, 0):
        for sd in seeds:
            cands = [
                ("posix_pipe_criu", "posix", {}),
                ("v61_w16_avx512_pf4_lf80", "v61", {
                    "bucket_way": 16, "prefetch_dist": 4, "load_factor_pct": 80,
                    "probe_step_mode": 2, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
                }),
                ("v62_w16_vec_pf0_ppf0_lf80", "v62", {
                    "bucket_way": 16, "prefetch_dist": 0, "parent_pf_mode": 0, "load_factor_pct": 80,
                    "probe_step_mode": 2, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
                }),
                ("v62_w16_vec_pf4_ppf0_lf80", "v62", {
                    "bucket_way": 16, "prefetch_dist": 4, "parent_pf_mode": 0, "load_factor_pct": 80,
                    "probe_step_mode": 2, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
                }),
                ("v62_w16_vec_pf4_ppf1_lf80", "v62", {
                    "bucket_way": 16, "prefetch_dist": 4, "parent_pf_mode": 1, "load_factor_pct": 80,
                    "probe_step_mode": 2, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
                }),
                ("v62_w16_lin_pf4_ppf1_lf85", "v62", {
                    "bucket_way": 16, "prefetch_dist": 4, "parent_pf_mode": 1, "load_factor_pct": 85,
                    "probe_step_mode": 0, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
                }),
                ("v62_w8_vec_pf0_ppf0_lf80", "v62", {
                    "bucket_way": 8, "prefetch_dist": 0, "parent_pf_mode": 0, "load_factor_pct": 80,
                    "probe_step_mode": 2, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "hash_fn": 0,
                }),
                ("search_mm_nig_ts_v62", "v62", winners[(sd, "mm_nig_ts_v62")]),
                ("search_mm_nig_ts_onehot_v62", "v62", winners[(sd, "mm_nig_ts_onehot_v62")]),
                ("search_random_1x_multi_v62", "v62", winners[(sd, "random_1x_multi_v62")]),
            ]
            ref_xors = None
            for rep in range(repeats):
                order = cands if (rep % 2 == 0) else list(reversed(cands))
                for cname, kind, cfg in order:
                    if kind == "posix":
                        r = k62.run_vec16_bench(mode="posix_pipe_criu", workers=1, n_ops=n_hold, regime=reg, seed=sd)
                    elif kind == "v61":
                        r = k61.run_pipe16_bench(mode="v61_pipe16_simd16", workers=2, n_ops=n_hold, regime=reg, seed=sd, config=cfg)
                    else:
                        r = k62.run_vec16_bench(mode="v62_vec16_avx512", workers=2, n_ops=n_hold, regime=reg, seed=sd, config=cfg)
                        if rep > 0:
                            steady_mallocs += r["ckpt_malloc_calls"]
                    xors = (r["read_xor_64"], r["ipc_xor_64"], r["recovered_xor_64"])
                    if ref_xors is None:
                        ref_xors = xors
                    elif xors != ref_xors:
                        cross_mismatches += 1
                    meas_rows.append({
                        "seed": sd,
                        "regime": REGIME_NAMES[reg],
                        "repeat": rep,
                        "candidate": cname,
                        "workers": r["workers_used"],
                        "bucket_way": r["bucket_way_used"],
                        "prefetch_dist": r["prefetch_dist_used"],
                        "parent_pf": r.get("parent_pf_used", 0),
                        "n_ops": r["n_ops"],
                        "elapsed_us": round(r["elapsed_us"], 3),
                        "exec_us": round(r["exec_us"], 3),
                        "ipc_us": round(r["ipc_us"], 3),
                        "ckpt_us": round(r["ckpt_us"], 3),
                        "recover_us": round(r["recover_us"], 3),
                        "m_ops_per_sec": round(r["m_ops_per_sec"], 3),
                        "retained_bytes": r["retained_bytes"],
                        "written_bytes": r["written_bytes"],
                        "bucket_overflows": r["bucket_overflows"],
                        "ckpt_slab_allocs": r.get("ckpt_slab_allocs", 0),
                        "ckpt_malloc_calls": r.get("ckpt_malloc_calls", 0),
                        "read_xor_hex": hex(r["read_xor_64"]),
                        "ipc_xor_hex": hex(r["ipc_xor_64"]),
                        "recovered_xor_hex": hex(r["recovered_xor_64"]),
                    })

    meas_csv = os.path.join(out_dir, "measurements-v62.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    print(f"\nCross-kernel mismatches: {cross_mismatches}/{len(meas_rows)} | Steady-state ckpt_malloc_calls: {steady_mallocs}")
    assert cross_mismatches == 0
    assert steady_mallocs == 0

    for reg in (1, 2, 0):
        rname = REGIME_NAMES[reg]
        print(f"\n--- {rname} (N={n_hold}, 14 samples/cand) ---")
        sub = [row for row in meas_rows if row["regime"] == rname]
        p_base = float(np.median([row["elapsed_us"] for row in sub if row["candidate"] == "posix_pipe_criu"]))
        v61_base = float(np.median([row["elapsed_us"] for row in sub if row["candidate"] == "v61_w16_avx512_pf4_lf80"]))
        cand_names = list(dict.fromkeys(row["candidate"] for row in sub))
        for cn in cand_names:
            rs = [row for row in sub if row["candidate"] == cn]
            el = np.array([row["elapsed_us"] for row in rs])
            p50 = float(np.median(el))
            p95 = float(np.percentile(el, 95))
            ex = float(np.median([row["exec_us"] for row in rs]))
            ip = float(np.median([row["ipc_us"] for row in rs]))
            ck = float(np.median([row["ckpt_us"] for row in rs]))
            rc = float(np.median([row["recover_us"] for row in rs]))
            ovf = int(np.median([row["bucket_overflows"] for row in rs]))
            print(
                f"  {cn:28s}: P50={p50:8.2f}us (P95={p95:8.1f}) | "
                f"{p_base/p50:5.2f}x POSIX | {v61_base/p50:4.2f}x v6.1 | "
                f"ex={ex:6.1f} ipc={ip:6.1f} ck={ck:5.1f} rec={rc:6.1f} ovf={ovf}"
            )

    print("\n=== Artifact Checksums (SHA-256 prefix) ===")
    print(f"  measurements-v62.csv         = {_sha12(meas_csv)} ({len(meas_rows)} rows)")
    print(f"  search-v62.csv               = {_sha12(search_csv)} ({len(all_search_rows)} rows)")
    print(f"  gno_v62_vec16_megakernel.cu  = {_sha12(cuda_path)}")
    print(f"  host={platform.machine()} physical_gpu_ready=false")


if __name__ == "__main__":
    main()
