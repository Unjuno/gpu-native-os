"""GPU-Native OS v6.0 (`GNO-SPEC`) Full Experiment, Bucket4-vs-Bucket8 Ablation & CO-MM-TS Policy Search Suite.

Compares POSIX baseline, unmodified v5.9 (`v59_hoist_adapt_lf70`), and v6.0 specialized kernels
(`v60_spec_b4_lin_lf70`, `v60_spec_b4_adapt_lf70`, `v60_spec_b4_adapt_lf80`,
 `v60_spec_b8_adapt_lf70`, `v60_spec_b8_adapt_lf80`) plus equal-budget 18-run policy search
(`co_mm_ts_multi`, `v59_onehot_mm_nig_ts`, `random_1x_multi`) on the identical 10-knob search
space and composite log-cost objective across 3 unseen large-scale holdout regimes
(`N = 184,320`, `E = 8` checkpoints, 14 interleaved samples per candidate).
"""
import csv
import hashlib
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

from experiments.v59.runtime import GnoV59NativeKernel
from experiments.v60.runtime import (
    GnoV60NativeKernel,
    emit_v60_cuda_megakernel,
    eval_spec_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

DOMAINS: Dict[str, Tuple[List[int], str]] = {
    "load_factor_pct": ([55, 70, 80], "lin"),
    "probe_step_mode": ([0, 1, 2], "cat3"),
    "filter_gran": ([1, 2], "bin"),
    "promote_thresh": ([8, 16, 32, 64], "log2"),
    "skew_mult": ([8, 12, 16, 24], "log2"),
    "rho_thresh_pct": ([125, 150, 200], "log2"),
    "pre_promote_rec": ([0, 1], "bin"),
    "headroom_pct": ([105, 120, 140], "lin"),
    "hash_fn": ([0, 1, 2], "cat3"),
    "ipc_ring_bits": ([6, 8, 10], "lin"),
}

SEARCH_SPACE: Dict[str, List[int]] = {k: v[0] for k, v in DOMAINS.items()}
PARAM_NAMES: List[str] = list(SEARCH_SPACE.keys())

BASE_CFG: Dict[str, int] = {
    "load_factor_pct": 70,
    "probe_step_mode": 2,
    "filter_gran": 2,
    "promote_thresh": 16,
    "skew_mult": 12,
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "hash_fn": 0,
    "ipc_ring_bits": 8,
}

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]

# Regular-simplex 2D isotropic contrast for 3-way categoricals
_SIMPLEX3 = [
    (math.sqrt(2.0), 0.0),
    (-1.0 / math.sqrt(2.0), math.sqrt(1.5)),
    (-1.0 / math.sqrt(2.0), -math.sqrt(1.5)),
]

_ORD_STATS: Dict[str, Tuple[float, float]] = {}
for _k, (_vals, _kind) in DOMAINS.items():
    if _kind in ("lin", "log2"):
        _xs = [math.log2(v) if _kind == "log2" else float(v) for v in _vals]
        _mu = sum(_xs) / len(_xs)
        _sd = math.sqrt(sum((x - _mu) ** 2 for x in _xs) / len(_xs))
        _ORD_STATS[_k] = (_mu, _sd)


def _encode_phi_ordinal(cfg: Dict[str, int]) -> List[float]:
    """Compact-ordinal standardized feature vector (d = 12, exact zero mean, unit variance)."""
    phi: List[float] = []
    for k in PARAM_NAMES:
        vals, kind = DOMAINS[k]
        v = cfg[k]
        if kind == "lin":
            mu, sd = _ORD_STATS[k]
            phi.append((float(v) - mu) / sd)
        elif kind == "log2":
            mu, sd = _ORD_STATS[k]
            phi.append((math.log2(v) - mu) / sd)
        elif kind == "bin":
            phi.append(-1.0 if v == vals[0] else 1.0)
        elif kind == "cat3":
            c0, c1 = _SIMPLEX3[vals.index(v)]
            phi.extend((c0, c1))
    return phi


def _encode_psi_hier(phi: List[float], regime: int) -> List[float]:
    """Hierarchical shared + regime-contrast feature vector (d = 26)."""
    is_r0 = 1.0 if regime == 0 else 0.0
    is_r2 = 1.0 - is_r0
    s = 1.0 if regime == 0 else -1.0
    return [is_r0, is_r2] + phi + [s * x for x in phi]


def _encode_phi_onehot(cfg: Dict[str, int]) -> List[float]:
    """v5.9 one-hot feature vector with intercept (d = 29)."""
    phi: List[float] = [1.0]
    for p in PARAM_NAMES:
        val = cfg[p]
        for v in SEARCH_SPACE[p]:
            phi.append(1.0 if val == v else 0.0)
    return phi


PHI_OH_DIM = len(_encode_phi_onehot(BASE_CFG))


def _cholesky(A: List[List[float]]) -> List[List[float]]:
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                L[i][j] = math.sqrt(max(A[i][i] - s, 1e-12))
            else:
                L[i][j] = (A[i][j] - s) / L[j][j]
    return L


def _solve_lower(L: List[List[float]], b: List[float]) -> List[float]:
    n = len(L)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(L[i][j] * y[j] for j in range(i))) / L[i][i]
    return y


def _solve_upper_T(L: List[List[float]], y: List[float]) -> List[float]:
    n = len(L)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(L[j][i] * x[j] for j in range(i + 1, n))) / L[i][i]
    return x


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class COMMTSOptimizer:
    """v6.0 Compact-Ordinal Hierarchical Multi-Regime Minimax Thompson Sampling (d=12, psi=26)."""

    def __init__(
        self,
        candidates: List[Dict[str, int]],
        base_cfg: Dict[str, int],
        seed: int = 0,
        lam_alpha: float = 0.01,
        lam_s: float = 0.75,
        lam_delta: float = 3.0,
        a0: float = 4.0,
        sigma0: float = 0.04,
        eta: float = 0.25,
        beta_ts: float = 0.75,
        tau_nl: float = 0.03,
    ):
        self.rng = random.Random(seed)
        self.candidates = [dict(base_cfg)] + [c for c in candidates if c != base_cfg]
        self.phis = [_encode_phi_ordinal(c) for c in self.candidates]
        self.psis = {r: [_encode_psi_hier(p, r) for p in self.phis] for r in (0, 2)}
        self.d = 26
        self.lam0 = [lam_alpha, lam_alpha] + [lam_s] * 12 + [lam_delta] * 12
        self.a0 = a0
        self.b0 = a0 * (sigma0 ** 2)
        self.eta = eta
        self.beta_ts = beta_ts
        self.tau_nl2 = tau_nl ** 2
        self.obs: List[Tuple[int, int, float]] = []
        self.counts = {0: 0, 2: 0}
        self._fit()

    def _fit(self) -> None:
        d = self.d
        V = [[self.lam0[i] if i == j else 0.0 for j in range(d)] for i in range(d)]
        rhs = [0.0] * d
        for idx, r, y in self.obs:
            psi = self.psis[r][idx]
            for i in range(d):
                rhs[i] += psi[i] * y
                pi = psi[i]
                Vi = V[i]
                for j in range(i + 1):
                    Vi[j] += pi * psi[j]
        for i in range(d):
            for j in range(i + 1, d):
                V[i][j] = V[j][i]
        self.L = _cholesky(V)
        self.mu = _solve_upper_T(self.L, _solve_lower(self.L, rhs))
        self.an = self.a0 + 0.5 * len(self.obs)
        rss = sum((y - _dot(self.psis[r][idx], self.mu)) ** 2 for idx, r, y in self.obs)
        pen = sum(self.lam0[i] * (self.mu[i] ** 2) for i in range(d))
        self.bn = self.b0 + 0.5 * (rss + pen)
        self.sigma2_hat = self.bn / max(self.an - 1.0, 1.0)

    def _quad_inv(self, psi: List[float]) -> float:
        y = _solve_lower(self.L, psi)
        return _dot(y, y)

    def observe(self, cand_idx: int, regime: int, y: float) -> None:
        self.obs.append((cand_idx, regime, y))
        self.counts[regime] += 1
        self._fit()

    def _tcheb(self, y0: float, y2: float) -> float:
        return max(y0, y2) + self.eta * 0.5 * (y0 + y2)

    def _pick_regime(self, cand_idx: int) -> int:
        if self.counts[0] < self.counts[2]:
            return 0
        if self.counts[2] < self.counts[0]:
            return 2
        seen_r = {r for i, r, _ in self.obs if i == cand_idx}
        if 0 in seen_r and 2 not in seen_r:
            return 2
        if 2 in seen_r and 0 not in seen_r:
            return 0
        v0 = self._quad_inv(self.psis[0][cand_idx])
        v2 = self._quad_inv(self.psis[2][cand_idx])
        return 0 if v0 >= v2 else 2

    def suggest(self, step_idx: int) -> Tuple[int, int, str]:
        if step_idx == 0:
            return 0, 0, "anchor"
        if step_idx == 1:
            return 0, 2, "anchor"
        if step_idx < 6:
            r = 0 if step_idx % 2 == 0 else 2
            best_i = max(range(len(self.candidates)), key=lambda i: self._quad_inv(self.psis[r][i]))
            return best_i, r, "d_opt_warm"
        if step_idx >= 16:
            r = 0 if self.counts[0] <= self.counts[2] else 2
            best_i = min(
                range(len(self.candidates)),
                key=lambda i: self._tcheb(_dot(self.psis[0][i], self.mu), _dot(self.psis[2][i], self.mu)),
            )
            return best_i, r, "final_verify"

        means0 = [_dot(p, self.mu) for p in self.psis[0]]
        means2 = [_dot(p, self.mu) for p in self.psis[2]]
        j_best = min(self._tcheb(means0[i], means2[i]) for i in range(len(self.candidates)))
        active: List[int] = []
        for i in range(len(self.candidates)):
            s0 = math.sqrt(self.sigma2_hat * self._quad_inv(self.psis[0][i]))
            s2 = math.sqrt(self.sigma2_hat * self._quad_inv(self.psis[2][i]))
            if self._tcheb(means0[i] - 1.96 * s0, means2[i] - 1.96 * s2) <= j_best:
                active.append(i)
        if not active:
            active = list(range(len(self.candidates)))

        sig2_tilde = self.bn / self.rng.gammavariate(self.an, 1.0)
        z = [self.rng.gauss(0.0, 1.0) for _ in range(self.d)]
        u = _solve_upper_T(self.L, z)
        scale = self.beta_ts * math.sqrt(sig2_tilde)
        w_tilde = [self.mu[j] + scale * u[j] for j in range(self.d)]

        best_i = min(
            active,
            key=lambda i: self._tcheb(_dot(self.psis[0][i], w_tilde), _dot(self.psis[2][i], w_tilde)),
        )
        return best_i, self._pick_regime(best_i), "co_mm_ts"

    def select_final(self) -> Dict[str, int]:
        emp: Dict[Tuple[int, int], List[float]] = {}
        for i, r, y in self.obs:
            emp.setdefault((i, r), []).append(y)
        eval_idxs = sorted({i for i, _, _ in self.obs})

        def shrink_score(i: int) -> float:
            vals = []
            for r in (0, 2):
                y_hat = _dot(self.psis[r][i], self.mu)
                ys = emp.get((i, r))
                if ys:
                    k = len(ys)
                    kappa = (k * self.tau_nl2) / (k * self.tau_nl2 + self.sigma2_hat)
                    y_hat = (1.0 - kappa) * y_hat + kappa * (sum(ys) / k)
                vals.append(y_hat)
            return self._tcheb(vals[0], vals[1])

        best_i = min(eval_idxs, key=shrink_score)
        return dict(self.candidates[best_i])


class NIGLinearBanditV59:
    """v5.9 One-Hot Independent Per-Regime NIG Bandit (d = 29) for fair head-to-head comparison."""

    def __init__(self, d: int, lam0: float = 2.0, a0: float = 2.0, sigma0: float = 0.05):
        self.d = d
        self.mu = [0.0] * d
        self.V = [[(1.0 / lam0) if i == j else 0.0 for j in range(d)] for i in range(d)]
        self.a = a0
        self.b = a0 * (sigma0 ** 2)

    def update(self, phi: List[float], y: float) -> None:
        g = [sum(row[j] * phi[j] for j in range(self.d)) for row in self.V]
        s = 1.0 + sum(phi[j] * g[j] for j in range(self.d))
        e = y - sum(phi[j] * self.mu[j] for j in range(self.d))
        for i in range(self.d):
            self.mu[i] += (e / s) * g[i]
            gi_s = g[i] / s
            for j in range(i, self.d):
                v = self.V[i][j] - gi_s * g[j]
                self.V[i][j] = self.V[j][i] = v
        self.a += 0.5
        self.b += (e * e) / (2.0 * s)

    def sample_weights(self, rng: random.Random, s_min: float = 0.015, s_max: float = 0.5) -> List[float]:
        tau = rng.gammavariate(self.a, 1.0 / max(self.b, 1e-12))
        sigma = math.sqrt(min(s_max * s_max, max(s_min * s_min, 1.0 / max(tau, 1e-12))))
        L = _cholesky(self.V)
        z = [rng.gauss(0.0, 1.0) for _ in range(self.d)]
        return [self.mu[i] + sigma * sum(L[i][k] * z[k] for k in range(i + 1)) for i in range(self.d)]

    def ucb(self, phi: List[float], gamma: float = 0.5) -> float:
        mean = sum(phi[j] * self.mu[j] for j in range(self.d))
        v_phi = [sum(row[j] * phi[j] for j in range(self.d)) for row in self.V]
        var_scale = (self.b / max(self.a, 1e-9)) * (1.0 + sum(phi[j] * v_phi[j] for j in range(self.d)))
        return mean + gamma * math.sqrt(max(var_scale, 1e-12))


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES)


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(SEARCH_SPACE[p]) for p in PARAM_NAMES}


def _mutate_cfg(rng: random.Random, base: Dict[str, int], steps: int = 1) -> Dict[str, int]:
    c = dict(base)
    for _ in range(steps):
        p = rng.choice(PARAM_NAMES)
        c[p] = rng.choice(SEARCH_SPACE[p])
    return c


def _eval_single(k: GnoV60NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_spec_bench(
        mode="v60_spec_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
    )


def _composite_y(rep: Dict[str, Any], base_lat: float, base_wr: float, w_wa: float = 0.20) -> float:
    return (
        math.log(max(rep["elapsed_us"], 1.0) / max(base_lat, 1.0))
        + w_wa * math.log(max(rep["written_bytes"], 1.0) / max(base_wr, 1.0))
    )


def _tchebycheff(y_vec: Dict[int, float], z_star: Dict[int, float], rho: float = 0.1) -> float:
    regs = list(y_vec.keys())
    alpha = 1.0 / len(regs)
    terms = [alpha * (y_vec[r] - z_star[r]) for r in regs]
    return max(terms) + rho * sum(terms)


def _make_search_row(
    seed: int, method: str, run_idx: int, stage: str, regime: int, cfg: Dict[str, int], rep: Dict[str, Any], loss: float
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "method": method,
        "run_idx": run_idx,
        "stage": stage,
        "train_regime": regime,
        "load_factor_pct": cfg["load_factor_pct"],
        "probe_step_mode": cfg["probe_step_mode"],
        "filter_gran": cfg["filter_gran"],
        "promote_thresh": cfg["promote_thresh"],
        "skew_mult": cfg["skew_mult"],
        "rho_thresh_pct": cfg["rho_thresh_pct"],
        "pre_promote_rec": cfg["pre_promote_rec"],
        "headroom_pct": cfg["headroom_pct"],
        "hash_fn": cfg["hash_fn"],
        "ipc_ring_bits": cfg["ipc_ring_bits"],
        "elapsed_us": round(rep["elapsed_us"], 3),
        "written_bytes": rep["written_bytes"],
        "bucket_overflows": rep["bucket_overflows"],
        "loss": round(loss, 4),
    }


def run_policy_search(
    k: GnoV60NativeKernel, seeds: List[int], budget_runs: int = 18
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float]]:
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    methods = ("co_mm_ts_multi", "v59_onehot_mm_nig_ts", "random_1x_multi")
    wall_ms: Dict[str, float] = {m: 0.0 for m in methods}
    distinct_cfgs: Dict[str, List[int]] = {m: [] for m in methods}
    train_regimes = [0, 2]
    mini_n = 24_000

    for seed in seeds:
        train_seed = seed + 100
        # Establish shared regime anchors for identical dimensionless log-cost scaling
        base_lat: Dict[int, float] = {}
        base_wr: Dict[int, float] = {}
        for r in train_regimes:
            b_rep = _eval_single(k, BASE_CFG, regime=r, n_ops=mini_n, seed=train_seed)
            base_lat[r] = b_rep["elapsed_us"]
            base_wr[r] = float(b_rep["written_bytes"])

        # 1) v6.0 CO-MM-TS (Compact-Ordinal d=12, Hierarchical Shared+Delta NIG, D-Opt Warm-Start, 2-Run Finalist Verify)
        t0 = time.perf_counter()
        pool_rng = random.Random(seed * 131 + 1)
        cand_pool = [_sample_random_cfg(pool_rng) for _ in range(512)]
        opt = COMMTSOptimizer(cand_pool, BASE_CFG, seed=seed * 131 + 2)
        seen_co = set()
        for step in range(budget_runs):
            c_idx, r, stage = opt.suggest(step)
            cfg = opt.candidates[c_idx]
            rep = _eval_single(k, cfg, regime=r, n_ops=mini_n, seed=train_seed)
            y = _composite_y(rep, base_lat[r], base_wr[r])
            opt.observe(c_idx, r, y)
            seen_co.add(_cfg_key(cfg))
            rows.append(_make_search_row(seed, "co_mm_ts_multi", step, stage, r, cfg, rep, y))
        winners[(seed, "co_mm_ts_multi")] = opt.select_final()
        wall_ms["co_mm_ts_multi"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["co_mm_ts_multi"].append(len(seen_co))

        # 2) v5.9 One-Hot MM-NIG-TS (d=29, independent per-regime NIG, UCB final selection)
        t0 = time.perf_counter()
        rng = random.Random(seed * 131 + 3)
        models = {r: NIGLinearBanditV59(PHI_OH_DIM, lam0=2.0, a0=2.0, sigma0=0.05) for r in train_regimes}
        obs_by_cfg: Dict[Tuple[int, ...], Dict[int, float]] = {}
        cfg_by_key: Dict[Tuple[int, ...], Dict[str, int]] = {}
        min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
        runs_used = 0

        def _eval_oh(cfg: Dict[str, int], reg: int, stage: str) -> float:
            nonlocal runs_used
            rep = _eval_single(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed)
            y = _composite_y(rep, base_lat[reg], base_wr[reg])
            models[reg].update(_encode_phi_onehot(cfg), y)
            ck = _cfg_key(cfg)
            cfg_by_key[ck] = dict(cfg)
            obs_by_cfg.setdefault(ck, {})[reg] = y
            if y < min_y[reg]:
                min_y[reg] = y
            rows.append(_make_search_row(seed, "v59_onehot_mm_nig_ts", runs_used, stage, reg, cfg, rep, y))
            runs_used += 1
            return y

        for r in train_regimes:
            _eval_oh(BASE_CFG, r, "anchor")
        warm_cfgs = [dict(BASE_CFG)]
        for _ in range(3):
            pool = [_sample_random_cfg(rng) for _ in range(32)]
            best_c = max(pool, key=lambda c: min(sum(1 for p in PARAM_NAMES if c[p] != w[p]) for w in warm_cfgs))
            warm_cfgs.append(best_c)
            for r in train_regimes:
                _eval_oh(best_c, r, "warm_start")

        while runs_used < budget_runs:
            rem = budget_runs - runs_used
            zs = {r: min_y[r] - 0.01 for r in train_regimes}
            full_keys = [ck for ck, ym in obs_by_cfg.items() if len(ym) == 2]
            j_best = min(_tchebycheff(obs_by_cfg[ck], zs, rho=0.1) for ck in full_keys)
            if rem == 1:
                partial = [ck for ck, ym in obs_by_cfg.items() if len(ym) == 1]
                if partial:
                    best_pk = min(partial, key=lambda ck: next(iter(obs_by_cfg[ck].values())))
                    missing_r = [r for r in train_regimes if r not in obs_by_cfg[best_pk]][0]
                    _eval_oh(cfg_by_key[best_pk], missing_r, "last_complete")
                else:
                    best_fk = min(full_keys, key=lambda ck: _tchebycheff(obs_by_cfg[ck], zs, rho=0.1))
                    _eval_oh(cfg_by_key[best_fk], train_regimes[0], "last_verify")
                break
            w_samp = {r: models[r].sample_weights(rng) for r in train_regimes}
            full_keys.sort(key=lambda ck: _tchebycheff(obs_by_cfg[ck], zs, rho=0.1))
            top_cfgs = [cfg_by_key[ck] for ck in full_keys[:3]]
            seen_full = set(full_keys)
            cpool = []
            for _ in range(96):
                c = _sample_random_cfg(rng)
                if _cfg_key(c) not in seen_full:
                    cpool.append(c)
            for _ in range(96):
                c = _mutate_cfg(rng, rng.choice(top_cfgs), steps=rng.choice([1, 2]))
                if _cfg_key(c) not in seen_full:
                    cpool.append(c)
            best_cand, best_pj, best_py = cpool[0], float("inf"), {}
            for c in cpool:
                phi = _encode_phi_onehot(c)
                py = {r: _dot(phi, w_samp[r]) for r in train_regimes}
                pj = _tchebycheff(py, zs, rho=0.1)
                if pj < best_pj:
                    best_pj, best_cand, best_py = pj, c, py
            r_first = max(train_regimes, key=lambda r: 0.5 * (best_py[r] - zs[r]))
            r_second = [r for r in train_regimes if r != r_first][0]
            y_first = _eval_oh(best_cand, r_first, "mm_ts_first")
            zs_now = {r: min_y[r] - 0.01 for r in train_regimes}
            if 0.5 * (y_first - zs_now[r_first]) <= j_best + 0.02 and runs_used < budget_runs:
                _eval_oh(best_cand, r_second, "mm_ts_second")

        zs_final = {r: min_y[r] - 0.01 for r in train_regimes}
        full_keys = [ck for ck, ym in obs_by_cfg.items() if len(ym) == 2]
        best_oh_k = min(
            full_keys,
            key=lambda ck: _tchebycheff(
                {r: models[r].ucb(_encode_phi_onehot(cfg_by_key[ck]), gamma=0.5) for r in train_regimes},
                zs_final,
                rho=0.1,
            ),
        )
        winners[(seed, "v59_onehot_mm_nig_ts")] = dict(cfg_by_key[best_oh_k])
        wall_ms["v59_onehot_mm_nig_ts"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["v59_onehot_mm_nig_ts"].append(len(obs_by_cfg))

        # 3) random_1x_multi (9 random pairs = 18 runs, identical composite objective)
        t0 = time.perf_counter()
        rng = random.Random(seed * 131 + 4)
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_min_y = {r: 0.0 for r in train_regimes}
        r_run = 0
        for _ in range(budget_runs // 2):
            cfg = _sample_random_cfg(rng)
            ymap: Dict[int, float] = {}
            for r in train_regimes:
                rep = _eval_single(k, cfg, regime=r, n_ops=mini_n, seed=train_seed)
                y = _composite_y(rep, base_lat[r], base_wr[r])
                ymap[r] = y
                if y < r_min_y[r]:
                    r_min_y[r] = y
                rows.append(_make_search_row(seed, "random_1x_multi", r_run, "random_pair", r, cfg, rep, y))
                r_run += 1
            rand_obs.append((cfg, ymap))
        rzs = {r: r_min_y[r] - 0.01 for r in train_regimes}
        best_rcfg = min(rand_obs, key=lambda item: _tchebycheff(item[1], rzs, rho=0.1))[0]
        winners[(seed, "random_1x_multi")] = dict(best_rcfg)
        wall_ms["random_1x_multi"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["random_1x_multi"].append(len(rand_obs))

    avg_distinct = {m: round(sum(v) / len(v), 1) for m, v in distinct_cfgs.items()}
    return winners, rows, wall_ms, avg_distinct


def run_experiment() -> None:
    t_start = time.perf_counter()
    k59 = GnoV59NativeKernel()
    k60 = GnoV60NativeKernel()
    try:
        seeds = [3001, 3002]
        repeats = 7
        n_ops = 184_320

        # Warmup both persistent pools (park v59 worker before v60 search)
        k59.run_hoist_bench(mode="v59_hoist_simd4", workers=2, n_ops=9_600, regime=1, seed=3001)
        time.sleep(0.005)
        k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=9_600, regime=1, seed=3001)
        k60.run_spec_bench(mode="v60_spec_b8", workers=2, n_ops=9_600, regime=1, seed=3001)

        winners, search_rows, wall_ms, avg_distinct = run_policy_search(k60, seeds=seeds, budget_runs=18)

        search_csv = os.path.join(OUT_DIR, "search-v60.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_adapt70 = dict(BASE_CFG, load_factor_pct=70, probe_step_mode=2)
        cfg_adapt80 = dict(BASE_CFG, load_factor_pct=80, probe_step_mode=2)
        cfg_lin70 = dict(BASE_CFG, load_factor_pct=70, probe_step_mode=0)

        meas_rows: List[Dict[str, Any]] = []
        mismatches = 0
        total_checked = 0

        for regime, rname in HOLDOUT_REGIMES:
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_adapt70),
                    ("v59_hoist_adapt_lf70", "v59", cfg_adapt70),
                    ("v60_spec_b4_lin_lf70", "v60_b4", cfg_lin70),
                    ("v60_spec_b4_adapt_lf70", "v60_b4", cfg_adapt70),
                    ("v60_spec_b4_adapt_lf80", "v60_b4", cfg_adapt80),
                    ("v60_spec_b8_adapt_lf70", "v60_b8", cfg_adapt70),
                    ("v60_spec_b8_adapt_lf80", "v60_b8", cfg_adapt80),
                    ("search_co_mm_ts_multi", "v60_b4", winners[(seed, "co_mm_ts_multi")]),
                    ("search_v59_onehot_ts", "v60_b4", winners[(seed, "v59_onehot_mm_nig_ts")]),
                    ("search_random_1x_multi", "v60_b4", winners[(seed, "random_1x_multi")]),
                ]
                prev_pool = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        cur_pool = "v59" if eng == "v59" else ("posix" if eng == "posix" else "v60")
                        if prev_pool is not None and cur_pool != prev_pool and prev_pool in ("v59", "v60"):
                            time.sleep(0.005)
                        prev_pool = cur_pool
                        if eng == "posix":
                            r = k60.run_spec_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v59":
                            r = k59.run_hoist_bench(mode="v59_hoist_simd4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60_b8":
                            r = k60.run_spec_bench(mode="v60_spec_b8", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

                        if ref_read is None:
                            ref_read = r["read_xor_64"]
                            ref_ipc = r["ipc_xor_64"]
                            ref_rec = r["recovered_xor_64"]
                        else:
                            if (
                                r["read_xor_64"] != ref_read
                                or r["ipc_xor_64"] != ref_ipc
                                or r["recovered_xor_64"] != ref_rec
                            ):
                                mismatches += 1
                        total_checked += 1

                        meas_rows.append({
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
                            "ckpt_alloc_calls": r.get("ckpt_alloc_calls", 0),
                            "bucket_overflows": r.get("bucket_overflows", 0),
                            "adaptive_quad_selected": r.get("adaptive_quad_selected", 0),
                            "avx512_mix_batches": r.get("avx512_mix_batches", 0),
                            "pages_promoted_exec": r["pages_promoted_exec"],
                            "pages_promoted_rec": r["pages_promoted_rec"],
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })

        oracle_mismatches = 0
        for regime, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_spec_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                for mode in ("v60_spec_b4", "v60_spec_b8"):
                    r = k60.run_spec_bench(
                        mode=mode, workers=2, n_ops=9_600, regime=regime, seed=seed, config=cfg_adapt70
                    )
                    if (
                        r["read_xor_64"] != o["read_xor_64"]
                        or r["ipc_xor_64"] != o["ipc_xor_64"]
                        or r["recovered_xor_64"] != o["recovered_xor_64"]
                    ):
                        oracle_mismatches += 1

        meas_csv = os.path.join(OUT_DIR, "measurements-v60.csv")
        with open(meas_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
            writer.writeheader()
            writer.writerows(meas_rows)

        cu_path = os.path.join(OUT_DIR, "gno_v60_spec_megakernel.cu")
        cu_sha = emit_v60_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-SPEC v6.0 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/12"
        )
        print(
            f"SHA256: measurements-v60.csv={_sha(meas_csv)} ({len(meas_rows)} rows), "
            f"search-v60.csv={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print("Search wall_ms:", {m: round(v, 1) for m, v in wall_ms.items()}, "| avg_distinct_cfgs:", avg_distinct)
        for seed in seeds:
            for m in ("co_mm_ts_multi", "v59_onehot_mm_nig_ts", "random_1x_multi"):
                w_cfg = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:20s}: lf={w_cfg['load_factor_pct']} pstep={w_cfg['probe_step_mode']} "
                    f"gran={w_cfg['filter_gran']} pt={w_cfg['promote_thresh']} sk={w_cfg['skew_mult']} "
                    f"rho={w_cfg['rho_thresh_pct']} hfn={w_cfg['hash_fn']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v59_hoist_adapt_lf70",
            "v60_spec_b4_lin_lf70",
            "v60_spec_b4_adapt_lf70",
            "v60_spec_b4_adapt_lf80",
            "v60_spec_b8_adapt_lf70",
            "v60_spec_b8_adapt_lf80",
            "search_co_mm_ts_multi",
            "search_v59_onehot_ts",
            "search_random_1x_multi",
        )
        for _, rname in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = [row for row in meas_rows if row["regime"] == rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v59 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v59_hoist_adapt_lf70")
            for cname in cand_order:
                crows = [r for r in sub if r["candidate"] == cname]
                els = sorted(r["elapsed_us"] for r in crows)
                p50 = statistics.median(els)
                p95 = els[min(len(els) - 1, int(0.95 * (len(els) - 1)))]
                p99 = els[-1]
                iqr = els[10] - els[3]
                ex = statistics.median(r["exec_us"] for r in crows)
                ip = statistics.median(r["ipc_us"] for r in crows)
                ck = statistics.median(r["ckpt_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                ov = int(statistics.median(r["bucket_overflows"] for r in crows))
                wr = int(statistics.median(r["written_bytes"] for r in crows))
                print(
                    f"  {cname:24s} P50={p50:9.2f}us P95={p95:8.1f} P99={p99:8.1f} (IQR={iqr:5.1f}) "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v59/p50:4.2f}x v59) "
                    f"exec={ex:6.1f} ipc={ip:5.1f} ckpt={ck:5.1f} rec={rc:5.1f} ovf={ov:5d} wr={wr}"
                )
    finally:
        k60.close()
        k59.close()


if __name__ == "__main__":
    run_experiment()
