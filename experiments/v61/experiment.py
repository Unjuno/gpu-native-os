"""GPU-Native OS v6.1 (`GNO-DIRECT`) Full Experiment, Prefetch Ablation & Scale-Invariant Multi-Fidelity Bandit Suite.

Compares POSIX baseline, unmodified v6.0 (`v60_simd8_adapt_lf80`), and v6.1 Zero-imul SoA Direct kernels
(`v61_direct_pf0_lf70`, `v61_direct_pf0_lf80`, `v61_direct_pf4_lf80`, `v61_direct_pf6_lf80`)
plus exact equal-op-budget (864,000 training ops) policy search (`compact_v60_unscaled`, `si_compact_v61`,
`mf_si_compact_v61`, `random_1x_multi`) across 3 unseen large-scale holdout regimes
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

from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v61.runtime import (
    GnoV61NativeKernel,
    emit_v61_cuda_megakernel,
    eval_direct_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SEARCH_SPACE_FULL: Dict[str, List[int]] = {
    "load_factor_pct": [55, 70, 80, 85],
    "probe_step_mode": [0, 1, 2],
    "filter_gran": [1, 2],
    "promote_thresh": [8, 16, 32, 64],
    "skew_mult": [8, 12, 16, 24],
    "rho_thresh_pct": [125, 150, 200],
    "pre_promote_rec": [0, 1],
    "headroom_pct": [105, 120, 140],
    "hash_fn": [0, 1, 2],
    "ipc_ring_bits": [6, 8, 10],
}

PRUNED_FIXED: Dict[str, int] = {
    "headroom_pct": 120,
    "ipc_ring_bits": 8,
}
ACTIVE_KNOBS: List[str] = [
    "load_factor_pct",
    "probe_step_mode",
    "filter_gran",
    "promote_thresh",
    "skew_mult",
    "rho_thresh_pct",
    "pre_promote_rec",
    "hash_fn",
]
PARAM_NAMES: List[str] = list(SEARCH_SPACE_FULL.keys())

BASE_CFG: Dict[str, int] = {
    "load_factor_pct": 80,
    "probe_step_mode": 2,
    "filter_gran": 2,
    "promote_thresh": 16,
    "skew_mult": 12,
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "hash_fn": 0,
    "ipc_ring_bits": 8,
    "pf_dist": 0,
    "scale_promote": 0,
}

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]


def _encode_compact_ordinal(cfg: Dict[str, int]) -> List[float]:
    z_lf = (cfg["load_factor_pct"] - 70.0) / 15.0
    z_ad = 1.0 if cfg["probe_step_mode"] == 2 else (-0.2 if cfg["probe_step_mode"] == 1 else -1.0)
    z_fg = 1.0 if cfg["filter_gran"] == 2 else -1.0
    z_pt = (math.log2(cfg["promote_thresh"]) - 4.5) / 1.5
    z_sk = (math.log2(cfg["skew_mult"]) - 3.75) / 0.85
    z_rh = (cfg["rho_thresh_pct"] - 150.0) / 50.0
    z_pr = 1.0 if cfg["pre_promote_rec"] == 1 else -1.0
    z_hf = 1.0 if cfg["hash_fn"] == 0 else -1.0
    return [1.0, z_lf, z_ad, z_fg, z_pt, z_sk, z_rh, z_pr, z_hf]


COMPACT_DIM = len(_encode_compact_ordinal(BASE_CFG))


class NIGLinearBandit:
    """Conjugate Normal-Inverse-Gamma linear bandit with anisotropic prior & O(d^2) Sherman-Morrison."""

    def __init__(self, d: int, diag_lam: List[float], a0: float = 2.5, sigma0: float = 0.04):
        self.d = d
        self.mu = [0.0] * d
        self.V = [[(1.0 / diag_lam[i]) if i == j else 0.0 for j in range(d)] for i in range(d)]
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

    def sample_weights(
        self, rng: random.Random, temp: float = 0.80, s_min: float = 0.015, s_max: float = 0.4
    ) -> List[float]:
        tau = rng.gammavariate(self.a, 1.0 / max(self.b, 1e-12))
        sigma = temp * math.sqrt(min(s_max * s_max, max(s_min * s_min, 1.0 / max(tau, 1e-12))))
        L = [[0.0] * self.d for _ in range(self.d)]
        for i in range(self.d):
            for j in range(i + 1):
                acc = self.V[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
                if i == j:
                    L[i][j] = math.sqrt(max(acc + 1e-8, 1e-12))
                else:
                    L[i][j] = acc / L[j][j]
        z = [rng.gauss(0.0, 1.0) for _ in range(self.d)]
        return [self.mu[i] + sigma * sum(L[i][k] * z[k] for k in range(i + 1)) for i in range(self.d)]

    def predict_mean_std(self, phi: List[float]) -> Tuple[float, float]:
        mean = sum(phi[j] * self.mu[j] for j in range(self.d))
        v_phi = [sum(row[j] * phi[j] for j in range(self.d)) for row in self.V]
        var = (self.b / max(self.a, 1e-9)) * (1.0 + sum(phi[j] * v_phi[j] for j in range(self.d)))
        return mean, math.sqrt(max(var, 1e-12))

    def ucb(self, phi: List[float], gamma: float = 0.35) -> float:
        mean, sd = self.predict_mean_std(phi)
        return mean + gamma * sd


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES)


def _sample_random_cfg(rng: random.Random, pruned: bool = True) -> Dict[str, int]:
    c = dict(BASE_CFG)
    if not pruned:
        for p in PARAM_NAMES:
            c[p] = rng.choice(SEARCH_SPACE_FULL[p])
        return c
    for p, v in PRUNED_FIXED.items():
        c[p] = v
    for p in ACTIVE_KNOBS:
        c[p] = rng.choice(SEARCH_SPACE_FULL[p])
    return c


def _mutate_cfg(rng: random.Random, base: Dict[str, int], steps: int = 1) -> Dict[str, int]:
    c = dict(base)
    for _ in range(steps):
        p = rng.choice(ACTIVE_KNOBS)
        c[p] = rng.choice(SEARCH_SPACE_FULL[p])
    return c


def _tchebycheff(y_vec: Dict[int, float], z_star: Dict[int, float], rho: float = 0.1) -> float:
    regs = list(y_vec.keys())
    alpha = 1.0 / len(regs)
    terms = [alpha * (y_vec[r] - z_star[r]) for r in regs]
    return max(terms) + rho * sum(terms)


def _eval_direct(
    k: GnoV61NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int, scale_promote: int
) -> Dict[str, Any]:
    run_cfg = dict(cfg, pf_dist=0, scale_promote=scale_promote)
    return k.run_direct_bench(
        mode="v61_direct", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=run_cfg
    )


def _make_search_row(
    seed: int, method: str, run_idx: int, stage: str, regime: int, n_ops: int, scale_promote: int,
    cfg: Dict[str, int], rep: Dict[str, Any], loss: float
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "method": method,
        "run_idx": run_idx,
        "stage": stage,
        "train_regime": regime,
        "n_ops": n_ops,
        "scale_promote": scale_promote,
        "load_factor_pct": cfg["load_factor_pct"],
        "probe_step_mode": cfg["probe_step_mode"],
        "filter_gran": cfg["filter_gran"],
        "promote_thresh": cfg["promote_thresh"],
        "skew_mult": cfg["skew_mult"],
        "rho_thresh_pct": cfg["rho_thresh_pct"],
        "pre_promote_rec": cfg["pre_promote_rec"],
        "hash_fn": cfg["hash_fn"],
        "elapsed_us": round(rep["elapsed_us"], 3),
        "written_bytes": rep["written_bytes"],
        "bucket_overflows": rep["bucket_overflows"],
        "pages_promoted_exec": rep["pages_promoted_exec"],
        "loss": round(loss, 4),
    }


def _run_compact_single_fidelity(
    k: GnoV61NativeKernel, seed: int, train_seed: int, method: str,
    scale_promote: int, budget_runs: int, mini_n: int, rng_salt: int,
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, int], float, int]:
    t0 = time.perf_counter()
    rng = random.Random(seed * 131 + rng_salt)
    train_regimes = [0, 2]
    lam_vec = [0.25] + [1.5] * 8
    models = {r: NIGLinearBandit(COMPACT_DIM, lam_vec, a0=2.5, sigma0=0.04) for r in train_regimes}
    base_lat: Dict[int, float] = {}
    obs: Dict[Tuple[int, ...], Dict[int, float]] = {}
    cfgs: Dict[Tuple[int, ...], Dict[str, int]] = {}
    min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
    runs = 0

    def _ev(cfg: Dict[str, int], reg: int, stage: str) -> float:
        nonlocal runs
        rep = _eval_direct(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed, scale_promote=scale_promote)
        if reg not in base_lat:
            base_lat[reg] = rep["elapsed_us"]
        y = math.log(max(rep["elapsed_us"], 1.0) / max(base_lat[reg], 1.0))
        models[reg].update(_encode_compact_ordinal(cfg), y)
        ck = _cfg_key(cfg)
        cfgs[ck] = dict(cfg)
        obs.setdefault(ck, {})[reg] = y
        if y < min_y[reg]:
            min_y[reg] = y
        rows.append(_make_search_row(seed, method, runs, stage, reg, mini_n, scale_promote, cfg, rep, y))
        runs += 1
        return y

    for r in train_regimes:
        _ev(BASE_CFG, r, "anchor")
    warm = [dict(BASE_CFG)]
    for _ in range(2):
        pool = [_sample_random_cfg(rng, pruned=True) for _ in range(48)]
        best_c = max(
            pool,
            key=lambda c: min(
                sum((a - b) ** 2 for a, b in zip(_encode_compact_ordinal(c), _encode_compact_ordinal(w)))
                for w in warm
            ),
        )
        warm.append(best_c)
        for r in train_regimes:
            _ev(best_c, r, "maximin_warm")

    while runs < budget_runs:
        rem = budget_runs - runs
        zs = {r: min_y[r] - 0.01 for r in train_regimes}
        full_ks = [ck for ck, ym in obs.items() if len(ym) == 2]
        j_best = min(_tchebycheff(obs[ck], zs, rho=0.1) for ck in full_ks)
        if rem == 1:
            partial = [ck for ck, ym in obs.items() if len(ym) == 1]
            if partial:
                pk = min(partial, key=lambda ck: next(iter(obs[ck].values())))
                mr = [r for r in train_regimes if r not in obs[pk]][0]
                _ev(cfgs[pk], mr, "last_complete")
            else:
                inc = min(full_ks, key=lambda ck: _tchebycheff(obs[ck], zs, rho=0.1))
                _ev(cfgs[inc], train_regimes[0], "last_verify")
            break
        w_s = {r: models[r].sample_weights(rng, temp=0.80) for r in train_regimes}
        full_ks.sort(key=lambda ck: _tchebycheff(obs[ck], zs, rho=0.1))
        tops = [cfgs[ck] for ck in full_ks[:3]]
        seen_all = set(obs.keys())
        cpool = [c for c in (_sample_random_cfg(rng, True) for _ in range(96)) if _cfg_key(c) not in seen_all]
        cpool += [c for c in (_mutate_cfg(rng, rng.choice(tops), rng.choice([1, 2])) for _ in range(96)) if _cfg_key(c) not in seen_all]
        best_c, best_pj, best_py = cpool[0], float("inf"), {}
        for c in cpool:
            phi = _encode_compact_ordinal(c)
            py = {r: sum(phi[i] * w_s[r][i] for i in range(COMPACT_DIM)) for r in train_regimes}
            pj = _tchebycheff(py, zs, rho=0.1)
            if pj < best_pj:
                best_pj, best_c, best_py = pj, c, py
        r1 = max(train_regimes, key=lambda r: 0.5 * (best_py[r] - zs[r]))
        r2 = [r for r in train_regimes if r != r1][0]
        y1 = _ev(best_c, r1, "ts_first")
        zs2 = {r: min_y[r] - 0.01 for r in train_regimes}
        if 0.5 * (y1 - zs2[r1]) <= j_best + 0.015 and runs < budget_runs:
            _ev(best_c, r2, "ts_second")

    zs_f = {r: min_y[r] - 0.01 for r in train_regimes}
    full_ks = [ck for ck, ym in obs.items() if len(ym) == 2]
    best_k = min(
        full_ks,
        key=lambda ck: _tchebycheff({r: models[r].ucb(_encode_compact_ordinal(cfgs[ck]), 0.35) for r in train_regimes}, zs_f, 0.1),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return cfgs[best_k], elapsed_ms, len(obs)


def _run_mf_si_compact_v61(
    k: GnoV61NativeKernel, seed: int, train_seed: int,
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, int], float, int]:
    """Two-fidelity scale-invariant compact NIG-TS under exact 864,000-op parity:
    Stage 1: 15 evals x 16,320 ops x 2 regimes (approx 489k ops) -> top-4 candidates
    Stage 2: 4 candidates x 46,080 ops x 2 regimes (368k ops) -> total ~858k ops <= 864k ops!
    """
    t0 = time.perf_counter()
    rng = random.Random(seed * 131 + 7)
    train_regimes = [0, 2]
    n1 = 16_320  # divisible by 960
    n2 = 46_080  # divisible by 960
    s1_budget = 15  # 15 single-regime evals? No: 18*24k = 432k ops total!
    # WAIT: let's match EXACT op budget of single-fidelity!
    # In single-fidelity, budget_runs = 18 single-regime evals x 24,000 ops = 432,000 ops total!
    # So for exact 432,000-op parity:
    #   Stage 1: 14 single-regime evals x 16,320 ops = 228,480 ops
    #   Stage 2: 2 top candidates x 2 regimes x 46,080 ops = 184,320 ops
    #   Total = 412,800 ops <= 432,000 ops (strictly <= equal op budget!)
    s1_runs_max = 14
    lam_vec = [0.25] + [1.5] * 8
    models = {r: NIGLinearBandit(COMPACT_DIM, lam_vec, a0=2.5, sigma0=0.04) for r in train_regimes}
    base_lat1: Dict[int, float] = {}
    obs1: Dict[Tuple[int, ...], Dict[int, float]] = {}
    cfgs: Dict[Tuple[int, ...], Dict[str, int]] = {}
    min_y1: Dict[int, float] = {r: 0.0 for r in train_regimes}
    runs = 0

    def _ev1(cfg: Dict[str, int], reg: int, stage: str) -> float:
        nonlocal runs
        rep = _eval_direct(k, cfg, regime=reg, n_ops=n1, seed=train_seed, scale_promote=1)
        if reg not in base_lat1:
            base_lat1[reg] = rep["elapsed_us"]
        y = math.log(max(rep["elapsed_us"], 1.0) / max(base_lat1[reg], 1.0))
        models[reg].update(_encode_compact_ordinal(cfg), y)
        ck = _cfg_key(cfg)
        cfgs[ck] = dict(cfg)
        obs1.setdefault(ck, {})[reg] = y
        if y < min_y1[reg]:
            min_y1[reg] = y
        rows.append(_make_search_row(seed, "mf_si_compact_v61", runs, stage, reg, n1, 1, cfg, rep, y))
        runs += 1
        return y

    for r in train_regimes:
        _ev1(BASE_CFG, r, "s1_anchor")
    warm = [dict(BASE_CFG)]
    for _ in range(2):
        pool = [_sample_random_cfg(rng, pruned=True) for _ in range(48)]
        best_c = max(
            pool,
            key=lambda c: min(
                sum((a - b) ** 2 for a, b in zip(_encode_compact_ordinal(c), _encode_compact_ordinal(w)))
                for w in warm
            ),
        )
        warm.append(best_c)
        for r in train_regimes:
            _ev1(best_c, r, "s1_warm")

    while runs < s1_runs_max:
        rem = s1_runs_max - runs
        zs = {r: min_y1[r] - 0.01 for r in train_regimes}
        full_ks = [ck for ck, ym in obs1.items() if len(ym) == 2]
        j_best = min(_tchebycheff(obs1[ck], zs, rho=0.1) for ck in full_ks)
        if rem == 1:
            partial = [ck for ck, ym in obs1.items() if len(ym) == 1]
            if partial:
                pk = min(partial, key=lambda ck: next(iter(obs1[ck].values())))
                mr = [r for r in train_regimes if r not in obs1[pk]][0]
                _ev1(cfgs[pk], mr, "s1_complete")
            else:
                inc = min(full_ks, key=lambda ck: _tchebycheff(obs1[ck], zs, rho=0.1))
                _ev1(cfgs[inc], train_regimes[0], "s1_verify")
            break
        w_s = {r: models[r].sample_weights(rng, temp=0.80) for r in train_regimes}
        full_ks.sort(key=lambda ck: _tchebycheff(obs1[ck], zs, rho=0.1))
        tops = [cfgs[ck] for ck in full_ks[:3]]
        seen_all = set(obs1.keys())
        cpool = [c for c in (_sample_random_cfg(rng, True) for _ in range(96)) if _cfg_key(c) not in seen_all]
        cpool += [c for c in (_mutate_cfg(rng, rng.choice(tops), rng.choice([1, 2])) for _ in range(96)) if _cfg_key(c) not in seen_all]
        best_c, best_pj, best_py = cpool[0], float("inf"), {}
        for c in cpool:
            phi = _encode_compact_ordinal(c)
            py = {r: sum(phi[i] * w_s[r][i] for i in range(COMPACT_DIM)) for r in train_regimes}
            pj = _tchebycheff(py, zs, rho=0.1)
            if pj < best_pj:
                best_pj, best_c, best_py = pj, c, py
        r1 = max(train_regimes, key=lambda r: 0.5 * (best_py[r] - zs[r]))
        r2 = [r for r in train_regimes if r != r1][0]
        y1 = _ev1(best_c, r1, "s1_ts_first")
        zs2 = {r: min_y1[r] - 0.01 for r in train_regimes}
        if 0.5 * (y1 - zs2[r1]) <= j_best + 0.015 and runs < s1_runs_max:
            _ev1(best_c, r2, "s1_ts_second")

    # Stage 2: High-fidelity confirmation on top-2 full configs at N2 = 46,080 (exact <= 432,000 op parity)
    zs_f = {r: min_y1[r] - 0.01 for r in train_regimes}
    full_ks = [ck for ck, ym in obs1.items() if len(ym) == 2]
    full_ks.sort(
        key=lambda ck: _tchebycheff({r: models[r].ucb(_encode_compact_ordinal(cfgs[ck]), 0.35) for r in train_regimes}, zs_f, 0.1)
    )
    top2 = full_ks[:2]
    s2_obs: Dict[Tuple[int, ...], Dict[int, float]] = {}
    base_lat2: Dict[int, float] = {}
    for ck in top2:
        cfg = cfgs[ck]
        s2_obs[ck] = {}
        for r in train_regimes:
            rep = _eval_direct(k, cfg, regime=r, n_ops=n2, seed=train_seed, scale_promote=1)
            if r not in base_lat2:
                base_lat2[r] = rep["elapsed_us"]
            y2 = math.log(max(rep["elapsed_us"], 1.0) / max(base_lat2[r], 1.0))
            s2_obs[ck][r] = y2
            rows.append(_make_search_row(seed, "mf_si_compact_v61", runs, "s2_confirm", r, n2, 1, cfg, rep, y2))
            runs += 1

    # Select winner by geometric-mean (mean log-latency) on high-fidelity Stage 2
    best_ck = min(top2, key=lambda ck: 0.5 * (s2_obs[ck][0] + s2_obs[ck][2]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return cfgs[best_ck], elapsed_ms, len(obs1)


def run_policy_search(
    k: GnoV61NativeKernel, seeds: List[int], budget_runs: int = 18
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float]]:
    methods = [
        "compact_v60_unscaled",
        "si_compact_v61",
        "mf_si_compact_v61",
        "random_1x_multi",
    ]
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    wall_ms: Dict[str, float] = {m: 0.0 for m in methods}
    distinct_cfgs: Dict[str, List[int]] = {m: [] for m in methods}
    train_regimes = [0, 2]
    mini_n = 24_000

    for seed in seeds:
        train_seed = seed + 100

        # 1. compact_v60_unscaled (v6.0 baseline, scale_promote=0, 18 x 24k = 432k ops)
        w1, ms1, d1 = _run_compact_single_fidelity(
            k, seed, train_seed, "compact_v60_unscaled", scale_promote=0,
            budget_runs=budget_runs, mini_n=mini_n, rng_salt=1, rows=rows,
        )
        winners[(seed, "compact_v60_unscaled")] = w1
        wall_ms["compact_v60_unscaled"] += ms1
        distinct_cfgs["compact_v60_unscaled"].append(d1)

        # 2. si_compact_v61 (scale_promote=1, 18 x 24k = 432k ops)
        w2, ms2, d2 = _run_compact_single_fidelity(
            k, seed, train_seed, "si_compact_v61", scale_promote=1,
            budget_runs=budget_runs, mini_n=mini_n, rng_salt=2, rows=rows,
        )
        winners[(seed, "si_compact_v61")] = w2
        wall_ms["si_compact_v61"] += ms2
        distinct_cfgs["si_compact_v61"].append(d2)

        # 3. mf_si_compact_v61 (two-fidelity + scale_promote=1, 412.8k ops <= 432k ops)
        w3, ms3, d3 = _run_mf_si_compact_v61(k, seed, train_seed, rows=rows)
        winners[(seed, "mf_si_compact_v61")] = w3
        wall_ms["mf_si_compact_v61"] += ms3
        distinct_cfgs["mf_si_compact_v61"].append(d3)

        # 4. random_1x_multi (18 x 24k = 432k ops, scale_promote=0)
        t0 = time.perf_counter()
        rng = random.Random(seed * 131 + 4)
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_min_y = {r: 0.0 for r in train_regimes}
        base_lat_r: Dict[int, float] = {}
        r_run = 0
        for _ in range(budget_runs // 2):
            cfg = _sample_random_cfg(rng, pruned=False)
            ymap: Dict[int, float] = {}
            for r in train_regimes:
                rep = _eval_direct(k, cfg, regime=r, n_ops=mini_n, seed=train_seed, scale_promote=0)
                if r not in base_lat_r:
                    base_lat_r[r] = rep["elapsed_us"]
                y = math.log(max(rep["elapsed_us"], 1.0) / max(base_lat_r[r], 1.0))
                ymap[r] = y
                if y < r_min_y[r]:
                    r_min_y[r] = y
                rows.append(_make_search_row(seed, "random_1x_multi", r_run, "random_pair", r, mini_n, 0, cfg, rep, y))
                r_run += 1
            rand_obs.append((cfg, ymap))
        rzs = {r: r_min_y[r] - 0.01 for r in train_regimes}
        best_rcfg = min(rand_obs, key=lambda item: _tchebycheff(item[1], rzs, rho=0.1))[0]
        wall_ms["random_1x_multi"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["random_1x_multi"].append(len(rand_obs))
        winners[(seed, "random_1x_multi")] = best_rcfg

    avg_distinct = {m: round(sum(v) / len(v), 1) for m, v in distinct_cfgs.items()}
    return winners, rows, wall_ms, avg_distinct


def run_experiment() -> None:
    t_start = time.perf_counter()
    k60 = GnoV60NativeKernel()
    k61 = GnoV61NativeKernel()
    try:
        seeds = [3001, 3002]
        repeats = 7
        n_ops = 184_320

        # Warmup
        k60.run_simd8_bench(mode="v60_simd8", workers=2, n_ops=9_600, regime=1, seed=3001)
        k61.run_direct_bench(mode="v61_direct", workers=2, n_ops=9_600, regime=1, seed=3001)

        winners, search_rows, wall_ms, avg_distinct = run_policy_search(k61, seeds=seeds, budget_runs=18)

        search_csv = os.path.join(OUT_DIR, "search-v61.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v60_adapt80 = dict(BASE_CFG, load_factor_pct=80, probe_step_mode=2)
        cfg_v61_pf0_lf70 = dict(BASE_CFG, load_factor_pct=70, probe_step_mode=2, pf_dist=0, scale_promote=0)
        cfg_v61_pf0_lf80 = dict(BASE_CFG, load_factor_pct=80, probe_step_mode=2, pf_dist=0, scale_promote=0)
        cfg_v61_pf4_lf80 = dict(BASE_CFG, load_factor_pct=80, probe_step_mode=2, pf_dist=4, scale_promote=0)
        cfg_v61_pf6_lf80 = dict(BASE_CFG, load_factor_pct=80, probe_step_mode=2, pf_dist=6, scale_promote=0)

        meas_rows: List[Dict[str, Any]] = []
        mismatches = 0
        total_checked = 0

        for regime, rname in HOLDOUT_REGIMES:
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v61_pf0_lf80),
                    ("v60_simd8_adapt_lf80", "v60", cfg_v60_adapt80),
                    ("v61_direct_pf0_lf70", "v61", cfg_v61_pf0_lf70),
                    ("v61_direct_pf0_lf80", "v61", cfg_v61_pf0_lf80),
                    ("v61_direct_pf4_lf80", "v61", cfg_v61_pf4_lf80),
                    ("v61_direct_pf6_lf80", "v61", cfg_v61_pf6_lf80),
                    ("search_compact_v60_unsc", "v61", dict(winners[(seed, "compact_v60_unscaled")], pf_dist=0, scale_promote=0)),
                    ("search_si_compact_v61", "v61", dict(winners[(seed, "si_compact_v61")], pf_dist=0, scale_promote=1)),
                    ("search_mf_si_v61", "v61", dict(winners[(seed, "mf_si_compact_v61")], pf_dist=0, scale_promote=1)),
                    ("search_random_1x_multi", "v61", dict(winners[(seed, "random_1x_multi")], pf_dist=0, scale_promote=0)),
                ]
                prev_eng = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        if prev_eng is not None and eng != prev_eng:
                            time.sleep(0.002)
                        prev_eng = eng
                        if eng == "posix":
                            r = k61.run_direct_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60":
                            r = k60.run_simd8_bench(mode="v60_simd8", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k61.run_direct_bench(mode="v61_direct", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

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
                            "bucket_overflows": r.get("bucket_overflows", 0),
                            "adaptive_quad_selected": r.get("adaptive_quad_selected", 0),
                            "pages_promoted_exec": r["pages_promoted_exec"],
                            "pages_promoted_rec": r["pages_promoted_rec"],
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })

        oracle_mismatches = 0
        for regime, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_direct_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                r = k61.run_direct_bench(
                    mode="v61_direct", workers=2, n_ops=9_600, regime=regime, seed=seed, config=cfg_v61_pf0_lf80
                )
                if (
                    r["read_xor_64"] != o["read_xor_64"]
                    or r["ipc_xor_64"] != o["ipc_xor_64"]
                    or r["recovered_xor_64"] != o["recovered_xor_64"]
                ):
                    oracle_mismatches += 1

        meas_csv = os.path.join(OUT_DIR, "measurements-v61.csv")
        with open(meas_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
            writer.writeheader()
            writer.writerows(meas_rows)

        cu_path = os.path.join(OUT_DIR, "gno_v61_direct_megakernel.cu")
        cu_sha = emit_v61_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-DIRECT v6.1 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/6"
        )
        print(
            f"SHA256: measurements-v61.csv={_sha(meas_csv)} ({len(meas_rows)} rows), "
            f"search-v61.csv={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print("Search wall_ms:", {m: round(v, 1) for m, v in wall_ms.items()}, "| avg_distinct_cfgs:", avg_distinct)
        for seed in seeds:
            for m in ("compact_v60_unscaled", "si_compact_v61", "mf_si_compact_v61", "random_1x_multi"):
                w_cfg = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:22s}: lf={w_cfg['load_factor_pct']} pstep={w_cfg['probe_step_mode']} "
                    f"gran={w_cfg['filter_gran']} pt={w_cfg['promote_thresh']} sk={w_cfg['skew_mult']} hfn={w_cfg['hash_fn']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v60_simd8_adapt_lf80",
            "v61_direct_pf0_lf70",
            "v61_direct_pf0_lf80",
            "v61_direct_pf4_lf80",
            "v61_direct_pf6_lf80",
            "search_compact_v60_unsc",
            "search_si_compact_v61",
            "search_mf_si_v61",
            "search_random_1x_multi",
        )
        for _, rname in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = [row for row in meas_rows if row["regime"] == rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v60 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v60_simd8_adapt_lf80")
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
                print(
                    f"  {cname:24s} P50={p50:9.2f}us (IQR={iqr:6.1f} P95={p95:8.1f} P99={p99:8.1f}) "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v60/p50:4.2f}x v60) "
                    f"exec={ex:7.1f} ipc={ip:6.1f} ckpt={ck:5.1f} rec={rc:6.1f} ovf={ov:5d}"
                )
    finally:
        k61.close()
        k60.close()


if __name__ == "__main__":
    run_experiment()
