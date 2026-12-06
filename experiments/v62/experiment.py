"""GPU-Native OS v6.2 (`GNO-KV16-S4`) Full Experiment, Ablation & 5-Way Policy Search Suite.

Compares POSIX baseline, unmodified v6.0 (`v60_kv16_adapt_lf75`), unmodified v6.1
(`v61_pf8_avx1`), and v6.2 (`v62_dp1_bm0`: dense_cnt-gated dense_ptrs + IPC m+2 prefetch +
AVX-512VL mixed-page 4-sample recovery; `v62_dp1_bm1`: + deferred 8-wide batch_read_mix
ablation) plus equal-budget 18-run 5-way policy search (`mm_nig_ts_struct_v2` [finalist
2-run denoising + lambda_ovf=0.08], `mm_nig_ts_struct` [v6.1 winner], `mm_nig_ts_compact`
[lambda_ovf=0], `mm_evo_elite_multi`, `random_1x_multi`) across 3 unseen large-scale
holdout regimes (`N = 184,320`, `E = 8`, 14 interleaved samples per candidate).
"""
import csv
import hashlib
import math
import os
import random
import statistics
import time
from typing import Any, Callable, Dict, List, Tuple

from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v61.runtime import GnoV61NativeKernel
from experiments.v62.runtime import (
    GnoV62NativeKernel,
    emit_v62_cuda_megakernel,
    eval_kv16s4_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SEARCH_SPACE: Dict[str, List[int]] = {
    "bucket_ways": [8, 16],
    "load_factor_pct": [65, 75, 85],
    "probe_step_mode": [0, 1, 2],
    "filter_gran": [1, 2],
    "promote_thresh": [8, 16, 32, 64],
    "skew_mult": [8, 12, 16, 24],
    "rho_thresh_pct": [125, 150, 200],
    "pre_promote_rec": [0, 1],
    "hash_fn": [0, 1, 2],
    "prefetch_dist": [0, 4, 8],
    "batch_read_mix": [0, 1],
    "dense_ptr_fast": [0, 1],
}

PARAM_NAMES: List[str] = list(SEARCH_SPACE.keys())

BASE_CFG: Dict[str, int] = {
    "bucket_ways": 16,
    "load_factor_pct": 75,
    "probe_step_mode": 2,
    "filter_gran": 2,
    "promote_thresh": 16,
    "skew_mult": 12,
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "hash_fn": 0,
    "prefetch_dist": 8,
    "use_avx512_mix": 1,
    "batch_read_mix": 0,
    "dense_ptr_fast": 1,
    "headroom_pct": 120,
    "ipc_ring_bits": 8,
}

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]


def encode_phi_onehot(cfg: Dict[str, int]) -> List[float]:
    """One-hot feature vector with intercept (d=34)."""
    phi: List[float] = [1.0]
    for p in PARAM_NAMES:
        val = cfg[p]
        for v in SEARCH_SPACE[p]:
            phi.append(1.0 if val == v else 0.0)
    return phi


def encode_phi_compact(cfg: Dict[str, int]) -> List[float]:
    """Compact ordinal + contrast feature vector with intercept (d=16)."""
    bw = 1.0 if cfg["bucket_ways"] == 16 else -1.0
    lf = (float(cfg["load_factor_pct"]) - 75.0) / 10.0
    pm = cfg["probe_step_mode"]
    pm_quad = 1.0 if pm == 1 else -0.5
    pm_adapt = 1.0 if pm == 2 else -0.5
    fg = 1.0 if cfg["filter_gran"] == 2 else -1.0
    pt = (math.log2(max(cfg["promote_thresh"], 1)) - 4.5) / 1.5
    sk = (float(cfg["skew_mult"]) - 15.0) / 8.0
    rho = (float(cfg["rho_thresh_pct"]) - 158.33) / 37.5
    ppr = 1.0 if cfg["pre_promote_rec"] == 1 else -1.0
    hf = cfg["hash_fn"]
    hf1 = 1.0 if hf == 1 else -0.5
    hf2 = 1.0 if hf == 2 else -0.5
    pf = float(cfg["prefetch_dist"])
    pf_lin = (pf - 4.0) / 4.0
    pf_on = 1.0 if pf > 0.0 else -1.0
    bm = 1.0 if cfg["batch_read_mix"] == 1 else -1.0
    dp = 1.0 if cfg["dense_ptr_fast"] == 1 else -1.0
    return [1.0, bw, lf, pm_quad, pm_adapt, fg, pt, sk, rho, ppr, hf1, hf2, pf_lin, pf_on, bm, dp]


PHI_ONEHOT_DIM = len(encode_phi_onehot(BASE_CFG))
PHI_COMPACT_DIM = len(encode_phi_compact(BASE_CFG))


class NIGLinearBandit:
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

    def ucb(self, phi: List[float], gamma: float = 0.5) -> float:
        mean = sum(phi[j] * self.mu[j] for j in range(self.d))
        v_phi = [sum(row[j] * phi[j] for j in range(self.d)) for row in self.V]
        var_scale = (self.b / max(self.a, 1e-9)) * (1.0 + sum(phi[j] * v_phi[j] for j in range(self.d)))
        return mean + gamma * math.sqrt(max(var_scale, 1e-12))


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES)


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    c = {p: rng.choice(SEARCH_SPACE[p]) for p in PARAM_NAMES}
    c["use_avx512_mix"] = 1
    c["headroom_pct"] = 120
    c["ipc_ring_bits"] = 8
    return c


def _mutate_cfg(rng: random.Random, base: Dict[str, int], steps: int = 1) -> Dict[str, int]:
    c = dict(base)
    for _ in range(steps):
        p = rng.choice(PARAM_NAMES)
        c[p] = rng.choice(SEARCH_SPACE[p])
    return c


def _crossover_cfg(rng: random.Random, p1: Dict[str, int], p2: Dict[str, int]) -> Dict[str, int]:
    c = dict(BASE_CFG)
    for p in PARAM_NAMES:
        c[p] = p1[p] if rng.random() < 0.5 else p2[p]
    return c


def _eval_single(k: GnoV62NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_kv16s4_bench(
        mode="v62_kv16s4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
    )


def _tchebycheff(y_vec: Dict[int, float], z_star: Dict[int, float], rho: float = 0.1) -> float:
    regs = list(y_vec.keys())
    alpha = 1.0 / len(regs)
    terms = [alpha * (y_vec[r] - z_star[r]) for r in regs]
    return max(terms) + rho * sum(terms)


def _compute_loss(elapsed_us: float, base_us: float, bucket_overflows: int, lambda_ovf: float) -> float:
    lat_term = math.log(max(elapsed_us, 1.0) / max(base_us, 1.0))
    if lambda_ovf <= 0.0:
        return lat_term
    return lat_term + lambda_ovf * math.log1p(float(bucket_overflows) / 100.0)


def _make_search_row(
    seed: int, method: str, run_idx: int, stage: str, regime: int, cfg: Dict[str, int], rep: Dict[str, Any], loss: float
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "method": method,
        "run_idx": run_idx,
        "stage": stage,
        "train_regime": regime,
        "bucket_ways": cfg["bucket_ways"],
        "load_factor_pct": cfg["load_factor_pct"],
        "probe_step_mode": cfg["probe_step_mode"],
        "filter_gran": cfg["filter_gran"],
        "promote_thresh": cfg["promote_thresh"],
        "skew_mult": cfg["skew_mult"],
        "rho_thresh_pct": cfg["rho_thresh_pct"],
        "pre_promote_rec": cfg["pre_promote_rec"],
        "hash_fn": cfg["hash_fn"],
        "prefetch_dist": cfg["prefetch_dist"],
        "batch_read_mix": cfg["batch_read_mix"],
        "dense_ptr_fast": cfg["dense_ptr_fast"],
        "elapsed_us": round(rep["elapsed_us"], 3),
        "written_bytes": rep["written_bytes"],
        "bucket_overflows": rep["bucket_overflows"],
        "loss": round(loss, 4),
    }


def _run_mm_nig_ts(
    k: GnoV62NativeKernel,
    method_name: str,
    encode_fn: Callable[[Dict[str, int]], List[float]],
    phi_dim: int,
    seed: int,
    train_seed: int,
    train_regimes: List[int],
    mini_n: int,
    budget_runs: int,
    rng: random.Random,
    rows: List[Dict[str, Any]],
    lam0: float = 1.5,
    lambda_ovf: float = 0.0,
    denoise_finalist_runs: int = 0,
) -> Tuple[Dict[str, int], Dict[int, float], int]:
    models = {r: NIGLinearBandit(phi_dim, lam0=lam0, a0=2.0, sigma0=0.05) for r in train_regimes}
    base_lat: Dict[int, float] = {}
    obs_by_cfg: Dict[Tuple[int, ...], Dict[int, List[float]]] = {}
    cfg_by_key: Dict[Tuple[int, ...], Dict[str, int]] = {}
    min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
    runs_used = 0
    explore_budget = budget_runs - denoise_finalist_runs

    def _eval_and_update(cfg: Dict[str, int], reg: int, stage: str) -> float:
        nonlocal runs_used
        rep = _eval_single(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed)
        if reg not in base_lat:
            base_lat[reg] = rep["elapsed_us"]
        y = _compute_loss(rep["elapsed_us"], base_lat[reg], int(rep["bucket_overflows"]), lambda_ovf)
        phi = encode_fn(cfg)
        models[reg].update(phi, y)
        ck = _cfg_key(cfg)
        cfg_by_key[ck] = dict(cfg)
        obs_by_cfg.setdefault(ck, {}).setdefault(reg, []).append(y)
        if y < min_y[reg]:
            min_y[reg] = y
        rows.append(_make_search_row(seed, method_name, runs_used, stage, reg, cfg, rep, y))
        runs_used += 1
        return y

    def _med_ymap(ck: Tuple[int, ...]) -> Dict[int, float]:
        return {r: statistics.median(vs) for r, vs in obs_by_cfg[ck].items()}

    for r in train_regimes:
        _eval_and_update(BASE_CFG, r, "anchor")

    warm_cfgs: List[Dict[str, int]] = [dict(BASE_CFG)]
    for _ in range(3):
        pool = [_sample_random_cfg(rng) for _ in range(32)]
        best_c = max(
            pool,
            key=lambda c: min(sum(1 for p in PARAM_NAMES if c[p] != w[p]) for w in warm_cfgs),
        )
        warm_cfgs.append(best_c)
        for r in train_regimes:
            _eval_and_update(best_c, r, "warm_start")

    def _current_z_star() -> Dict[int, float]:
        return {r: min_y[r] - 0.01 for r in train_regimes}

    def _current_best_full() -> Tuple[float, Tuple[int, ...]]:
        zs = _current_z_star()
        best_j = float("inf")
        best_k = _cfg_key(BASE_CFG)
        for ck, ym in obs_by_cfg.items():
            if len(ym) == len(train_regimes):
                j = _tchebycheff(_med_ymap(ck), zs, rho=0.1)
                if j < best_j:
                    best_j, best_k = j, ck
        return best_j, best_k

    while runs_used < explore_budget:
        rem = explore_budget - runs_used
        zs = _current_z_star()
        j_best, inc_key = _current_best_full()

        if rem == 1:
            partial = [ck for ck, ym in obs_by_cfg.items() if len(ym) == 1]
            if partial:
                best_pk = min(partial, key=lambda ck: next(iter(_med_ymap(ck).values())))
                missing_r = [r for r in train_regimes if r not in obs_by_cfg[best_pk]][0]
                _eval_and_update(cfg_by_key[best_pk], missing_r, "last_complete")
            else:
                _eval_and_update(cfg_by_key[inc_key], train_regimes[0], "last_verify")
            break

        w_samp = {r: models[r].sample_weights(rng) for r in train_regimes}
        full_keys = [ck for ck, ym in obs_by_cfg.items() if len(ym) == len(train_regimes)]
        full_keys.sort(key=lambda ck: _tchebycheff(_med_ymap(ck), zs, rho=0.1))
        top_cfgs = [cfg_by_key[ck] for ck in full_keys[:3]]

        cand_pool: List[Dict[str, int]] = []
        seen_full = set(full_keys)
        for _ in range(96):
            c = _sample_random_cfg(rng)
            if _cfg_key(c) not in seen_full:
                cand_pool.append(c)
        for _ in range(96):
            parent = rng.choice(top_cfgs)
            c = _mutate_cfg(rng, parent, steps=rng.choice([1, 2]))
            if _cfg_key(c) not in seen_full:
                cand_pool.append(c)

        best_cand = cand_pool[0]
        best_pred_j = float("inf")
        best_pred_y: Dict[int, float] = {}
        for c in cand_pool:
            phi = encode_fn(c)
            py = {r: sum(phi[i] * w_samp[r][i] for i in range(phi_dim)) for r in train_regimes}
            pj = _tchebycheff(py, zs, rho=0.1)
            if pj < best_pred_j:
                best_pred_j = pj
                best_cand = c
                best_pred_y = py

        r_first = max(train_regimes, key=lambda r: 0.5 * (best_pred_y[r] - zs[r]))
        r_second = [r for r in train_regimes if r != r_first][0]
        y_first = _eval_and_update(best_cand, r_first, "mm_ts_first")

        zs_now = _current_z_star()
        lb = 0.5 * (y_first - zs_now[r_first])
        if lb <= j_best + 0.02 and runs_used < explore_budget:
            _eval_and_update(best_cand, r_second, "mm_ts_second")

    if denoise_finalist_runs > 0 and runs_used < budget_runs:
        zs_d = _current_z_star()
        full_keys = [ck for ck, ym in obs_by_cfg.items() if len(ym) == len(train_regimes)]
        full_keys.sort(
            key=lambda ck: _tchebycheff(
                {r: models[r].ucb(encode_fn(cfg_by_key[ck]), gamma=0.35) for r in train_regimes},
                zs_d,
                rho=0.1,
            )
        )
        for fi in range(min(denoise_finalist_runs, len(full_keys))):
            if runs_used >= budget_runs:
                break
            _eval_and_update(cfg_by_key[full_keys[fi]], train_regimes[0], "finalist_denoise")

    zs_final = _current_z_star()
    full_keys = [ck for ck, ym in obs_by_cfg.items() if len(ym) == len(train_regimes)]
    best_final_key = min(
        full_keys,
        key=lambda ck: _tchebycheff(
            {r: models[r].ucb(encode_fn(cfg_by_key[ck]), gamma=0.35) for r in train_regimes},
            zs_final,
            rho=0.1,
        ),
    )
    return cfg_by_key[best_final_key], base_lat, len(obs_by_cfg)


def run_policy_search(
    k: GnoV62NativeKernel, seeds: List[int], budget_runs: int = 18
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float]]:
    methods = (
        "mm_nig_ts_struct_v2",
        "mm_nig_ts_struct",
        "mm_nig_ts_compact",
        "mm_evo_elite_multi",
        "random_1x_multi",
    )
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    wall_ms: Dict[str, float] = {m: 0.0 for m in methods}
    distinct_cfgs: Dict[str, List[int]] = {m: [] for m in methods}
    train_regimes = [0, 2]
    mini_n = 24_000

    for seed in seeds:
        train_seed = seed + 100

        t0 = time.perf_counter()
        w_s2, base_lat, n_s2 = _run_mm_nig_ts(
            k, "mm_nig_ts_struct_v2", encode_phi_compact, PHI_COMPACT_DIM,
            seed, train_seed, train_regimes, mini_n, budget_runs,
            random.Random(seed * 127 + 1), rows, lam0=1.5, lambda_ovf=0.08, denoise_finalist_runs=2,
        )
        wall_ms["mm_nig_ts_struct_v2"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["mm_nig_ts_struct_v2"].append(n_s2)
        winners[(seed, "mm_nig_ts_struct_v2")] = w_s2

        t0 = time.perf_counter()
        w_st, _, n_st = _run_mm_nig_ts(
            k, "mm_nig_ts_struct", encode_phi_compact, PHI_COMPACT_DIM,
            seed, train_seed, train_regimes, mini_n, budget_runs,
            random.Random(seed * 127 + 2), rows, lam0=1.5, lambda_ovf=0.08, denoise_finalist_runs=0,
        )
        wall_ms["mm_nig_ts_struct"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["mm_nig_ts_struct"].append(n_st)
        winners[(seed, "mm_nig_ts_struct")] = w_st

        t0 = time.perf_counter()
        w_cp, _, n_cp = _run_mm_nig_ts(
            k, "mm_nig_ts_compact", encode_phi_compact, PHI_COMPACT_DIM,
            seed, train_seed, train_regimes, mini_n, budget_runs,
            random.Random(seed * 127 + 3), rows, lam0=1.5, lambda_ovf=0.0, denoise_finalist_runs=0,
        )
        wall_ms["mm_nig_ts_compact"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["mm_nig_ts_compact"].append(n_cp)
        winners[(seed, "mm_nig_ts_compact")] = w_cp

        t0 = time.perf_counter()
        rng = random.Random(seed * 127 + 4)
        evo_obs: Dict[Tuple[int, ...], Dict[int, float]] = {}
        evo_cfg: Dict[Tuple[int, ...], Dict[str, int]] = {}
        evo_min = {r: 0.0 for r in train_regimes}
        e_runs = 0

        def _evo_eval(cfg: Dict[str, int], reg: int, stage: str) -> float:
            nonlocal e_runs
            rep = _eval_single(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed)
            y = _compute_loss(rep["elapsed_us"], base_lat[reg], int(rep["bucket_overflows"]), 0.0)
            ck = _cfg_key(cfg)
            evo_cfg[ck] = dict(cfg)
            evo_obs.setdefault(ck, {})[reg] = y
            if y < evo_min[reg]:
                evo_min[reg] = y
            rows.append(_make_search_row(seed, "mm_evo_elite_multi", e_runs, stage, reg, cfg, rep, y))
            e_runs += 1
            return y

        for r in train_regimes:
            _evo_eval(BASE_CFG, r, "anchor")
        for _ in range(3):
            c = _sample_random_cfg(rng)
            for r in train_regimes:
                _evo_eval(c, r, "evo_init")

        while e_runs < budget_runs:
            zs = {r: evo_min[r] - 0.01 for r in train_regimes}
            full_k = [ck for ck, ym in evo_obs.items() if len(ym) == len(train_regimes)]
            full_k.sort(key=lambda ck: _tchebycheff(evo_obs[ck], zs, rho=0.1))
            j_best = _tchebycheff(evo_obs[full_k[0]], zs, rho=0.1)
            if budget_runs - e_runs == 1:
                partial = [ck for ck, ym in evo_obs.items() if len(ym) == 1]
                if partial:
                    pk = min(partial, key=lambda ck: next(iter(evo_obs[ck].values())))
                    mr = [r for r in train_regimes if r not in evo_obs[pk]][0]
                    _evo_eval(evo_cfg[pk], mr, "last_complete")
                else:
                    _evo_eval(evo_cfg[full_k[0]], train_regimes[0], "last_verify")
                break
            p1 = evo_cfg[full_k[0]]
            p2 = evo_cfg[full_k[min(1, len(full_k) - 1)]]
            child = _mutate_cfg(rng, _crossover_cfg(rng, p1, p2), steps=rng.choice([1, 2]))
            r_first = train_regimes[e_runs % 2]
            r_second = [r for r in train_regimes if r != r_first][0]
            y1 = _evo_eval(child, r_first, "evo_first")
            zs_now = {r: evo_min[r] - 0.01 for r in train_regimes}
            if 0.5 * (y1 - zs_now[r_first]) <= j_best + 0.02 and e_runs < budget_runs:
                _evo_eval(child, r_second, "evo_second")

        zs_f = {r: evo_min[r] - 0.01 for r in train_regimes}
        full_k = [ck for ck, ym in evo_obs.items() if len(ym) == len(train_regimes)]
        best_ek = min(full_k, key=lambda ck: _tchebycheff(evo_obs[ck], zs_f, rho=0.1))
        wall_ms["mm_evo_elite_multi"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["mm_evo_elite_multi"].append(len(evo_obs))
        winners[(seed, "mm_evo_elite_multi")] = evo_cfg[best_ek]

        t0 = time.perf_counter()
        rng = random.Random(seed * 127 + 5)
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_min_y = {r: 0.0 for r in train_regimes}
        r_run = 0
        for _ in range(budget_runs // 2):
            cfg = _sample_random_cfg(rng)
            ymap: Dict[int, float] = {}
            for r in train_regimes:
                rep = _eval_single(k, cfg, regime=r, n_ops=mini_n, seed=train_seed)
                y = _compute_loss(rep["elapsed_us"], base_lat[r], int(rep["bucket_overflows"]), 0.0)
                ymap[r] = y
                if y < r_min_y[r]:
                    r_min_y[r] = y
                rows.append(_make_search_row(seed, "random_1x_multi", r_run, "random_pair", r, cfg, rep, y))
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
    k62 = GnoV62NativeKernel()
    try:
        seeds = [3001, 3002]
        repeats = 7
        n_ops = 184_320

        k60.run_kv16_bench(mode="v60_kv16_simd", workers=2, n_ops=9_600, regime=1, seed=3001)
        k61.run_kv16p2_bench(mode="v61_kv16p2", workers=2, n_ops=9_600, regime=1, seed=3001)
        k62.run_kv16s4_bench(mode="v62_kv16s4", workers=2, n_ops=9_600, regime=1, seed=3001)

        winners, search_rows, wall_ms, avg_distinct = run_policy_search(k62, seeds=seeds, budget_runs=18)

        search_csv = os.path.join(OUT_DIR, "search-v62.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v60 = dict(BASE_CFG, bucket_ways=16, load_factor_pct=75, probe_step_mode=2)
        cfg_v61 = dict(BASE_CFG, bucket_ways=16, load_factor_pct=75, probe_step_mode=2, prefetch_dist=8, use_avx512_mix=1)
        cfg_v62_dp1_bm0 = dict(BASE_CFG, dense_ptr_fast=1, batch_read_mix=0)
        cfg_v62_dp1_bm1 = dict(BASE_CFG, dense_ptr_fast=1, batch_read_mix=1)

        meas_rows: List[Dict[str, Any]] = []
        mismatches = 0
        total_checked = 0
        ckpt_alloc_violations = 0

        for regime, rname in HOLDOUT_REGIMES:
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v62_dp1_bm0),
                    ("v60_kv16_adapt_lf75", "v60", cfg_v60),
                    ("v61_pf8_avx1", "v61", cfg_v61),
                    ("v62_dp1_bm0", "v62", cfg_v62_dp1_bm0),
                    ("v62_dp1_bm1", "v62", cfg_v62_dp1_bm1),
                    ("search_mm_nig_ts_struct_v2", "v62", winners[(seed, "mm_nig_ts_struct_v2")]),
                    ("search_mm_nig_ts_struct", "v62", winners[(seed, "mm_nig_ts_struct")]),
                    ("search_mm_nig_ts_compact", "v62", winners[(seed, "mm_nig_ts_compact")]),
                    ("search_mm_evo_elite", "v62", winners[(seed, "mm_evo_elite_multi")]),
                    ("search_random_1x_multi", "v62", winners[(seed, "random_1x_multi")]),
                ]
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        if eng == "posix":
                            r = k62.run_kv16s4_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60":
                            r = k60.run_kv16_bench(mode="v60_kv16_simd", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v61":
                            r = k61.run_kv16p2_bench(mode="v61_kv16p2", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k62.run_kv16s4_bench(mode="v62_kv16s4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                            if r["ckpt_alloc_calls"] != 0:
                                ckpt_alloc_violations += 1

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
                            "ckpt_alloc_calls": r.get("ckpt_alloc_calls", 0),
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })

        oracle_mismatches = 0
        for regime, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_kv16s4_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                r = k62.run_kv16s4_bench(
                    mode="v62_kv16s4", workers=2, n_ops=9_600, regime=regime, seed=seed, config=cfg_v62_dp1_bm0
                )
                if (
                    r["read_xor_64"] != o["read_xor_64"]
                    or r["ipc_xor_64"] != o["ipc_xor_64"]
                    or r["recovered_xor_64"] != o["recovered_xor_64"]
                ):
                    oracle_mismatches += 1

        meas_csv = os.path.join(OUT_DIR, "measurements-v62.csv")
        with open(meas_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
            writer.writeheader()
            writer.writerows(meas_rows)

        cu_path = os.path.join(OUT_DIR, "gno_v62_batchmix_megakernel.cu")
        cu_sha = emit_v62_cuda_megakernel(cu_path) if os.path.exists(cu_path) else "pending"

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-KV16-S4 v6.2 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/6 | ckpt_alloc_violations = {ckpt_alloc_violations}"
        )
        print(
            f"SHA256: measurements-v62.csv={_sha(meas_csv)} ({len(meas_rows)} rows), "
            f"search-v62.csv={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print(
            f"Dims: onehot={PHI_ONEHOT_DIM}, compact={PHI_COMPACT_DIM} | "
            f"Search wall_ms: { {m: round(v, 1) for m, v in wall_ms.items()} } | avg_distinct: {avg_distinct}"
        )
        for seed in seeds:
            for m in ("mm_nig_ts_struct_v2", "mm_nig_ts_struct", "mm_nig_ts_compact", "mm_evo_elite_multi", "random_1x_multi"):
                w_cfg = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:19s}: ways={w_cfg['bucket_ways']:2d} lf={w_cfg['load_factor_pct']} "
                    f"pf={w_cfg['prefetch_dist']} dp={w_cfg['dense_ptr_fast']} bm={w_cfg['batch_read_mix']} "
                    f"pstep={w_cfg['probe_step_mode']} gran={w_cfg['filter_gran']} hfn={w_cfg['hash_fn']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v60_kv16_adapt_lf75",
            "v61_pf8_avx1",
            "v62_dp1_bm0",
            "v62_dp1_bm1",
            "search_mm_nig_ts_struct_v2",
            "search_mm_nig_ts_struct",
            "search_mm_nig_ts_compact",
            "search_mm_evo_elite",
            "search_random_1x_multi",
        )
        for _, rname in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = [row for row in meas_rows if row["regime"] == rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v61 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v61_pf8_avx1")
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
                    f"  {cname:26s} P50={p50:9.2f}us (P95={p95:8.1f} P99={p99:8.1f} IQR={iqr:6.1f}) "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v61/p50:4.2f}x v61) "
                    f"exec={ex:6.1f} ipc={ip:5.1f} ckpt={ck:5.1f} rec={rc:6.1f} ovf={ov:5d}"
                )
    finally:
        k62.close()
        k61.close()
        k60.close()


if __name__ == "__main__":
    run_experiment()
