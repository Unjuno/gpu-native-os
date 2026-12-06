"""GPU-Native OS v6.0 (`GNO-SIMD8`) Full Experiment, Ablation & Compact MM-NIG-TS Bandit Suite.

Compares POSIX baseline, unmodified v5.9 (`v59_hoist_adapt_lf70`), and v6.0 SoA 8-way AVX2
kernels (`v60_simd8_lin_lf70`, `v60_simd8_quad_lf80`, `v60_simd8_adapt_lf70`, `v60_simd8_adapt_lf80`)
plus equal-budget 18-run policy search (`mo_thompson_2stage_single`, `mm_nig_ts_onehot_v59`,
`compact_mm_nig_ts_v60`, `random_1x_multi`) across 3 unseen large-scale holdout regimes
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
    eval_simd8_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Full v5.9 search space (10 knobs, d=29 one-hot) for apples-to-apples comparison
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

# v6.0 pruned search space (8 active knobs; zero-effect headroom_pct=120, ipc_ring_bits=8 fixed)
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


def _encode_onehot(cfg: Dict[str, int]) -> List[float]:
    phi: List[float] = [1.0]
    for p in PARAM_NAMES:
        val = cfg[p]
        for v in SEARCH_SPACE_FULL[p]:
            phi.append(1.0 if val == v else 0.0)
    return phi


ONEHOT_DIM = len(_encode_onehot(BASE_CFG))


def _encode_compact_ordinal(cfg: Dict[str, int]) -> List[float]:
    """Compact ordinal feature vector (d = 9) for per-regime NIG-TS under B = 18 budget.

    Prunes zero-effect knobs (headroom_pct, ipc_ring_bits) and maps the 8 active knobs
    to normalized [-1, +1] ordinal coordinates so n ~= d per regime (vs d=30 one-hot in v5.9).
    """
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

    def __init__(self, d: int, diag_lam: List[float], a0: float = 2.5, sigma0: float = 0.05):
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
        self, rng: random.Random, temp: float = 0.85, s_min: float = 0.015, s_max: float = 0.4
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

    def ucb(self, phi: List[float], gamma: float = 0.5) -> float:
        mean, sd = self.predict_mean_std(phi)
        return mean + gamma * sd


def _cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in PARAM_NAMES)


def _sample_random_cfg(rng: random.Random, pruned: bool = False) -> Dict[str, int]:
    if not pruned:
        return {p: rng.choice(SEARCH_SPACE_FULL[p]) for p in PARAM_NAMES}
    c = dict(PRUNED_FIXED)
    for p in ACTIVE_KNOBS:
        c[p] = rng.choice(SEARCH_SPACE_FULL[p])
    return c


def _mutate_cfg(rng: random.Random, base: Dict[str, int], steps: int = 1, pruned: bool = False) -> Dict[str, int]:
    c = dict(base)
    knobs = ACTIVE_KNOBS if pruned else PARAM_NAMES
    for _ in range(steps):
        p = rng.choice(knobs)
        c[p] = rng.choice(SEARCH_SPACE_FULL[p])
    return c


def _eval_single(k: GnoV60NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_simd8_bench(
        mode="v60_simd8", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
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
    methods = [
        "mo_thompson_2stage_single",
        "mm_nig_ts_onehot_v59",
        "compact_mm_nig_ts_v60",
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

        # 1. mo_thompson_2stage_single (v5.9 baseline)
        t0 = time.perf_counter()
        rng = random.Random(seed * 109 + 1)
        param_scores: Dict[str, Dict[int, List[float]]] = {p: {v: [] for v in vals} for p, vals in SEARCH_SPACE_FULL.items()}
        cands_s1: List[Tuple[float, Dict[str, int], float]] = []
        seen_s1 = set()
        for ev in range(budget_runs - 6):
            if ev < 3:
                cfg = _sample_random_cfg(rng, pruned=False)
            else:
                cfg = {}
                for p, vals in SEARCH_SPACE_FULL.items():
                    best_v, best_d = vals[0], float("inf")
                    for v in vals:
                        obs = param_scores[p][v]
                        d = rng.gauss(0.95, 0.25) if not obs else rng.gauss(sum(obs) / len(obs), 0.12 / (len(obs) ** 0.5))
                        if d < best_d:
                            best_d, best_v = d, v
                    cfg[p] = best_v
            rep = _eval_single(k, cfg, regime=0, n_ops=46_080, seed=train_seed)
            sc = 0.70 * (rep["elapsed_us"] / 4000.0) + 0.30 * (rep["written_bytes"] / 400_000.0)
            for p, v in cfg.items():
                param_scores[p][v].append(sc)
            cands_s1.append((sc, dict(cfg), rep["elapsed_us"]))
            seen_s1.add(_cfg_key(cfg))
            rows.append(_make_search_row(seed, "mo_thompson_2stage_single", ev, "stage1_1x", 0, cfg, rep, sc))

        cands_s1.sort(key=lambda x: x[0])
        best_sc, best_cfg = float("inf"), cands_s1[0][1]
        run_i = budget_runs - 6
        for _, cfg, el1 in cands_s1[:3]:
            r2 = _eval_single(k, cfg, regime=0, n_ops=46_080, seed=train_seed)
            r3 = _eval_single(k, cfg, regime=0, n_ops=46_080, seed=train_seed)
            med_el = statistics.median([el1, r2["elapsed_us"], r3["elapsed_us"]])
            sc = 0.70 * (med_el / 4000.0) + 0.30 * (r2["written_bytes"] / 400_000.0)
            if sc < best_sc:
                best_sc, best_cfg = sc, dict(cfg)
            rows.append(_make_search_row(seed, "mo_thompson_2stage_single", run_i, "stage2_verify", 0, cfg, r2, sc))
            run_i += 2
        wall_ms["mo_thompson_2stage_single"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["mo_thompson_2stage_single"].append(len(seen_s1))
        winners[(seed, "mo_thompson_2stage_single")] = best_cfg

        # 2. mm_nig_ts_onehot_v59 (v5.9 d=30 one-hot per-regime baseline)
        t0 = time.perf_counter()
        rng = random.Random(seed * 109 + 2)
        models_oh = {r: NIGLinearBandit(ONEHOT_DIM, [2.0] * ONEHOT_DIM, a0=2.0, sigma0=0.05) for r in train_regimes}
        base_lat: Dict[int, float] = {}
        obs_oh: Dict[Tuple[int, ...], Dict[int, float]] = {}
        cfg_oh: Dict[Tuple[int, ...], Dict[str, int]] = {}
        min_y_oh: Dict[int, float] = {r: 0.0 for r in train_regimes}
        runs_oh = 0

        def _eval_oh(cfg: Dict[str, int], reg: int, stage: str) -> float:
            nonlocal runs_oh
            rep = _eval_single(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed)
            if reg not in base_lat:
                base_lat[reg] = rep["elapsed_us"]
            y = math.log(max(rep["elapsed_us"], 1.0) / max(base_lat[reg], 1.0))
            models_oh[reg].update(_encode_onehot(cfg), y)
            ck = _cfg_key(cfg)
            cfg_oh[ck] = dict(cfg)
            obs_oh.setdefault(ck, {})[reg] = y
            if y < min_y_oh[reg]:
                min_y_oh[reg] = y
            rows.append(_make_search_row(seed, "mm_nig_ts_onehot_v59", runs_oh, stage, reg, cfg, rep, y))
            runs_oh += 1
            return y

        for r in train_regimes:
            _eval_oh(BASE_CFG, r, "anchor")
        warm_oh = [dict(BASE_CFG)]
        for _ in range(3):
            pool = [_sample_random_cfg(rng, pruned=False) for _ in range(32)]
            best_c = max(pool, key=lambda c: min(sum(1 for p in PARAM_NAMES if c[p] != w[p]) for w in warm_oh))
            warm_oh.append(best_c)
            for r in train_regimes:
                _eval_oh(best_c, r, "warm_start")

        while runs_oh < budget_runs:
            rem = budget_runs - runs_oh
            zs = {r: min_y_oh[r] - 0.01 for r in train_regimes}
            full_ks = [ck for ck, ym in obs_oh.items() if len(ym) == 2]
            j_best = min(_tchebycheff(obs_oh[ck], zs, rho=0.1) for ck in full_ks)
            if rem == 1:
                partial = [ck for ck, ym in obs_oh.items() if len(ym) == 1]
                if partial:
                    pk = min(partial, key=lambda ck: next(iter(obs_oh[ck].values())))
                    mr = [r for r in train_regimes if r not in obs_oh[pk]][0]
                    _eval_oh(cfg_oh[pk], mr, "last_complete")
                else:
                    inc = min(full_ks, key=lambda ck: _tchebycheff(obs_oh[ck], zs, rho=0.1))
                    _eval_oh(cfg_oh[inc], train_regimes[0], "last_verify")
                break
            ws = {r: models_oh[r].sample_weights(rng, temp=1.0) for r in train_regimes}
            full_ks.sort(key=lambda ck: _tchebycheff(obs_oh[ck], zs, rho=0.1))
            tops = [cfg_oh[ck] for ck in full_ks[:3]]
            seen_f = set(full_ks)
            cpool = [c for c in (_sample_random_cfg(rng, False) for _ in range(96)) if _cfg_key(c) not in seen_f]
            cpool += [c for c in (_mutate_cfg(rng, rng.choice(tops), rng.choice([1, 2]), False) for _ in range(96)) if _cfg_key(c) not in seen_f]
            best_c, best_pj, best_py = cpool[0], float("inf"), {}
            for c in cpool:
                phi = _encode_onehot(c)
                py = {r: sum(phi[i] * ws[r][i] for i in range(ONEHOT_DIM)) for r in train_regimes}
                pj = _tchebycheff(py, zs, rho=0.1)
                if pj < best_pj:
                    best_pj, best_c, best_py = pj, c, py
            r1 = max(train_regimes, key=lambda r: 0.5 * (best_py[r] - zs[r]))
            r2 = [r for r in train_regimes if r != r1][0]
            y1 = _eval_oh(best_c, r1, "mm_ts_first")
            zs2 = {r: min_y_oh[r] - 0.01 for r in train_regimes}
            if 0.5 * (y1 - zs2[r1]) <= j_best + 0.02 and runs_oh < budget_runs:
                _eval_oh(best_c, r2, "mm_ts_second")

        zs_f = {r: min_y_oh[r] - 0.01 for r in train_regimes}
        full_ks = [ck for ck, ym in obs_oh.items() if len(ym) == 2]
        best_oh_k = min(
            full_ks,
            key=lambda ck: _tchebycheff({r: models_oh[r].ucb(_encode_onehot(cfg_oh[ck]), 0.5) for r in train_regimes}, zs_f, 0.1),
        )
        wall_ms["mm_nig_ts_onehot_v59"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["mm_nig_ts_onehot_v59"].append(len(obs_oh))
        winners[(seed, "mm_nig_ts_onehot_v59")] = cfg_oh[best_oh_k]

        # 3. compact_mm_nig_ts_v60 (v6.0 pruned space + per-regime d=9 compact ordinal NIG-TS + minimax pruning)
        t0 = time.perf_counter()
        rng = random.Random(seed * 109 + 3)
        lam_vec = [0.25] + [1.5] * 8
        cp_models = {r: NIGLinearBandit(COMPACT_DIM, lam_vec, a0=2.5, sigma0=0.04) for r in train_regimes}
        obs_cp: Dict[Tuple[int, ...], Dict[int, float]] = {}
        cfg_cp: Dict[Tuple[int, ...], Dict[str, int]] = {}
        min_y_cp: Dict[int, float] = {r: 0.0 for r in train_regimes}
        runs_cp = 0

        def _eval_cp(cfg: Dict[str, int], reg: int, stage: str) -> float:
            nonlocal runs_cp
            rep = _eval_single(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed)
            y = math.log(max(rep["elapsed_us"], 1.0) / max(base_lat[reg], 1.0))
            cp_models[reg].update(_encode_compact_ordinal(cfg), y)
            ck = _cfg_key(cfg)
            cfg_cp[ck] = dict(cfg)
            obs_cp.setdefault(ck, {})[reg] = y
            if y < min_y_cp[reg]:
                min_y_cp[reg] = y
            rows.append(_make_search_row(seed, "compact_mm_nig_ts_v60", runs_cp, stage, reg, cfg, rep, y))
            runs_cp += 1
            return y

        # Phase 1: Anchor + 2 Greedy Maximin diverse configs (3 configs x 2 regimes = 6 runs, leaving 12 for TS!)
        for r in train_regimes:
            _eval_cp(BASE_CFG, r, "anchor")
        warm_cp = [dict(BASE_CFG)]
        for _ in range(2):
            pool = [_sample_random_cfg(rng, pruned=True) for _ in range(48)]
            best_c = max(
                pool,
                key=lambda c: min(
                    sum((a - b) ** 2 for a, b in zip(_encode_compact_ordinal(c), _encode_compact_ordinal(w)))
                    for w in warm_cp
                ),
            )
            warm_cp.append(best_c)
            for r in train_regimes:
                _eval_cp(best_c, r, "maximin_warm")

        # Phase 2: Adaptive 2-stage Minimax Thompson Sampling with lower-bound pruning (12 runs)
        while runs_cp < budget_runs:
            rem = budget_runs - runs_cp
            zs = {r: min_y_cp[r] - 0.01 for r in train_regimes}
            full_ks = [ck for ck, ym in obs_cp.items() if len(ym) == 2]
            j_best = min(_tchebycheff(obs_cp[ck], zs, rho=0.1) for ck in full_ks)

            if rem == 1:
                partial = [ck for ck, ym in obs_cp.items() if len(ym) == 1]
                if partial:
                    pk = min(partial, key=lambda ck: next(iter(obs_cp[ck].values())))
                    mr = [r for r in train_regimes if r not in obs_cp[pk]][0]
                    _eval_cp(cfg_cp[pk], mr, "last_complete")
                else:
                    inc = min(full_ks, key=lambda ck: _tchebycheff(obs_cp[ck], zs, rho=0.1))
                    _eval_cp(cfg_cp[inc], train_regimes[0], "last_verify")
                break

            w_s = {r: cp_models[r].sample_weights(rng, temp=0.80) for r in train_regimes}
            full_ks.sort(key=lambda ck: _tchebycheff(obs_cp[ck], zs, rho=0.1))
            tops = [cfg_cp[ck] for ck in full_ks[:3]]
            seen_all = set(obs_cp.keys())
            cpool = [c for c in (_sample_random_cfg(rng, True) for _ in range(96)) if _cfg_key(c) not in seen_all]
            cpool += [c for c in (_mutate_cfg(rng, rng.choice(tops), rng.choice([1, 2]), True) for _ in range(96)) if _cfg_key(c) not in seen_all]
            best_c, best_pj, best_py = cpool[0], float("inf"), {}
            for c in cpool:
                phi = _encode_compact_ordinal(c)
                py = {r: sum(phi[i] * w_s[r][i] for i in range(COMPACT_DIM)) for r in train_regimes}
                pj = _tchebycheff(py, zs, rho=0.1)
                if pj < best_pj:
                    best_pj, best_c, best_py = pj, c, py

            r1 = max(train_regimes, key=lambda r: 0.5 * (best_py[r] - zs[r]))
            r2 = [r for r in train_regimes if r != r1][0]
            y1 = _eval_cp(best_c, r1, "compact_ts_first")
            zs2 = {r: min_y_cp[r] - 0.01 for r in train_regimes}
            if 0.5 * (y1 - zs2[r1]) <= j_best + 0.015 and runs_cp < budget_runs:
                _eval_cp(best_c, r2, "compact_ts_second")

        zs_f = {r: min_y_cp[r] - 0.01 for r in train_regimes}
        full_ks = [ck for ck, ym in obs_cp.items() if len(ym) == 2]
        def _final_score_cp(ck: Tuple[int, ...]) -> float:
            phi = _encode_compact_ordinal(cfg_cp[ck])
            return _tchebycheff({r: cp_models[r].ucb(phi, gamma=0.35) for r in train_regimes}, zs_f, rho=0.1)

        best_cp_k = min(full_ks, key=_final_score_cp)
        wall_ms["compact_mm_nig_ts_v60"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["compact_mm_nig_ts_v60"].append(len(obs_cp))
        winners[(seed, "compact_mm_nig_ts_v60")] = cfg_cp[best_cp_k]

        # 4. random_1x_multi (baseline)
        t0 = time.perf_counter()
        rng = random.Random(seed * 109 + 4)
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_min_y = {r: 0.0 for r in train_regimes}
        r_run = 0
        for _ in range(budget_runs // 2):
            cfg = _sample_random_cfg(rng, pruned=False)
            ymap: Dict[int, float] = {}
            for r in train_regimes:
                rep = _eval_single(k, cfg, regime=r, n_ops=mini_n, seed=train_seed)
                y = math.log(max(rep["elapsed_us"], 1.0) / max(base_lat[r], 1.0))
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
    k59 = GnoV59NativeKernel()
    k60 = GnoV60NativeKernel()
    try:
        seeds = [3001, 3002]
        repeats = 7
        n_ops = 184_320

        # Warmup
        k59.run_hoist_bench(mode="v59_hoist_simd4", workers=2, n_ops=9_600, regime=1, seed=3001)
        k60.run_simd8_bench(mode="v60_simd8", workers=2, n_ops=9_600, regime=1, seed=3001)

        winners, search_rows, wall_ms, avg_distinct = run_policy_search(k60, seeds=seeds, budget_runs=18)

        search_csv = os.path.join(OUT_DIR, "search-v60.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v59_adapt70 = dict(BASE_CFG, load_factor_pct=70, probe_step_mode=2)
        cfg_v60_lin70 = dict(BASE_CFG, load_factor_pct=70, probe_step_mode=0)
        cfg_v60_quad80 = dict(BASE_CFG, load_factor_pct=80, probe_step_mode=1)
        cfg_v60_adapt70 = dict(BASE_CFG, load_factor_pct=70, probe_step_mode=2)
        cfg_v60_adapt80 = dict(BASE_CFG, load_factor_pct=80, probe_step_mode=2)

        meas_rows: List[Dict[str, Any]] = []
        mismatches = 0
        total_checked = 0

        for regime, rname in HOLDOUT_REGIMES:
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v60_adapt70),
                    ("v59_hoist_adapt_lf70", "v59", cfg_v59_adapt70),
                    ("v60_simd8_lin_lf70", "v60", cfg_v60_lin70),
                    ("v60_simd8_quad_lf80", "v60", cfg_v60_quad80),
                    ("v60_simd8_adapt_lf70", "v60", cfg_v60_adapt70),
                    ("v60_simd8_adapt_lf80", "v60", cfg_v60_adapt80),
                    ("search_2stage_single", "v60", winners[(seed, "mo_thompson_2stage_single")]),
                    ("search_mm_nig_onehot_v59", "v60", winners[(seed, "mm_nig_ts_onehot_v59")]),
                    ("search_compact_mm_ts_v60", "v60", winners[(seed, "compact_mm_nig_ts_v60")]),
                    ("search_random_1x_multi", "v60", winners[(seed, "random_1x_multi")]),
                ]
                prev_eng = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        if prev_eng is not None and eng != prev_eng:
                            time.sleep(0.002)
                        prev_eng = eng
                        if eng == "posix":
                            r = k60.run_simd8_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v59":
                            r = k59.run_hoist_bench(mode="v59_hoist_simd4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k60.run_simd8_bench(mode="v60_simd8", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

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
                o = eval_simd8_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                r = k60.run_simd8_bench(
                    mode="v60_simd8", workers=2, n_ops=9_600, regime=regime, seed=seed, config=cfg_v60_adapt80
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

        cu_path = os.path.join(OUT_DIR, "gno_v60_simd8_megakernel.cu")
        cu_sha = emit_v60_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-SIMD8 v6.0 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/6"
        )
        print(
            f"SHA256: measurements-v60.csv={_sha(meas_csv)} ({len(meas_rows)} rows), "
            f"search-v60.csv={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print("Search wall_ms:", {m: round(v, 1) for m, v in wall_ms.items()}, "| avg_distinct_cfgs:", avg_distinct)
        for seed in seeds:
            for m in ("mo_thompson_2stage_single", "mm_nig_ts_onehot_v59", "compact_mm_nig_ts_v60", "random_1x_multi"):
                w_cfg = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:25s}: lf={w_cfg['load_factor_pct']} pstep={w_cfg['probe_step_mode']} "
                    f"gran={w_cfg['filter_gran']} pt={w_cfg['promote_thresh']} sk={w_cfg['skew_mult']} hfn={w_cfg['hash_fn']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v59_hoist_adapt_lf70",
            "v60_simd8_lin_lf70",
            "v60_simd8_quad_lf80",
            "v60_simd8_adapt_lf70",
            "v60_simd8_adapt_lf80",
            "search_2stage_single",
            "search_mm_nig_onehot_v59",
            "search_compact_mm_ts_v60",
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
                aq = int(statistics.median(r["adaptive_quad_selected"] for r in crows))
                print(
                    f"  {cname:25s} P50={p50:9.2f}us (IQR={iqr:6.1f} P95={p95:8.1f} P99={p99:8.1f}) "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v59/p50:4.2f}x v59) "
                    f"exec={ex:7.1f} ipc={ip:6.1f} ckpt={ck:5.1f} rec={rc:6.1f} ovf={ov:5d} aq={aq}"
                )
    finally:
        k60.close()
        k59.close()


if __name__ == "__main__":
    run_experiment()
