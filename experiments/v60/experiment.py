"""GPU-Native OS v6.0 (`GNO-WIDE8`) Full Experiment, Controlled Ablation & Compact-Ordinal Bandit Suite.

Compares:
  - POSIX baseline (`posix_pipe_criu`, 1T)
  - Unmodified v5.9 champion (`v59_hoist_adapt_lf70`, 2T)
  - v6.0 controlled ablation (`v60_w4_ilp4_lf70`: 4-way + 4x ILP recovery)
  - v6.0 8-way AVX2 SIMD8 kernels (`v60_w8_adapt_lf70`, `v60_w8_adapt_lf80`, `v60_w8_adapt_lf85`, `v60_w8_lin_lf80`)
  - Equal-budget (B = 18 runs, N = 24,000, regimes 0 & 2) policy search showdown:
      * `mm_nig_ts_ord` (v6.0 compact-ordinal + 2D simplex contrasts, d = 11, stratified maximin warm-start, minimax pruning)
      * `mm_nig_ts_onehot` (v5.9 one-hot NIG-TS on the same v6.0 space, d = 31)
      * `random_1x_multi` (9 uniform random pairs, 18 runs)

Evaluated on 3 unseen large-scale holdouts (`N = 184,320`, `E = 8` checkpoints, 2 seeds x 7 interleaved repeats = 14 samples/cand).
"""
import csv
import hashlib
import itertools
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
    eval_wide8_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

FIXED_DEFAULTS: Dict[str, int] = {
    "ipc_ring_bits": 8,
    "headroom_pct": 120,
    "pre_promote_rec": 1,
}

ACTIVE_SPACE: Dict[str, List[int]] = {
    "bucket_way": [4, 8],
    "load_factor_pct": [70, 80, 85],
    "filter_gran": [1, 2],
    "promote_thresh": [8, 16, 32, 64],
    "skew_mult": [8, 12, 16, 24],
    "rho_thresh_pct": [125, 150, 200],
    "probe_step_mode": [0, 1, 2],
    "hash_fn": [0, 1, 2],
}

FULL_SPACE: Dict[str, List[int]] = {
    **ACTIVE_SPACE,
    "pre_promote_rec": [0, 1],
    "headroom_pct": [105, 120, 140],
    "ipc_ring_bits": [6, 8, 10],
}

ACTIVE_KEYS: List[str] = list(ACTIVE_SPACE.keys())
FULL_KEYS: List[str] = list(FULL_SPACE.keys())

BASE_CFG: Dict[str, int] = {
    "bucket_way": 8,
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
}

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]

_INV_SQRT3 = 1.0 / math.sqrt(3.0)
_SIMPLEX_3 = {
    0: (-1.0, -_INV_SQRT3),
    1: (+1.0, -_INV_SQRT3),
    2: (0.0, +2.0 * _INV_SQRT3),
}
_LF_MAP = {70: -1.0, 80: 0.0, 85: +1.0}  # linear in 1/(1 - lf/100) = {3.33, 5.00, 6.67}
_LOG_SKEW_LO, _LOG_SKEW_HI = math.log2(8), math.log2(24)
_LOG_RHO_LO, _LOG_RHO_HI = math.log2(125), math.log2(200)


def _scale_log2(val: float, lo: float, hi: float) -> float:
    return 2.0 * (math.log2(val) - lo) / (hi - lo) - 1.0


def encode_ordinal(cfg: Dict[str, int]) -> List[float]:
    """Compact d=11 feature vector: [1.0, 6 centered ordinal/binary, 4 orthogonal simplex contrasts]."""
    p1, p2 = _SIMPLEX_3[cfg["probe_step_mode"]]
    h1, h2 = _SIMPLEX_3[cfg["hash_fn"]]
    return [
        1.0,
        1.0 if cfg["bucket_way"] == 8 else -1.0,
        _LF_MAP[cfg["load_factor_pct"]],
        1.0 if cfg["filter_gran"] == 2 else -1.0,
        (math.log2(cfg["promote_thresh"]) - 4.5) / 1.5,
        _scale_log2(cfg["skew_mult"], _LOG_SKEW_LO, _LOG_SKEW_HI),
        _scale_log2(cfg["rho_thresh_pct"], _LOG_RHO_LO, _LOG_RHO_HI),
        p1, p2,
        h1, h2,
    ]


def encode_onehot(cfg: Dict[str, int]) -> List[float]:
    """v5.9-style one-hot encoding across all 11 knobs (d=31)."""
    phi: List[float] = [1.0]
    for p in FULL_KEYS:
        val = cfg[p]
        for v in FULL_SPACE[p]:
            phi.append(1.0 if val == v else 0.0)
    return phi


ORD_DIM = len(encode_ordinal(BASE_CFG))
ONEHOT_DIM = len(encode_onehot(BASE_CFG))


def _cholesky(mat: List[List[float]]) -> List[List[float]]:
    d = len(mat)
    L = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = mat[i][i] - s
                L[i][j] = math.sqrt(val if val > 1e-12 else 1e-12)
            else:
                L[i][j] = (mat[i][j] - s) / L[j][j]
    return L


def _solve_lower(L: List[List[float]], b: List[float]) -> List[float]:
    d = len(b)
    y = [0.0] * d
    for i in range(d):
        y[i] = (b[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    return y


def _solve_upper_t(L: List[List[float]], y: List[float]) -> List[float]:
    d = len(y)
    x = [0.0] * d
    for i in range(d - 1, -1, -1):
        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, d))) / L[i][i]
    return x


class NIGLinearModel:
    """Conjugate Normal-Inverse-Gamma linear model on standardized log-latency."""

    def __init__(self, d: int, lam0: float = 2.0, lam_int: float = 0.01, a0: float = 3.0, sigma0: float = 0.35):
        self.d = d
        self.lam_diag = [lam_int] + [lam0] * (d - 1)
        self.a0 = a0
        self.b0 = a0 * (sigma0 ** 2)
        self.xs: List[List[float]] = []
        self.log_ys: List[float] = []
        self.mu_y = 0.0
        self.sd_y = 0.15

    def add(self, phi: List[float], latency_us: float) -> None:
        self.xs.append(phi)
        self.log_ys.append(math.log(max(latency_us, 1e-6)))
        self.mu_y = statistics.fmean(self.log_ys)
        if len(self.log_ys) >= 2:
            self.sd_y = max(statistics.stdev(self.log_ys), 0.05)
        else:
            self.sd_y = 0.15

    def _posterior(self):
        d = self.d
        prec = [[0.0] * d for _ in range(d)]
        for i in range(d):
            prec[i][i] = self.lam_diag[i]
        xty = [0.0] * d
        yty = 0.0
        for phi, ly in zip(self.xs, self.log_ys):
            z = (ly - self.mu_y) / self.sd_y
            yty += z * z
            for i in range(d):
                xty[i] += phi[i] * z
                for j in range(i, d):
                    prec[i][j] += phi[i] * phi[j]
        for i in range(d):
            for j in range(i):
                prec[i][j] = prec[j][i]
        L = _cholesky(prec)
        mu_n = _solve_upper_t(L, _solve_lower(L, xty))
        a_n = self.a0 + 0.5 * len(self.xs)
        quad = sum(mu_n[i] * xty[i] for i in range(d))
        b_n = self.b0 + 0.5 * max(0.0, yty - quad)
        return L, mu_n, a_n, b_n

    def sample_weights(self, rng: random.Random) -> List[float]:
        L, mu_n, a_n, b_n = self._posterior()
        sigma2 = 1.0 / max(rng.gammavariate(a_n, 1.0 / max(b_n, 1e-12)), 1e-12)
        sigma = math.sqrt(min(4.0, max(1e-4, sigma2)))
        u = [rng.gauss(0.0, sigma) for _ in range(self.d)]
        noise = _solve_upper_t(L, u)
        return [mu_n[i] + noise[i] for i in range(self.d)]

    def predict_us(self, weights: List[float], phi: List[float]) -> float:
        z_hat = sum(w * x for w, x in zip(weights, phi))
        z_hat = max(-6.0, min(6.0, z_hat))
        return math.exp(self.mu_y + self.sd_y * z_hat)


def _sq_dist(a: List[float], b: List[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def _build_active_grid() -> List[Dict[str, int]]:
    grid = []
    for vals in itertools.product(*(ACTIVE_SPACE[k] for k in ACTIVE_KEYS)):
        cfg = dict(FIXED_DEFAULTS)
        cfg.update(zip(ACTIVE_KEYS, vals))
        grid.append(cfg)
    return grid


def _select_maximin_warmstart(
    grid: List[Dict[str, int]], feats: List[List[float]], k_init: int, rng: random.Random, n_trials: int = 200
) -> List[int]:
    best_idxs: List[int] = []
    best_min_d = -1.0
    n = len(grid)
    for _ in range(n_trials):
        cand = rng.sample(range(n), k_init)
        if (
            len({grid[i]["bucket_way"] for i in cand}) < 2
            or len({grid[i]["load_factor_pct"] for i in cand}) < 3
            or len({grid[i]["probe_step_mode"] for i in cand}) < 3
            or len({grid[i]["hash_fn"] for i in cand}) < 3
        ):
            continue
        min_d = min(
            _sq_dist(feats[cand[a]], feats[cand[b]])
            for a in range(k_init) for b in range(a + 1, k_init)
        )
        if min_d > best_min_d:
            best_min_d = min_d
            best_idxs = cand
    return best_idxs if best_idxs else rng.sample(range(n), k_init)


def _sample_random_full(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(FULL_SPACE[p]) for p in FULL_KEYS}


def _mutate_full(rng: random.Random, base: Dict[str, int], steps: int = 1) -> Dict[str, int]:
    c = dict(base)
    for _ in range(steps):
        p = rng.choice(FULL_KEYS)
        c[p] = rng.choice(FULL_SPACE[p])
    return c


def _cfg_key_full(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(cfg[p] for p in FULL_KEYS)


def _eval_single(k: GnoV60NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_wide8_bench(
        mode="v60_wide8_simd8", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
    )


def _make_search_row(
    seed: int, method: str, run_idx: int, stage: str, regime: int, cfg: Dict[str, int], rep: Dict[str, Any], loss: float
) -> Dict[str, Any]:
    return {
        "seed": seed,
        "method": method,
        "run_idx": run_idx,
        "stage": stage,
        "train_regime": regime,
        "bucket_way": cfg["bucket_way"],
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
    wall_ms: Dict[str, float] = {
        "mm_nig_ts_ord": 0.0,
        "mm_nig_ts_onehot": 0.0,
        "random_1x_multi": 0.0,
    }
    distinct_cfgs: Dict[str, List[int]] = {
        "mm_nig_ts_ord": [],
        "mm_nig_ts_onehot": [],
        "random_1x_multi": [],
    }
    r0, r2 = 0, 2
    mini_n = 24_000
    grid = _build_active_grid()
    feats = [encode_ordinal(c) for c in grid]

    for seed in seeds:
        train_seed = seed + 100

        # ------------------------------------------------------------------
        # 1. v6.0 Compact-Ordinal + Simplex Minimax NIG-TS (d = 11, B = 18)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        rng = random.Random(seed * 113 + 1)
        models = {r0: NIGLinearModel(d=ORD_DIM), r2: NIGLinearModel(d=ORD_DIM)}
        obs: Dict[int, Dict[int, float]] = {}
        runs_used = 0
        k_init = 5
        rho = 0.05

        warm_idxs = _select_maximin_warmstart(grid, feats, k_init, rng)
        for idx in warm_idxs:
            obs[idx] = {}
            for r in (r0, r2):
                rep = _eval_single(k, grid[idx], regime=r, n_ops=mini_n, seed=train_seed)
                lat = rep["elapsed_us"]
                obs[idx][r] = lat
                models[r].add(feats[idx], lat)
                rows.append(_make_search_row(seed, "mm_nig_ts_ord", runs_used, "warm_maximin", r, grid[idx], rep, lat))
                runs_used += 1

        ref = {
            r0: statistics.median(obs[i][r0] for i in warm_idxs),
            r2: statistics.median(obs[i][r2] for i in warm_idxs),
        }

        def _at_score(c0: float, c2: float) -> float:
            return max(c0, c2) + rho * (c0 + c2)

        def _incumbent() -> Tuple[int, float]:
            bi, bu = -1, float("inf")
            for idx, dm in obs.items():
                if r0 in dm and r2 in dm:
                    u = _at_score(dm[r0] / ref[r0], dm[r2] / ref[r2])
                    if u < bu:
                        bu, bi = u, idx
            return bi, bu

        while runs_used < budget_runs:
            rem = budget_runs - runs_used
            w0 = models[r0].sample_weights(rng)
            w2 = models[r2].sample_weights(rng)

            if rem == 1:
                partials = [i for i, dm in obs.items() if len(dm) == 1]
                if not partials:
                    bi, _ = _incumbent()
                    rep = _eval_single(k, grid[bi], regime=r0, n_ops=mini_n, seed=train_seed)
                    rows.append(_make_search_row(seed, "mm_nig_ts_ord", runs_used, "last_verify", r0, grid[bi], rep, rep["elapsed_us"] / ref[r0]))
                    runs_used += 1
                    break
                best_p, best_sc = partials[0], float("inf")
                for idx in partials:
                    seen_r = next(iter(obs[idx]))
                    miss_r = r2 if seen_r == r0 else r0
                    c_seen = obs[idx][seen_r] / ref[seen_r]
                    w_miss = w0 if miss_r == r0 else w2
                    c_miss = models[miss_r].predict_us(w_miss, feats[idx]) / ref[miss_r]
                    sc = _at_score(c_seen, c_miss)
                    if sc < best_sc:
                        best_sc, best_p = sc, idx
                miss_r = r2 if r0 in obs[best_p] else r0
                rep = _eval_single(k, grid[best_p], regime=miss_r, n_ops=mini_n, seed=train_seed)
                obs[best_p][miss_r] = rep["elapsed_us"]
                models[miss_r].add(feats[best_p], rep["elapsed_us"])
                rows.append(_make_search_row(seed, "mm_nig_ts_ord", runs_used, "last_complete", miss_r, grid[best_p], rep, rep["elapsed_us"] / ref[miss_r]))
                runs_used += 1
                break

            best_idx, best_pred_u = -1, float("inf")
            best_c0, best_c2 = 0.0, 0.0
            for idx, phi in enumerate(feats):
                if idx in obs:
                    continue
                c0 = models[r0].predict_us(w0, phi) / ref[r0]
                c2 = models[r2].predict_us(w2, phi) / ref[r2]
                u = _at_score(c0, c2)
                if u < best_pred_u:
                    best_pred_u, best_idx, best_c0, best_c2 = u, idx, c0, c2

            n0, n2 = len(models[r0].xs), len(models[r2].xs)
            if n0 - n2 >= 3:
                first_r, second_r = r2, r0
            elif n2 - n0 >= 3:
                first_r, second_r = r0, r2
            else:
                first_r, second_r = (r0, r2) if best_c0 >= best_c2 else (r2, r0)

            rep1 = _eval_single(k, grid[best_idx], regime=first_r, n_ops=mini_n, seed=train_seed)
            lat1 = rep1["elapsed_us"]
            obs[best_idx] = {first_r: lat1}
            models[first_r].add(feats[best_idx], lat1)
            rows.append(_make_search_row(seed, "mm_nig_ts_ord", runs_used, "mm_ord_first", first_r, grid[best_idx], rep1, lat1 / ref[first_r]))
            runs_used += 1

            _, u_star = _incumbent()
            c1 = lat1 / ref[first_r]
            c2_min = min(dm[second_r] for dm in obs.values() if second_r in dm) / ref[second_r]
            u_lb = _at_score(c1, 0.95 * c2_min)
            if u_lb > u_star * 1.02:
                continue

            rep2 = _eval_single(k, grid[best_idx], regime=second_r, n_ops=mini_n, seed=train_seed)
            lat2 = rep2["elapsed_us"]
            obs[best_idx][second_r] = lat2
            models[second_r].add(feats[best_idx], lat2)
            rows.append(_make_search_row(seed, "mm_nig_ts_ord", runs_used, "mm_ord_second", second_r, grid[best_idx], rep2, lat2 / ref[second_r]))
            runs_used += 1

        win_idx, _ = _incumbent()
        wall_ms["mm_nig_ts_ord"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["mm_nig_ts_ord"].append(len(obs))
        winners[(seed, "mm_nig_ts_ord")] = dict(grid[win_idx])

        # ------------------------------------------------------------------
        # 2. v5.9-style One-Hot Minimax NIG-TS (d = 31, B = 18) Control
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        rng = random.Random(seed * 113 + 2)
        oh_models = {r0: NIGLinearModel(d=ONEHOT_DIM), r2: NIGLinearModel(d=ONEHOT_DIM)}
        oh_obs: Dict[Tuple[int, ...], Dict[int, float]] = {}
        oh_cfgs: Dict[Tuple[int, ...], Dict[str, int]] = {}
        oh_runs = 0

        def _oh_eval(cfg: Dict[str, int], r: int, stg: str) -> float:
            nonlocal oh_runs
            rep = _eval_single(k, cfg, regime=r, n_ops=mini_n, seed=train_seed)
            lat = rep["elapsed_us"]
            ck = _cfg_key_full(cfg)
            oh_cfgs[ck] = dict(cfg)
            oh_obs.setdefault(ck, {})[r] = lat
            oh_models[r].add(encode_onehot(cfg), lat)
            rows.append(_make_search_row(seed, "mm_nig_ts_onehot", oh_runs, stg, r, cfg, rep, lat / ref[r]))
            oh_runs += 1
            return lat

        for r in (r0, r2):
            _oh_eval(BASE_CFG, r, "anchor")
        warm_oh = [dict(BASE_CFG)]
        for _ in range(3):
            pool = [_sample_random_full(rng) for _ in range(32)]
            bc = max(pool, key=lambda c: min(sum(1 for p in FULL_KEYS if c[p] != w[p]) for w in warm_oh))
            warm_oh.append(bc)
            for r in (r0, r2):
                _oh_eval(bc, r, "warm_start")

        def _oh_incumbent() -> Tuple[Tuple[int, ...], float]:
            bk, bu = _cfg_key_full(BASE_CFG), float("inf")
            for ck, dm in oh_obs.items():
                if r0 in dm and r2 in dm:
                    u = _at_score(dm[r0] / ref[r0], dm[r2] / ref[r2])
                    if u < bu:
                        bu, bk = u, ck
            return bk, bu

        while oh_runs < budget_runs:
            rem = budget_runs - oh_runs
            if rem == 1:
                partials = [ck for ck, dm in oh_obs.items() if len(dm) == 1]
                if partials:
                    bp = min(partials, key=lambda ck: next(iter(oh_obs[ck].values())))
                    mr = r2 if r0 in oh_obs[bp] else r0
                    _oh_eval(oh_cfgs[bp], mr, "last_complete")
                else:
                    bk, _ = _oh_incumbent()
                    _oh_eval(oh_cfgs[bk], r0, "last_verify")
                break
            w0 = oh_models[r0].sample_weights(rng)
            w2 = oh_models[r2].sample_weights(rng)
            full_ks = [ck for ck, dm in oh_obs.items() if len(dm) == 2]
            full_ks.sort(key=lambda ck: _at_score(oh_obs[ck][r0] / ref[r0], oh_obs[ck][r2] / ref[r2]))
            tops = [oh_cfgs[ck] for ck in full_ks[:3]]
            seen_k = set(oh_obs.keys())
            cpool = []
            for _ in range(96):
                c = _sample_random_full(rng)
                if _cfg_key_full(c) not in seen_k:
                    cpool.append(c)
            for _ in range(96):
                c = _mutate_full(rng, rng.choice(tops), steps=rng.choice([1, 2]))
                if _cfg_key_full(c) not in seen_k:
                    cpool.append(c)
            best_c, best_pu, bc0, bc2 = cpool[0], float("inf"), 0.0, 0.0
            for c in cpool:
                phi = encode_onehot(c)
                c0 = oh_models[r0].predict_us(w0, phi) / ref[r0]
                c2 = oh_models[r2].predict_us(w2, phi) / ref[r2]
                u = _at_score(c0, c2)
                if u < best_pu:
                    best_pu, best_c, bc0, bc2 = u, c, c0, c2
            fr, sr = (r0, r2) if bc0 >= bc2 else (r2, r0)
            lat1 = _oh_eval(best_c, fr, "mm_oh_first")
            _, u_star = _oh_incumbent()
            c2_min = min(dm[sr] for dm in oh_obs.values() if sr in dm) / ref[sr]
            if _at_score(lat1 / ref[fr], 0.95 * c2_min) <= u_star * 1.02 and oh_runs < budget_runs:
                _oh_eval(best_c, sr, "mm_oh_second")

        bk, _ = _oh_incumbent()
        wall_ms["mm_nig_ts_onehot"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["mm_nig_ts_onehot"].append(len(oh_obs))
        winners[(seed, "mm_nig_ts_onehot")] = dict(oh_cfgs[bk])

        # ------------------------------------------------------------------
        # 3. Equal-Budget Random Pairs (B = 18 = 9 pairs) Control
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        rng = random.Random(seed * 113 + 3)
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_run = 0
        for _ in range(budget_runs // 2):
            cfg = dict(FIXED_DEFAULTS)
            cfg.update({p: rng.choice(ACTIVE_SPACE[p]) for p in ACTIVE_KEYS})
            ym: Dict[int, float] = {}
            for r in (r0, r2):
                rep = _eval_single(k, cfg, regime=r, n_ops=mini_n, seed=train_seed)
                ym[r] = rep["elapsed_us"]
                rows.append(_make_search_row(seed, "random_1x_multi", r_run, "random_pair", r, cfg, rep, ym[r] / ref[r]))
                r_run += 1
            rand_obs.append((cfg, ym))
        best_rcfg = min(rand_obs, key=lambda item: _at_score(item[1][r0] / ref[r0], item[1][r2] / ref[r2]))[0]
        wall_ms["random_1x_multi"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["random_1x_multi"].append(len(rand_obs))
        winners[(seed, "random_1x_multi")] = dict(best_rcfg)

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

        # Warm up thread pools
        k59.run_hoist_bench(mode="v59_hoist_simd4", workers=2, n_ops=9_600, regime=1, seed=3001)
        k60.run_wide8_bench(mode="v60_wide8_simd8", workers=2, n_ops=9_600, regime=1, seed=3001)

        winners, search_rows, wall_ms, avg_distinct = run_policy_search(k60, seeds=seeds, budget_runs=18)

        search_csv = os.path.join(OUT_DIR, "search-v60.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v59 = dict(BASE_CFG, load_factor_pct=70, probe_step_mode=2)
        cfg_v60_w4 = dict(BASE_CFG, bucket_way=4, load_factor_pct=70, probe_step_mode=2)
        cfg_v60_w8_lf70 = dict(BASE_CFG, bucket_way=8, load_factor_pct=70, probe_step_mode=2)
        cfg_v60_w8_lf80 = dict(BASE_CFG, bucket_way=8, load_factor_pct=80, probe_step_mode=2)
        cfg_v60_w8_lf85 = dict(BASE_CFG, bucket_way=8, load_factor_pct=85, probe_step_mode=2)
        cfg_v60_w8_lin80 = dict(BASE_CFG, bucket_way=8, load_factor_pct=80, probe_step_mode=0)

        meas_rows: List[Dict[str, Any]] = []
        mismatches = 0
        total_checked = 0

        for regime, rname in HOLDOUT_REGIMES:
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v60_w8_lf80),
                    ("v59_hoist_adapt_lf70", "v59", cfg_v59),
                    ("v60_w4_ilp4_lf70", "v60", cfg_v60_w4),
                    ("v60_w8_adapt_lf70", "v60", cfg_v60_w8_lf70),
                    ("v60_w8_adapt_lf80", "v60", cfg_v60_w8_lf80),
                    ("v60_w8_adapt_lf85", "v60", cfg_v60_w8_lf85),
                    ("v60_w8_lin_lf80", "v60", cfg_v60_w8_lin80),
                    ("search_mm_nig_ts_ord", "v60", winners[(seed, "mm_nig_ts_ord")]),
                    ("search_mm_nig_ts_onehot", "v60", winners[(seed, "mm_nig_ts_onehot")]),
                    ("search_random_1x_multi", "v60", winners[(seed, "random_1x_multi")]),
                ]
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        if eng == "posix":
                            r = k60.run_wide8_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v59":
                            r = k59.run_hoist_bench(mode="v59_hoist_simd4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k60.run_wide8_bench(mode="v60_wide8_simd8", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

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
                            "bucket_way": r.get("bucket_way_used", 4 if eng == "v59" else 0),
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
                o = eval_wide8_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                r = k60.run_wide8_bench(
                    mode="v60_wide8_simd8", workers=2, n_ops=9_600, regime=regime, seed=seed, config=cfg_v60_w8_lf80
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

        cu_path = os.path.join(OUT_DIR, "gno_v60_wide8_megakernel.cu")
        cu_sha = emit_v60_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-WIDE8 v6.0 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/6 | ord_dim={ORD_DIM} vs onehot_dim={ONEHOT_DIM}"
        )
        print(
            f"SHA256: measurements-v60.csv={_sha(meas_csv)} ({len(meas_rows)} rows), "
            f"search-v60.csv={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print("Search wall_ms:", {m: round(v, 1) for m, v in wall_ms.items()}, "| avg_distinct_cfgs:", avg_distinct)
        for seed in seeds:
            for m in ("mm_nig_ts_ord", "mm_nig_ts_onehot", "random_1x_multi"):
                w_cfg = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:16s}: way={w_cfg['bucket_way']} lf={w_cfg['load_factor_pct']} "
                    f"pstep={w_cfg['probe_step_mode']} gran={w_cfg['filter_gran']} "
                    f"pt={w_cfg['promote_thresh']} sk={w_cfg['skew_mult']} hfn={w_cfg['hash_fn']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v59_hoist_adapt_lf70",
            "v60_w4_ilp4_lf70",
            "v60_w8_adapt_lf70",
            "v60_w8_adapt_lf80",
            "v60_w8_adapt_lf85",
            "v60_w8_lin_lf80",
            "search_mm_nig_ts_ord",
            "search_mm_nig_ts_onehot",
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
                p95 = els[12]
                p99 = els[13]
                iqr = els[10] - els[3]
                ex = statistics.median(r["exec_us"] for r in crows)
                ip = statistics.median(r["ipc_us"] for r in crows)
                ck = statistics.median(r["ckpt_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                ov = int(statistics.median(r["bucket_overflows"] for r in crows))
                print(
                    f"  {cname:25s} P50={p50:9.2f}us (P95={p95:8.1f} P99={p99:8.1f} IQR={iqr:6.1f}) "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v59/p50:4.2f}x v59) "
                    f"exec={ex:7.1f} ipc={ip:6.1f} ckpt={ck:5.1f} rec={rc:6.1f} ovf={ov:5d}"
                )
    finally:
        k60.close()
        k59.close()


if __name__ == "__main__":
    run_experiment()
