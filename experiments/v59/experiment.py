"""GPU-Native OS v5.9 (`GNO-HOIST`) Full Experiment, Ablation & MM-NIG-TS Minimax Bandit Suite.

Compares POSIX baseline, unmodified v5.6 (`v56_simd4_lf70`), unmodified v5.8 (`v58_split_adapt_lf70`),
and v5.9 loop-hoisted kernels (`v59_hoist_lin_lf70`, `v59_hoist_quad_lf80`, `v59_hoist_adapt_lf70`,
`v59_hoist_adapt_lf80`) plus equal-budget 18-run policy search (`mo_thompson_2stage_single`,
`mm_nig_ts_multi`, `random_1x_multi`) across 3 unseen large-scale holdout regimes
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

from experiments.v56.runtime import GnoV56NativeKernel
from experiments.v58.runtime import GnoV58NativeKernel
from experiments.v59.runtime import (
    GnoV59NativeKernel,
    emit_v59_cuda_megakernel,
    eval_hoist_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SEARCH_SPACE: Dict[str, List[int]] = {
    "load_factor_pct": [55, 70, 80],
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


def _encode_phi(cfg: Dict[str, int]) -> List[float]:
    """One-hot feature vector with intercept (zero external dependencies)."""
    phi: List[float] = [1.0]
    for p in PARAM_NAMES:
        val = cfg[p]
        for v in SEARCH_SPACE[p]:
            phi.append(1.0 if val == v else 0.0)
    return phi


PHI_DIM = len(_encode_phi(BASE_CFG))


class NIGLinearBandit:
    """Conjugate Normal-Inverse-Gamma linear bandit with O(d^2) Sherman-Morrison updates."""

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
    return {p: rng.choice(SEARCH_SPACE[p]) for p in PARAM_NAMES}


def _mutate_cfg(rng: random.Random, base: Dict[str, int], steps: int = 1) -> Dict[str, int]:
    c = dict(base)
    for _ in range(steps):
        p = rng.choice(PARAM_NAMES)
        c[p] = rng.choice(SEARCH_SPACE[p])
    return c


def _eval_single(k: GnoV59NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_hoist_bench(
        mode="v59_hoist_simd4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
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
    k: GnoV59NativeKernel, seeds: List[int], budget_runs: int = 18
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float]]:
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    wall_ms: Dict[str, float] = {
        "mo_thompson_2stage_single": 0.0,
        "mm_nig_ts_multi": 0.0,
        "random_1x_multi": 0.0,
    }
    distinct_cfgs: Dict[str, List[int]] = {
        "mo_thompson_2stage_single": [],
        "mm_nig_ts_multi": [],
        "random_1x_multi": [],
    }
    train_regimes = [0, 2]
    mini_n = 24_000

    for seed in seeds:
        train_seed = seed + 100

        t0 = time.perf_counter()
        rng = random.Random(seed * 107 + 1)
        param_scores: Dict[str, Dict[int, List[float]]] = {p: {v: [] for v in vals} for p, vals in SEARCH_SPACE.items()}
        cands_s1: List[Tuple[float, Dict[str, int], float]] = []
        seen_s1 = set()
        for ev in range(budget_runs - 6):
            if ev < 3:
                cfg = _sample_random_cfg(rng)
            else:
                cfg = {}
                for p, vals in SEARCH_SPACE.items():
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

        t0 = time.perf_counter()
        rng = random.Random(seed * 107 + 2)
        models = {r: NIGLinearBandit(PHI_DIM, lam0=2.0, a0=2.0, sigma0=0.05) for r in train_regimes}
        base_lat: Dict[int, float] = {}
        obs_by_cfg: Dict[Tuple[int, ...], Dict[int, float]] = {}
        cfg_by_key: Dict[Tuple[int, ...], Dict[str, int]] = {}
        min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
        runs_used = 0

        def _eval_and_update(cfg: Dict[str, int], reg: int, stage: str) -> float:
            nonlocal runs_used
            rep = _eval_single(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed)
            if reg not in base_lat:
                base_lat[reg] = rep["elapsed_us"]
            y = math.log(max(rep["elapsed_us"], 1.0) / max(base_lat[reg], 1.0))
            phi = _encode_phi(cfg)
            models[reg].update(phi, y)
            ck = _cfg_key(cfg)
            cfg_by_key[ck] = dict(cfg)
            obs_by_cfg.setdefault(ck, {})[reg] = y
            if y < min_y[reg]:
                min_y[reg] = y
            rows.append(_make_search_row(seed, "mm_nig_ts_multi", runs_used, stage, reg, cfg, rep, y))
            runs_used += 1
            return y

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
            for ck, ymap in obs_by_cfg.items():
                if len(ymap) == len(train_regimes):
                    j = _tchebycheff(ymap, zs, rho=0.1)
                    if j < best_j:
                        best_j, best_k = j, ck
            return best_j, best_k

        while runs_used < budget_runs:
            rem = budget_runs - runs_used
            zs = _current_z_star()
            j_best, inc_key = _current_best_full()

            if rem == 1:
                partial = [ck for ck, ym in obs_by_cfg.items() if len(ym) == 1]
                if partial:
                    best_pk = min(partial, key=lambda ck: next(iter(obs_by_cfg[ck].values())))
                    missing_r = [r for r in train_regimes if r not in obs_by_cfg[best_pk]][0]
                    _eval_and_update(cfg_by_key[best_pk], missing_r, "last_complete")
                else:
                    _eval_and_update(cfg_by_key[inc_key], train_regimes[0], "last_verify")
                break

            w_samp = {r: models[r].sample_weights(rng) for r in train_regimes}
            full_keys = [ck for ck, ym in obs_by_cfg.items() if len(ym) == len(train_regimes)]
            full_keys.sort(key=lambda ck: _tchebycheff(obs_by_cfg[ck], zs, rho=0.1))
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
                phi = _encode_phi(c)
                py = {r: sum(phi[i] * w_samp[r][i] for i in range(PHI_DIM)) for r in train_regimes}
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
            if lb <= j_best + 0.02 and runs_used < budget_runs:
                _eval_and_update(best_cand, r_second, "mm_ts_second")

        zs_final = _current_z_star()
        full_keys = [ck for ck, ym in obs_by_cfg.items() if len(ym) == len(train_regimes)]
        best_final_key = min(
            full_keys,
            key=lambda ck: _tchebycheff(
                {r: models[r].ucb(_encode_phi(cfg_by_key[ck]), gamma=0.5) for r in train_regimes},
                zs_final,
                rho=0.1,
            ),
        )
        wall_ms["mm_nig_ts_multi"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["mm_nig_ts_multi"].append(len(obs_by_cfg))
        winners[(seed, "mm_nig_ts_multi")] = cfg_by_key[best_final_key]

        t0 = time.perf_counter()
        rng = random.Random(seed * 107 + 3)
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_min_y = {r: 0.0 for r in train_regimes}
        r_run = 0
        for _ in range(budget_runs // 2):
            cfg = _sample_random_cfg(rng)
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
    k56 = GnoV56NativeKernel()
    k58 = GnoV58NativeKernel()
    k59 = GnoV59NativeKernel()
    try:
        seeds = [2901, 2902]
        repeats = 7
        n_ops = 184_320

        k56.run_simd4_bench(mode="v56_simd4_bucket", workers=2, n_ops=9_600, regime=1, seed=2901)
        k58.run_split_bench(mode="v58_split_simd4", workers=2, n_ops=9_600, regime=1, seed=2901)
        k59.run_hoist_bench(mode="v59_hoist_simd4", workers=2, n_ops=9_600, regime=1, seed=2901)

        winners, search_rows, wall_ms, avg_distinct = run_policy_search(k59, seeds=seeds, budget_runs=18)

        search_csv = os.path.join(OUT_DIR, "search-v59.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v56_lf70 = dict(BASE_CFG, load_factor_pct=70)
        cfg_v58_adapt70 = dict(BASE_CFG, load_factor_pct=70, probe_step_mode=2)
        cfg_v59_lin70 = dict(BASE_CFG, load_factor_pct=70, probe_step_mode=0)
        cfg_v59_quad80 = dict(BASE_CFG, load_factor_pct=80, probe_step_mode=1)
        cfg_v59_adapt70 = dict(BASE_CFG, load_factor_pct=70, probe_step_mode=2)
        cfg_v59_adapt80 = dict(BASE_CFG, load_factor_pct=80, probe_step_mode=2)

        meas_rows: List[Dict[str, Any]] = []
        mismatches = 0
        total_checked = 0

        for regime, rname in HOLDOUT_REGIMES:
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v59_adapt70),
                    ("v56_simd4_lf70", "v56", cfg_v56_lf70),
                    ("v58_split_adapt_lf70", "v58", cfg_v58_adapt70),
                    ("v59_hoist_lin_lf70", "v59", cfg_v59_lin70),
                    ("v59_hoist_quad_lf80", "v59", cfg_v59_quad80),
                    ("v59_hoist_adapt_lf70", "v59", cfg_v59_adapt70),
                    ("v59_hoist_adapt_lf80", "v59", cfg_v59_adapt80),
                    ("search_2stage_single", "v59", winners[(seed, "mo_thompson_2stage_single")]),
                    ("search_mm_nig_ts_multi", "v59", winners[(seed, "mm_nig_ts_multi")]),
                    ("search_random_1x_multi", "v59", winners[(seed, "random_1x_multi")]),
                ]
                for rep in range(repeats):
                    for cname, eng, cfg in cands:
                        if eng == "posix":
                            r = k59.run_hoist_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v56":
                            r = k56.run_simd4_bench(mode="v56_simd4_bucket", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v58":
                            r = k58.run_split_bench(mode="v58_split_simd4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k59.run_hoist_bench(mode="v59_hoist_simd4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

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
                o = eval_hoist_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                r = k59.run_hoist_bench(
                    mode="v59_hoist_simd4", workers=2, n_ops=9_600, regime=regime, seed=seed, config=cfg_v59_adapt70
                )
                if (
                    r["read_xor_64"] != o["read_xor_64"]
                    or r["ipc_xor_64"] != o["ipc_xor_64"]
                    or r["recovered_xor_64"] != o["recovered_xor_64"]
                ):
                    oracle_mismatches += 1

        meas_csv = os.path.join(OUT_DIR, "measurements-v59.csv")
        with open(meas_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
            writer.writeheader()
            writer.writerows(meas_rows)

        cu_path = os.path.join(OUT_DIR, "gno_v59_hoist_megakernel.cu")
        cu_sha = emit_v59_cuda_megakernel(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-HOIST v5.9 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/6"
        )
        print(
            f"SHA256: measurements-v59.csv={_sha(meas_csv)} ({len(meas_rows)} rows), "
            f"search-v59.csv={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print("Search wall_ms:", {m: round(v, 1) for m, v in wall_ms.items()}, "| avg_distinct_cfgs:", avg_distinct)
        for seed in seeds:
            for m in ("mo_thompson_2stage_single", "mm_nig_ts_multi", "random_1x_multi"):
                w_cfg = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m}: lf={w_cfg['load_factor_pct']} pstep={w_cfg['probe_step_mode']} "
                    f"gran={w_cfg['filter_gran']} pt={w_cfg['promote_thresh']} sk={w_cfg['skew_mult']} hfn={w_cfg['hash_fn']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v56_simd4_lf70",
            "v58_split_adapt_lf70",
            "v59_hoist_lin_lf70",
            "v59_hoist_quad_lf80",
            "v59_hoist_adapt_lf70",
            "v59_hoist_adapt_lf80",
            "search_2stage_single",
            "search_mm_nig_ts_multi",
            "search_random_1x_multi",
        )
        for _, rname in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = [row for row in meas_rows if row["regime"] == rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v56 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v56_simd4_lf70")
            p50_v58 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v58_split_adapt_lf70")
            for cname in cand_order:
                crows = [r for r in sub if r["candidate"] == cname]
                els = sorted(r["elapsed_us"] for r in crows)
                p50 = statistics.median(els)
                iqr = els[10] - els[3]
                ex = statistics.median(r["exec_us"] for r in crows)
                ip = statistics.median(r["ipc_us"] for r in crows)
                ck = statistics.median(r["ckpt_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                ov = int(statistics.median(r["bucket_overflows"] for r in crows))
                aq = int(statistics.median(r["adaptive_quad_selected"] for r in crows))
                print(
                    f"  {cname:25s} P50={p50:9.2f}us (IQR={iqr:6.1f}) "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v56/p50:4.2f}x v56, {p50_v58/p50:4.2f}x v58) "
                    f"exec={ex:7.1f} ipc={ip:6.1f} ckpt={ck:5.1f} rec={rc:6.1f} ovf={ov:5d} aq={aq}"
                )
    finally:
        k59.close()
        k58.close()
        k56.close()


if __name__ == "__main__":
    run_experiment()
