"""Search algorithms (Random Search, Evolutionary Algorithm, Gaussian-Process Bayesian Optimization)
for GPU-Native OS v7.3 (`GNO-EVO-BO`) over the 8-dimensional discrete `v7.2` kernel configuration space.
"""
import math
import random
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm

SEARCH_SPACE: Dict[str, List[int]] = {
    "load_factor_pct": [45, 55, 65, 70, 80],
    "probe_step_mode": [0, 1, 2],
    "promote_thresh": [8, 16, 32, 64],
    "skew_mult": [6, 12, 24],
    "rho_thresh_pct": [120, 150, 200],
    "ipc_ring_bits": [6, 8, 10],
    "ro_sparse_pf": [0, 1, 2],
    "rw_batch_split": [0, 1, 2],
}
KNOB_NAMES: List[str] = list(SEARCH_SPACE.keys())


def encode_cfg(cfg: Dict[str, int]) -> np.ndarray:
    """Map discrete config dict into normalized [0, 1]^D vector for GP surrogate."""
    vec = np.zeros(len(KNOB_NAMES), dtype=np.float64)
    for i, k in enumerate(KNOB_NAMES):
        vals = SEARCH_SPACE[k]
        idx = vals.index(int(cfg[k]))
        vec[i] = idx / max(1, len(vals) - 1)
    return vec


def cfg_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(int(cfg[k]) for k in KNOB_NAMES)


def random_cfg(rng: random.Random) -> Dict[str, int]:
    return {k: rng.choice(SEARCH_SPACE[k]) for k in KNOB_NAMES}


def run_random_search(
    eval_fn: Callable[[Dict[str, int]], float],
    budget: int = 36,
    seed: int = 7301,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    seen = set()
    history: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_cfg: Dict[str, int] = {}

    for step in range(budget):
        cfg = random_cfg(rng)
        for _ in range(32):
            if cfg_key(cfg) not in seen:
                break
            cfg = random_cfg(rng)
        seen.add(cfg_key(cfg))
        score = eval_fn(cfg)
        if score < best_score:
            best_score = score
            best_cfg = dict(cfg)
        history.append({"step": step, "score": score, "best_so_far": best_score, "cfg": dict(cfg)})

    return {"method": "random_search", "seed": seed, "budget": budget, "best_score": best_score, "best_cfg": best_cfg, "history": history}


def run_evolutionary_search(
    eval_fn: Callable[[Dict[str, int]], float],
    budget: int = 36,
    seed: int = 7301,
    pop_size: int = 6,
    mut_prob: float = 0.25,
) -> Dict[str, Any]:
    """Elitist (mu + lambda) Evolutionary Strategy with tournament selection, uniform crossover & creep mutation."""
    rng = random.Random(seed)
    seen = set()
    history: List[Dict[str, Any]] = []
    pop: List[Tuple[float, Dict[str, int]]] = []
    best_score = float("inf")
    best_cfg: Dict[str, int] = {}

    def _eval_and_record(step: int, cfg: Dict[str, int]) -> float:
        nonlocal best_score, best_cfg
        seen.add(cfg_key(cfg))
        sc = eval_fn(cfg)
        if sc < best_score:
            best_score = sc
            best_cfg = dict(cfg)
        history.append({"step": step, "score": sc, "best_so_far": best_score, "cfg": dict(cfg)})
        return sc

    step = 0
    while len(pop) < min(pop_size, budget):
        cfg = random_cfg(rng)
        if cfg_key(cfg) in seen:
            continue
        sc = _eval_and_record(step, cfg)
        pop.append((sc, cfg))
        step += 1

    while step < budget:
        offspring: List[Tuple[float, Dict[str, int]]] = []
        n_gen = min(pop_size, budget - step)
        for _ in range(n_gen):
            p1 = min(rng.sample(pop, k=min(3, len(pop))), key=lambda x: x[0])[1]
            p2 = min(rng.sample(pop, k=min(3, len(pop))), key=lambda x: x[0])[1]
            child: Dict[str, int] = {}
            for k in KNOB_NAMES:
                val = p1[k] if rng.random() < 0.5 else p2[k]
                if rng.random() < mut_prob:
                    vals = SEARCH_SPACE[k]
                    idx = vals.index(val)
                    delta = rng.choice([-1, 1])
                    idx = max(0, min(len(vals) - 1, idx + delta))
                    val = vals[idx]
                child[k] = val
            for _ in range(16):
                if cfg_key(child) not in seen:
                    break
                k_mut = rng.choice(KNOB_NAMES)
                child[k_mut] = rng.choice(SEARCH_SPACE[k_mut])
            sc = _eval_and_record(step, child)
            offspring.append((sc, child))
            step += 1
        pop = sorted(pop + offspring, key=lambda x: x[0])[:pop_size]

    return {"method": "evolutionary_ea", "seed": seed, "budget": budget, "best_score": best_score, "best_cfg": best_cfg, "history": history}


def _matern52_kernel(X1: np.ndarray, X2: np.ndarray, length_scale: float = 0.65) -> np.ndarray:
    diff = X1[:, None, :] - X2[None, :, :]
    d = np.sqrt(np.sum(diff * diff, axis=2) + 1e-12) / length_scale
    s5 = math.sqrt(5.0) * d
    return (1.0 + s5 + (5.0 / 3.0) * d * d) * np.exp(-s5)


def run_bayesian_gp_search(
    eval_fn: Callable[[Dict[str, int]], float],
    budget: int = 36,
    seed: int = 7301,
    n_init: int = 8,
    cand_pool: int = 256,
    xi: float = 0.01,
) -> Dict[str, Any]:
    """Gaussian-Process Bayesian Optimization (Matern-5/2 kernel + Expected Improvement)."""
    rng = random.Random(seed)
    seen = set()
    X_obs: List[np.ndarray] = []
    y_obs: List[float] = []
    history: List[Dict[str, Any]] = []
    best_score = float("inf")
    best_cfg: Dict[str, int] = {}

    def _observe(step: int, cfg: Dict[str, int]) -> None:
        nonlocal best_score, best_cfg
        seen.add(cfg_key(cfg))
        sc = eval_fn(cfg)
        X_obs.append(encode_cfg(cfg))
        y_obs.append(sc)
        if sc < best_score:
            best_score = sc
            best_cfg = dict(cfg)
        history.append({"step": step, "score": sc, "best_so_far": best_score, "cfg": dict(cfg)})

    for step in range(min(n_init, budget)):
        cfg = random_cfg(rng)
        while cfg_key(cfg) in seen:
            cfg = random_cfg(rng)
        _observe(step, cfg)

    for step in range(n_init, budget):
        X = np.vstack(X_obs)
        y = np.array(y_obs, dtype=np.float64)
        y_mean = float(np.mean(y))
        y_std = float(np.std(y)) + 1e-6
        y_norm = (y - y_mean) / y_std
        f_best = float(np.min(y_norm))

        K = _matern52_kernel(X, X) + 1e-3 * np.eye(len(y))
        L = cho_factor(K, lower=True)
        alpha = cho_solve(L, y_norm)

        cands: List[Dict[str, int]] = []
        cand_seen = set()
        for _ in range(cand_pool * 2):
            if len(cands) >= cand_pool:
                break
            c = random_cfg(rng)
            ck = cfg_key(c)
            if ck not in seen and ck not in cand_seen:
                cand_seen.add(ck)
                cands.append(c)

        if not cands:
            cands = [random_cfg(rng)]

        Xc = np.vstack([encode_cfg(c) for c in cands])
        Ks = _matern52_kernel(Xc, X)
        mu = Ks @ alpha
        V = cho_solve(L, Ks.T)
        var = np.maximum(1.0 - np.sum(Ks.T * V, axis=0), 1e-9)
        sigma = np.sqrt(var)

        imp = f_best - mu - xi
        Z = imp / sigma
        ei = imp * norm.cdf(Z) + sigma * norm.pdf(Z)
        next_idx = int(np.argmax(ei))
        _observe(step, cands[next_idx])

    return {"method": "bayesian_gp_bo", "seed": seed, "budget": budget, "best_score": best_score, "best_cfg": best_cfg, "history": history}
