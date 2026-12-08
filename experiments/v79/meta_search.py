"""GPU-Native OS v7.9 Meta-Compiler Search Engine:
Compares Random Search (RS), Evolutionary Strategy (ES), and Pure-Python Gaussian Process Bayesian Optimization (BO-GP-EI)
over the compiler policy space backed by verified C11 v7.7/v7.8 execution engines.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from experiments.v60.oracle_v60 import (
    OP_CRASH_RECOVER,
    OP_GET,
    OP_IPC_PUSH,
    OP_TX_ABORT,
)
from experiments.v73.dag_compiler import FlatInst

BACKENDS: Tuple[str, ...] = (
    "c11_scalar_flat",
    "v77_super_1w",
    "v77_super_2w",
    "v78_alg_os_1w",
    "v78_alg_os_2w",
)

POLICY_DIM = 6


@dataclass(frozen=True)
class StreamFeatures:
    n_insts: int
    n_reuses: int
    os_frac: float
    est_os_ops: float
    est_unique_ratio: float
    est_tx_crash_frac: float


def extract_fast_features(insts: Sequence[FlatInst], n_reuses: int, n_samples: int = 256) -> StreamFeatures:
    """O(1)-cost strided feature probe over raw flat bytecode (zero oracle peeking)."""
    n = len(insts)
    if n == 0:
        return StreamFeatures(0, n_reuses, 0.0, 0.0, 1.0, 0.0)
    stride = max(1, n // n_samples)
    sampled = insts[::stride][:n_samples]
    m = len(sampled)
    os_cnt = 0
    kv_cnt = 0
    tx_crash_cnt = 0
    seen_keys = set()
    for oc, _a, _b, _c, kc, _vi, _aux in sampled:
        if oc <= OP_CRASH_RECOVER:
            os_cnt += 1
            if oc in (OP_GET, OP_IPC_PUSH, OP_TX_ABORT, OP_CRASH_RECOVER):
                tx_crash_cnt += 1
            if oc <= 4:
                kv_cnt += 1
                seen_keys.add(kc)
    os_frac = os_cnt / max(m, 1)
    est_os_ops = n * os_frac
    est_unique_ratio = (len(seen_keys) / kv_cnt) if kv_cnt > 0 else 1.0
    est_tx_crash_frac = (tx_crash_cnt / os_cnt) if os_cnt > 0 else 0.0
    return StreamFeatures(
        n_insts=n,
        n_reuses=n_reuses,
        os_frac=os_frac,
        est_os_ops=est_os_ops,
        est_unique_ratio=est_unique_ratio,
        est_tx_crash_frac=est_tx_crash_frac,
    )


def select_backend_from_policy(feat: StreamFeatures, x: Sequence[float]) -> str:
    """Deterministic mapping from (StreamFeatures, policy vector x in [0,1]^6) -> verified C11 backend."""
    reuse_min = 1.0 + 2.0 * x[0]
    cold_max_os_frac = 0.05 + 0.75 * x[1]
    dce_unique_thresh = 0.05 + 0.90 * x[2]
    dce_tx_thresh = 0.05 + 0.75 * x[3]
    shard2_thresh = 10.0 ** (3.0 + 2.2 * x[4])
    cold_min_insts = 10.0 ** (3.5 + 2.5 * x[5])

    use_jit = (feat.n_reuses >= reuse_min) or (
        feat.n_insts >= cold_min_insts and feat.os_frac <= cold_max_os_frac
    )
    if not use_jit:
        return "c11_scalar_flat"

    use_os_dce = (feat.est_unique_ratio <= dce_unique_thresh) or (feat.est_tx_crash_frac >= dce_tx_thresh)
    est_surviving = feat.est_os_ops * (min(1.0, feat.est_unique_ratio * 1.2) if use_os_dce else 1.0)
    n_shards = 2 if est_surviving >= shard2_thresh else 1

    if use_os_dce:
        return "v78_alg_os_2w" if n_shards == 2 else "v78_alg_os_1w"
    return "v77_super_2w" if n_shards == 2 else "v77_super_1w"


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _rbf_kernel(a: Sequence[float], b: Sequence[float], lengthscale: float = 0.45) -> float:
    sq = sum((ai - bi) ** 2 for ai, bi in zip(a, b))
    return math.exp(-0.5 * sq / (lengthscale * lengthscale))


def _cholesky(mat: List[List[float]]) -> List[List[float]]:
    n = len(mat)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                val = mat[i][i] - s
                L[i][j] = math.sqrt(val if val > 1e-12 else 1e-12)
            else:
                L[i][j] = (mat[i][j] - s) / L[j][j]
    return L


def _solve_lower(L: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    return y


def _solve_upper_from_lower(L: List[List[float]], y: List[float]) -> List[float]:
    n = len(y)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, n))) / L[i][i]
    return x


def run_random_search(
    objective: Callable[[Sequence[float]], float],
    budget: int = 24,
    seed: int = 1,
) -> Tuple[List[float], float, List[float]]:
    """Baseline 1: Uniform Random Search over [0,1]^POLICY_DIM."""
    rng = random.Random(seed)
    best_x: List[float] = []
    best_y = float("inf")
    trace: List[float] = []
    for _ in range(budget):
        x = [rng.random() for _ in range(POLICY_DIM)]
        y = objective(x)
        if y < best_y:
            best_y = y
            best_x = list(x)
        trace.append(best_y)
    return best_x, best_y, trace


def run_evolutionary_search(
    objective: Callable[[Sequence[float]], float],
    budget: int = 24,
    seed: int = 1,
    pop_size: int = 6,
) -> Tuple[List[float], float, List[float]]:
    """Method 2: Elitist (mu+lambda) Evolutionary Strategy with Gaussian mutation & uniform crossover."""
    rng = random.Random(seed)
    pop: List[Tuple[float, List[float]]] = []
    best_y = float("inf")
    best_x: List[float] = []
    trace: List[float] = []

    init_n = min(pop_size, budget)
    for _ in range(init_n):
        x = [rng.random() for _ in range(POLICY_DIM)]
        y = objective(x)
        pop.append((y, x))
        if y < best_y:
            best_y = y
            best_x = list(x)
        trace.append(best_y)

    evals = init_n
    sigma = 0.22
    while evals < budget:
        pop.sort(key=lambda t: t[0])
        elites = pop[: max(2, pop_size // 2)]
        p1 = rng.choice(elites)[1]
        p2 = rng.choice(elites)[1]
        child = [
            _clamp01((p1[d] if rng.random() < 0.5 else p2[d]) + rng.gauss(0.0, sigma))
            for d in range(POLICY_DIM)
        ]
        y = objective(child)
        pop.append((y, child))
        if y < best_y:
            best_y = y
            best_x = list(child)
        trace.append(best_y)
        evals += 1
        sigma *= 0.96
    return best_x, best_y, trace


def run_bayesian_opt_gp_ei(
    objective: Callable[[Sequence[float]], float],
    budget: int = 24,
    seed: int = 1,
    n_init: int = 6,
    n_candidates: int = 96,
) -> Tuple[List[float], float, List[float]]:
    """Method 3: Exact Pure-Python Gaussian Process (RBF) + Expected Improvement Bayesian Optimization."""
    rng = random.Random(seed)
    X: List[List[float]] = []
    Y: List[float] = []
    best_y = float("inf")
    best_x: List[float] = []
    trace: List[float] = []

    for _ in range(min(n_init, budget)):
        x = [rng.random() for _ in range(POLICY_DIM)]
        y = objective(x)
        X.append(x)
        Y.append(y)
        if y < best_y:
            best_y = y
            best_x = list(x)
        trace.append(best_y)

    while len(X) < budget:
        n = len(X)
        y_mean = sum(Y) / n
        y_var = sum((v - y_mean) ** 2 for v in Y) / max(n, 1)
        y_std = math.sqrt(y_var) if y_var > 1e-12 else 1.0
        yn = [(v - y_mean) / y_std for v in Y]
        y_best_n = min(yn)

        K = [[_rbf_kernel(X[i], X[j]) + (1e-4 if i == j else 0.0) for j in range(n)] for i in range(n)]
        L = _cholesky(K)
        alpha = _solve_upper_from_lower(L, _solve_lower(L, yn))

        cand_best_x = [rng.random() for _ in range(POLICY_DIM)]
        cand_best_ei = -1.0
        for _ in range(n_candidates):
            if rng.random() < 0.35 and best_x:
                cx = [_clamp01(v + rng.gauss(0.0, 0.15)) for v in best_x]
            else:
                cx = [rng.random() for _ in range(POLICY_DIM)]
            k_star = [_rbf_kernel(cx, xi) for xi in X]
            mu = sum(k * a for k, a in zip(k_star, alpha))
            v_vec = _solve_lower(L, k_star)
            var = max(1e-9, 1.0 - sum(vv * vv for vv in v_vec))
            sd = math.sqrt(var)
            imp = y_best_n - mu - 0.01
            z = imp / sd
            ei = imp * _norm_cdf(z) + sd * _norm_pdf(z)
            if ei > cand_best_ei:
                cand_best_ei = ei
                cand_best_x = cx

        y = objective(cand_best_x)
        X.append(cand_best_x)
        Y.append(y)
        if y < best_y:
            best_y = y
            best_x = list(cand_best_x)
        trace.append(best_y)

    return best_x, best_y, trace
