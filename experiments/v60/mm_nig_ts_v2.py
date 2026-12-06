"""MM-NIG-TS-v2: Compact Physical-Feature (d=10) Hierarchical Minimax Bayesian Optimizer (Zero External Dependencies)."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class KernelConfig:
    probe_mode: str       # "lin", "quad", "adapt"
    load_factor_pct: int  # 55, 65, 70, 75, 80
    promote_thresh: int   # 4, 8, 16, 32, 64
    prefetch_k: int       # 1, 4, 8, 16
    tx_tile: int          # 64, 128, 256

    def to_c_dict(self) -> Dict[str, int]:
        pm = {"lin": 0, "quad": 1, "adapt": 2}[self.probe_mode]
        return {
            "probe_mode": pm,
            "load_factor_pct": self.load_factor_pct,
            "promote_thresh": self.promote_thresh,
            "prefetch_k": self.prefetch_k,
            "tx_tile": self.tx_tile,
            "l2_gate_kb": 0,
            "table_buckets": 0,
        }


FEATURE_DIM = 10


def extract_physical_features(cfg: KernelConfig) -> List[float]:
    """Maps a GPU-Native OS kernel config to a compact d=10 physical/ordinal basis."""
    is_quad = 1.0 if cfg.probe_mode == "quad" else 0.0
    is_adapt = 1.0 if cfg.probe_mode == "adapt" else 0.0
    z_lf = (cfg.load_factor_pct - 70.0) / 20.0
    z_lf2 = z_lf * z_lf
    z_pt = math.log2(max(cfg.promote_thresh, 1)) / 6.0
    adapt_x_pt = is_adapt * z_pt
    z_pk = math.log2(max(cfg.prefetch_k, 1)) / 4.0
    pk_active = 1.0 if cfg.prefetch_k > 1 else 0.0
    z_tile = (math.log2(max(cfg.tx_tile, 1)) - 7.0) / 2.0
    pk_x_lf = z_pk * z_lf
    return [
        1.0,
        is_quad,
        is_adapt,
        z_lf,
        z_lf2,
        adapt_x_pt,
        z_pk,
        pk_active,
        z_tile,
        pk_x_lf,
    ]


def extract_onehot_v59_features(cfg: KernelConfig) -> List[float]:
    """v5.9-style sparse one-hot encoding (d=22) for direct apples-to-apples ablation."""
    probe_vals = ("lin", "quad", "adapt")
    lf_vals = (55, 65, 70, 75, 80)
    pt_vals = (4, 8, 16, 32, 64)
    pk_vals = (1, 4, 8, 16)
    tile_vals = (64, 128, 256)
    vec = [1.0]
    vec.extend(1.0 if cfg.probe_mode == v else 0.0 for v in probe_vals)
    vec.extend(1.0 if cfg.load_factor_pct == v else 0.0 for v in lf_vals)
    vec.extend(1.0 if cfg.promote_thresh == v else 0.0 for v in pt_vals)
    vec.extend(1.0 if cfg.prefetch_k == v else 0.0 for v in pk_vals)
    vec.extend(1.0 if cfg.tx_tile == v else 0.0 for v in tile_vals)
    return vec


def _normalized_design_coords(cfg: KernelConfig) -> List[float]:
    phi = extract_physical_features(cfg)
    return [
        phi[1],
        phi[2],
        (phi[3] + 1.0) * 0.5,
        phi[5],
        phi[6],
        (phi[8] + 1.0) * 0.5,
    ]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _mat_vec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> List[float]:
    return [_dot(row, vec) for row in mat]


def _cholesky_lower(mat: Sequence[Sequence[float]], base_jitter: float = 1e-9) -> List[List[float]]:
    n = len(mat)
    jitter = base_jitter
    for _ in range(7):
        L = [[0.0] * n for _ in range(n)]
        ok = True
        for i in range(n):
            for j in range(i + 1):
                s = mat[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
                if i == j:
                    s += jitter
                    if s <= 0.0:
                        ok = False
                        break
                    L[i][j] = math.sqrt(s)
                else:
                    L[i][j] = s / L[j][j]
            if not ok:
                break
        if ok:
            return L
        jitter *= 100.0
    raise ValueError("Matrix is not positive definite after jitter escalation.")


class HierarchicalNIGModel:
    """
    Joint Normal-Inverse-Gamma linear model with shared physics backbone:
        z_r(x) = phi(x)^T (beta_0 + delta_r) + eps,  eps ~ N(0, sigma^2)
    Exact O(D^2) Sherman-Morrison posterior updates.
    """

    def __init__(
        self,
        num_regimes: int,
        d: int = FEATURE_DIM,
        lambda_bias: float = 1e-3,
        lambda_shared: float = 0.5,
        lambda_delta_bias: float = 0.05,
        lambda_delta_slope: float = 3.0,
        a0: float = 2.0,
        b0: float = 0.02,
    ) -> None:
        self.R = num_regimes
        self.d = d
        self.D = (num_regimes + 1) * d

        diag_prec: List[float] = [lambda_bias] + [lambda_shared] * (d - 1)
        for _ in range(num_regimes):
            diag_prec.append(lambda_delta_bias)
            diag_prec.extend([lambda_delta_slope] * (d - 1))

        self.mu: List[float] = [0.0] * self.D
        self.sigma: List[List[float]] = [
            [1.0 / diag_prec[i] if i == j else 0.0 for j in range(self.D)]
            for i in range(self.D)
        ]
        self.a: float = a0
        self.b: float = b0
        self.n_obs: int = 0

    def psi(self, phi: Sequence[float], regime: int) -> List[float]:
        vec = [0.0] * self.D
        vec[0:self.d] = phi
        off = (regime + 1) * self.d
        vec[off:off + self.d] = phi
        return vec

    def update(self, phi: Sequence[float], regime: int, log_latency: float) -> None:
        psi = self.psi(phi, regime)
        pred = _dot(psi, self.mu)
        err = log_latency - pred
        v = _mat_vec(self.sigma, psi)
        s = 1.0 + _dot(psi, v)
        inv_s = 1.0 / s

        for i in range(self.D):
            vi = v[i] * inv_s
            row = self.sigma[i]
            for j in range(i, self.D):
                val = row[j] - vi * v[j]
                row[j] = val
                self.sigma[j][i] = val

        gain = err * inv_s
        for i in range(self.D):
            self.mu[i] += gain * v[i]
        self.a += 0.5
        self.b += 0.5 * err * err * inv_s
        self.n_obs += 1

    def predict(self, phi: Sequence[float], regime: int) -> Tuple[float, float]:
        psi = self.psi(phi, regime)
        mean = _dot(psi, self.mu)
        v = _mat_vec(self.sigma, psi)
        quad = max(_dot(psi, v), 0.0)
        std = math.sqrt((self.b / self.a) * quad)
        return mean, std

    def predict_ood(self, phi: Sequence[float]) -> float:
        return _dot(phi, self.mu[0:self.d])

    def sample_regime_betas(
        self, rng: random.Random, temperature: float = 1.0
    ) -> List[List[float]]:
        gamma_draw = max(rng.gammavariate(self.a, 1.0), 1e-12)
        sigma2 = self.b / gamma_draw
        scale = temperature * math.sqrt(sigma2)
        L = _cholesky_lower(self.sigma)
        u = [rng.gauss(0.0, 1.0) for _ in range(self.D)]
        theta = [
            self.mu[i] + scale * sum(L[i][k] * u[k] for k in range(i + 1))
            for i in range(self.D)
        ]
        beta0 = theta[0:self.d]
        betas: List[List[float]] = []
        for r in range(self.R):
            off = (r + 1) * self.d
            betas.append([beta0[j] + theta[off + j] for j in range(self.d)])
        return betas


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b))


def maximin_warm_start(
    candidates: Sequence[KernelConfig],
    n_configs: int,
    rng: random.Random,
) -> List[int]:
    coords = [_normalized_design_coords(c) for c in candidates]
    n = len(coords)
    if n_configs >= n:
        return list(range(n))

    selected = [rng.randrange(n)]
    while len(selected) < n_configs:
        best_idx = -1
        best_min_d = -1.0
        for i in range(n):
            if i in selected:
                continue
            min_d = min(_sq_dist(coords[i], coords[s]) for s in selected)
            if min_d > best_min_d:
                best_min_d = min_d
                best_idx = i
        selected.append(best_idx)

    def min_pair_dist(idxs: Sequence[int]) -> float:
        return min(
            _sq_dist(coords[idxs[a]], coords[idxs[b]])
            for a in range(len(idxs))
            for b in range(a + 1, len(idxs))
        )

    cur_score = min_pair_dist(selected)
    for _ in range(2):
        improved = False
        for pos in range(n_configs):
            for cand in range(n):
                if cand in selected:
                    continue
                trial = list(selected)
                trial[pos] = cand
                sc = min_pair_dist(trial)
                if sc > cur_score + 1e-12:
                    selected = trial
                    cur_score = sc
                    improved = True
        if not improved:
            break
    return selected


class MMNIGTSv2:
    """Compact Physical-Feature (d=10) Hierarchical Minimax-Tchebycheff Thompson Sampler."""

    def __init__(
        self,
        candidates: Sequence[KernelConfig],
        num_regimes: int = 2,
        budget: int = 18,
        seed: int = 42,
        n_warm_configs: int = 4,
        n_paired_anchors: int = 2,
        tau_max: float = 0.85,
        tau_min: float = 0.25,
        rho_aug: float = 0.05,
        kappa_prune: float = 2.0,
        beta_rec: float = 0.25,
    ) -> None:
        self.candidates = list(candidates)
        self.phis = [extract_physical_features(c) for c in self.candidates]
        self.R = num_regimes
        self.budget = budget
        self.rng = random.Random(seed)
        self.tau_max = tau_max
        self.tau_min = tau_min
        self.rho_aug = rho_aug
        self.kappa_prune = kappa_prune
        self.beta_rec = beta_rec

        self.model = HierarchicalNIGModel(num_regimes=num_regimes, d=FEATURE_DIM)
        self.observed: Dict[Tuple[int, int], float] = {}
        self.regime_counts: List[int] = [0] * num_regimes
        self.best_obs_z: List[float] = [math.inf] * num_regimes

        warm_idxs = maximin_warm_start(self.candidates, n_warm_configs, self.rng)
        self._warm_queue: List[Tuple[int, int]] = []
        for k, idx in enumerate(warm_idxs):
            if k < n_paired_anchors:
                for r in range(num_regimes):
                    self._warm_queue.append((idx, r))
            else:
                self._warm_queue.append((idx, k % num_regimes))
        self.t_warm = len(self._warm_queue)

    def _temperature(self) -> float:
        t = self.model.n_obs
        if t <= self.t_warm:
            return self.tau_max
        denom = max(self.budget - self.t_warm, 1)
        frac = min(max((t - self.t_warm) / denom, 0.0), 1.0)
        return self.tau_min + 0.5 * (self.tau_max - self.tau_min) * (1.0 + math.cos(math.pi * frac))

    def suggest(self) -> Tuple[int, int, KernelConfig]:
        if self._warm_queue:
            idx, r = self._warm_queue.pop(0)
            return idx, r, self.candidates[idx]

        tau = self._temperature()
        betas = self.model.sample_regime_betas(self.rng, temperature=tau)
        sampled_z = [[_dot(phi, betas[r]) for r in range(self.R)] for phi in self.phis]
        z_star = [
            min(self.best_obs_z[r], min(row[r] for row in sampled_z)) - 0.01
            for r in range(self.R)
        ]

        active = list(range(len(self.candidates)))
        if self.model.n_obs >= 8:
            lcbs: List[float] = []
            ucbs: List[float] = []
            for idx in active:
                max_lcb = -math.inf
                max_ucb = -math.inf
                for r in range(self.R):
                    m, s = self.model.predict(self.phis[idx], r)
                    max_lcb = max(max_lcb, (m - self.kappa_prune * s) - z_star[r])
                    max_ucb = max(max_ucb, (m + self.kappa_prune * s) - z_star[r])
                lcbs.append(max_lcb)
                ucbs.append(max_ucb)
            u_best = min(ucbs)
            pruned = [idx for idx, lcb in zip(active, lcbs) if lcb <= u_best]
            if pruned:
                active = pruned

        eligible = [
            idx for idx in active
            if any((idx, r) not in self.observed for r in range(self.R))
        ]
        if not eligible:
            eligible = [
                idx for idx in range(len(self.candidates))
                if any((idx, r) not in self.observed for r in range(self.R))
            ]

        def tch_score(idx: int) -> float:
            gaps = [sampled_z[idx][r] - z_star[r] for r in range(self.R)]
            return max(gaps) + self.rho_aug * sum(gaps)

        best_idx = min(eligible, key=tch_score)
        unobs_r = [r for r in range(self.R) if (best_idx, r) not in self.observed]
        min_cnt = min(self.regime_counts)
        lagging = [r for r in unobs_r if self.regime_counts[r] == min_cnt]
        pool_r = lagging if (max(self.regime_counts) - min_cnt >= 1 and lagging) else unobs_r

        def regime_priority(r: int) -> float:
            _, s = self.model.predict(self.phis[best_idx], r)
            return (sampled_z[best_idx][r] - z_star[r]) + s

        best_r = max(pool_r, key=regime_priority)
        return best_idx, best_r, self.candidates[best_idx]

    def observe(self, cand_idx: int, regime: int, latency_us: float) -> None:
        z = math.log(max(latency_us, 1e-6))
        self.model.update(self.phis[cand_idx], regime, z)
        self.observed[(cand_idx, regime)] = z
        self.regime_counts[regime] += 1
        if z < self.best_obs_z[regime]:
            self.best_obs_z[regime] = z

    def recommend(self) -> Tuple[int, KernelConfig]:
        means_stds = [
            [self.model.predict(phi, r) for r in range(self.R)]
            for phi in self.phis
        ]
        z_star = [
            min(self.best_obs_z[r], min(row[r][0] for row in means_stds)) - 0.01
            for r in range(self.R)
        ]

        def rec_score(idx: int) -> float:
            gaps = [
                (means_stds[idx][r][0] + self.beta_rec * means_stds[idx][r][1]) - z_star[r]
                for r in range(self.R)
            ]
            return max(gaps) + self.rho_aug * sum(gaps)

        best_idx = min(range(len(self.candidates)), key=rec_score)
        return best_idx, self.candidates[best_idx]


class V59OneHotMMNIGTS:
    """v5.9 baseline: sparse one-hot encoding (d=22) with independent per-regime models."""

    def __init__(self, candidates: Sequence[KernelConfig], num_regimes: int = 2, budget: int = 18, seed: int = 42) -> None:
        self.candidates = list(candidates)
        self.phis = [extract_onehot_v59_features(c) for c in self.candidates]
        self.d = len(self.phis[0])
        self.R = num_regimes
        self.budget = budget
        self.rng = random.Random(seed)
        self.models = [
            HierarchicalNIGModel(
                num_regimes=1, d=self.d,
                lambda_bias=1e-2, lambda_shared=1.0,
                lambda_delta_bias=1e6, lambda_delta_slope=1e6,
            )
            for _ in range(num_regimes)
        ]
        self.observed: Dict[Tuple[int, int], float] = {}
        self.best_obs_z: List[float] = [math.inf] * num_regimes
        self.step = 0

    def suggest(self) -> Tuple[int, int, KernelConfig]:
        r = self.step % self.R
        if self.step < 2 * self.R:
            idx = self.rng.randrange(len(self.candidates))
            return idx, r, self.candidates[idx]
        betas = [self.models[rr].sample_regime_betas(self.rng, temperature=1.0)[0] for rr in range(self.R)]
        sampled_z = [[_dot(phi, betas[rr]) for rr in range(self.R)] for phi in self.phis]
        z_star = [min(self.best_obs_z[rr], min(row[rr] for row in sampled_z)) - 0.01 for rr in range(self.R)]
        eligible = [i for i in range(len(self.candidates)) if (i, r) not in self.observed]
        if not eligible:
            eligible = list(range(len(self.candidates)))
        best_idx = min(
            eligible,
            key=lambda i: max(sampled_z[i][rr] - z_star[rr] for rr in range(self.R))
            + 0.05 * sum(sampled_z[i][rr] - z_star[rr] for rr in range(self.R)),
        )
        return best_idx, r, self.candidates[best_idx]

    def observe(self, cand_idx: int, regime: int, latency_us: float) -> None:
        z = math.log(max(latency_us, 1e-6))
        self.models[regime].update(self.phis[cand_idx], 0, z)
        self.observed[(cand_idx, regime)] = z
        if z < self.best_obs_z[regime]:
            self.best_obs_z[regime] = z
        self.step += 1

    def recommend(self) -> Tuple[int, KernelConfig]:
        means = [[self.models[r].predict(phi, 0)[0] for r in range(self.R)] for phi in self.phis]
        z_star = [min(self.best_obs_z[r], min(row[r] for row in means)) - 0.01 for r in range(self.R)]
        best_idx = min(
            range(len(self.candidates)),
            key=lambda i: max(means[i][r] - z_star[r] for r in range(self.R))
            + 0.05 * sum(means[i][r] - z_star[r] for r in range(self.R)),
        )
        return best_idx, self.candidates[best_idx]


def build_v60_search_space() -> List[KernelConfig]:
    """Builds the discrete v6.0 kernel configuration grid (180 configs)."""
    configs: List[KernelConfig] = []
    for pm in ("lin", "quad", "adapt"):
        for lf in (55, 65, 70, 75, 80):
            pts = (4, 16, 64) if pm == "adapt" else (16,)
            for pt in pts:
                for pk in (1, 4, 8, 16):
                    for tile in (64, 128, 256):
                        configs.append(KernelConfig(pm, lf, pt, pk, tile))
    return configs
