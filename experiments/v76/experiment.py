"""GPU-Native OS v7.6 (`GNO-KV16-S18`) Full Experiment, Pool-Isolated Ablation & 5-Way Policy Search Suite.

Tests three targeted, falsifiable hardware/algorithmic hypotheses inside a single warm `GnoV76NativeKernel` pool:
  - H1 (`exec_compact_l1i=1`): Out-of-line cold Phase-0/1 legacy batch fallbacks shrinking `exec_p0_w16_lin` (-52.3%) and `exec_p1_w16_ll` (-56.9%) so the full hot working set fits inside 64 KiB L1i.
  - H2 (`rec_sparse_skip_pass0=1`): Cost-model-gated recovery skipping Pass 0 + 4 KiB parent page copies with 1.25x sparse arena headroom.
  - H3 (`mm_nig_ts_struct_v16`): Synergy-aware anisotropic NIG TS incorporating `rec_sparse_skip_pass0` + `knuth16_s64_synergy` (`PHI_INTER_DIM=61`, `B=18`).
"""
import csv
import hashlib
import math
import os
import random
import statistics
import time
from typing import Any, Callable, Dict, List, Tuple

from experiments.v76.runtime import (
    GnoV76NativeKernel,
    emit_v76_cuda_megakernel,
    eval_kv16s18_python_oracle,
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
    "batch_read_mix": [0, 1, 2],
    "dense_ptr_fast": [0, 1],
    "rec_wide8": [0, 1, 2, 3],
    "ckpt_pf": [0, 1],
    "ipc_zmm8": [0, 1, 2],
    "p1_parent_pf": [0, 1],
    "exec_split_pf": [0, 1],
    "exec_pf_gate": [0, 1],
    "probe_ovf_skip": [0, 1],
    "exec_dense_hoist": [0, 1],
    "write_val_pf": [0, 1, 2],
    "rec_seg0_uniq": [0, 1],
    "bucket_cnt_fast": [0, 1],
    "dense_write_fast": [0, 1],
    "pf_branchless": [0, 1],
    "rec_page_fastskip": [0, 1],
    "pf_dual_cmov": [0, 1],
    "ipc_fused_zmm": [0, 1],
    "exec_knuth_hoist": [0, 1],
    "rec_fused_zmm": [0],
    "exec_dense_fast": [0, 1],
    "rec_fused_compact": [0, 1],
    "exec_hybrid_pf": [0, 1],
    "ipc_compact_pf": [0, 1],
    "rec_sparse_skip_pass0": [0, 1],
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
    "batch_read_mix": 2,
    "dense_ptr_fast": 1,
    "rec_wide8": 3,
    "ckpt_pf": 1,
    "ipc_zmm8": 2,
    "p1_parent_pf": 1,
    "exec_split_pf": 1,
    "exec_pf_gate": 0,
    "probe_ovf_skip": 1,
    "exec_dense_hoist": 1,
    "write_val_pf": 1,
    "rec_seg0_uniq": 1,
    "bucket_cnt_fast": 0,
    "dense_write_fast": 1,
    "pf_branchless": 1,
    "rec_page_fastskip": 1,
    "pf_dual_cmov": 0,
    "ipc_fused_zmm": 1,
    "exec_knuth_hoist": 1,
    "rec_fused_zmm": 0,
    "exec_dense_fast": 1,
    "rec_fused_compact": 0,
    "exec_hybrid_pf": 0,
    "ipc_compact_pf": 1,
    "exec_compact_l1i": 1,
    "rec_sparse_skip_pass0": 1,
    "headroom_pct": 120,
    "ipc_ring_bits": 8,
}

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]


def encode_phi_onehot(cfg: Dict[str, int]) -> List[float]:
    """One-hot feature vector with intercept (d=44)."""
    phi: List[float] = [1.0]
    for p in PARAM_NAMES:
        val = cfg[p]
        for v in SEARCH_SPACE[p]:
            phi.append(1.0 if val == v else 0.0)
    return phi


def encode_phi_compact(cfg: Dict[str, int]) -> List[float]:
    """Compact ordinal + contrast feature vector with intercept (d=22)."""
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
    bm = cfg["batch_read_mix"]
    bm_always = 1.0 if bm == 1 else -0.5
    bm_dual = 1.0 if bm == 2 else -0.5
    dp = 1.0 if cfg["dense_ptr_fast"] == 1 else -1.0
    rw = cfg["rec_wide8"]
    rw_clean = 1.0 if rw == 1 else -0.33
    rw_any = 1.0 if rw == 2 else -0.33
    rw_reg = 1.0 if rw == 3 else -0.33
    cpf = 1.0 if cfg["ckpt_pf"] == 1 else -1.0
    iz = cfg["ipc_zmm8"]
    iz_stk = 1.0 if iz == 1 else -0.5
    iz_reg = 1.0 if iz == 2 else -0.5
    ppf = 1.0 if cfg["p1_parent_pf"] == 1 else -1.0
    spf = 1.0 if cfg["exec_split_pf"] == 1 else -1.0
    pfg = 1.0 if cfg["exec_pf_gate"] == 1 else -1.0
    oskip = 1.0 if cfg["probe_ovf_skip"] == 1 else -1.0
    dhoist = 1.0 if cfg["exec_dense_hoist"] == 1 else -1.0
    wv = cfg["write_val_pf"]
    wv1 = 1.0 if wv == 1 else -0.5
    wv2 = 1.0 if wv == 2 else -0.5
    rsu = 1.0 if cfg["rec_seg0_uniq"] == 1 else -1.0
    bcf = 1.0 if cfg["bucket_cnt_fast"] == 1 else -1.0
    dwf = 1.0 if cfg["dense_write_fast"] == 1 else -1.0
    pbl = 1.0 if cfg["pf_branchless"] == 1 else -1.0
    rfs = 1.0 if cfg["rec_page_fastskip"] == 1 else -1.0
    pdc = 1.0 if cfg["pf_dual_cmov"] == 1 else -1.0
    ifz = 1.0 if cfg["ipc_fused_zmm"] == 1 else -1.0
    ekh = 1.0 if cfg["exec_knuth_hoist"] == 1 else -1.0
    rfz = 1.0 if cfg["rec_fused_zmm"] == 1 else -1.0
    edf = 1.0 if cfg["exec_dense_fast"] == 1 else -1.0
    rfc = 1.0 if cfg["rec_fused_compact"] == 1 else -1.0
    ehp = 1.0 if cfg["exec_hybrid_pf"] == 1 else -1.0
    icp = 1.0 if cfg["ipc_compact_pf"] == 1 else -1.0
    rssp = 1.0 if cfg["rec_sparse_skip_pass0"] == 1 else -1.0
    return [
        1.0, bw, lf, pm_quad, pm_adapt, fg, pt, sk, rho, ppr,
        hf1, hf2, pf_lin, pf_on, bm_always, bm_dual, dp,
        rw_clean, rw_any, rw_reg, cpf, iz_stk, iz_reg, ppf, spf, pfg, oskip, dhoist,
        wv1, wv2, rsu, bcf, dwf, pbl, rfs, pdc, ifz, ekh, rfz, edf, rfc, ehp, icp, rssp,
    ]


def encode_phi_inter(cfg: Dict[str, int]) -> List[float]:
    """Compact feature vector + 2 physics-informed interaction terms (d=28)."""
    base = encode_phi_compact(cfg)
    pf_on = base[13]
    bm_dual = base[15]
    rw_reg = base[19]
    iz_reg = base[22]
    oskip = base[26]
    dhoist = base[27]
    wv_on = 1.0 if cfg["write_val_pf"] > 0 else -1.0
    rsu = base[30]
    bcf = base[31]
    dwf = base[32]
    pbl = base[33]
    rfs = base[34]
    pdc = base[35]
    ifz = base[36]
    ekh = base[37]
    rfz = base[38]
    edf = base[39]
    rfc = base[40]
    ehp = base[41]
    icp = base[42]
    rssp = base[43]
    ppr = base[9]
    knuth16_s64_syn = 1.0 if (cfg["hash_fn"] == 0 and cfg["bucket_ways"] == 16 and cfg["filter_gran"] == 2 and cfg["exec_knuth_hoist"] == 1) else -1.0
    return base + [
        oskip * dhoist, wv_on * pf_on, bcf * rsu, dwf * dhoist, pbl * pf_on,
        rfs * rw_reg, pdc * pbl, ifz * iz_reg, ekh * pbl, rfz * rw_reg,
        edf * dwf, rfc * rw_reg, ehp * edf, icp * ifz, knuth16_s64_syn,
        rssp * rsu, rssp * ppr,
    ]


PHI_ONEHOT_DIM = len(encode_phi_onehot(BASE_CFG))
PHI_COMPACT_DIM = len(encode_phi_compact(BASE_CFG))
PHI_INTER_DIM = len(encode_phi_inter(BASE_CFG))


class NIGLinearBandit:
    def __init__(self, d: int, lam0: float = 2.0, a0: float = 2.0, sigma0: float = 0.05, lam_vec=None):
        self.d = d
        self.mu = [0.0] * d
        lams = lam_vec if (lam_vec is not None and len(lam_vec) == d) else [lam0] * d
        self.V = [[(1.0 / lams[i]) if i == j else 0.0 for j in range(d)] for i in range(d)]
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


def _make_orthogonal_warm_starts(rng: random.Random) -> List[Dict[str, int]]:
    """3 stratified orthogonal warm-start configs covering v7.2 structural corners."""
    c1 = {
        **BASE_CFG,
        "bucket_ways": 16, "load_factor_pct": 65, "probe_step_mode": 2,
        "filter_gran": 2, "hash_fn": rng.choice([0, 2]), "prefetch_dist": 8,
        "batch_read_mix": 2, "rec_wide8": 3, "ckpt_pf": 1, "ipc_zmm8": 2, "p1_parent_pf": 1, "exec_split_pf": 1, "exec_pf_gate": 0, "probe_ovf_skip": 1, "exec_dense_hoist": 1, "write_val_pf": 1, "rec_seg0_uniq": 1, "bucket_cnt_fast": 0, "dense_write_fast": 1, "pf_branchless": 1, "rec_page_fastskip": 1, "pf_dual_cmov": 0, "ipc_fused_zmm": 1, "exec_knuth_hoist": 1, "rec_fused_zmm": 1,
    }
    c2 = {
        **BASE_CFG,
        "bucket_ways": 16, "load_factor_pct": 75, "probe_step_mode": 1,
        "filter_gran": 2, "hash_fn": rng.choice([1, 2]), "prefetch_dist": 8,
        "batch_read_mix": 2, "rec_wide8": 3, "ckpt_pf": 0, "ipc_zmm8": 2, "p1_parent_pf": 0, "exec_split_pf": 1, "exec_pf_gate": 0, "probe_ovf_skip": 1, "exec_dense_hoist": 1, "write_val_pf": 2, "rec_seg0_uniq": 1, "bucket_cnt_fast": 1, "dense_write_fast": 1, "pf_branchless": 0, "rec_page_fastskip": 1, "pf_dual_cmov": 0, "ipc_fused_zmm": 1, "exec_knuth_hoist": 1, "rec_fused_zmm": 0,
    }
    c3 = {
        **BASE_CFG,
        "bucket_ways": 8, "load_factor_pct": 85, "probe_step_mode": 0,
        "filter_gran": 1, "hash_fn": 0, "prefetch_dist": 4,
        "batch_read_mix": 0, "rec_wide8": 1, "ckpt_pf": 0, "ipc_zmm8": 0, "p1_parent_pf": 0, "exec_split_pf": 0, "exec_pf_gate": 0, "probe_ovf_skip": 0, "exec_dense_hoist": 0, "write_val_pf": 0, "rec_seg0_uniq": 0, "bucket_cnt_fast": 0, "dense_write_fast": 0, "pf_branchless": 0, "rec_page_fastskip": 0, "pf_dual_cmov": 0, "ipc_fused_zmm": 0, "exec_knuth_hoist": 0, "rec_fused_zmm": 0,
    }
    return [c1, c2, c3]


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


def _eval_single(k: GnoV76NativeKernel, cfg: Dict[str, int], regime: int, n_ops: int, seed: int) -> Dict[str, Any]:
    return k.run_kv16s18_bench(
        mode="v76_kv16s18", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
    )


def _tchebycheff(y_vec: Dict[int, float], z_star: Dict[int, float], rho: float = 0.1) -> float:
    regs = list(y_vec.keys())
    alpha = 1.0 / len(regs)
    terms = [alpha * (y_vec[r] - z_star[r]) for r in regs]
    return max(terms) + rho * sum(terms)


def _compute_loss(elapsed_us: float, base_us: float, bucket_overflows: int, lambda_ovf: float, ovf_hinge: int = 0) -> float:
    lat_term = math.log(max(elapsed_us, 1.0) / max(base_us, 1.0))
    if lambda_ovf <= 0.0:
        return lat_term
    eff_ovf = max(0, bucket_overflows - ovf_hinge)
    return lat_term + lambda_ovf * math.log1p(float(eff_ovf) / 100.0)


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
        "rec_wide8": cfg["rec_wide8"],
        "ckpt_pf": cfg["ckpt_pf"],
        "ipc_zmm8": cfg["ipc_zmm8"],
        "p1_parent_pf": cfg["p1_parent_pf"],
        "exec_split_pf": cfg["exec_split_pf"],
        "exec_pf_gate": cfg["exec_pf_gate"],
        "probe_ovf_skip": cfg["probe_ovf_skip"],
        "exec_dense_hoist": cfg["exec_dense_hoist"],
        "write_val_pf": cfg["write_val_pf"],
        "rec_seg0_uniq": cfg["rec_seg0_uniq"],
        "bucket_cnt_fast": cfg["bucket_cnt_fast"],
        "dense_write_fast": cfg["dense_write_fast"],
        "pf_branchless": cfg["pf_branchless"],
        "rec_page_fastskip": cfg["rec_page_fastskip"],
        "pf_dual_cmov": cfg["pf_dual_cmov"],
        "ipc_fused_zmm": cfg["ipc_fused_zmm"],
        "exec_knuth_hoist": cfg["exec_knuth_hoist"],
        "rec_fused_zmm": cfg["rec_fused_zmm"],
        "elapsed_us": round(rep["elapsed_us"], 3),
        "written_bytes": rep["written_bytes"],
        "bucket_overflows": rep["bucket_overflows"],
        "loss": round(loss, 4),
    }


def _run_mm_nig_ts(
    k: GnoV76NativeKernel,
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
    denoise_worst_regime: bool = False,
    use_median_agg: bool = False,
    use_ortho_warm: bool = False,
    use_evo_pool: bool = False,
    lam_vec=None,
    ovf_hinge: int = 0,
    ucb_weight: float = 0.35,
    ucb_gamma: float = 0.5,
) -> Tuple[Dict[str, int], Dict[int, float], int]:
    models = {r: NIGLinearBandit(phi_dim, lam0=lam0, a0=2.0, sigma0=0.05, lam_vec=lam_vec) for r in train_regimes}
    base_lat: Dict[int, float] = {}
    obs_by_cfg: Dict[Tuple[int, ...], Dict[int, List[float]]] = {}
    cfg_by_key: Dict[Tuple[int, ...], Dict[str, int]] = {}
    min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
    runs_used = 0
    explore_budget = budget_runs - denoise_finalist_runs

    def _agg(vals: List[float]) -> float:
        return statistics.median(vals) if use_median_agg else statistics.mean(vals)

    def _eval_and_update(cfg: Dict[str, int], reg: int, stage: str) -> float:
        nonlocal runs_used
        rep = _eval_single(k, cfg, reg, mini_n, train_seed)
        if reg not in base_lat:
            base_lat[reg] = rep["elapsed_us"]
        y = _compute_loss(rep["elapsed_us"], base_lat[reg], int(rep["bucket_overflows"]), lambda_ovf, ovf_hinge=ovf_hinge)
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

    for reg in train_regimes:
        if runs_used < explore_budget:
            _eval_and_update(BASE_CFG, reg, "anchor")

    warm_list = _make_orthogonal_warm_starts(rng) if use_ortho_warm else []
    for wi in range(3):
        if runs_used + len(train_regimes) > explore_budget:
            break
        if use_ortho_warm and wi < len(warm_list) and _cfg_key(warm_list[wi]) not in obs_by_cfg:
            c = warm_list[wi]
            stage = "ortho_warm"
        else:
            c = _sample_random_cfg(rng)
            while _cfg_key(c) in obs_by_cfg:
                c = _sample_random_cfg(rng)
            stage = "warm_start"
        for reg in train_regimes:
            _eval_and_update(c, reg, stage)

    def _incumbent_best_tcheb() -> float:
        best = float("inf")
        for ck, reg_map in obs_by_cfg.items():
            if len(reg_map) == len(train_regimes):
                y_val = {r: _agg(reg_map[r]) for r in train_regimes}
                sc = _tchebycheff(y_val, min_y)
                if sc < best:
                    best = sc
        return best

    while runs_used < explore_budget:
        if runs_used == explore_budget - 1:
            part_cands = [
                (ck, rm) for ck, rm in obs_by_cfg.items() if len(rm) == 1 and len(train_regimes) == 2
            ]
            if part_cands:
                part_cands.sort(key=lambda item: _agg(next(iter(item[1].values()))))
                ck_best, rm_best = part_cands[0]
                missing_reg = [r for r in train_regimes if r not in rm_best][0]
                _eval_and_update(cfg_by_key[ck_best], missing_reg, "last_complete")
                break

        w_samp = {r: models[r].sample_weights(rng) for r in train_regimes}
        pool: List[Dict[str, int]] = []
        complete_keys = [ck for ck, rm in obs_by_cfg.items() if len(rm) == len(train_regimes)]
        complete_keys.sort(
            key=lambda ck: _tchebycheff({r: _agg(obs_by_cfg[ck][r]) for r in train_regimes}, min_y)
        )
        if use_evo_pool and len(complete_keys) >= 2:
            e0, e1 = cfg_by_key[complete_keys[0]], cfg_by_key[complete_keys[1]]
            for _ in range(18):
                pool.append(_mutate_cfg(rng, _crossover_cfg(rng, e0, e1), steps=1))
            for ck in complete_keys[:2]:
                for _ in range(12):
                    pool.append(_mutate_cfg(rng, cfg_by_key[ck], steps=rng.choice([1, 2])))
            for _ in range(24):
                pool.append(_sample_random_cfg(rng))
        else:
            for ck in complete_keys[:2]:
                for _ in range(18):
                    pool.append(_mutate_cfg(rng, cfg_by_key[ck], steps=rng.choice([1, 2])))
            for _ in range(36):
                pool.append(_sample_random_cfg(rng))

        best_c = None
        best_score = float("inf")
        best_worst_reg = train_regimes[0]
        seen = set()
        for c in pool:
            ck = _cfg_key(c)
            if ck in obs_by_cfg or ck in seen:
                continue
            seen.add(ck)
            phi = encode_fn(c)
            y_hat = {r: sum(w_samp[r][j] * phi[j] for j in range(phi_dim)) for r in train_regimes}
            sc = _tchebycheff(y_hat, min_y)
            if sc < best_score:
                best_score = sc
                best_c = c
                best_worst_reg = max(train_regimes, key=lambda r: y_hat[r] - min_y[r])

        if best_c is None:
            best_c = _sample_random_cfg(rng)
            best_worst_reg = train_regimes[0]

        y1 = _eval_and_update(best_c, best_worst_reg, "mm_ts_first")
        if runs_used >= explore_budget:
            break

        inc = _incumbent_best_tcheb()
        alpha = 1.0 / len(train_regimes)
        if alpha * (y1 - min_y[best_worst_reg]) <= inc + 0.04:
            other_reg = [r for r in train_regimes if r != best_worst_reg][0]
            _eval_and_update(best_c, other_reg, "mm_ts_second")

    if denoise_finalist_runs > 0:
        complete_keys = [ck for ck, rm in obs_by_cfg.items() if len(rm) == len(train_regimes)]
        complete_keys.sort(
            key=lambda ck: _tchebycheff({r: _agg(obs_by_cfg[ck][r]) for r in train_regimes}, min_y)
        )
        finalists = complete_keys[:2]
        idx_f = 0
        while runs_used < budget_runs and finalists:
            ck_f = finalists[idx_f % len(finalists)]
            if denoise_worst_regime:
                reg_f = max(
                    train_regimes,
                    key=lambda r: _agg(obs_by_cfg[ck_f][r]) - min_y[r],
                )
                stage_name = "finalist_worst_denoise"
            else:
                reg_f = train_regimes[0]
                stage_name = "finalist_denoise"
            _eval_and_update(cfg_by_key[ck_f], reg_f, stage_name)
            idx_f += 1

    best_ck = _cfg_key(BASE_CFG)
    best_sel = float("inf")
    for ck, rm in obs_by_cfg.items():
        if len(rm) != len(train_regimes):
            continue
        phi = encode_fn(cfg_by_key[ck])
        y_cons = {
            r: (1.0 - ucb_weight) * _agg(rm[r]) + ucb_weight * models[r].ucb(phi, gamma=ucb_gamma)
            for r in train_regimes
        }
        sc = _tchebycheff(y_cons, min_y)
        if sc < best_sel:
            best_sel = sc
            best_ck = ck

    return dict(cfg_by_key[best_ck]), base_lat, runs_used


def _run_mm_evo_elite(
    k: GnoV76NativeKernel,
    seed: int,
    train_seed: int,
    train_regimes: List[int],
    mini_n: int,
    budget_runs: int,
    rng: random.Random,
    rows: List[Dict[str, Any]],
    base_lat: Dict[int, float],
) -> Tuple[Dict[str, int], int]:
    obs_by_cfg: Dict[Tuple[int, ...], Dict[int, float]] = {}
    cfg_by_key: Dict[Tuple[int, ...], Dict[str, int]] = {}
    min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
    runs_used = 0

    def _eval_one(cfg: Dict[str, int], reg: int, stage: str) -> float:
        nonlocal runs_used
        rep = _eval_single(k, cfg, reg, mini_n, train_seed)
        if reg not in base_lat:
            base_lat[reg] = rep["elapsed_us"]
        y = _compute_loss(rep["elapsed_us"], base_lat[reg], int(rep["bucket_overflows"]), 0.0)
        ck = _cfg_key(cfg)
        cfg_by_key[ck] = dict(cfg)
        obs_by_cfg.setdefault(ck, {})[reg] = y
        if y < min_y[reg]:
            min_y[reg] = y
        rows.append(_make_search_row(seed, "mm_evo_elite_multi", runs_used, stage, reg, cfg, rep, y))
        runs_used += 1
        return y

    for reg in train_regimes:
        if runs_used < budget_runs:
            _eval_one(BASE_CFG, reg, "anchor")
    for _ in range(3):
        if runs_used + len(train_regimes) > budget_runs:
            break
        c = _sample_random_cfg(rng)
        for reg in train_regimes:
            _eval_one(c, reg, "evo_init")

    while runs_used < budget_runs:
        complete = [
            (ck, _tchebycheff(rm, min_y))
            for ck, rm in obs_by_cfg.items()
            if len(rm) == len(train_regimes)
        ]
        complete.sort(key=lambda x: x[1])
        elites = [cfg_by_key[ck] for ck, _ in complete[:2]]
        inc = complete[0][1] if complete else 0.0

        if runs_used == budget_runs - 1:
            part = [(ck, rm) for ck, rm in obs_by_cfg.items() if len(rm) == 1]
            if part:
                part.sort(key=lambda x: next(iter(x[1].values())))
                ck_p, rm_p = part[0]
                miss = [r for r in train_regimes if r not in rm_p][0]
                _eval_one(cfg_by_key[ck_p], miss, "last_complete")
                break

        if len(elites) >= 2 and rng.random() < 0.35:
            child = _mutate_cfg(rng, _crossover_cfg(rng, elites[0], elites[1]), steps=1)
        else:
            child = _mutate_cfg(rng, rng.choice(elites), steps=rng.choice([1, 2]))

        first_reg = rng.choice(train_regimes)
        y1 = _eval_one(child, first_reg, "evo_first")
        if runs_used >= budget_runs:
            break
        if (1.0 / len(train_regimes)) * (y1 - min_y[first_reg]) <= inc + 0.05:
            other = [r for r in train_regimes if r != first_reg][0]
            _eval_one(child, other, "evo_second")

    complete = [
        (ck, _tchebycheff(rm, min_y))
        for ck, rm in obs_by_cfg.items()
        if len(rm) == len(train_regimes)
    ]
    complete.sort(key=lambda x: x[1])
    best_ck = complete[0][0] if complete else _cfg_key(BASE_CFG)
    return dict(cfg_by_key[best_ck]), runs_used


def _run_random_multi(
    k: GnoV76NativeKernel,
    seed: int,
    train_seed: int,
    train_regimes: List[int],
    mini_n: int,
    budget_runs: int,
    rng: random.Random,
    rows: List[Dict[str, Any]],
    base_lat: Dict[int, float],
) -> Tuple[Dict[str, int], int]:
    best_cfg = dict(BASE_CFG)
    best_sc = float("inf")
    min_y = {r: 0.0 for r in train_regimes}
    runs_used = 0
    while runs_used + len(train_regimes) <= budget_runs:
        c = _sample_random_cfg(rng)
        ym = {}
        for reg in train_regimes:
            rep = _eval_single(k, c, reg, mini_n, train_seed)
            if reg not in base_lat:
                base_lat[reg] = rep["elapsed_us"]
            y = _compute_loss(rep["elapsed_us"], base_lat[reg], int(rep["bucket_overflows"]), 0.0)
            ym[reg] = y
            if y < min_y[reg]:
                min_y[reg] = y
            rows.append(_make_search_row(seed, "random_1x_multi", runs_used, "random_pair", reg, c, rep, y))
            runs_used += 1
        sc = _tchebycheff(ym, min_y)
        if sc < best_sc:
            best_sc = sc
            best_cfg = c
    return best_cfg, runs_used


def run_policy_search_comparison(
    k: GnoV76NativeKernel,
    seeds: List[int],
    budget_runs: int = 18,
    mini_n: int = 24_000,
) -> Tuple[Dict[str, Dict[str, int]], List[Dict[str, Any]], Dict[str, float]]:
    train_regimes = [0, 2]
    all_rows: List[Dict[str, Any]] = []
    # Anisotropic prior (v11 reference) vs hinged overflow penalty isotropic prior (v12 H3)
    primary_idx_v14 = {0, 1, 2, 5, 12, 13, 15, 19, 22, 26, 27, 30, 31, 32, 33, 34, 35, 36, 37, 38}
    lam_vec_v14 = [2.0 if i in primary_idx_v14 else 6.0 for i in range(PHI_INTER_DIM)]
    primary_idx_v15 = primary_idx_v14 | {10, 11, 39, 41, 42, PHI_INTER_DIM - 5, PHI_INTER_DIM - 4, PHI_INTER_DIM - 3}
    primary_idx_v16 = primary_idx_v15 | {43, PHI_INTER_DIM - 2, PHI_INTER_DIM - 1}
    lam_vec_v16 = [1.8 if i in primary_idx_v16 else 6.0 for i in range(PHI_INTER_DIM)]
    lam_vec_v15 = [1.8 if i in primary_idx_v15 else 6.0 for i in range(PHI_INTER_DIM)]
    wall_ms: Dict[str, List[float]] = {
        "mm_nig_ts_struct_v16": [],
        "mm_nig_ts_struct_v15": [],
        "mm_nig_ts_struct_v10": [],
        "mm_evo_elite_multi": [],
        "random_1x_multi": [],
    }
    selected_by_method: Dict[str, List[Dict[str, int]]] = {m: [] for m in wall_ms}

    for seed in seeds:
        train_seed = seed + 500

        t0 = time.perf_counter()
        c_s6, base_lat, n_s6 = _run_mm_nig_ts(
            k, "mm_nig_ts_struct_v16", encode_phi_inter, PHI_INTER_DIM,
            seed, train_seed, train_regimes, mini_n, budget_runs,
            random.Random(seed * 101 + 1), all_rows,
            lam0=3.0, lambda_ovf=0.08, ovf_hinge=0, denoise_finalist_runs=2, denoise_worst_regime=True,
            use_median_agg=True, use_ortho_warm=True, use_evo_pool=False, ucb_weight=0.25, ucb_gamma=0.4,
            lam_vec=lam_vec_v16,
        )
        wall_ms["mm_nig_ts_struct_v16"].append((time.perf_counter() - t0) * 1000.0)
        selected_by_method["mm_nig_ts_struct_v16"].append(c_s6)

        t0 = time.perf_counter()
        c_cp, _, n_cp = _run_mm_nig_ts(
            k, "mm_nig_ts_struct_v15", encode_phi_inter, PHI_INTER_DIM,
            seed, train_seed, train_regimes, mini_n, budget_runs,
            random.Random(seed * 101 + 2), all_rows,
            lam0=3.0, lambda_ovf=0.08, ovf_hinge=0, denoise_finalist_runs=2, denoise_worst_regime=True,
            use_median_agg=True, use_ortho_warm=True, use_evo_pool=False, ucb_weight=0.25, ucb_gamma=0.4,
            lam_vec=lam_vec_v15,
        )
        wall_ms["mm_nig_ts_struct_v15"].append((time.perf_counter() - t0) * 1000.0)
        selected_by_method["mm_nig_ts_struct_v15"].append(c_cp)

        t0 = time.perf_counter()
        c_s5, _, n_s5 = _run_mm_nig_ts(
            k, "mm_nig_ts_struct_v10", encode_phi_inter, PHI_INTER_DIM,
            seed, train_seed, train_regimes, mini_n, budget_runs,
            random.Random(seed * 101 + 3), all_rows,
            lam0=3.0, lambda_ovf=0.08, ovf_hinge=0, denoise_finalist_runs=2, denoise_worst_regime=True,
            use_median_agg=True, use_ortho_warm=True, use_evo_pool=False,
        )
        wall_ms["mm_nig_ts_struct_v10"].append((time.perf_counter() - t0) * 1000.0)
        selected_by_method["mm_nig_ts_struct_v10"].append(c_s5)

        t0 = time.perf_counter()
        c_ev, n_ev = _run_mm_evo_elite(
            k, seed, train_seed, train_regimes, mini_n, budget_runs,
            random.Random(seed * 101 + 4), all_rows, dict(base_lat),
        )
        wall_ms["mm_evo_elite_multi"].append((time.perf_counter() - t0) * 1000.0)
        selected_by_method["mm_evo_elite_multi"].append(c_ev)

        t0 = time.perf_counter()
        c_rn, n_rn = _run_random_multi(
            k, seed, train_seed, train_regimes, mini_n, budget_runs,
            random.Random(seed * 101 + 5), all_rows, dict(base_lat),
        )
        wall_ms["random_1x_multi"].append((time.perf_counter() - t0) * 1000.0)
        selected_by_method["random_1x_multi"].append(c_rn)

        assert n_s6 == budget_runs and n_s5 == budget_runs and n_cp == budget_runs
        assert n_ev == budget_runs and n_rn == budget_runs

        print(
            f"[Search seed={seed}, B={budget_runs}, onehot={PHI_ONEHOT_DIM}, compact={PHI_COMPACT_DIM}, inter={PHI_INTER_DIM}]\n"
            f"  mm_nig_ts_struct_v16   -> ways={c_s6['bucket_ways']} lf={c_s6['load_factor_pct']} "
            f"pstep={c_s6['probe_step_mode']} gran={c_s6['filter_gran']} hfn={c_s6['hash_fn']} "
            f"pf={c_s6['prefetch_dist']} bm={c_s6['batch_read_mix']} rw8={c_s6['rec_wide8']} "
            f"cpf={c_s6['ckpt_pf']} iz8={c_s6['ipc_zmm8']} ppf={c_s6['p1_parent_pf']} spf={c_s6['exec_split_pf']}\n"
            f"  mm_nig_ts_struct_v10 -> ways={c_s5['bucket_ways']} lf={c_s5['load_factor_pct']} "
            f"pstep={c_s5['probe_step_mode']} gran={c_s5['filter_gran']} hfn={c_s5['hash_fn']} "
            f"pf={c_s5['prefetch_dist']} bm={c_s5['batch_read_mix']} rw8={c_s5['rec_wide8']} "
            f"cpf={c_s5['ckpt_pf']} iz8={c_s5['ipc_zmm8']} ppf={c_s5['p1_parent_pf']} spf={c_s5['exec_split_pf']}"
        )

    best_per_method = {m: cfgs[0] for m, cfgs in selected_by_method.items()}
    mean_wall = {m: round(statistics.mean(vs), 1) for m, vs in wall_ms.items()}
    return best_per_method, all_rows, mean_wall


def _pct(vals: List[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def run_v76_experiment() -> None:
    t_start = time.perf_counter()
    k67 = GnoV76NativeKernel()

    try:
        # 1. Pure-Python oracle equivalence check across all 3 regimes x 2 configs
        oracle_mismatches = 0
        oracle_checks = 0
        for reg in (0, 1, 2):
            for icp_val, rssp_val in ((0, 0), (1, 0), (0, 1), (1, 1)):
                oracle = eval_kv16s18_python_oracle(n_ops=9600, regime=reg, seed=7601 + reg)
                c_test = {**BASE_CFG, "ipc_compact_pf": icp_val, "rec_sparse_skip_pass0": rssp_val}
                rep = k67.run_kv16s18_bench(
                    mode="v76_kv16s18", workers=2, n_ops=9600, regime=reg, seed=7601 + reg, config=c_test
                )
                oracle_checks += 1
                for fld in (
                    "read_xor_64", "ipc_xor_64", "recovered_xor_64",
                    "committed_writes", "aborted_writes", "fault_cnt",
                    "cap_fault_cnt", "ipc_msgs_committed", "ipc_msgs_aborted",
                ):
                    if int(rep[fld]) != int(oracle[fld]):
                        oracle_mismatches += 1
        assert oracle_mismatches == 0, f"Pure-Python oracle mismatches: {oracle_mismatches}"
        print(f"[Oracle] 0 / {oracle_checks} pure-Python oracle mismatches")

        # 2. Equal-budget (B=18) 5-way policy search on mini training regimes {0, 2}
        search_cfgs, search_rows, search_wall = run_policy_search_comparison(
            k67, seeds=[3001, 3002], budget_runs=18, mini_n=24_000
        )
        print(f"[Search mean wall_ms] {search_wall}")

        search_csv = os.path.join(OUT_DIR, "search-v76.csv")
        with open(search_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            w.writeheader()
            w.writerows(search_rows)

        # 3. Single-Pool Unconfounded Holdout Benchmark (N = 184,320, E = 8, 14 interleaved samples)
        n_ops = 184_320
        n_samples = 14
        holdout_seed = 4001

        cfg_v74_ref    = {**BASE_CFG, "exec_dense_fast": 1, "exec_hybrid_pf": 0, "ipc_compact_pf": 0, "rec_sparse_skip_pass0": 0}
        cfg_v75_ref    = {**BASE_CFG, "exec_dense_fast": 1, "exec_hybrid_pf": 0, "ipc_compact_pf": 1, "rec_sparse_skip_pass0": 0}
        cfg_rssp1_icp0 = {**BASE_CFG, "exec_dense_fast": 1, "exec_hybrid_pf": 0, "ipc_compact_pf": 0, "rec_sparse_skip_pass0": 1}
        cfg_v76_def    = {**BASE_CFG, "exec_dense_fast": 1, "exec_hybrid_pf": 0, "ipc_compact_pf": 1, "rec_sparse_skip_pass0": 1}
        cfg_v76_ehp1   = {**BASE_CFG, "exec_dense_fast": 1, "exec_hybrid_pf": 1, "ipc_compact_pf": 1, "rec_sparse_skip_pass0": 1}

        candidates: List[Tuple[str, Callable[[int], Dict[str, Any]]]] = [
            ("posix_pipe_criu", lambda r: k67.run_kv16s18_bench("posix_pipe_criu", 1, n_ops, r, holdout_seed, BASE_CFG)),
            ("v74_ref_icp0_rssp0", lambda r: k67.run_kv16s18_bench("v76_kv16s18", 2, n_ops, r, holdout_seed, cfg_v74_ref)),
            ("v75_ref_icp1_rssp0", lambda r: k67.run_kv16s18_bench("v76_kv16s18", 2, n_ops, r, holdout_seed, cfg_v75_ref)),
            ("v76_icp0_rssp1", lambda r: k67.run_kv16s18_bench("v76_kv16s18", 2, n_ops, r, holdout_seed, cfg_rssp1_icp0)),
            ("v76_icp1_rssp1", lambda r: k67.run_kv16s18_bench("v76_kv16s18", 2, n_ops, r, holdout_seed, cfg_v76_def)),
            ("v76_ehp1_icp1_rssp1", lambda r: k67.run_kv16s18_bench("v76_kv16s18", 2, n_ops, r, holdout_seed, cfg_v76_ehp1)),
            ("search_mm_nig_ts_struct_v16", lambda r: k67.run_kv16s18_bench("v76_kv16s18", 2, n_ops, r, holdout_seed, search_cfgs["mm_nig_ts_struct_v16"])),
            ("search_mm_nig_ts_struct_v15", lambda r: k67.run_kv16s18_bench("v76_kv16s18", 2, n_ops, r, holdout_seed, search_cfgs["mm_nig_ts_struct_v15"])),
            ("search_mm_nig_ts_struct_v10", lambda r: k67.run_kv16s18_bench("v76_kv16s18", 2, n_ops, r, holdout_seed, search_cfgs["mm_nig_ts_struct_v10"])),
            ("search_mm_evo_elite", lambda r: k67.run_kv16s18_bench("v76_kv16s18", 2, n_ops, r, holdout_seed, search_cfgs["mm_evo_elite_multi"])),
            ("search_random_1x_multi", lambda r: k67.run_kv16s18_bench("v76_kv16s18", 2, n_ops, r, holdout_seed, search_cfgs["random_1x_multi"])),
        ]

        meas_rows: List[Dict[str, Any]] = []
        cross_mismatches = 0
        ckpt_alloc_violations = 0

        for reg_id, reg_name in HOLDOUT_REGIMES:
            for _, fn in candidates[1:5]:
                fn(reg_id)

            ref_sigs: Dict[str, int] = {}
            by_cand: Dict[str, List[Dict[str, Any]]] = {name: [] for name, _ in candidates}

            rng_order = random.Random(20260730 + reg_id * 97)
            for s_idx in range(n_samples):
                order = list(candidates)
                rng_order.shuffle(order)
                for cname, fn in order:
                    rep = fn(reg_id)
                    if not ref_sigs:
                        for fld in (
                            "read_xor_64", "ipc_xor_64", "recovered_xor_64",
                            "committed_writes", "aborted_writes", "fault_cnt",
                            "cap_fault_cnt", "ipc_msgs_committed", "ipc_msgs_aborted",
                        ):
                            ref_sigs[fld] = int(rep[fld])
                    else:
                        for fld, ref_v in ref_sigs.items():
                            if int(rep[fld]) != ref_v:
                                cross_mismatches += 1
                    if cname != "posix_pipe_criu" and int(rep["ckpt_alloc_calls"]) != 0:
                        ckpt_alloc_violations += 1
                    by_cand[cname].append(rep)
                    meas_rows.append({
                        "regime": reg_name,
                        "candidate": cname,
                        "sample": s_idx,
                        "workers": rep["workers_used"],
                        "n_ops": rep["n_ops"],
                        "elapsed_us": round(rep["elapsed_us"], 3),
                        "exec_us": round(rep["exec_us"], 3),
                        "ipc_us": round(rep["ipc_us"], 3),
                        "ckpt_us": round(rep["ckpt_us"], 3),
                        "recover_us": round(rep["recover_us"], 3),
                        "m_ops_per_sec": round(rep["m_ops_per_sec"], 3),
                        "retained_bytes": rep["retained_bytes"],
                        "written_bytes": rep["written_bytes"],
                        "ipc_copied_bytes": rep["ipc_payload_copied_bytes"],
                        "bucket_overflows": rep["bucket_overflows"],
                        "ckpt_alloc_calls": rep["ckpt_alloc_calls"],
                        "pages_promoted_exec": rep["pages_promoted_exec"],
                        "read_xor_64": f"0x{rep['read_xor_64']:016x}",
                        "ipc_xor_64": f"0x{rep['ipc_xor_64']:016x}",
                        "recovered_xor_64": f"0x{rep['recovered_xor_64']:016x}",
                    })

            posix_p50 = statistics.median(r["elapsed_us"] for r in by_cand["posix_pipe_criu"])
            base_p50 = statistics.median(r["elapsed_us"] for r in by_cand["v75_ref_icp1_rssp0"])
            print(f"\n=== Holdout (Single-Pool Unconfounded): {reg_name} (N={n_ops}, 14 samples) ===")
            for cname, _ in candidates:
                rs = by_cand[cname]
                el = [r["elapsed_us"] for r in rs]
                p50 = statistics.median(el)
                p95 = _pct(el, 95)
                p99 = _pct(el, 99)
                ex = statistics.median(r["exec_us"] for r in rs)
                ip = statistics.median(r["ipc_us"] for r in rs)
                ck = statistics.median(r["ckpt_us"] for r in rs)
                rc = statistics.median(r["recover_us"] for r in rs)
                ov = int(statistics.median(r["bucket_overflows"] for r in rs))
                print(
                    f"  {cname:28s}: P50={p50:9.2f} P95={p95:8.1f} P99={p99:8.1f} "
                    f"({posix_p50/p50:5.2f}x POSIX, {base_p50/p50:4.2f}x v75) "
                    f"exec={ex:6.1f} ipc={ip:5.1f} ckpt={ck:5.1f} rec={rc:5.1f} ovf={ov:4d}"
                )

        assert cross_mismatches == 0, f"Cross-kernel mismatches: {cross_mismatches}"
        assert ckpt_alloc_violations == 0, f"ckpt_alloc_calls violations: {ckpt_alloc_violations}"

        meas_csv = os.path.join(OUT_DIR, "measurements-v76.csv")
        with open(meas_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
            w.writeheader()
            w.writerows(meas_rows)

        with open(meas_csv, "rb") as f:
            meas_sha = hashlib.sha256(f.read()).hexdigest()[:12]
        with open(search_csv, "rb") as f:
            search_sha = hashlib.sha256(f.read()).hexdigest()[:12]
        cu_path = os.path.join(OUT_DIR, "gno_v76_l1icompact_recsparse_megakernel.cu")
        cu_sha = emit_v76_cuda_megakernel(cu_path) if os.path.exists(cu_path) else "pending"

        print(
            f"\n[DONE in {time.perf_counter() - t_start:.1f}s] "
            f"cross_mismatches=0/{len(meas_rows)} oracle_mismatches=0/{oracle_checks} "
            f"ckpt_alloc_violations=0\n"
            f"  measurements-v76.csv: {len(meas_rows)} rows, sha256={meas_sha}\n"
            f"  search-v76.csv:       {len(search_rows)} rows, sha256={search_sha}\n"
            f"  gno_v76_l1icompact_recsparse_megakernel.cu: sha256={cu_sha} (physical_gpu_ready=false)"
        )
    finally:
        k67.close()


if __name__ == "__main__":
    run_v76_experiment()
