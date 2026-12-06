"""GPU-Native OS v6.0 (`GNO-OMNI`) Full Experiment, Differential ISA Oracle & Compact Ordinal Bandit Suite."""
import csv
import hashlib
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

from experiments.v60.runtime import (
    CAP_ALL,
    CAP_READ,
    DEFAULT_V60_CFG,
    OP_ADD32,
    OP_ADD64,
    OP_ADDI64,
    OP_AND64,
    OP_BEQ,
    OP_BLT,
    OP_BNE,
    OP_FB_PLOT,
    OP_HALT,
    OP_IPC_RECV,
    OP_IPC_SEND,
    OP_JMP,
    OP_LD64,
    OP_MOVI,
    OP_MUL64,
    OP_OR64,
    OP_SAR64,
    OP_SHL64,
    OP_SHR64,
    OP_ST64,
    OP_SUB32,
    OP_SUB64,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    OP_XOR64,
    GnoV60NativeKernel,
    emit_v60_cuda_megakernel,
    emit_v60_wgsl_kernel,
    eval_omni_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SEARCH_SPACE: Dict[str, List[int]] = {
    "load_factor_pct": [55, 70, 80],
    "probe_step_mode": [0, 1, 2],
    "filter_gran": [0, 1, 2],
    "promote_thresh": [8, 16, 32, 64],
    "skew_mult": [8, 12, 16, 24],
    "hash_fn": [0, 1, 2],
    "pre_promote_rec": [0, 1],
    "use_avx2_probe": [0, 1],
}

PARAM_NAMES: List[str] = list(SEARCH_SPACE.keys())

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_isa_ipc"),
    (2, "hot_overwrite_fb_ipc"),
    (3, "general_isa_compute_tx"),
]


def encode_phi_compact(cfg: Dict[str, int]) -> List[float]:
    """Compact ordinal + structural indicator encoding (d = 9 <= 12)."""
    return [
        1.0,
        (cfg["load_factor_pct"] - 70.0) / 15.0,
        1.0 if cfg["probe_step_mode"] == 1 else 0.0,
        1.0 if cfg["probe_step_mode"] == 2 else 0.0,
        (cfg["filter_gran"] - 1.0),
        (math.log2(float(cfg["promote_thresh"])) - 4.0) / 2.0,
        (cfg["skew_mult"] - 14.0) / 8.0,
        1.0 if cfg["hash_fn"] == 0 else 0.0,
        float(cfg["use_avx2_probe"]) - 0.5,
    ]


def encode_phi_onehot(cfg: Dict[str, int]) -> List[float]:
    """One-hot feature vector with intercept (d = 25), replicating v5.9 encoding."""
    phi: List[float] = [1.0]
    for p in PARAM_NAMES:
        val = cfg[p]
        for v in SEARCH_SPACE[p]:
            phi.append(1.0 if val == v else 0.0)
    return phi


COMPACT_DIM = len(encode_phi_compact(DEFAULT_V60_CFG))
ONEHOT_DIM = len(encode_phi_onehot(DEFAULT_V60_CFG))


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


def _tchebycheff(y_vec: Dict[int, float], z_star: Dict[int, float], rho: float = 0.1) -> float:
    regs = list(y_vec.keys())
    alpha = 1.0 / len(regs)
    terms = [alpha * (y_vec[r] - z_star[r]) for r in regs]
    return max(terms) + rho * sum(terms)


def build_differential_isa_suite() -> List[Tuple[str, List[Tuple[int, int, int, int, int]], int, int, int]]:
    """6 independent general-purpose GNO-OMNI ISA v1 programs for oracle differential testing."""
    suite = []
    p1 = [
        (OP_MOVI, 1, 0, 0, -1),
        (OP_MOVI, 2, 0, 0, 1),
        (OP_ADD64, 3, 1, 2, 0),
        (OP_ADD32, 4, 1, 2, 0),
        (OP_SUB32, 5, 3, 2, 0),
        (OP_MOVI, 6, 0, 0, 4),
        (OP_SAR64, 7, 1, 6, 0),
        (OP_SHR64, 8, 1, 6, 0),
        (OP_SHL64, 9, 2, 6, 0),
        (OP_MUL64, 10, 5, 9, 0),
        (OP_XOR64, 11, 7, 8, 0),
        (OP_AND64, 12, 10, 8, 0),
        (OP_OR64, 13, 11, 12, 0),
        (OP_SUB64, 14, 13, 5, 0),
        (OP_ADDI64, 15, 14, 0, -42),
        (OP_HALT, 0, 0, 0, 0),
    ]
    suite.append(("arith_32_64_wrap_sar", p1, 256, CAP_ALL, 4096))

    p2 = [
        (OP_MOVI, 1, 0, 0, 32),
        (OP_MOVI, 2, 0, 0, 0),
        (OP_MOVI, 3, 0, 0, 1),
        (OP_MOVI, 4, 0, 0, 0x13579),
        (OP_TX_BEGIN, 0, 0, 0, 0),
        (OP_LD64, 5, 2, 0, 0),
        (OP_ADD64, 4, 4, 5, 0),
        (OP_ST64, 0, 2, 4, 128),
        (OP_FB_PLOT, 0, 2, 4, 0),
        (OP_IPC_SEND, 0, 2, 4, 0),
        (OP_IPC_RECV, 6, 0, 0, 0),
        (OP_XOR64, 4, 4, 6, 0),
        (OP_TX_COMMIT, 0, 0, 0, 0),
        (OP_ADD64, 2, 2, 3, 0),
        (OP_BLT, 0, 2, 1, 4),
        (OP_HALT, 0, 0, 0, 0),
    ]
    suite.append(("loop_mem_ipc_fb", p2, 2048, CAP_ALL, 4096))

    p3 = [
        (OP_MOVI, 1, 0, 0, 10),
        (OP_MOVI, 2, 0, 0, 0x1111),
        (OP_ST64, 0, 1, 2, 0),
        (OP_TX_BEGIN, 0, 0, 0, 0),
        (OP_MOVI, 3, 0, 0, 0xDEAD),
        (OP_ST64, 0, 1, 3, 0),
        (OP_ST64, 0, 1, 3, 1),
        (OP_TX_ABORT, 0, 0, 0, 0),
        (OP_LD64, 4, 1, 0, 0),
        (OP_LD64, 5, 1, 0, 1),
        (OP_HALT, 0, 0, 0, 0),
    ]
    suite.append(("tx_abort_rollback", p3, 256, CAP_ALL, 4096))

    p4 = [
        (OP_MOVI, 1, 0, 0, 5),
        (OP_LD64, 2, 1, 0, 0),
        (OP_ST64, 0, 1, 2, 0),
        (OP_MOVI, 3, 0, 0, 999),
        (OP_HALT, 0, 0, 0, 0),
    ]
    suite.append(("cap_fault_write_denied", p4, 256, CAP_READ, 4096))

    p5 = [
        (OP_MOVI, 1, 0, 0, 0),
        (OP_MOVI, 2, 0, 0, 1),
        (OP_ADD64, 1, 1, 2, 0),
        (OP_JMP, 0, 0, 0, 2),
    ]
    suite.append(("budget_exhaustion_trap", p5, 50, CAP_ALL, 4096))

    p6 = [
        (OP_MOVI, 1, 0, 0, 7),
        (OP_MOVI, 2, 0, 0, 7),
        (OP_BEQ, 0, 1, 2, 4),
        (OP_MOVI, 3, 0, 0, 999),
        (OP_MOVI, 4, 0, 0, 8),
        (OP_BNE, 0, 1, 4, 7),
        (OP_MOVI, 5, 0, 0, 888),
        (OP_ADD64, 6, 1, 4, 0),
        (OP_HALT, 0, 0, 0, 0),
    ]
    suite.append(("branch_beq_bne", p6, 256, CAP_ALL, 4096))
    return suite


def _run_mm_nig_ts(
    k: GnoV60NativeKernel,
    seed: int,
    method_name: str,
    encoder,
    dim: int,
    budget_runs: int,
    train_regimes: List[int],
    mini_n: int,
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, int], float, int]:
    train_seed = seed + 100
    t0 = time.perf_counter()
    rng = random.Random(seed * 131 + dim)
    models = {r: NIGLinearBandit(dim, lam0=2.0, a0=2.0, sigma0=0.05) for r in train_regimes}
    base_lat: Dict[int, float] = {}
    obs_by_cfg: Dict[Tuple[int, ...], Dict[int, float]] = {}
    cfg_by_key: Dict[Tuple[int, ...], Dict[str, int]] = {}
    min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
    runs_used = 0

    def _eval_and_update(cfg: Dict[str, int], reg: int, stage: str) -> float:
        nonlocal runs_used
        rep = k.run_bench(mode="v60_omni_simd4", workers=1, n_ops=mini_n, regime=reg, seed=train_seed, config=cfg)
        if reg not in base_lat:
            base_lat[reg] = rep["elapsed_us"]
        y = math.log(max(rep["elapsed_us"], 1.0) / max(base_lat[reg], 1.0))
        phi = encoder(cfg)
        models[reg].update(phi, y)
        ck = _cfg_key(cfg)
        cfg_by_key[ck] = dict(cfg)
        obs_by_cfg.setdefault(ck, {})[reg] = y
        if y < min_y[reg]:
            min_y[reg] = y
        rows.append({
            "seed": seed, "method": method_name, "dim": dim, "run_idx": runs_used,
            "stage": stage, "train_regime": reg,
            "load_factor_pct": cfg["load_factor_pct"], "probe_step_mode": cfg["probe_step_mode"],
            "filter_gran": cfg["filter_gran"], "promote_thresh": cfg["promote_thresh"],
            "skew_mult": cfg["skew_mult"], "hash_fn": cfg["hash_fn"],
            "pre_promote_rec": cfg["pre_promote_rec"], "use_avx2_probe": cfg["use_avx2_probe"],
            "elapsed_us": round(rep["elapsed_us"], 3), "written_bytes": rep["written_bytes"],
            "bucket_overflows": rep["bucket_overflows"], "loss": round(y, 4),
        })
        runs_used += 1
        return y

    for r in train_regimes:
        _eval_and_update(DEFAULT_V60_CFG, r, "anchor")

    warm_cfgs: List[Dict[str, int]] = [dict(DEFAULT_V60_CFG)]
    for _ in range(3):
        pool = [_sample_random_cfg(rng) for _ in range(32)]
        best_c = max(
            pool,
            key=lambda c: min(sum(1 for p in PARAM_NAMES if c[p] != w[p]) for w in warm_cfgs),
        )
        warm_cfgs.append(best_c)
        for r in train_regimes:
            _eval_and_update(best_c, r, "warm_start")

    def _z_star() -> Dict[int, float]:
        return {r: min_y[r] - 0.01 for r in train_regimes}

    def _best_full() -> Tuple[float, Tuple[int, ...]]:
        zs = _z_star()
        best_j = float("inf")
        best_k = _cfg_key(DEFAULT_V60_CFG)
        for ck, ym in obs_by_cfg.items():
            if len(ym) == len(train_regimes):
                j = _tchebycheff(ym, zs, rho=0.1)
                if j < best_j:
                    best_j, best_k = j, ck
        return best_j, best_k

    while runs_used < budget_runs:
        rem = budget_runs - runs_used
        zs = _z_star()
        j_best, inc_key = _best_full()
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
            c = _mutate_cfg(rng, rng.choice(top_cfgs), steps=rng.choice([1, 2]))
            if _cfg_key(c) not in seen_full:
                cand_pool.append(c)

        best_cand = cand_pool[0]
        best_pred_j = float("inf")
        best_pred_y: Dict[int, float] = {}
        for c in cand_pool:
            phi = encoder(c)
            py = {r: sum(phi[i] * w_samp[r][i] for i in range(dim)) for r in train_regimes}
            pj = _tchebycheff(py, zs, rho=0.1)
            if pj < best_pred_j:
                best_pred_j, best_cand, best_pred_y = pj, c, py

        r_first = max(train_regimes, key=lambda r: 0.5 * (best_pred_y[r] - zs[r]))
        r_second = [r for r in train_regimes if r != r_first][0]
        y_first = _eval_and_update(best_cand, r_first, "mm_ts_first")

        zs_now = _z_star()
        lb = 0.5 * (y_first - zs_now[r_first])
        if lb <= j_best + 0.02 and runs_used < budget_runs:
            _eval_and_update(best_cand, r_second, "mm_ts_second")

    zs_final = _z_star()
    full_keys = [ck for ck, ym in obs_by_cfg.items() if len(ym) == len(train_regimes)]
    best_final_key = min(
        full_keys,
        key=lambda ck: _tchebycheff(
            {r: models[r].ucb(encoder(cfg_by_key[ck]), gamma=0.5) for r in train_regimes},
            zs_final,
            rho=0.1,
        ),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return cfg_by_key[best_final_key], elapsed_ms, len(obs_by_cfg)


def run_policy_search(
    k: GnoV60NativeKernel, seeds: List[int], budget_runs: int = 18
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float], Dict[str, float]]:
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    wall_ms: Dict[str, float] = {
        "mm_nig_ts_v2_compact": 0.0,
        "mm_nig_ts_v1_onehot": 0.0,
        "random_1x_multi": 0.0,
    }
    distinct_cfgs: Dict[str, List[int]] = {m: [] for m in wall_ms}
    train_regimes = [0, 2]
    mini_n = 24_000

    for seed in seeds:
        w_c, ms_c, dc_c = _run_mm_nig_ts(
            k, seed, "mm_nig_ts_v2_compact", encode_phi_compact, COMPACT_DIM,
            budget_runs, train_regimes, mini_n, rows
        )
        winners[(seed, "mm_nig_ts_v2_compact")] = w_c
        wall_ms["mm_nig_ts_v2_compact"] += ms_c
        distinct_cfgs["mm_nig_ts_v2_compact"].append(dc_c)

        w_o, ms_o, dc_o = _run_mm_nig_ts(
            k, seed, "mm_nig_ts_v1_onehot", encode_phi_onehot, ONEHOT_DIM,
            budget_runs, train_regimes, mini_n, rows
        )
        winners[(seed, "mm_nig_ts_v1_onehot")] = w_o
        wall_ms["mm_nig_ts_v1_onehot"] += ms_o
        distinct_cfgs["mm_nig_ts_v1_onehot"].append(dc_o)

        train_seed = seed + 100
        t0 = time.perf_counter()
        rng = random.Random(seed * 131 + 999)
        base_lat = {
            r: k.run_bench("v60_omni_simd4", 1, mini_n, r, train_seed, DEFAULT_V60_CFG)["elapsed_us"]
            for r in train_regimes
        }
        rand_obs: List[Tuple[Dict[str, int], Dict[int, float]]] = []
        r_min_y = {r: 0.0 for r in train_regimes}
        r_run = 0
        for _ in range(budget_runs // 2):
            cfg = _sample_random_cfg(rng)
            ymap: Dict[int, float] = {}
            for r in train_regimes:
                rep = k.run_bench("v60_omni_simd4", 1, mini_n, r, train_seed, cfg)
                y = math.log(max(rep["elapsed_us"], 1.0) / max(base_lat[r], 1.0))
                ymap[r] = y
                if y < r_min_y[r]:
                    r_min_y[r] = y
                rows.append({
                    "seed": seed, "method": "random_1x_multi", "dim": 0, "run_idx": r_run,
                    "stage": "random_pair", "train_regime": r,
                    "load_factor_pct": cfg["load_factor_pct"], "probe_step_mode": cfg["probe_step_mode"],
                    "filter_gran": cfg["filter_gran"], "promote_thresh": cfg["promote_thresh"],
                    "skew_mult": cfg["skew_mult"], "hash_fn": cfg["hash_fn"],
                    "pre_promote_rec": cfg["pre_promote_rec"], "use_avx2_probe": cfg["use_avx2_probe"],
                    "elapsed_us": round(rep["elapsed_us"], 3), "written_bytes": rep["written_bytes"],
                    "bucket_overflows": rep["bucket_overflows"], "loss": round(y, 4),
                })
                r_run += 1
            rand_obs.append((cfg, ymap))
        rzs = {r: r_min_y[r] - 0.01 for r in train_regimes}
        best_rcfg = min(rand_obs, key=lambda item: _tchebycheff(item[1], rzs, rho=0.1))[0]
        wall_ms["random_1x_multi"] += (time.perf_counter() - t0) * 1000.0
        distinct_cfgs["random_1x_multi"].append(len(rand_obs))
        winners[(seed, "random_1x_multi")] = best_rcfg

    avg_distinct = {m: round(sum(v) / len(v), 1) for m, v in distinct_cfgs.items()}
    return winners, rows, wall_ms, avg_distinct


def run_experiment() -> Dict[str, Any]:
    k = GnoV60NativeKernel()
    try:
        cu_sha = emit_v60_cuda_megakernel()
        wgsl_sha = emit_v60_wgsl_kernel()

        isa_suite = build_differential_isa_suite()
        isa_mismatches = 0
        for name, prog, max_steps, perms, klimit in isa_suite:
            ref = eval_omni_python_oracle(prog, max_steps=max_steps, cap_perms=perms, key_limit=klimit, seed=2901)
            for pmode in (0, 1):
                cfg = dict(DEFAULT_V60_CFG, probe_step_mode=pmode)
                got = k.run_isa_program(prog, max_steps=max_steps, cap_perms=perms, key_limit=klimit, seed=2901, config=cfg)
                for field in ("trap_code", "steps_executed", "tx_commits", "tx_aborts", "cap_faults",
                              "fb_writes", "reg_xor_64", "mem_xor_64", "ipc_xor_64", "fb_xor_64", "regs"):
                    if got[field] != ref[field]:
                        isa_mismatches += 1

        seeds = [2901, 2902]
        winners, search_rows, wall_ms, avg_distinct = run_policy_search(k, seeds=seeds, budget_runs=18)

        search_csv = os.path.join(OUT_DIR, "search-v60.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        n_ops = 131_072
        repeats = 5
        cfg_scalar = dict(DEFAULT_V60_CFG, probe_step_mode=0, use_avx2_probe=0)
        cfg_lin70 = dict(DEFAULT_V60_CFG, load_factor_pct=70, probe_step_mode=0, use_avx2_probe=1)
        cfg_quad80 = dict(DEFAULT_V60_CFG, load_factor_pct=80, probe_step_mode=1, use_avx2_probe=1)
        cfg_adapt70 = dict(DEFAULT_V60_CFG, load_factor_pct=70, probe_step_mode=2, use_avx2_probe=1)

        meas_rows: List[Dict[str, Any]] = []
        cross_mismatches = 0
        total_checked = 0

        for reg_id, rname in HOLDOUT_REGIMES:
            for seed in seeds:
                cands = [
                    ("posix_baseline", "posix_baseline", DEFAULT_V60_CFG),
                    ("v60_scalar_lin_lf70", "v60_omni_simd4", cfg_scalar),
                    ("v60_omni_lin_lf70", "v60_omni_simd4", cfg_lin70),
                    ("v60_omni_quad_lf80", "v60_omni_simd4", cfg_quad80),
                    ("v60_omni_adapt_lf70", "v60_omni_simd4", cfg_adapt70),
                    ("search_compact_d9", "v60_omni_simd4", winners[(seed, "mm_nig_ts_v2_compact")]),
                    ("search_onehot_d24", "v60_omni_simd4", winners[(seed, "mm_nig_ts_v1_onehot")]),
                    ("search_random_multi", "v60_omni_simd4", winners[(seed, "random_1x_multi")]),
                ]
                ref_sig = None
                for rep in range(repeats):
                    for cname, mode_str, cfg in cands:
                        r = k.run_bench(mode=mode_str, workers=1, n_ops=n_ops, regime=reg_id, seed=seed, config=cfg)
                        sig = (r["read_xor_64"], r["ipc_xor_64"], r["recovered_xor_64"], r["fb_xor_64"], r["isa_reg_xor_64"])
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        total_checked += 1
                        meas_rows.append({
                            "seed": seed, "regime": rname, "repeat": rep, "candidate": cname,
                            "n_ops": r["n_ops"], "elapsed_us": round(r["elapsed_us"], 3),
                            "exec_us": round(r["exec_us"], 3), "ipc_us": round(r["ipc_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3), "recover_us": round(r["recover_us"], 3),
                            "m_ops_per_sec": round(r["m_ops_per_sec"], 3),
                            "retained_bytes": r["retained_bytes"], "written_bytes": r["written_bytes"],
                            "bucket_overflows": r["bucket_overflows"],
                            "adaptive_quad_selected": r["adaptive_quad_selected"],
                            "pages_promoted": r["pages_promoted"],
                            "slot_direct_undos": r["slot_direct_undos"],
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                            "fb_xor_hex": hex(r["fb_xor_64"]),
                            "isa_reg_xor_hex": hex(r["isa_reg_xor_64"]),
                        })

        meas_csv = os.path.join(OUT_DIR, "measurements-v60.csv")
        with open(meas_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
            writer.writeheader()
            writer.writerows(meas_rows)

        def _sha(p: str) -> str:
            with open(p, "rb") as fp:
                return hashlib.sha256(fp.read()).hexdigest()[:12]

        print(f"=== GNO-OMNI v6.0 Verification & Benchmark Report (physical_gpu_ready = false) ===")
        print(f"ISA Oracle Differential Checks: {isa_mismatches} / {len(isa_suite) * 2} mismatches")
        print(f"Cross-Kernel Bit-Exactness:     {cross_mismatches} / {total_checked} mismatches")
        print(f"Feature Dimensions:             compact_d={COMPACT_DIM} vs onehot_d={ONEHOT_DIM}")
        print(
            f"SHA256: measurements-v60.csv={_sha(meas_csv)} ({len(meas_rows)} rows), "
            f"search-v60.csv={_sha(search_csv)} ({len(search_rows)} rows), "
            f"cu={cu_sha}, wgsl={wgsl_sha}"
        )
        print("Search wall_ms:", {m: round(v, 1) for m, v in wall_ms.items()}, "| avg_distinct_cfgs:", avg_distinct)
        return {"isa_mismatches": isa_mismatches, "cross_mismatches": cross_mismatches}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
