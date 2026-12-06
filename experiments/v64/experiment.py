"""GPU-Native OS v6.4 (`GNO-PIPE`) Full Experiment:
1. Isolated 2x2 Ablation of H1 (`union_filter`: coalesced 8 KiB L1d `union_sector_bm[pg]` 1-test read fast-path)
   and H2 (`pf_root`: compile-time hoisted dist=8 `root_pages_flat` lookahead prefetch on read ops)
   vs POSIX and unmodified v6.3 (`v63_wave1_soa1_lf70`).
2. Controlled Fault-Injection Bandit Verification of H3 (`asym_robust_si_v64`: median-of-3 baseline +
   asymmetric upper-tail-only Huber clipping `e > +0.60`) vs `si_compact_v61` (unclipped, 1-run base),
   `sym_huber_v63` (symmetric `|e| > 0.25`, 1-run base), and `random_1x_multi` under:
     (a) clean (no injected spikes),
     (b) spike15 (15% x 5.0x deterministic spike injection on run_idx >= 2), and
     (c) base_spike (3.0x spike on init_base run_idx == 1 + 15% x 5.0x on run_idx >= 2),
   at exact 432,000-op parity per seed.
"""
import csv
import hashlib
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

from experiments.v62.experiment import (
    COMPACT_DIM,
    NIGLinearBandit,
    _cfg_key,
    _encode_compact_ordinal,
    _mutate_cfg,
    _sample_random_cfg,
    _tchebycheff,
)
from experiments.v63.runtime import DEFAULT_CFG_V63, GnoV63NativeKernel
from experiments.v64.runtime import (
    DEFAULT_CFG_V64,
    GnoV64NativeKernel,
    emit_v64_cuda_megakernel,
    eval_pipe_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]


class AsymRobustNIGBandit(NIGLinearBandit):
    """NIG Linear Bandit with asymmetric upper-tail-only Huber-Winsorized update (`e > +delta_hi`).

    Never clips negative residuals (`e < 0`), so genuinely fast configurations and recovery
    from any baseline shift are preserved while upward VM latency spikes are down-weighted.
    """

    def __init__(
        self,
        dim: int,
        lam_vec: List[float],
        a0: float = 2.5,
        sigma0: float = 0.04,
        huber_delta_hi: float = 0.60,
    ) -> None:
        super().__init__(dim, lam_vec, a0=a0, sigma0=sigma0, huber_delta=0.0)
        self.huber_delta_hi = huber_delta_hi
        self.upper_clips = 0

    def update(self, phi: List[float], y: float) -> None:
        g = [sum(row[j] * phi[j] for j in range(self.d)) for row in self.V]
        s = 1.0 + sum(phi[j] * g[j] for j in range(self.d))
        e = y - sum(phi[j] * self.mu[j] for j in range(self.d))
        if self.huber_delta_hi > 0.0 and e > self.huber_delta_hi:
            w = self.huber_delta_hi / e
            e_eff = self.huber_delta_hi
            self.upper_clips += 1
            self.outliers_clipped += 1
        else:
            w = 1.0
            e_eff = e
        sw = 1.0 + w * (s - 1.0)
        for i in range(self.d):
            self.mu[i] += (w * e_eff / sw) * g[i]
            gi_s = (w * g[i]) / sw
            for j in range(i, self.d):
                v = self.V[i][j] - gi_s * g[j]
                self.V[i][j] = self.V[j][i] = v
        self.a += 0.5 * w
        self.b += (w * e_eff * e_eff) / (2.0 * sw)


def _eval_pipe(
    k: GnoV64NativeKernel,
    cfg: Dict[str, int],
    regime: int,
    n_ops: int,
    seed: int,
    scale_promote: int,
) -> Dict[str, Any]:
    run_cfg = dict(DEFAULT_CFG_V64)
    run_cfg.update(cfg)
    run_cfg["rec_m4_fast"] = 1
    run_cfg["scale_promote"] = scale_promote
    run_cfg["wave_simd"] = 1
    run_cfg["soa_ckpt"] = 1
    run_cfg["union_filter"] = 1
    run_cfg["pf_root"] = 0
    return k.run_pipe_bench("v64_pipe", 2, n_ops, regime, seed, run_cfg)


def _is_injected_spike(seed: int, run_idx: int, spike_prob: float, base_spike: bool) -> Tuple[bool, float]:
    if base_spike and run_idx == 1:
        return True, 3.0
    if spike_prob <= 0.0 or run_idx < 2:
        return False, 1.0
    h = hashlib.sha256(f"v64_spike_{seed}_{run_idx}".encode("utf-8")).digest()
    u = int.from_bytes(h[:4], "little") / float(1 << 32)
    if u < spike_prob:
        return True, 5.0
    return False, 1.0


def _run_bandit_v64(
    k: GnoV64NativeKernel,
    seed: int,
    train_seed: int,
    method: str,
    protocol: str,
    asym_mode: bool,
    median_base: bool,
    huber_delta: float,
    spike_prob: float,
    base_spike: bool,
    budget_runs: int,
    mini_n: int,
    rng_salt: int,
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, int], float, int, int, int, float]:
    t0 = time.perf_counter()
    rng = random.Random(seed * 131 + rng_salt)
    train_regimes = [0, 2]
    lam_vec = [0.25] + [1.5] * 8
    if asym_mode:
        models = {
            r: AsymRobustNIGBandit(COMPACT_DIM, lam_vec, a0=2.5, sigma0=0.04, huber_delta_hi=huber_delta)
            for r in train_regimes
        }
    else:
        models = {
            r: NIGLinearBandit(COMPACT_DIM, lam_vec, a0=2.5, sigma0=0.04, huber_delta=huber_delta)
            for r in train_regimes
        }

    base_lat: Dict[int, float] = {}
    obs: Dict[Tuple[int, ...], Dict[int, float]] = {}
    cfgs: Dict[Tuple[int, ...], Dict[str, int]] = {}
    min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
    runs = 0
    injected_spikes = 0

    def _measure_raw(cfg: Dict[str, int], reg: int) -> Tuple[float, float, bool]:
        nonlocal runs, injected_spikes
        rep = _eval_pipe(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed, scale_promote=1)
        raw_us = rep["elapsed_us"]
        spiked, mult = _is_injected_spike(seed, runs, spike_prob, base_spike)
        obs_us = raw_us * mult if spiked else raw_us
        if spiked:
            injected_spikes += 1
        runs += 1
        return raw_us, obs_us, spiked

    def _record_eval(cfg: Dict[str, int], reg: int, stage: str, raw_us: float, obs_us: float, spiked: bool, run_idx: int) -> float:
        y = math.log(max(obs_us, 1.0) / max(base_lat[reg], 1.0))
        phi = _encode_compact_ordinal(cfg)
        models[reg].update(phi, y)
        ck = _cfg_key(cfg)
        cfgs[ck] = dict(cfg)
        obs.setdefault(ck, {})[reg] = y
        if y < min_y[reg]:
            min_y[reg] = y
        rows.append({
            "seed": seed,
            "protocol": protocol,
            "method": method,
            "run_idx": run_idx,
            "stage": stage,
            "train_regime": reg,
            "n_ops": mini_n,
            "asym_mode": 1 if asym_mode else 0,
            "median_base": 1 if median_base else 0,
            "huber_delta": huber_delta,
            "spike_injected": 1 if spiked else 0,
            "load_factor_pct": cfg["load_factor_pct"],
            "probe_step_mode": cfg["probe_step_mode"],
            "filter_gran": cfg["filter_gran"],
            "promote_thresh": cfg["promote_thresh"],
            "skew_mult": cfg["skew_mult"],
            "rho_thresh_pct": cfg["rho_thresh_pct"],
            "pre_promote_rec": cfg["pre_promote_rec"],
            "hash_fn": cfg["hash_fn"],
            "raw_elapsed_us": round(raw_us, 3),
            "obs_elapsed_us": round(obs_us, 3),
            "base_lat_us": round(base_lat[reg], 3),
            "loss": round(y, 4),
        })
        return y

    base_c = dict(DEFAULT_CFG_V64)
    if median_base:
        # Median-of-3 baseline per regime: 6 runs total (exact budget parity with budget_runs=24).
        samples: Dict[int, List[Tuple[float, float, bool, int]]] = {r: [] for r in train_regimes}
        for rep_i in range(3):
            for r in train_regimes:
                ridx = runs
                raw_us, obs_us, spiked = _measure_raw(base_c, r)
                samples[r].append((raw_us, obs_us, spiked, ridx))
        for r in train_regimes:
            base_lat[r] = statistics.median([s[1] for s in samples[r]])
        for r in train_regimes:
            # Record median observation once to initialize model cleanly, log all 3 samples
            for raw_us, obs_us, spiked, ridx in samples[r]:
                _record_eval(base_c, r, "init_base_m3", raw_us, obs_us, spiked, ridx)
    else:
        for r in train_regimes:
            ridx = runs
            raw_us, obs_us, spiked = _measure_raw(base_c, r)
            base_lat[r] = obs_us  # realistic: search only sees observed latency!
            _record_eval(base_c, r, "init_base", raw_us, obs_us, spiked, ridx)

    n_init_rand = 3 if median_base else 4
    for _ in range(n_init_rand):
        if runs + 2 > budget_runs:
            break
        c = _sample_random_cfg(rng, pruned=True)
        for r in train_regimes:
            ridx = runs
            raw_us, obs_us, spiked = _measure_raw(c, r)
            _record_eval(c, r, "init_rand", raw_us, obs_us, spiked, ridx)

    while runs + 2 <= budget_runs:
        w_draw = {r: models[r].sample_weights(rng) for r in train_regimes}
        pool = [_sample_random_cfg(rng, pruned=True) for _ in range(28)]
        if cfgs:
            top_ks = sorted(
                [ck for ck, d in obs.items() if len(d) == len(train_regimes)],
                key=lambda ck: _tchebycheff(obs[ck], min_y),
            )[:3]
            for ck in top_ks:
                for _ in range(4):
                    pool.append(_mutate_cfg(rng, cfgs[ck], steps=1))
        best_c = pool[0]
        best_sc = 1e18
        for cand in pool:
            phi = _encode_compact_ordinal(cand)
            pred = {r: sum(w_draw[r][j] * phi[j] for j in range(COMPACT_DIM)) for r in train_regimes}
            sc = _tchebycheff(pred, min_y)
            if sc < best_sc:
                best_sc = sc
                best_c = cand
        for r in train_regimes:
            ridx = runs
            raw_us, obs_us, spiked = _measure_raw(best_c, r)
            _record_eval(best_c, r, "ts_iter", raw_us, obs_us, spiked, ridx)

    best_ck = None
    best_ucb = 1e18
    for ck, c in cfgs.items():
        phi = _encode_compact_ordinal(c)
        ucb_vec = {r: models[r].ucb(phi, gamma=0.35) for r in train_regimes}
        sc = _tchebycheff(ucb_vec, min_y)
        if sc < best_ucb:
            best_ucb = sc
            best_ck = ck

    wall_ms = (time.perf_counter() - t0) * 1000.0
    clipped = sum(m.outliers_clipped for m in models.values())
    return cfgs[best_ck], wall_ms, len(cfgs), injected_spikes, clipped, base_lat[2]


def _run_random_v64(
    k: GnoV64NativeKernel,
    seed: int,
    train_seed: int,
    method: str,
    protocol: str,
    spike_prob: float,
    base_spike: bool,
    budget_runs: int,
    mini_n: int,
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, int], float, int, int, int, float]:
    t0 = time.perf_counter()
    rng = random.Random(seed * 257 + 7)
    train_regimes = [0, 2]
    base_lat: Dict[int, float] = {}
    obs: Dict[Tuple[int, ...], Dict[int, float]] = {}
    cfgs: Dict[Tuple[int, ...], Dict[str, int]] = {}
    min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
    runs = 0
    injected_spikes = 0

    while runs + 2 <= budget_runs:
        c = dict(DEFAULT_CFG_V64) if runs == 0 else _sample_random_cfg(rng, pruned=False)
        ck = _cfg_key(c)
        cfgs[ck] = c
        for r in train_regimes:
            ridx = runs
            rep = _eval_pipe(k, c, regime=r, n_ops=mini_n, seed=train_seed, scale_promote=1)
            raw_us = rep["elapsed_us"]
            spiked, mult = _is_injected_spike(seed, ridx, spike_prob, base_spike)
            obs_us = raw_us * mult if spiked else raw_us
            if spiked:
                injected_spikes += 1
            if r not in base_lat:
                base_lat[r] = obs_us
            y = math.log(max(obs_us, 1.0) / max(base_lat[r], 1.0))
            obs.setdefault(ck, {})[r] = y
            if y < min_y[r]:
                min_y[r] = y
            rows.append({
                "seed": seed,
                "protocol": protocol,
                "method": method,
                "run_idx": ridx,
                "stage": "rand",
                "train_regime": r,
                "n_ops": mini_n,
                "asym_mode": 0,
                "median_base": 0,
                "huber_delta": 0.0,
                "spike_injected": 1 if spiked else 0,
                "load_factor_pct": c["load_factor_pct"],
                "probe_step_mode": c["probe_step_mode"],
                "filter_gran": c["filter_gran"],
                "promote_thresh": c["promote_thresh"],
                "skew_mult": c["skew_mult"],
                "rho_thresh_pct": c["rho_thresh_pct"],
                "pre_promote_rec": c["pre_promote_rec"],
                "hash_fn": c["hash_fn"],
                "raw_elapsed_us": round(raw_us, 3),
                "obs_elapsed_us": round(obs_us, 3),
                "base_lat_us": round(base_lat[r], 3),
                "loss": round(y, 4),
            })
            runs += 1

    best_ck = min(
        [ck for ck, d in obs.items() if len(d) == len(train_regimes)],
        key=lambda ck: _tchebycheff(obs[ck], min_y),
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return cfgs[best_ck], wall_ms, len(cfgs), injected_spikes, 0, base_lat[2]


def _pct(vals: List[float], p: float) -> float:
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def run_v64_experiment() -> Dict[str, Any]:
    t_start = time.perf_counter()
    cu_path = os.path.join(OUT_DIR, "gno_v64_pipe_megakernel.cu")
    cu_sha = emit_v64_cuda_megakernel(cu_path)

    k63 = GnoV63NativeKernel()
    k64 = GnoV64NativeKernel()

    seeds = [3001, 3002]
    holdout_n = 184_320
    repeats = 7
    budget_runs = 24
    mini_n = 18_000  # 24 * 18,000 = 432,000 ops exact parity

    # 1. Bandit search under 3 noise protocols: clean, spike15, base_spike
    search_rows: List[Dict[str, Any]] = []
    protocols = [
        ("clean", 0.0, False),
        ("spike15", 0.15, False),
        ("base_spike", 0.15, True),
    ]
    bandit_cfgs: Dict[str, Dict[int, Dict[str, int]]] = {}
    bandit_stats: Dict[str, Dict[str, float]] = {}

    for proto, sp_prob, b_spike in protocols:
        for method, asym, mbase, hdelta, salt in [
            (f"si_compact_v61_{proto}", False, False, 0.0, 11),
            (f"sym_huber_v63_{proto}", False, False, 0.25, 29),
            (f"asym_robust_si_v64_{proto}", True, True, 0.60, 47),
        ]:
            bandit_cfgs[method] = {}
            walls, spikes, clips, b2s = [], [], [], []
            for sd in seeds:
                cfg, wms, _, nsp, ncl, b2 = _run_bandit_v64(
                    k64, sd, sd + 100, method, proto, asym, mbase, hdelta,
                    sp_prob, b_spike, budget_runs, mini_n, salt, search_rows,
                )
                bandit_cfgs[method][sd] = cfg
                walls.append(wms)
                spikes.append(nsp)
                clips.append(ncl)
                b2s.append(b2)
            bandit_stats[method] = {
                "wall_ms_mean": round(statistics.mean(walls), 2),
                "spikes_total": int(sum(spikes)),
                "clips_total": int(sum(clips)),
                "base_r2_mean": round(statistics.mean(b2s), 1),
            }

        rmethod = f"random_1x_multi_{proto}"
        bandit_cfgs[rmethod] = {}
        walls, spikes, b2s = [], [], []
        for sd in seeds:
            cfg, wms, _, nsp, _, b2 = _run_random_v64(
                k64, sd, sd + 100, rmethod, proto, sp_prob, b_spike, budget_runs, mini_n, search_rows,
            )
            bandit_cfgs[rmethod][sd] = cfg
            walls.append(wms)
            spikes.append(nsp)
            b2s.append(b2)
        bandit_stats[rmethod] = {
            "wall_ms_mean": round(statistics.mean(walls), 2),
            "spikes_total": int(sum(spikes)),
            "clips_total": 0,
            "base_r2_mean": round(statistics.mean(b2s), 1),
        }

    # 2. Paired interleaved holdout: POSIX, unmodified v6.3, 2x2 (union_filter x pf_root) ablations, and H3 bandit configs
    candidates: List[Tuple[str, str, Any]] = [
        ("posix_pipe_criu", "posix", None),
        ("v63_wave1_soa1_lf70", "v63", dict(DEFAULT_CFG_V63)),
        ("v64_uf0_pf0_lf70", "v64", dict(DEFAULT_CFG_V64, union_filter=0, pf_root=0)),
        ("v64_uf1_pf0_lf70", "v64", dict(DEFAULT_CFG_V64, union_filter=1, pf_root=0)),
        ("v64_uf0_pf1_lf70", "v64", dict(DEFAULT_CFG_V64, union_filter=0, pf_root=1)),
        ("v64_uf1_pf1_lf70", "v64", dict(DEFAULT_CFG_V64, union_filter=1, pf_root=1)),
    ]
    for proto, _, _ in protocols:
        for base_m in ("si_compact_v61", "sym_huber_v63", "asym_robust_si_v64", "random_1x_multi"):
            mname = f"{base_m}_{proto}"
            candidates.append((mname, "v64_bandit", bandit_cfgs[mname]))

    meas_rows: List[Dict[str, Any]] = []
    agg: Dict[str, Dict[str, List[Dict[str, Any]]]] = {rname: {c[0]: [] for c in candidates} for _, rname in HOLDOUT_REGIMES}

    for reg_id, reg_name in HOLDOUT_REGIMES:
        for sd in seeds:
            ref_xor = None
            for rep_i in range(repeats):
                order = list(candidates)
                random.Random(sd * 997 + reg_id * 31 + rep_i).shuffle(order)
                for cname, kind, spec in order:
                    if kind == "posix":
                        res = k64.run_pipe_bench("posix_pipe_criu", 1, holdout_n, reg_id, sd, DEFAULT_CFG_V64)
                    elif kind == "v63":
                        res = k63.run_wave_bench("v63_wave", 2, holdout_n, reg_id, sd, spec)
                        res["union_read_fast_hits"] = 0
                    elif kind == "v64":
                        res = k64.run_pipe_bench("v64_pipe", 2, holdout_n, reg_id, sd, spec)
                    else:
                        cfg = dict(DEFAULT_CFG_V64)
                        cfg.update(spec[sd])
                        cfg["union_filter"] = 1
                        cfg["pf_root"] = 0
                        cfg["scale_promote"] = 1
                        res = k64.run_pipe_bench("v64_pipe", 2, holdout_n, reg_id, sd, cfg)

                    sig = (
                        res["read_xor_64"],
                        res["ipc_xor_64"],
                        res["recovered_xor_64"],
                        res["committed_writes"],
                        res["aborted_writes"],
                    )
                    if ref_xor is None:
                        ref_xor = sig
                    else:
                        assert sig == ref_xor, f"BIT-EXACT MISMATCH on {reg_name} seed={sd} cand={cname}: {sig} != {ref_xor}"

                    row = {
                        "regime": reg_name,
                        "seed": sd,
                        "repeat": rep_i,
                        "candidate": cname,
                        "elapsed_us": round(res["elapsed_us"], 3),
                        "exec_us": round(res["exec_us"], 3),
                        "ipc_us": round(res["ipc_us"], 3),
                        "ckpt_us": round(res["ckpt_us"], 3),
                        "recover_us": round(res["recover_us"], 3),
                        "m_ops_per_sec": round(res["m_ops_per_sec"], 3),
                        "written_bytes": res["written_bytes"],
                        "retained_bytes": res["retained_bytes"],
                        "ckpt_alloc_calls": res["ckpt_alloc_calls"],
                        "avx512_wave_active": res["avx512_wave_active"],
                        "union_read_fast_hits": res["union_read_fast_hits"],
                        "read_xor_64": f"0x{res['read_xor_64']:016x}",
                        "ipc_xor_64": f"0x{res['ipc_xor_64']:016x}",
                        "recovered_xor_64": f"0x{res['recovered_xor_64']:016x}",
                    }
                    meas_rows.append(row)
                    agg[reg_name][cname].append(res)

    # Save CSVs
    meas_csv = os.path.join(OUT_DIR, "measurements-v64.csv")
    with open(meas_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    search_csv = os.path.join(OUT_DIR, "search-v64.csv")
    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    k63.close()
    k64.close()

    # Print clean summary
    print(f"=== GPU-Native OS v6.4 (GNO-PIPE) Summary (N={holdout_n}, E=8, n={len(seeds)*repeats}/cand, CUDA sha={cu_sha}) ===")
    for _, reg_name in HOLDOUT_REGIMES:
        p_posix = _pct([r["elapsed_us"] for r in agg[reg_name]["posix_pipe_criu"]], 0.5)
        p_v63 = _pct([r["elapsed_us"] for r in agg[reg_name]["v63_wave1_soa1_lf70"]], 0.5)
        print(f"\n--- {reg_name} ---")
        for cname, _, _ in candidates:
            rs = agg[reg_name][cname]
            els = [r["elapsed_us"] for r in rs]
            p50 = _pct(els, 0.5)
            iqr = _pct(els, 0.75) - _pct(els, 0.25)
            ex = _pct([r["exec_us"] for r in rs], 0.5)
            ipc = _pct([r["ipc_us"] for r in rs], 0.5)
            ck = _pct([r["ckpt_us"] for r in rs], 0.5)
            rec = _pct([r["recover_us"] for r in rs], 0.5)
            ufh = int(_pct([float(r["union_read_fast_hits"]) for r in rs], 0.5))
            print(
                f"  {cname:30s} P50={p50:8.2f}us (IQR={iqr:6.1f}) "
                f"vsPOSIX={p_posix/p50:5.2f}x vsV63={p_v63/p50:5.2f}x "
                f"exec={ex:7.1f} ipc={ipc:5.1f} ckpt={ck:5.1f} rec={rec:6.1f} ufh={ufh}"
            )

    print("\n--- Bandit Search Stats (432,000-op parity/seed) ---")
    for m, st in bandit_stats.items():
        print(f"  {m:30s} wall={st['wall_ms_mean']:6.1f}ms spikes={st['spikes_total']:2d} clips={st['clips_total']:2d} base_r2={st['base_r2_mean']:7.1f}us")

    print(f"\nTotal experiment wall time: {time.perf_counter() - t_start:.2f}s")
    return {"cu_sha": cu_sha, "bandit_stats": bandit_stats}


if __name__ == "__main__":
    run_v64_experiment()
