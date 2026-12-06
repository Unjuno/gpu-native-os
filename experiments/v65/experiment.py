"""GPU-Native OS v6.5 (`GNO-ADAPT`) Full Experiment:
1. Isolated 2x2 Ablation of H1 (`adapt_union`: Phase-0 telemetry-gated union filter `avg_active >= 64`)
   and H2 (`wave_read_batch`: 8-wide AVX-512DQ micro-batched exec read mix64/XOR wavefront + register-hoisted
   union fast-hit counter) vs POSIX and unmodified v6.4 (`v64_uf1_pf0_lf70`).
2. Controlled Fault-Injection Bandit Verification of H3 (`online_asym_v65`: zero-budget-overhead online
   running-median reference + asymmetric upper-tail-only Huber clipping `e > +0.60`) vs `si_compact_v61`,
   `sym_huber_v63` (`|e| > 0.25`), and `random_1x_multi` under `clean`, `spike15` (15% x 5.0x), and
   `base_spike` (3.0x on init_base run_idx == 1 + 15% x 5.0x) at exact 432,000-op parity (full 12 configs).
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
from experiments.v64.experiment import AsymRobustNIGBandit
from experiments.v64.runtime import DEFAULT_CFG_V64, GnoV64NativeKernel
from experiments.v65.runtime import (
    DEFAULT_CFG_V65,
    GnoV65NativeKernel,
    emit_v65_cuda_megakernel,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]


def _eval_adapt(
    k: GnoV65NativeKernel,
    cfg: Dict[str, int],
    regime: int,
    n_ops: int,
    seed: int,
    scale_promote: int,
) -> Dict[str, Any]:
    run_cfg = dict(DEFAULT_CFG_V65)
    run_cfg.update(cfg)
    run_cfg["rec_m4_fast"] = 1
    run_cfg["scale_promote"] = scale_promote
    run_cfg["wave_simd"] = 1
    run_cfg["soa_ckpt"] = 1
    run_cfg["union_filter"] = 1
    run_cfg["adapt_union"] = 1
    run_cfg["wave_read_batch"] = 0
    return k.run_adapt_bench("v65_adapt", 2, n_ops, regime, seed, run_cfg)


def _is_injected_spike(seed: int, run_idx: int, spike_prob: float, base_spike: bool) -> Tuple[bool, float]:
    if base_spike and run_idx == 1:
        return True, 3.0
    if spike_prob <= 0.0 or run_idx < 2:
        return False, 1.0
    h = hashlib.sha256(f"v65_spike_{seed}_{run_idx}".encode("utf-8")).digest()
    u = int.from_bytes(h[:4], "little") / float(1 << 32)
    if u < spike_prob:
        return True, 5.0
    return False, 1.0


def _run_bandit_v65(
    k: GnoV65NativeKernel,
    seed: int,
    train_seed: int,
    method: str,
    protocol: str,
    online_asym: bool,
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

    def _make_model() -> NIGLinearBandit:
        if online_asym:
            return AsymRobustNIGBandit(COMPACT_DIM, lam_vec, a0=2.5, sigma0=0.04, huber_delta_hi=huber_delta)
        return NIGLinearBandit(COMPACT_DIM, lam_vec, a0=2.5, sigma0=0.04, huber_delta=huber_delta)

    models: Dict[int, NIGLinearBandit] = {r: _make_model() for r in train_regimes}
    hist: Dict[int, List[Tuple[List[float], float, Tuple[int, ...]]]] = {r: [] for r in train_regimes}
    base_lat: Dict[int, float] = {}
    obs: Dict[Tuple[int, ...], Dict[int, float]] = {}
    cfgs: Dict[Tuple[int, ...], Dict[str, int]] = {}
    min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
    runs = 0
    injected_spikes = 0

    def _ev(cfg: Dict[str, int], reg: int, stage: str) -> float:
        nonlocal runs, injected_spikes
        ridx = runs
        rep = _eval_adapt(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed, scale_promote=1)
        raw_us = rep["elapsed_us"]
        spiked, mult = _is_injected_spike(seed, ridx, spike_prob, base_spike)
        obs_us = raw_us * mult if spiked else raw_us
        if spiked:
            injected_spikes += 1
        runs += 1

        ck = _cfg_key(cfg)
        cfgs[ck] = dict(cfg)
        phi = _encode_compact_ordinal(cfg)
        hist[reg].append((phi, obs_us, ck))

        if online_asym:
            # Zero-budget-overhead online running-median reference + full 9-dim refit (<50us)
            ref = statistics.median([h[1] for h in hist[reg]])
            base_lat[reg] = ref
            m = _make_model()
            min_y[reg] = 0.0
            for h_phi, h_obs, h_ck in hist[reg]:
                hy = math.log(max(h_obs, 1.0) / max(ref, 1.0))
                m.update(h_phi, hy)
                obs.setdefault(h_ck, {})[reg] = hy
                if hy < min_y[reg]:
                    min_y[reg] = hy
            models[reg] = m
            y = math.log(max(obs_us, 1.0) / max(ref, 1.0))
        else:
            if reg not in base_lat:
                base_lat[reg] = obs_us
            y = math.log(max(obs_us, 1.0) / max(base_lat[reg], 1.0))
            models[reg].update(phi, y)
            obs.setdefault(ck, {})[reg] = y
            if y < min_y[reg]:
                min_y[reg] = y

        rows.append({
            "seed": seed,
            "protocol": protocol,
            "method": method,
            "run_idx": ridx,
            "stage": stage,
            "train_regime": reg,
            "n_ops": mini_n,
            "online_asym": 1 if online_asym else 0,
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
            "ref_lat_us": round(base_lat[reg], 3),
            "loss": round(y, 4),
        })
        return y

    base_c = dict(DEFAULT_CFG_V65)
    for r in train_regimes:
        _ev(base_c, r, "init_base")

    for _ in range(4):
        if runs + 2 > budget_runs:
            break
        c = _sample_random_cfg(rng, pruned=True)
        for r in train_regimes:
            _ev(c, r, "init_rand")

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
            _ev(best_c, r, "ts_iter")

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


def _run_random_v65(
    k: GnoV65NativeKernel,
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
        c = dict(DEFAULT_CFG_V65) if runs == 0 else _sample_random_cfg(rng, pruned=False)
        ck = _cfg_key(c)
        cfgs[ck] = c
        for r in train_regimes:
            ridx = runs
            rep = _eval_adapt(k, c, regime=r, n_ops=mini_n, seed=train_seed, scale_promote=1)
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
                "online_asym": 0,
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
                "ref_lat_us": round(base_lat[r], 3),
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


def run_v65_experiment() -> Dict[str, Any]:
    t_start = time.perf_counter()
    cu_path = os.path.join(OUT_DIR, "gno_v65_adapt_megakernel.cu")
    cu_sha = emit_v65_cuda_megakernel(cu_path)

    k65 = GnoV65NativeKernel()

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
        for method, oasym, hdelta, salt in [
            (f"si_compact_v61_{proto}", False, 0.0, 11),
            (f"sym_huber_v63_{proto}", False, 0.25, 29),
            (f"online_asym_v65_{proto}", True, 0.60, 47),
        ]:
            bandit_cfgs[method] = {}
            walls, spikes, clips, b2s, ncfgs = [], [], [], [], []
            for sd in seeds:
                cfg, wms, nc, nsp, ncl, b2 = _run_bandit_v65(
                    k65, sd, sd + 100, method, proto, oasym, hdelta,
                    sp_prob, b_spike, budget_runs, mini_n, salt, search_rows,
                )
                bandit_cfgs[method][sd] = cfg
                walls.append(wms)
                spikes.append(nsp)
                clips.append(ncl)
                b2s.append(b2)
                ncfgs.append(nc)
            bandit_stats[method] = {
                "wall_ms_mean": round(statistics.mean(walls), 2),
                "uniq_cfgs_mean": round(statistics.mean(ncfgs), 1),
                "spikes_total": int(sum(spikes)),
                "clips_total": int(sum(clips)),
                "ref_r2_mean": round(statistics.mean(b2s), 1),
            }

        rmethod = f"random_1x_multi_{proto}"
        bandit_cfgs[rmethod] = {}
        walls, spikes, b2s, ncfgs = [], [], [], []
        for sd in seeds:
            cfg, wms, nc, nsp, _, b2 = _run_random_v65(
                k65, sd, sd + 100, rmethod, proto, sp_prob, b_spike, budget_runs, mini_n, search_rows,
            )
            bandit_cfgs[rmethod][sd] = cfg
            walls.append(wms)
            spikes.append(nsp)
            b2s.append(b2)
            ncfgs.append(nc)
        bandit_stats[rmethod] = {
            "wall_ms_mean": round(statistics.mean(walls), 2),
            "uniq_cfgs_mean": round(statistics.mean(ncfgs), 1),
            "spikes_total": int(sum(spikes)),
            "clips_total": 0,
            "ref_r2_mean": round(statistics.mean(b2s), 1),
        }

    # 2. Paired interleaved holdout: POSIX, unmodified v6.4, 2x2 (adapt_union x wave_read_batch) ablations, and H3 bandits
    candidates: List[Tuple[str, str, Any]] = [
        ("posix_pipe_criu", "posix", None),
        ("v64_uf1_pf0_lf70", "v64", dict(DEFAULT_CFG_V64, union_filter=1, pf_root=0)),
        ("v65_au0_wr0_lf70", "v65", dict(DEFAULT_CFG_V65, union_filter=1, adapt_union=0, wave_read_batch=0)),
        ("v65_au1_wr0_lf70", "v65", dict(DEFAULT_CFG_V65, union_filter=1, adapt_union=1, wave_read_batch=0)),
        ("v65_au0_wr1_lf70", "v65", dict(DEFAULT_CFG_V65, union_filter=1, adapt_union=0, wave_read_batch=1)),
        ("v65_au1_wr1_lf70", "v65", dict(DEFAULT_CFG_V65, union_filter=1, adapt_union=1, wave_read_batch=1)),
    ]
    for proto, _, _ in protocols:
        for base_m in ("si_compact_v61", "sym_huber_v63", "online_asym_v65", "random_1x_multi"):
            mname = f"{base_m}_{proto}"
            candidates.append((mname, "v65_bandit", bandit_cfgs[mname]))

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
                        res = k65.run_adapt_bench("posix_pipe_criu", 1, holdout_n, reg_id, sd, DEFAULT_CFG_V65)
                    elif kind == "v64":
                        k65.close()
                        k64 = GnoV64NativeKernel()
                        res = k64.run_pipe_bench("v64_pipe", 2, holdout_n, reg_id, sd, spec)
                        k64.close()
                        k65 = GnoV65NativeKernel()
                        res["union_gated_off"] = 0
                        res["wave_read_flushes"] = 0
                    elif kind == "v65":
                        res = k65.run_adapt_bench("v65_adapt", 2, holdout_n, reg_id, sd, spec)
                    else:
                        cfg = dict(DEFAULT_CFG_V65)
                        cfg.update(spec[sd])
                        cfg["union_filter"] = 1
                        cfg["adapt_union"] = 1
                        cfg["wave_read_batch"] = 0
                        cfg["scale_promote"] = 1
                        res = k65.run_adapt_bench("v65_adapt", 2, holdout_n, reg_id, sd, cfg)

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
                        "union_read_fast_hits": res["union_read_fast_hits"],
                        "union_gated_off": res["union_gated_off"],
                        "wave_read_flushes": res["wave_read_flushes"],
                        "read_xor_64": f"0x{res['read_xor_64']:016x}",
                        "ipc_xor_64": f"0x{res['ipc_xor_64']:016x}",
                        "recovered_xor_64": f"0x{res['recovered_xor_64']:016x}",
                    }
                    meas_rows.append(row)
                    agg[reg_name][cname].append(res)

    # Save raw CSVs and compact summary CSV
    meas_csv = os.path.join(OUT_DIR, "measurements-v65.csv")
    with open(meas_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    search_csv = os.path.join(OUT_DIR, "search-v65.csv")
    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    summary_rows: List[Dict[str, Any]] = []
    for _, reg_name in HOLDOUT_REGIMES:
        for cname, _, _ in candidates:
            rs = agg[reg_name][cname]
            els = [r["elapsed_us"] for r in rs]
            summary_rows.append({
                "regime": reg_name,
                "candidate": cname,
                "n": len(rs),
                "p50_us": round(_pct(els, 0.5), 2),
                "p25_us": round(_pct(els, 0.25), 2),
                "p75_us": round(_pct(els, 0.75), 2),
                "iqr_us": round(_pct(els, 0.75) - _pct(els, 0.25), 2),
                "exec_p50_us": round(_pct([r["exec_us"] for r in rs], 0.5), 1),
                "ipc_p50_us": round(_pct([r["ipc_us"] for r in rs], 0.5), 1),
                "ckpt_p50_us": round(_pct([r["ckpt_us"] for r in rs], 0.5), 1),
                "rec_p50_us": round(_pct([r["recover_us"] for r in rs], 0.5), 1),
                "written_bytes": int(rs[0]["written_bytes"]),
                "union_read_fast_hits_p50": int(_pct([float(r["union_read_fast_hits"]) for r in rs], 0.5)),
                "union_gated_off_p50": int(_pct([float(r["union_gated_off"]) for r in rs], 0.5)),
                "wave_read_flushes_p50": int(_pct([float(r["wave_read_flushes"]) for r in rs], 0.5)),
                "read_xor_64_s3001": f"0x{rs[0]['read_xor_64']:016x}",
                "recovered_xor_64_s3001": f"0x{rs[0]['recovered_xor_64']:016x}",
            })
    summary_csv = os.path.join(OUT_DIR, "summary-v65.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    k65.close()

    print(f"=== GPU-Native OS v6.5 (GNO-ADAPT) Summary (N={holdout_n}, E=8, n={len(seeds)*repeats}/cand, CUDA sha={cu_sha}) ===")
    for _, reg_name in HOLDOUT_REGIMES:
        p_posix = _pct([r["elapsed_us"] for r in agg[reg_name]["posix_pipe_criu"]], 0.5)
        p_v64 = _pct([r["elapsed_us"] for r in agg[reg_name]["v64_uf1_pf0_lf70"]], 0.5)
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
            ugo = int(_pct([float(r["union_gated_off"]) for r in rs], 0.5))
            wrf = int(_pct([float(r["wave_read_flushes"]) for r in rs], 0.5))
            print(
                f"  {cname:28s} P50={p50:8.2f}us (IQR={iqr:6.1f}) "
                f"vsPOSIX={p_posix/p50:5.2f}x vsV64={p_v64/p50:5.2f}x "
                f"exec={ex:7.1f} ipc={ipc:5.1f} ckpt={ck:5.1f} rec={rec:6.1f} ufh={ufh:5d} go={ugo:2d} wrf={wrf:5d}"
            )

    print("\n--- Bandit Search Stats (432,000-op parity/seed) ---")
    for m, st in bandit_stats.items():
        print(
            f"  {m:28s} wall={st['wall_ms_mean']:6.1f}ms uniq={st['uniq_cfgs_mean']:4.1f} "
            f"spikes={st['spikes_total']:2d} clips={st['clips_total']:2d} ref_r2={st['ref_r2_mean']:7.1f}us"
        )

    print(f"\nTotal experiment wall time: {time.perf_counter() - t_start:.2f}s")
    return {"cu_sha": cu_sha, "bandit_stats": bandit_stats}


if __name__ == "__main__":
    run_v65_experiment()
