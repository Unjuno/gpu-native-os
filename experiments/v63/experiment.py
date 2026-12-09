"""GPU-Native OS v6.3 (`GNO-WAVE`) Full Experiment:
1. Isolated 2x2 Ablation of H1 (AVX-512DQ Wavefront SIMD mix64/XOR) and
   H2 (Pre-Allocated Zero-Malloc 12B/rec SoA Checkpoint Arena) vs POSIX & unmodified v6.2.
2. Controlled Fault-Injection Bandit Verification of H3 (Huber-Winsorized `robust_si_compact_v63`
   under deterministic 15% x 5.0x VM spike injection vs `si_compact_v61`, `compact_v60_unscaled`,
   and `random_1x_multi` at exact 432,000-op parity).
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
    ACTIVE_KNOBS,
    COMPACT_DIM,
    NIGLinearBandit,
    PARAM_NAMES,
    SEARCH_SPACE_FULL,
    _cfg_key,
    _encode_compact_ordinal,
    _mutate_cfg,
    _sample_random_cfg,
    _tchebycheff,
)
from experiments.v62.runtime import DEFAULT_CFG_V62, GnoV62NativeKernel
from experiments.v63.runtime import (
    DEFAULT_CFG_V63,
    GnoV63NativeKernel,
    emit_v63_cuda_megakernel,
    eval_wave_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]


def _eval_wave(
    k: GnoV63NativeKernel,
    cfg: Dict[str, int],
    regime: int,
    n_ops: int,
    seed: int,
    scale_promote: int,
) -> Dict[str, Any]:
    run_cfg = dict(DEFAULT_CFG_V63)
    run_cfg.update(cfg)
    run_cfg["rec_m4_fast"] = 1
    run_cfg["scale_promote"] = scale_promote
    run_cfg["wave_simd"] = 1
    run_cfg["soa_ckpt"] = 1
    return k.run_wave_bench("v63_wave", 2, n_ops, regime, seed, run_cfg)


def _is_injected_spike(seed: int, run_idx: int, spike_prob: float) -> bool:
    if spike_prob <= 0.0 or run_idx < 2:
        return False
    # Deterministic per-(seed, run_idx) spike schedule so every search method faces identical spikes
    h = hashlib.sha256(f"v63_spike_{seed}_{run_idx}".encode("utf-8")).digest()
    u = int.from_bytes(h[:4], "little") / float(1 << 32)
    return u < spike_prob


def _run_bandit_v63(
    k: GnoV63NativeKernel,
    seed: int,
    train_seed: int,
    method: str,
    scale_promote: int,
    huber_delta: float,
    spike_prob: float,
    spike_mult: float,
    budget_runs: int,
    mini_n: int,
    rng_salt: int,
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, int], float, int, int, int]:
    t0 = time.perf_counter()
    rng = random.Random(seed * 131 + rng_salt)
    train_regimes = [0, 2]
    lam_vec = [0.25] + [1.5] * 8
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

    def _ev(cfg: Dict[str, int], reg: int, stage: str) -> float:
        nonlocal runs, injected_spikes
        rep = _eval_wave(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed, scale_promote=scale_promote)
        raw_us = rep["elapsed_us"]
        spiked = _is_injected_spike(seed, runs, spike_prob)
        obs_us = raw_us * spike_mult if spiked else raw_us
        if spiked:
            injected_spikes += 1
        if reg not in base_lat:
            base_lat[reg] = raw_us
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
            "method": method,
            "run_idx": runs,
            "stage": stage,
            "train_regime": reg,
            "n_ops": mini_n,
            "scale_promote": scale_promote,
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
            "loss": round(y, 4),
        })
        runs += 1
        return y

    base_c = dict(DEFAULT_CFG_V63)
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

    # Select final config by posterior UCB (robust to single-run spikes when Huber-clipped!)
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
    return cfgs[best_ck], wall_ms, len(cfgs), injected_spikes, clipped


def _run_random_v63(
    k: GnoV63NativeKernel,
    seed: int,
    train_seed: int,
    method: str,
    spike_prob: float,
    spike_mult: float,
    budget_runs: int,
    mini_n: int,
    rows: List[Dict[str, Any]],
) -> Tuple[Dict[str, int], float, int, int, int]:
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
        c = dict(DEFAULT_CFG_V63) if runs == 0 else _sample_random_cfg(rng, pruned=False)
        ck = _cfg_key(c)
        cfgs[ck] = c
        for r in train_regimes:
            rep = _eval_wave(k, c, regime=r, n_ops=mini_n, seed=train_seed, scale_promote=1)
            raw_us = rep["elapsed_us"]
            spiked = _is_injected_spike(seed, runs, spike_prob)
            obs_us = raw_us * spike_mult if spiked else raw_us
            if spiked:
                injected_spikes += 1
            if r not in base_lat:
                base_lat[r] = raw_us
            y = math.log(max(obs_us, 1.0) / max(base_lat[r], 1.0))
            obs.setdefault(ck, {})[r] = y
            if y < min_y[r]:
                min_y[r] = y
            rows.append({
                "seed": seed,
                "method": method,
                "run_idx": runs,
                "stage": "rand",
                "train_regime": r,
                "n_ops": mini_n,
                "scale_promote": 1,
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
                "loss": round(y, 4),
            })
            runs += 1

    best_ck = min(
        [ck for ck, d in obs.items() if len(d) == len(train_regimes)],
        key=lambda ck: _tchebycheff(obs[ck], min_y),
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return cfgs[best_ck], wall_ms, len(cfgs), injected_spikes, 0


def _pct(vals: List[float], p: float) -> float:
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def run_v63_experiment() -> Dict[str, Any]:
    t_start = time.perf_counter()
    cu_path = os.path.join(OUT_DIR, "gno_v63_wave_megakernel.cu")
    cu_sha = emit_v63_cuda_megakernel(cu_path)

    k62 = GnoV62NativeKernel()
    k63 = GnoV63NativeKernel()

    seeds = [3001, 3002]
    mini_n = 24_000
    budget_runs = 18  # 18 * 24,000 = 432,000 ops/seed exact parity
    holdout_n = 184_320
    repeats = 7

    # 1. Independent pure-Python scalar oracle check
    oracle_mismatches = 0
    for s in seeds:
        for reg, _ in HOLDOUT_REGIMES:
            orc = eval_wave_python_oracle(n_ops=9_600, regime=reg, seed=s)
            res = k63.run_wave_bench("v63_wave", 2, 9_600, reg, s, DEFAULT_CFG_V63)
            for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                if res[key] != orc[key]:
                    oracle_mismatches += 1

    # 2. Search study: Clean + Controlled 15% x 5.0x Spike Injection
    search_rows: List[Dict[str, Any]] = []
    search_meta: Dict[str, List[Dict[str, Any]]] = {}
    winners: Dict[str, Dict[int, Dict[str, int]]] = {}

    methods = [
        ("si_compact_v61_clean",        1, 0.0,  0.00, 1.0, 11),
        ("robust_si_compact_v63_clean", 1, 0.25, 0.00, 1.0, 17),
        ("compact_v60_unscaled_spike",  0, 0.0,  0.15, 5.0, 23),
        ("si_compact_v61_spike",        1, 0.0,  0.15, 5.0, 29),
        ("robust_si_compact_v63_spike", 1, 0.25, 0.15, 5.0, 31),
        ("random_1x_multi_spike",       1, 0.0,  0.15, 5.0, 37),
    ]

    for mname, sp, hd, sp_prob, sp_mult, salt in methods:
        search_meta[mname] = []
        winners[mname] = {}
        for s in seeds:
            train_seed = s + 900
            if mname.startswith("random_"):
                cfg, wms, n_dist, inj, clip = _run_random_v63(
                    k63, s, train_seed, mname, sp_prob, sp_mult, budget_runs, mini_n, search_rows
                )
            else:
                cfg, wms, n_dist, inj, clip = _run_bandit_v63(
                    k63, s, train_seed, mname, sp, hd, sp_prob, sp_mult, budget_runs, mini_n, salt, search_rows
                )
            winners[mname][s] = cfg
            search_meta[mname].append({
                "seed": s, "wall_ms": wms, "distinct": n_dist, "injected_spikes": inj, "huber_clipped": clip,
            })

    # 3. Interleaved Paired Holdout Benchmarks (N=184,320, E=8, n=14/candidate/regime)
    meas_rows: List[Dict[str, Any]] = []
    cross_mismatches = 0

    for reg, rname in HOLDOUT_REGIMES:
        for s in seeds:
            cands: List[Tuple[str, str, Dict[str, int]]] = [
                ("posix_pipe_criu",             "posix", DEFAULT_CFG_V63),
                ("v62_stream_m4on_lf70",        "v62",   dict(DEFAULT_CFG_V62, load_factor_pct=70, rec_m4_fast=1)),
                ("v63_wave0_soa0_lf70",         "v63",   dict(DEFAULT_CFG_V63, load_factor_pct=70, wave_simd=0, soa_ckpt=0)),
                ("v63_wave1_soa0_lf70",         "v63",   dict(DEFAULT_CFG_V63, load_factor_pct=70, wave_simd=1, soa_ckpt=0)),
                ("v63_wave0_soa1_lf70",         "v63",   dict(DEFAULT_CFG_V63, load_factor_pct=70, wave_simd=0, soa_ckpt=1)),
                ("v63_wave1_soa1_lf70",         "v63",   dict(DEFAULT_CFG_V63, load_factor_pct=70, wave_simd=1, soa_ckpt=1)),
                ("search_si_v61_clean",         "v63",   {**DEFAULT_CFG_V63, **winners["si_compact_v61_clean"][s], "wave_simd": 1, "soa_ckpt": 1}),
                ("search_robust_v63_clean",     "v63",   {**DEFAULT_CFG_V63, **winners["robust_si_compact_v63_clean"][s], "wave_simd": 1, "soa_ckpt": 1}),
                ("search_v60_unsc_spike",       "v63",   {**DEFAULT_CFG_V63, **winners["compact_v60_unscaled_spike"][s], "wave_simd": 1, "soa_ckpt": 1}),
                ("search_si_v61_spike",         "v63",   {**DEFAULT_CFG_V63, **winners["si_compact_v61_spike"][s], "wave_simd": 1, "soa_ckpt": 1}),
                ("search_robust_v63_spike",     "v63",   {**DEFAULT_CFG_V63, **winners["robust_si_compact_v63_spike"][s], "wave_simd": 1, "soa_ckpt": 1}),
                ("search_random_spike",         "v63",   {**DEFAULT_CFG_V63, **winners["random_1x_multi_spike"][s], "wave_simd": 1, "soa_ckpt": 1}),
            ]

            ref_sigs = None
            shuf_rng = random.Random(s * 1009 + reg * 37)
            for rep_i in range(repeats):
                order = list(cands)
                shuf_rng.shuffle(order)
                for cname, kind, cfg in order:
                    if kind == "posix":
                        r = k63.run_wave_bench("posix_pipe_criu", 1, holdout_n, reg, s, cfg)
                    elif kind == "v62":
                        r = k62.run_stream_bench("v62_stream", 2, holdout_n, reg, s, cfg)
                        r["ckpt_alloc_calls"] = -1
                        r["avx512_wave_active"] = 0
                    else:
                        r = k63.run_wave_bench("v63_wave", 2, holdout_n, reg, s, cfg)

                    sig = (
                        r["read_xor_64"], r["ipc_xor_64"], r["recovered_xor_64"],
                        r["committed_writes"], r["aborted_writes"], r["fault_cnt"], r["cap_fault_cnt"],
                    )
                    if ref_sigs is None:
                        ref_sigs = sig
                    elif sig != ref_sigs:
                        cross_mismatches += 1

                    meas_rows.append({
                        "regime_id": reg,
                        "regime": rname,
                        "seed": s,
                        "repeat": rep_i,
                        "candidate": cname,
                        "elapsed_us": round(r["elapsed_us"], 3),
                        "exec_us": round(r["exec_us"], 3),
                        "ipc_us": round(r["ipc_us"], 3),
                        "ckpt_us": round(r["ckpt_us"], 3),
                        "recover_us": round(r["recover_us"], 3),
                        "retained_bytes": r["retained_bytes"],
                        "written_bytes": r["written_bytes"],
                        "ckpt_alloc_calls": r["ckpt_alloc_calls"],
                        "avx512_wave_active": r["avx512_wave_active"],
                        "bucket_overflows": r["bucket_overflows"],
                        "rec_m4_fast_hits": r["rec_m4_fast_hits"],
                        "read_xor_64": f"{r['read_xor_64']:016x}",
                        "ipc_xor_64": f"{r['ipc_xor_64']:016x}",
                        "recovered_xor_64": f"{r['recovered_xor_64']:016x}",
                    })

    k62.close()
    k63.close()

    # 4. Write CSVs
    meas_csv = os.path.join(OUT_DIR, "measurements-v63.csv")
    with open(meas_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    search_csv = os.path.join(OUT_DIR, "search-v63.csv")
    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    meas_sha = hashlib.sha256(open(meas_csv, "rb").read()).hexdigest()[:12]
    search_sha = hashlib.sha256(open(search_csv, "rb").read()).hexdigest()[:12]

    # 5. Print concise summary
    print(f"=== v6.3 GNO-WAVE COMPLETE in {time.perf_counter() - t_start:.1f}s ===")
    print(f"cross_kernel_mismatches={cross_mismatches}/{len(meas_rows)} | python_oracle_mismatches={oracle_mismatches}/6")
    print(f"SHA256: measurements-v63.csv={meas_sha} ({len(meas_rows)} rows) | search-v63.csv={search_sha} ({len(search_rows)} rows) | cu={cu_sha}")
    print("\n--- Search Summary (432,000-op budget/seed) ---")
    for mname, items in search_meta.items():
        avg_ms = statistics.mean(x["wall_ms"] for x in items)
        avg_d = statistics.mean(x["distinct"] for x in items)
        tot_inj = sum(x["injected_spikes"] for x in items)
        tot_clip = sum(x["huber_clipped"] for x in items)
        print(f"  {mname:30s} | wall={avg_ms:6.1f} ms | distinct={avg_d:4.1f} | injected_spikes={tot_inj:2d} | huber_clipped={tot_clip:2d}")

    for reg, rname in HOLDOUT_REGIMES:
        print(f"\n--- Holdout: {rname} (n=14/cand) ---")
        sub = [r for r in meas_rows if r["regime"] == rname]
        by_c: Dict[str, List[Dict[str, Any]]] = {}
        for r in sub:
            by_c.setdefault(r["candidate"], []).append(r)
        posix_p50 = _pct([x["elapsed_us"] for x in by_c["posix_pipe_criu"]], 0.50)
        v62_p50 = _pct([x["elapsed_us"] for x in by_c["v62_stream_m4on_lf70"]], 0.50)
        for cname in [
            "posix_pipe_criu", "v62_stream_m4on_lf70",
            "v63_wave0_soa0_lf70", "v63_wave1_soa0_lf70", "v63_wave0_soa1_lf70", "v63_wave1_soa1_lf70",
            "search_si_v61_clean", "search_robust_v63_clean",
            "search_v60_unsc_spike", "search_si_v61_spike", "search_robust_v63_spike", "search_random_spike",
        ]:
            xs = by_c[cname]
            els = [x["elapsed_us"] for x in xs]
            p50 = _pct(els, 0.50)
            iqr = _pct(els, 0.75) - _pct(els, 0.25)
            p95 = _pct(els, 0.95)
            ex = _pct([x["exec_us"] for x in xs], 0.50)
            ip = _pct([x["ipc_us"] for x in xs], 0.50)
            ck = _pct([x["ckpt_us"] for x in xs], 0.50)
            rc = _pct([x["recover_us"] for x in xs], 0.50)
            wb = int(xs[0]["written_bytes"])
            ca = int(xs[0]["ckpt_alloc_calls"])
            aw = int(xs[0]["avx512_wave_active"])
            print(
                f"  {cname:25s} | P50={p50:9.2f} (IQR={iqr:6.1f}, P95={p95:9.2f}) | "
                f"{posix_p50/p50:5.2f}x POSIX | {v62_p50/p50:4.2f}x v6.2 | "
                f"ex={ex:7.1f} ipc={ip:5.1f} ck={ck:5.1f} rec={rc:6.1f} | wb={wb:8d} ca={ca:3d} avx512={aw}"
            )

    return {
        "cross_kernel_mismatches": cross_mismatches,
        "python_oracle_mismatches": oracle_mismatches,
        "meas_sha": meas_sha,
        "search_sha": search_sha,
        "cu_sha": cu_sha,
    }


if __name__ == "__main__":
    run_v63_experiment()
