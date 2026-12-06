"""GPU-Native OS v6.7 (`GNO-INDEX`) Full Experiment:
1. Isolated 2x2 Ablation of H1 (`pg_slot_idx`: per-page intrusive slot chain O(dirty_on_pg) for
   `pa_promote_page` and `pa_copy_parent_page` vs O(count) full `dirty_slots` scan) and H2
   (`pre_promote_rec`: 0 vs 1 recovery pre-promotion) vs POSIX and unmodified v6.6 (`v66_fuse_base`),
   under single-active-pool, POSIX-isolated, rotated-interleaved discipline (`N=184,320`, `E=8`, `n=20`/cand).
2. 4-Seed Scale-Calibrated Bandit Verification of H3 (`online_asym_v67_sp0` with `scale_promote=0`
   vs `online_asym_v65_sp1` with `scale_promote=1`, `sym_huber_v63`, and `random_1x_multi`) across
   `clean`, `spike15` (15% x 5.0x), and `base_spike` (3.0x on run_idx==1 + 15% x 5.0x) at 432,000-op parity.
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
from experiments.v66.runtime import DEFAULT_CFG_V66, GnoV66NativeKernel
from experiments.v67.runtime import (
    DEFAULT_CFG_V67,
    GnoV67NativeKernel,
    emit_v67_cuda_megakernel,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

HOLDOUT_REGIMES: List[Tuple[int, str]] = [
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
    (0, "mixed_skew_ipc_8ckpt"),
]


def _eval_index(
    k: GnoV67NativeKernel,
    cfg: Dict[str, int],
    regime: int,
    n_ops: int,
    seed: int,
    scale_promote: int,
) -> Dict[str, Any]:
    run_cfg = dict(DEFAULT_CFG_V67)
    run_cfg.update(cfg)
    run_cfg["scale_promote"] = scale_promote
    run_cfg["flat_ring"] = 1
    run_cfg["pg_slot_idx"] = 1
    return k.run_index_bench("v67_index", 2, n_ops, regime, seed, run_cfg)


def _is_injected_spike(seed: int, run_idx: int, spike_prob: float, base_spike: bool) -> Tuple[bool, float]:
    if base_spike and run_idx == 1:
        return True, 3.0
    if spike_prob <= 0.0 or run_idx < 2:
        return False, 1.0
    h = hashlib.sha256(f"v67_spike_{seed}_{run_idx}".encode("utf-8")).digest()
    u = int.from_bytes(h[:4], "little") / float(1 << 32)
    if u < spike_prob:
        return True, 5.0
    return False, 1.0


def _run_bandit_v67(
    k: GnoV67NativeKernel,
    seed: int,
    train_seed: int,
    method: str,
    protocol: str,
    online_asym: bool,
    huber_delta: float,
    scale_promote: int,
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
        rep = _eval_index(k, cfg, regime=reg, n_ops=mini_n, seed=train_seed, scale_promote=scale_promote)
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
            "scale_promote": scale_promote,
            "spike_injected": 1 if spiked else 0,
            "raw_elapsed_us": round(raw_us, 3),
            "obs_elapsed_us": round(obs_us, 3),
            "ref_lat_us": round(base_lat[reg], 3),
            "loss": round(y, 4),
        })
        return y

    base_c = dict(DEFAULT_CFG_V67)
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


def _run_random_v67(
    k: GnoV67NativeKernel,
    seed: int,
    train_seed: int,
    method: str,
    protocol: str,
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
    base_lat: Dict[int, float] = {}
    obs: Dict[Tuple[int, ...], Dict[int, float]] = {}
    cfgs: Dict[Tuple[int, ...], Dict[str, int]] = {}
    min_y: Dict[int, float] = {r: 0.0 for r in train_regimes}
    runs = 0
    injected_spikes = 0

    while runs + 2 <= budget_runs:
        c = dict(DEFAULT_CFG_V67) if runs == 0 else _sample_random_cfg(rng, pruned=True)
        ck = _cfg_key(c)
        cfgs[ck] = dict(c)
        for r in train_regimes:
            ridx = runs
            rep = _eval_index(k, c, regime=r, n_ops=mini_n, seed=train_seed, scale_promote=0)
            raw_us = rep["elapsed_us"]
            spiked, mult = _is_injected_spike(seed, ridx, spike_prob, base_spike)
            obs_us = raw_us * mult if spiked else raw_us
            if spiked:
                injected_spikes += 1
            runs += 1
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
                "scale_promote": 0,
                "spike_injected": 1 if spiked else 0,
                "raw_elapsed_us": round(raw_us, 3),
                "obs_elapsed_us": round(obs_us, 3),
                "ref_lat_us": round(base_lat[r], 3),
                "loss": round(y, 4),
            })

    best_ck = min(obs.keys(), key=lambda ck: _tchebycheff(obs[ck], min_y))
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return cfgs[best_ck], wall_ms, len(cfgs), injected_spikes, 0, base_lat[2]


def _pct(vals: List[float], p: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    idx = (len(s) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def run_v67_experiment() -> Dict[str, Any]:
    t_start = time.perf_counter()
    cu_path = os.path.join(OUT_DIR, "gno_v67_index_megakernel.cu")
    cu_sha = emit_v67_cuda_megakernel(cu_path)

    holdout_n = 184_320
    seeds = [3001, 3002, 3003, 3004]
    repeats = 5

    # Phase 1: v6.7 native kernel (single active thread pool)
    k67 = GnoV67NativeKernel()
    for r in (1, 2, 0):
        k67.run_index_bench("v67_index", 2, 18_432, r, 3001, DEFAULT_CFG_V67)

    # 4-seed H3 Bandit Study: scale_promote=0 (scale-calibrated) vs scale_promote=1 (v6.5)
    protocols = [
        ("clean", 0.0, False),
        ("spike15", 0.15, False),
        ("base_spike", 0.15, True),
    ]
    method_specs = [
        ("sym_huber_v63", False, 0.25, 1, False, 17),
        ("online_asym_v65_sp1", True, 0.60, 1, False, 23),
        ("online_asym_v67_sp0", True, 0.60, 0, False, 23),
        ("random_1x_multi", False, 0.0, 0, True, 29),
    ]

    search_rows: List[Dict[str, Any]] = []
    bandit_stats: Dict[str, Dict[str, Any]] = {}
    bandit_winners: Dict[str, Dict[str, int]] = {}

    for proto, sp_prob, b_spike in protocols:
        for mname, online_asym, h_delta, sp_flag, is_rand, salt in method_specs:
            label = f"{mname}_{proto}"
            walls, uniqs, r2s = [], [], []
            sp_tot = 0
            cl_tot = 0
            last_cfg = dict(DEFAULT_CFG_V67)
            for s in seeds:
                if is_rand:
                    cfg_w, wms, uq, sp, cl, r2 = _run_random_v67(
                        k67, s, s + 100, mname, proto, sp_prob, b_spike, 24, 18_000, salt, search_rows
                    )
                else:
                    cfg_w, wms, uq, sp, cl, r2 = _run_bandit_v67(
                        k67, s, s + 100, mname, proto, online_asym, h_delta, sp_flag,
                        sp_prob, b_spike, 24, 18_000, salt, search_rows
                    )
                walls.append(wms)
                uniqs.append(uq)
                r2s.append(r2)
                sp_tot += sp
                cl_tot += cl
                last_cfg = cfg_w
            bandit_stats[label] = {
                "wall_ms_mean": round(statistics.mean(walls), 1),
                "uniq_cfgs_mean": round(statistics.mean(uniqs), 1),
                "spikes_total": sp_tot,
                "clips_total": cl_tot,
                "ref_r2_mean": round(statistics.mean(r2s), 1),
            }
            if proto == "base_spike":
                bandit_winners[label] = last_cfg

    # Holdout 2x2 ablation matrix (POSIX isolated first, then rotated-interleaved v6.7)
    v67_candidates: List[Tuple[str, str, Dict[str, int]]] = [
        ("v67_idx0_ppr1", "v67_index", {**DEFAULT_CFG_V67, "pg_slot_idx": 0, "pre_promote_rec": 1}),
        ("v67_idx1_ppr1", "v67_index", {**DEFAULT_CFG_V67, "pg_slot_idx": 1, "pre_promote_rec": 1}),
        ("v67_idx0_ppr0", "v67_index", {**DEFAULT_CFG_V67, "pg_slot_idx": 0, "pre_promote_rec": 0}),
        ("v67_idx1_ppr0", "v67_index", {**DEFAULT_CFG_V67, "pg_slot_idx": 1, "pre_promote_rec": 0}),
    ]
    for bname, bcfg in bandit_winners.items():
        v67_candidates.append((f"bandit_{bname}", "v67_index", {**DEFAULT_CFG_V67, **bcfg, "pg_slot_idx": 1}))

    all_candidate_names = ["posix_pipe_criu", "v66_fuse_base"] + [c[0] for c in v67_candidates]
    agg: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        reg_name: {cname: [] for cname in all_candidate_names}
        for _, reg_name in HOLDOUT_REGIMES
    }
    meas_rows: List[Dict[str, Any]] = []

    for reg_id, reg_name in HOLDOUT_REGIMES:
        for s in seeds:
            for rep in range(repeats):
                res = k67.run_index_bench("posix_pipe_criu", 2, holdout_n, reg_id, s, DEFAULT_CFG_V67)
                agg[reg_name]["posix_pipe_criu"].append(res)
                meas_rows.append({
                    "regime": reg_name, "candidate": "posix_pipe_criu", "seed": s, "repeat": rep,
                    "elapsed_us": round(res["elapsed_us"], 2), "exec_us": round(res["exec_us"], 2),
                    "ipc_us": round(res["ipc_us"], 2), "ckpt_us": round(res["ckpt_us"], 2),
                    "recover_us": round(res["recover_us"], 2),
                    "promo_slots_scanned": int(res["promo_slots_scanned"]),
                    "read_xor_64": f"0x{res['read_xor_64']:016x}",
                    "recovered_xor_64": f"0x{res['recovered_xor_64']:016x}",
                })
        k67.run_index_bench("v67_index", 2, holdout_n, reg_id, seeds[0], DEFAULT_CFG_V67)
        for s in seeds:
            for rep in range(repeats):
                order = list(v67_candidates)
                shift = rep % len(order)
                order = order[shift:] + order[:shift]
                for cname, mode, cfg in order:
                    res = k67.run_index_bench(mode, 2, holdout_n, reg_id, s, cfg)
                    agg[reg_name][cname].append(res)
                    meas_rows.append({
                        "regime": reg_name, "candidate": cname, "seed": s, "repeat": rep,
                        "elapsed_us": round(res["elapsed_us"], 2), "exec_us": round(res["exec_us"], 2),
                        "ipc_us": round(res["ipc_us"], 2), "ckpt_us": round(res["ckpt_us"], 2),
                        "recover_us": round(res["recover_us"], 2),
                        "promo_slots_scanned": int(res["promo_slots_scanned"]),
                        "read_xor_64": f"0x{res['read_xor_64']:016x}",
                        "recovered_xor_64": f"0x{res['recovered_xor_64']:016x}",
                    })

    k67.close()

    # Phase 2: Unmodified v6.6 baseline in isolated single active pool
    k66 = GnoV66NativeKernel()
    try:
        for r in (1, 2, 0):
            k66.run_fuse_bench("v66_fuse", 2, 18_432, r, 3001, DEFAULT_CFG_V66)
        for reg_id, reg_name in HOLDOUT_REGIMES:
            for s in seeds:
                for rep in range(repeats):
                    res = k66.run_fuse_bench("v66_fuse", 2, holdout_n, reg_id, s, DEFAULT_CFG_V66)
                    res_norm = dict(res)
                    res_norm["promo_slots_scanned"] = -1
                    agg[reg_name]["v66_fuse_base"].append(res_norm)
                    meas_rows.append({
                        "regime": reg_name, "candidate": "v66_fuse_base", "seed": s, "repeat": rep,
                        "elapsed_us": round(res["elapsed_us"], 2), "exec_us": round(res["exec_us"], 2),
                        "ipc_us": round(res["ipc_us"], 2), "ckpt_us": round(res["ckpt_us"], 2),
                        "recover_us": round(res["recover_us"], 2),
                        "promo_slots_scanned": -1,
                        "read_xor_64": f"0x{res['read_xor_64']:016x}",
                        "recovered_xor_64": f"0x{res['recovered_xor_64']:016x}",
                    })
    finally:
        k66.close()

    # Verify bit-exactness across all candidates on seed 3001 in every regime
    for _, reg_name in HOLDOUT_REGIMES:
        ref_r = agg[reg_name]["posix_pipe_criu"][0]
        for cname in all_candidate_names:
            c0 = agg[reg_name][cname][0]
            for kxor in ("read_xor_64", "ipc_xor_64", "recovered_xor_64"):
                assert c0[kxor] == ref_r[kxor], f"Bit mismatch {reg_name} {cname} {kxor}"

    summary_rows: List[Dict[str, Any]] = []
    for _, reg_name in HOLDOUT_REGIMES:
        for cname in all_candidate_names:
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
                "promo_slots_scanned_p50": int(_pct([float(r["promo_slots_scanned"]) for r in rs], 0.5)),
                "read_xor_64_s3001": f"0x{rs[0]['read_xor_64']:016x}",
                "recovered_xor_64_s3001": f"0x{rs[0]['recovered_xor_64']:016x}",
            })
    summary_csv = os.path.join(OUT_DIR, "summary-v67.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"=== GPU-Native OS v6.7 (GNO-INDEX) Summary (N={holdout_n}, E=8, n={len(seeds)*repeats}/cand, CUDA sha={cu_sha}) ===")
    for _, reg_name in HOLDOUT_REGIMES:
        p_posix = _pct([r["elapsed_us"] for r in agg[reg_name]["posix_pipe_criu"]], 0.5)
        p_v66 = _pct([r["elapsed_us"] for r in agg[reg_name]["v66_fuse_base"]], 0.5)
        print(f"\n--- {reg_name} ---")
        for cname in all_candidate_names:
            rs = agg[reg_name][cname]
            els = [r["elapsed_us"] for r in rs]
            p50 = _pct(els, 0.5)
            iqr = _pct(els, 0.75) - _pct(els, 0.25)
            ex = _pct([r["exec_us"] for r in rs], 0.5)
            ipc = _pct([r["ipc_us"] for r in rs], 0.5)
            ck = _pct([r["ckpt_us"] for r in rs], 0.5)
            rec = _pct([r["recover_us"] for r in rs], 0.5)
            ps = int(_pct([float(r["promo_slots_scanned"]) for r in rs], 0.5))
            print(
                f"  {cname:36s} P50={p50:8.2f}us (IQR={iqr:6.1f}) "
                f"vsPOSIX={p_posix/p50:5.2f}x vsV66={p_v66/p50:5.2f}x "
                f"exec={ex:7.1f} ipc={ipc:5.1f} ckpt={ck:5.1f} rec={rec:6.1f} promo_scan={ps:7d}"
            )

    print("\n--- 4-Seed Bandit Search Stats (432,000-op parity/seed, 4 seeds) ---")
    for m, st in bandit_stats.items():
        print(
            f"  {m:32s} wall={st['wall_ms_mean']:6.1f}ms uniq={st['uniq_cfgs_mean']:4.1f} "
            f"spikes={st['spikes_total']:2d} clips={st['clips_total']:2d} ref_r2={st['ref_r2_mean']:7.1f}us"
        )

    print(f"\nTotal experiment wall time: {time.perf_counter() - t_start:.2f}s")
    return {"cu_sha": cu_sha, "bandit_stats": bandit_stats}


if __name__ == "__main__":
    run_v67_experiment()
