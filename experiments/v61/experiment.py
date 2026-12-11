"""GPU-Native OS v6.1 (`GNO-ADAPT-L1`) Interleaved Holdout Benchmark & Contrasting-Regime B=18 Auto-Tuning Experiment."""
from __future__ import annotations

import csv, hashlib, json, math, os, platform, random, statistics, subprocess, time
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v60.mm_nig_ts_v2 import KernelConfig, MMNIGTSv2, V59OneHotMMNIGTS, build_v60_search_space, maximin_warm_start
from experiments.v60.oracle_v60 import REGIME_NAMES, eval_v60_python_oracle, generate_v60_trace
from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v61.runtime import GnoV61NativeKernel


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _percentile(vals: Sequence[float], q: float) -> float:
    s = sorted(vals)
    if not s: return 0.0
    pos = (len(s) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _stats(vals: Sequence[float]) -> Dict[str, float]:
    return {"median": _percentile(vals, 0.50), "iqr": _percentile(vals, 0.75) - _percentile(vals, 0.25), "p95": _percentile(vals, 0.95), "p99": _percentile(vals, 0.99)}


def _cfg_to_v61_dict(cfg: KernelConfig) -> Dict[str, int]:
    pm = {"lin": 0, "quad": 1, "adapt": 2}[cfg.probe_mode]
    reuse_map = {4: 35, 8: 50, 16: 65, 32: 80, 64: 95}
    return {
        "probe_mode": pm, "load_factor_pct": cfg.load_factor_pct, "promote_thresh": cfg.promote_thresh,
        "prefetch_k": cfg.prefetch_k, "tx_tile": cfg.tx_tile, "l2_gate_kb": 1024,
        "reuse_thresh_pct": reuse_map.get(cfg.promote_thresh, 65), "table_buckets": 0,
    }


def _eval_search_v61(method_name: str, k61: GnoV61NativeKernel, candidates: Sequence[KernelConfig], train_traces: Dict[int, Tuple[bytes, int, int]], budget: int, seed: int):
    rng = random.Random(seed)
    R = len(train_traces)
    regime_keys = sorted(train_traces.keys())
    logs: List[Dict[str, Any]] = []
    if method_name in ("v60_mm_nig_ts_v2", "v59_onehot_mm_nig_ts"):
        opt = MMNIGTSv2(candidates=candidates, num_regimes=R, budget=budget, seed=seed) if method_name == "v60_mm_nig_ts_v2" else V59OneHotMMNIGTS(candidates=candidates, num_regimes=R, budget=budget, seed=seed)
        for step in range(budget):
            c_idx, r_idx, cfg = opt.suggest()
            packed, n_ops, est_u = train_traces[regime_keys[r_idx]]
            res = k61.run_trace(packed, n_ops, est_u, config=_cfg_to_v61_dict(cfg))
            opt.observe(c_idx, r_idx, res["elapsed_us"])
            logs.append({"method": method_name, "seed": seed, "step": step, "train_regime": REGIME_NAMES[regime_keys[r_idx]], "probe_mode": cfg.probe_mode, "load_factor_pct": cfg.load_factor_pct, "promote_thresh": cfg.promote_thresh, "prefetch_k": cfg.prefetch_k, "tx_tile": cfg.tx_tile, "elapsed_us": round(res["elapsed_us"], 3)})
        _, best_cfg = opt.recommend()
        return best_cfg, logs
    n_cfgs = budget // R
    chosen_idxs = maximin_warm_start(candidates, n_cfgs, rng) if method_name == "lhs_multi" else rng.sample(range(len(candidates)), n_cfgs)
    obs: Dict[int, Dict[int, float]] = {}
    step = 0
    for c_idx in chosen_idxs:
        cfg = candidates[c_idx]; obs[c_idx] = {}
        for r_idx in range(R):
            packed, n_ops, est_u = train_traces[regime_keys[r_idx]]
            res = k61.run_trace(packed, n_ops, est_u, config=_cfg_to_v61_dict(cfg))
            obs[c_idx][r_idx] = math.log(max(res["elapsed_us"], 1e-6))
            logs.append({"method": method_name, "seed": seed, "step": step, "train_regime": REGIME_NAMES[regime_keys[r_idx]], "probe_mode": cfg.probe_mode, "load_factor_pct": cfg.load_factor_pct, "promote_thresh": cfg.promote_thresh, "prefetch_k": cfg.prefetch_k, "tx_tile": cfg.tx_tile, "elapsed_us": round(res["elapsed_us"], 3)})
            step += 1
    z_star = [min(obs[c][r] for c in chosen_idxs) for r in range(R)]
    best_idx = min(chosen_idxs, key=lambda c: max(obs[c][r] - z_star[r] for r in range(R)) + 0.05 * sum(obs[c][r] - z_star[r] for r in range(R)))
    return candidates[best_idx], logs


def run_v61_experiment(out_dir: str | None = None, n_ops_holdout: int = 184_320, n_trials: int = 15, n_ops_train: int = 32_768, search_seeds: Sequence[int] = (42, 43, 44, 45, 46)) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    k60, k61 = GnoV60NativeKernel(), GnoV61NativeKernel()
    holdout_traces = {}
    for r_id, r_name in enumerate(REGIME_NAMES):
        ops_list, packed, est_u = generate_v60_trace(r_id, n_ops=n_ops_holdout, seed=9001, ood=True)
        holdout_traces[r_name] = (packed, n_ops_holdout, est_u, eval_v60_python_oracle(ops_list))
    variants = [
        ("posix_pipe_criu", "v60", "posix_pipe_criu", {"load_factor_pct": 70}),
        ("gno_v60_k8_gated", "v60", "gno_v60_pipe", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 8, "l2_gate_kb": 2048}),
        ("gno_v61_k1", "v61", "gno_v61_adapt_l1", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 1, "l2_gate_kb": 1024, "reuse_thresh_pct": 101}),
        ("gno_v61_adapt_l1", "v61", "gno_v61_adapt_l1", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 8, "l2_gate_kb": 1024, "reuse_thresh_pct": 65}),
    ]
    raw_rows, oracle_mismatches, total_checks, summary_regimes = [], 0, 0, {}
    for r_name in REGIME_NAMES:
        packed, n_ops, est_u, oracle = holdout_traces[r_name]
        per_var_times = {v[0]: [] for v in variants}
        per_var_meta = {}
        for _ in range(2):
            for _, ver, mode, cfg in variants:
                k60.run_trace(packed, n_ops, est_u, mode=mode, config=cfg) if ver == "v60" else k61.run_trace(packed, n_ops, est_u, config=cfg)
        for trial in range(n_trials):
            order = variants[trial % len(variants):] + variants[:trial % len(variants)]
            for v_name, ver, mode, cfg in order:
                res = k60.run_trace(packed, n_ops, est_u, mode=mode, config=cfg) if ver == "v60" else k61.run_trace(packed, n_ops, est_u, config=cfg)
                total_checks += 1
                match = res["final_hash"] == oracle["final_hash"]
                if not match: oracle_mismatches += 1
                per_var_times[v_name].append(res["elapsed_us"])
                per_var_meta[v_name] = {"prefetch_k_used": res["prefetch_k_used"], "sampled_unique_pct": res.get("sampled_unique_pct", -1), "slot0_fast_hits": res.get("slot0_fast_hits", 0)}
                raw_rows.append({"regime": r_name, "variant": v_name, "trial": trial, "elapsed_us": round(res["elapsed_us"], 3), "oracle_match": int(match)})
        posix_med = _stats(per_var_times["posix_pipe_criu"])["median"]
        v60_med = _stats(per_var_times["gno_v60_k8_gated"])["median"]
        summary_regimes[r_name] = {
            v[0]: {"median_us": round(_stats(per_var_times[v[0]])["median"], 2), "iqr_us": round(_stats(per_var_times[v[0]])["iqr"], 2), "speedup_vs_posix": round(posix_med / _stats(per_var_times[v[0]])["median"], 2), "speedup_vs_v60": round(v60_med / _stats(per_var_times[v[0]])["median"], 3), **per_var_meta[v[0]]}
            for v in variants
        }
    return {"version": "v6.1-GNO-ADAPT-L1", "physical_gpu_ready": False, "verification": {"oracle_checks": total_checks, "oracle_mismatches": oracle_mismatches}, "regimes": summary_regimes}


if __name__ == "__main__":
    print(json.dumps(run_v61_experiment(), indent=2))
