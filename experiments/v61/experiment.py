"""GPU-Native OS v6.1 (`GNO-ADAPT-L1`) 6-Regime Interleaved Holdout Benchmark & Contrasting-Regime B=18 Auto-Tuning Experiment."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from experiments.v60.mm_nig_ts_v2 import HierarchicalNIGModel, _dot, _sq_dist
from experiments.v60.oracle_v60 import (
    REGIME_NAMES,
    eval_v60_python_oracle,
    generate_v60_trace,
)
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
    if not s:
        return 0.0
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    return s[lo] if lo == hi else s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _stats(vals: Sequence[float]) -> Dict[str, float]:
    return {
        "median": _percentile(vals, 0.50),
        "iqr": _percentile(vals, 0.75) - _percentile(vals, 0.25),
        "p95": _percentile(vals, 0.95),
        "p99": _percentile(vals, 0.99),
    }


@dataclass(frozen=True)
class V61Config:
    probe_mode: str
    load_factor_pct: int
    prefetch_k: int
    l2_gate_kb: int
    reuse_thresh_pct: int

    def to_c_dict(self) -> Dict[str, int]:
        pm = {"lin": 0, "quad": 1, "adapt": 2}[self.probe_mode]
        return {
            "probe_mode": pm,
            "load_factor_pct": self.load_factor_pct,
            "promote_thresh": 16,
            "prefetch_k": self.prefetch_k,
            "tx_tile": 128,
            "l2_gate_kb": self.l2_gate_kb,
            "reuse_thresh_pct": self.reuse_thresh_pct,
            "table_buckets": 0,
        }


def extract_v61_features(cfg: V61Config) -> List[float]:
    is_quad = 1.0 if cfg.probe_mode == "quad" else 0.0
    is_adapt = 1.0 if cfg.probe_mode == "adapt" else 0.0
    z_lf = (cfg.load_factor_pct - 70.0) / 20.0
    z_lf2 = z_lf * z_lf
    z_pk = math.log2(max(cfg.prefetch_k, 1)) / 3.0
    pk_on = 1.0 if cfg.prefetch_k > 1 else 0.0
    z_gate = (math.log2(max(cfg.l2_gate_kb, 1)) - 10.0) / 2.0
    z_reuse = (cfg.reuse_thresh_pct - 65.0) / 35.0
    pk_x_reuse = pk_on * z_reuse
    return [1.0, is_quad, is_adapt, z_lf, z_lf2, z_pk, pk_on, z_gate, z_reuse, pk_x_reuse]


def build_v61_search_space() -> List[V61Config]:
    out: List[V61Config] = []
    for pm in ("lin", "quad", "adapt"):
        for lf in (55, 65, 70, 80):
            for pk in (1, 4, 8):
                gates = (1024,) if pk == 1 else (512, 1024, 2048)
                reuses = (65,) if pk == 1 else (0, 50, 65, 80)
                for g in gates:
                    for rt in reuses:
                        out.append(V61Config(pm, lf, pk, g, rt))
    return out


def _maximin_v61(cands: Sequence[V61Config], n_pick: int, rng: random.Random) -> List[int]:
    coords = [extract_v61_features(c)[1:] for c in cands]
    sel = [rng.randrange(len(cands))]
    while len(sel) < n_pick:
        best_i = max(
            (i for i in range(len(cands)) if i not in sel),
            key=lambda i: min(_sq_dist(coords[i], coords[s]) for s in sel),
        )
        sel.append(best_i)
    return sel


def _run_v61_search(
    method: str,
    k61: GnoV61NativeKernel,
    cands: Sequence[V61Config],
    train_traces: Dict[int, Tuple[bytes, int, int]],
    budget: int,
    seed: int,
) -> V61Config:
    rng = random.Random(seed)
    r_keys = sorted(train_traces.keys())
    R = len(r_keys)

    if method == "v61_mm_nig_ts_v2":
        phis = [extract_v61_features(c) for c in cands]
        model = HierarchicalNIGModel(num_regimes=R, d=10)
        obs: Dict[Tuple[int, int], float] = {}
        rcnt = [0] * R
        best_z = [math.inf] * R
        warm = _maximin_v61(cands, 4, rng)
        queue: List[Tuple[int, int]] = []
        for idx_k, ci in enumerate(warm):
            if idx_k < 2:
                for rr in range(R):
                    queue.append((ci, rr))
            else:
                queue.append((ci, idx_k % R))

        for step in range(budget):
            if queue:
                ci, rr = queue.pop(0)
            else:
                frac = (step - 6) / max(budget - 6, 1)
                tau = 0.25 + 0.30 * (1.0 + math.cos(math.pi * frac))
                betas = model.sample_regime_betas(rng, temperature=tau)
                sz = [[_dot(phi, betas[r]) for r in range(R)] for phi in phis]
                zs = [min(best_z[r], min(row[r] for row in sz)) - 0.01 for r in range(R)]
                elig = [i for i in range(len(cands)) if any((i, r) not in obs for r in range(R))]
                ci = min(elig, key=lambda i: max(sz[i][r] - zs[r] for r in range(R)) + 0.05 * sum(sz[i][r] - zs[r] for r in range(R)))
                unobs = [r for r in range(R) if (ci, r) not in obs]
                mc = min(rcnt)
                lag = [r for r in unobs if rcnt[r] == mc]
                pool = lag if (max(rcnt) - mc >= 1 and lag) else unobs
                rr = max(pool, key=lambda r: (sz[ci][r] - zs[r]) + model.predict(phis[ci], r)[1])

            packed, n_ops, est_u = train_traces[r_keys[rr]]
            res = k61.run_trace(packed, n_ops, est_u, config=cands[ci].to_c_dict())
            z = math.log(max(res["elapsed_us"], 1e-6))
            model.update(phis[ci], rr, z)
            obs[(ci, rr)] = z
            rcnt[rr] += 1
            if z < best_z[rr]:
                best_z[rr] = z

        ms = [[model.predict(phi, r) for r in range(R)] for phi in phis]
        zs = [min(best_z[r], min(row[r][0] for row in ms)) - 0.01 for r in range(R)]
        best_i = min(
            range(len(cands)),
            key=lambda i: max((ms[i][r][0] + 0.25 * ms[i][r][1]) - zs[r] for r in range(R))
            + 0.05 * sum((ms[i][r][0] + 0.25 * ms[i][r][1]) - zs[r] for r in range(R)),
        )
        return cands[best_i]

    n_cfgs = budget // R
    chosen = _maximin_v61(cands, n_cfgs, rng) if method == "lhs_multi" else rng.sample(range(len(cands)), n_cfgs)
    ob: Dict[int, Dict[int, float]] = {}
    for ci in chosen:
        ob[ci] = {}
        for rr in range(R):
            packed, n_ops, est_u = train_traces[r_keys[rr]]
            res = k61.run_trace(packed, n_ops, est_u, config=cands[ci].to_c_dict())
            ob[ci][rr] = math.log(max(res["elapsed_us"], 1e-6))
    zs = [min(ob[c][r] for c in chosen) for r in range(R)]
    best_i = min(chosen, key=lambda c: max(ob[c][r] - zs[r] for r in range(R)) + 0.05 * sum(ob[c][r] - zs[r] for r in range(R)))
    return cands[best_i]


def run_v61_experiment(
    out_dir: str | None = None,
    n_ops_holdout: int = 184_320,
    n_trials: int = 15,
    n_ops_train: int = 32_768,
    search_seeds: Sequence[int] = (42, 43, 44, 45, 46),
) -> Dict[str, Any]:
    out_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    k60 = GnoV60NativeKernel()
    k61 = GnoV61NativeKernel()

    holdout_traces: Dict[str, Tuple[bytes, int, int, Dict[str, int]]] = {}
    for r_id, r_name in enumerate(REGIME_NAMES):
        ops_list, packed, est_u = generate_v60_trace(r_id, n_ops=n_ops_holdout, seed=9001, ood=True)
        oracle = eval_v60_python_oracle(ops_list)
        holdout_traces[r_name] = (packed, n_ops_holdout, est_u, oracle)

    variants = [
        ("posix_pipe_criu", "v60", "posix_pipe_criu", {"load_factor_pct": 70}),
        ("v60_k8_gated", "v60", "gno_v60_pipe", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 8, "l2_gate_kb": 2048}),
        ("v61_adapt_l1", "v61", "gno_v61_adapt_l1", {"probe_mode": 2, "load_factor_pct": 70, "promote_thresh": 16, "prefetch_k": 8, "l2_gate_kb": 1024, "reuse_thresh_pct": 65}),
    ]

    raw_rows: List[Dict[str, Any]] = []
    oracle_mismatches = 0
    total_checks = 0
    summary_regimes: Dict[str, Dict[str, Any]] = {}

    for r_name in REGIME_NAMES:
        packed, n_ops, est_u, oracle = holdout_traces[r_name]
        times: Dict[str, List[float]] = {v[0]: [] for v in variants}
        ckpts: Dict[str, List[float]] = {v[0]: [] for v in variants}
        recs: Dict[str, List[float]] = {v[0]: [] for v in variants}
        meta: Dict[str, Dict[str, Any]] = {}

        for _ in range(2):
            for v_name, eng, mode, cfg in variants:
                if eng == "v60":
                    k60.run_trace(packed, n_ops, est_u, mode=mode, config=cfg)
                else:
                    k61.run_trace(packed, n_ops, est_u, config=cfg)

        for trial in range(n_trials):
            shift = trial % len(variants)
            order = variants[shift:] + variants[:shift]
            for v_name, eng, mode, cfg in order:
                res = (
                    k60.run_trace(packed, n_ops, est_u, mode=mode, config=cfg)
                    if eng == "v60"
                    else k61.run_trace(packed, n_ops, est_u, config=cfg)
                )
                total_checks += 1
                match = (
                    res["kv_hash"] == oracle["kv_hash"]
                    and res["ipc_hash"] == oracle["ipc_hash"]
                    and res["out_hash"] == oracle["out_hash"]
                    and res["final_hash"] == oracle["final_hash"]
                )
                if not match:
                    oracle_mismatches += 1
                times[v_name].append(res["elapsed_us"])
                ckpts[v_name].append(res["ckpt_us"])
                recs[v_name].append(res["recover_us"])
                meta[v_name] = {
                    "prefetch_k_used": res["prefetch_k_used"],
                    "sampled_unique_pct": res.get("sampled_unique_pct", -1),
                    "slot0_fast_hits": res.get("slot0_fast_hits", 0),
                    "dirty_slots_flushed": res["dirty_slots_flushed"],
                }
                raw_rows.append({
                    "regime": r_name,
                    "variant": v_name,
                    "trial": trial,
                    "elapsed_us": round(res["elapsed_us"], 3),
                    "ns_per_op": round(res["ns_per_op"], 3),
                    "ckpt_us": round(res["ckpt_us"], 3),
                    "recover_us": round(res["recover_us"], 3),
                    "prefetch_k_used": res["prefetch_k_used"],
                    "sampled_unique_pct": res.get("sampled_unique_pct", -1),
                    "oracle_match": int(match),
                })

        posix_med = _stats(times["posix_pipe_criu"])["median"]
        v60_med = _stats(times["v60_k8_gated"])["median"]
        r_sum: Dict[str, Any] = {}
        for v_name, _, _, _ in variants:
            st = _stats(times[v_name])
            r_sum[v_name] = {
                "median_us": round(st["median"], 2),
                "iqr_us": round(st["iqr"], 2),
                "p95_us": round(st["p95"], 2),
                "ns_per_op": round((st["median"] * 1000.0) / n_ops, 2),
                "speedup_vs_posix": round(posix_med / max(st["median"], 1e-6), 2),
                "speedup_vs_v60": round(v60_med / max(st["median"], 1e-6), 2),
                "ckpt_median_us": round(_stats(ckpts[v_name])["median"], 2),
                "recover_median_us": round(_stats(recs[v_name])["median"], 2),
                **meta[v_name],
            }
        summary_regimes[r_name] = r_sum

    train_traces: Dict[int, Tuple[bytes, int, int]] = {}
    for r_id in (1, 3):
        _, packed, est_u = generate_v60_trace(r_id, n_ops=n_ops_train, seed=1001, ood=False)
        train_traces[r_id] = (packed, n_ops_train, est_u)

    cands = build_v61_search_space()
    methods = ("v61_mm_nig_ts_v2", "random_1x_multi", "lhs_multi")
    eval_rows: Dict[str, List[Dict[str, Any]]] = {m: [] for m in methods}
    eval_regimes = ("massive_sparse", "hot_overwrite", "mixed_skew", "read_heavy_kv")

    for seed in search_seeds:
        for m in methods:
            best_cfg = _run_v61_search(m, k61, cands, train_traces, budget=18, seed=seed)
            cdict = best_cfg.to_c_dict()
            sc: Dict[str, Any] = {
                "cfg": f"{best_cfg.probe_mode}/lf{best_cfg.load_factor_pct}/k{best_cfg.prefetch_k}/g{best_cfg.l2_gate_kb}/r{best_cfg.reuse_thresh_pct}"
            }
            for rn in eval_regimes:
                packed, n_ops, est_u, _ = holdout_traces[rn]
                sc[rn] = statistics.median(
                    k61.run_trace(packed, n_ops, est_u, config=cdict)["elapsed_us"]
                    for _ in range(3)
                )
            eval_rows[m].append(sc)

    ref_min = {rn: min(row[rn] for m in methods for row in eval_rows[m]) for rn in eval_regimes}
    search_summary: Dict[str, Any] = {}
    for m in methods:
        rows = eval_rows[m]
        tr_mm = [max(r[rn] / ref_min[rn] for rn in ("hot_overwrite", "read_heavy_kv")) for r in rows]
        ood_mm = [max(r[rn] / ref_min[rn] for rn in ("massive_sparse", "mixed_skew")) for r in rows]
        search_summary[m] = {
            "train_minimax_ratio_med": round(statistics.median(tr_mm), 4),
            "ood_minimax_ratio_med": round(statistics.median(ood_mm), 4),
            "massive_sparse_med_us": round(statistics.median(r["massive_sparse"] for r in rows), 2),
            "mixed_skew_med_us": round(statistics.median(r["mixed_skew"] for r in rows), 2),
            "configs_picked": [r["cfg"] for r in rows],
        }

    meas_csv = os.path.join(out_dir, "measurements-v61.csv")
    with open(meas_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    summary = {
        "version": "v6.1-GNO-ADAPT-L1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "execution_domain": "cpu_emulated_x86_64",
        "physical_gpu_ready": False,
        "hardware": {"platform": platform.platform(), "compiler": gcc_ver},
        "verification": {"oracle_checks": total_checks, "oracle_mismatches": oracle_mismatches},
        "regimes": summary_regimes,
        "search_comparison_b18": search_summary,
        "artifacts_sha256": {
            "measurements-v61.csv": _sha256_file(meas_csv)[:12],
            "v61_kernel.c": _sha256_file(os.path.join(out_dir, "v61_kernel.c"))[:12],
        },
    }
    with open(os.path.join(out_dir, "summary-v61.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(run_v61_experiment(), indent=2))
