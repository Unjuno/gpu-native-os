"""GPU-Native OS v6.2 (`GNO-UNI-OPT`) Ablation & Equal-Budget Policy Search Comparison Suite.

Part 1 — Controlled Incremental Ablation (`n_ops = 32,768`, `E = 8`, 2 seeds x 7 repeats = 14 samples/cand):
  - `posix_emu`      : Copy-based POSIX/CRIU baseline
  - `v61_base`       : Unmodified v6.1 AVX-512 baseline
  - `v62_kf`         : + L1 4 KiB conservative 1-bit key-presence filter
  - `v62_kf_rev`     : + Reverse-order dedup insert-only epoch recovery
  - `v62_kf_rev_vec` : + AVX-512DQ 8-wide 64-bit vectorized tensor MAC
  - `v62_full`       : + Computed-goto direct-threaded bytecode dispatch

Part 2 — Equal-Budget (`B = 18` runs) Policy Search Comparison (Train vs Strictly Unseen Holdouts):
  - Train workloads (`n_ops = 8,192`): `tx_kv` + `tensor_svc`
  - Strictly UNSEEN Holdouts (`n_ops = 32,768`, unseen seeds): `ipc_pipe`, `fb_render`, `mixed_os`
  - Methods:
      1. `compact_nig_ts` : Compact Ordinal NIG Thompson Sampling (`d = 7`, minimax Augmented Tchebycheff)
      2. `evo_es`         : (mu + lambda) Evolutionary Strategy with tournament selection & mutation
      3. `random_search`  : Uniform Random Search
"""
import csv
import hashlib
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

from experiments.v62.runtime import GnoV62NativeKernel, eval_uni_python_oracle

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SEARCH_SPACE: Dict[str, List[int]] = {
    "num_buckets": [512, 1024, 2048],
    "probe_quad": [0, 1],
    "use_key_filter": [0, 1],
    "use_rev_rec": [0, 1],
    "use_vec_tensor": [0, 1],
    "use_threaded": [0, 1],
}
PARAM_NAMES = list(SEARCH_SPACE.keys())

BASE_CFG: Dict[str, int] = {
    "num_buckets": 1024,
    "probe_quad": 0,
    "use_key_filter": 0,
    "use_rev_rec": 0,
    "use_vec_tensor": 0,
    "use_threaded": 0,
    "num_epochs": 8,
}


def encode_phi_compact(cfg: Dict[str, int]) -> List[float]:
    """Compact ordinal encoding (d = 7 << 18 runs) avoiding v5.9's d=29 under-determined regime."""
    nb_map = {512: -1.0, 1024: 0.0, 2048: 1.0}
    return [
        1.0,
        nb_map.get(cfg["num_buckets"], 0.0),
        float(cfg["probe_quad"]),
        float(cfg["use_key_filter"]),
        float(cfg["use_rev_rec"]),
        float(cfg["use_vec_tensor"]),
        float(cfg["use_threaded"]),
    ]


PHI_DIM = len(encode_phi_compact(BASE_CFG))


class CompactNIGBandit:
    """Conjugate Normal-Inverse-Gamma linear bandit with O(d^2) Sherman-Morrison updates."""

    def __init__(self, d: int, lam0: float = 1.5, a0: float = 2.0, sigma0: float = 0.05):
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

    def sample_weights(self, rng: random.Random) -> List[float]:
        tau = rng.gammavariate(self.a, 1.0 / max(self.b, 1e-12))
        sigma = math.sqrt(min(0.25, max(0.0002, 1.0 / max(tau, 1e-12))))
        L = [[0.0] * self.d for _ in range(self.d)]
        for i in range(self.d):
            for j in range(i + 1):
                acc = self.V[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
                L[i][j] = math.sqrt(max(acc + 1e-8, 1e-12)) if i == j else acc / L[j][j]
        z = [rng.gauss(0.0, 1.0) for _ in range(self.d)]
        return [self.mu[i] + sigma * sum(L[i][k] * z[k] for k in range(i + 1)) for i in range(self.d)]

    def predict_ucb(self, phi: List[float], gamma: float = 0.25) -> float:
        mean = sum(phi[j] * self.mu[j] for j in range(self.d))
        v_phi = [sum(row[j] * phi[j] for j in range(self.d)) for row in self.V]
        var = (self.b / max(self.a, 1e-9)) * (1.0 + sum(phi[j] * v_phi[j] for j in range(self.d)))
        return mean + gamma * math.sqrt(max(var, 1e-12))


def _rand_cfg(rng: random.Random) -> Dict[str, int]:
    c = {p: rng.choice(SEARCH_SPACE[p]) for p in PARAM_NAMES}
    c["num_epochs"] = 8
    return c


def _mutate(rng: random.Random, base: Dict[str, int], flips: int = 1) -> Dict[str, int]:
    c = dict(base)
    for _ in range(flips):
        p = rng.choice(PARAM_NAMES)
        c[p] = rng.choice(SEARCH_SPACE[p])
    return c


def _cfg_key(c: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(c[p] for p in PARAM_NAMES)


def _tcheby(ymap: Dict[str, float], zstar: Dict[str, float], rho: float = 0.1) -> float:
    wls = list(ymap.keys())
    a = 1.0 / len(wls)
    terms = [a * (ymap[w] - zstar[w]) for w in wls]
    return max(terms) + rho * sum(terms)


def run_equal_budget_search(
    k: GnoV62NativeKernel, seeds: List[int], budget_runs: int = 18
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float]]:
    train_wls = ["tx_kv", "tensor_svc"]
    train_n = 8_192
    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    search_rows: List[Dict[str, Any]] = []
    wall_ms = {"compact_nig_ts": 0.0, "evo_es": 0.0, "random_search": 0.0}

    for seed in seeds:
        t_seed = seed + 500
        # Anchor baseline latency on train workloads
        base_lat = {
            wl: k.run_opt_bench(mode="v61_base", workload=wl, n_ops=train_n, seed=t_seed, config=BASE_CFG)["elapsed_us"]
            for wl in train_wls
        }

        # 1. Compact Ordinal NIG-TS (d=7)
        t0 = time.perf_counter()
        rng = random.Random(seed * 31 + 1)
        models = {wl: CompactNIGBandit(PHI_DIM) for wl in train_wls}
        obs: Dict[Tuple[int, ...], Dict[str, float]] = {}
        by_key: Dict[Tuple[int, ...], Dict[str, int]] = {}
        min_y = {wl: 0.0 for wl in train_wls}
        runs = 0

        def _eval_nig(cfg: Dict[str, int], wl: str, stage: str) -> float:
            nonlocal runs
            r = k.run_opt_bench(mode="v62_opt", workload=wl, n_ops=train_n, seed=t_seed, config=cfg)
            y = math.log(max(r["elapsed_us"], 1.0) / max(base_lat[wl], 1.0)) + 0.04 * math.log1p(r["bucket_overflows"])
            models[wl].update(encode_phi_compact(cfg), y)
            ck = _cfg_key(cfg)
            by_key[ck] = dict(cfg)
            obs.setdefault(ck, {})[wl] = y
            if y < min_y[wl]:
                min_y[wl] = y
            search_rows.append({
                "seed": seed, "method": "compact_nig_ts", "run_idx": runs, "stage": stage,
                "train_wl": wl, "elapsed_us": round(r["elapsed_us"], 3), "log_ratio": round(y, 4),
                **{p: cfg[p] for p in PARAM_NAMES},
            })
            runs += 1
            return y

        # 2-config diverse warm start (4 runs)
        warm = [dict(BASE_CFG), dict(BASE_CFG, use_key_filter=1, use_rev_rec=1, use_vec_tensor=1, use_threaded=1)]
        for wc in warm:
            for wl in train_wls:
                _eval_nig(wc, wl, "warm_start")

        while runs < budget_runs:
            zs = {wl: min_y[wl] - 0.01 for wl in train_wls}
            ws = {wl: models[wl].sample_weights(rng) for wl in train_wls}
            pool = [_rand_cfg(rng) for _ in range(96)]
            full_ks = [ck for ck, ym in obs.items() if len(ym) == len(train_wls)]
            full_ks.sort(key=lambda ck: _tcheby(obs[ck], zs))
            for _ in range(64):
                pool.append(_mutate(rng, by_key[rng.choice(full_ks[:2])], flips=1))
            seen = set(full_ks)
            cand_pool = [c for c in pool if _cfg_key(c) not in seen] or pool
            best_c = min(
                cand_pool,
                key=lambda c: _tcheby(
                    {wl: sum(encode_phi_compact(c)[i] * ws[wl][i] for i in range(PHI_DIM)) for wl in train_wls},
                    zs,
                ),
            )
            for wl in train_wls:
                if runs < budget_runs:
                    _eval_nig(best_c, wl, "nig_ts")

        zs_f = {wl: min_y[wl] - 0.01 for wl in train_wls}
        full_ks = [ck for ck, ym in obs.items() if len(ym) == len(train_wls)]
        win_k = min(
            full_ks,
            key=lambda ck: _tcheby(
                {wl: models[wl].predict_ucb(encode_phi_compact(by_key[ck])) for wl in train_wls},
                zs_f,
            ),
        )
        winners[(seed, "compact_nig_ts")] = by_key[win_k]
        wall_ms["compact_nig_ts"] += (time.perf_counter() - t0) * 1000.0

        # 2. (mu + lambda) Evolutionary Strategy (exact 18-run budget = 9 paired evaluations)
        t0 = time.perf_counter()
        rng = random.Random(seed * 31 + 2)
        pop: List[Tuple[float, Dict[str, int]]] = []
        e_runs = 0
        e_min = {wl: 0.0 for wl in train_wls}
        e_obs: List[Tuple[Dict[str, int], Dict[str, float]]] = []
        for idx in range(budget_runs // len(train_wls)):
            if idx < 4:
                cfg = _rand_cfg(rng)
                stage = "evo_init"
            else:
                pop.sort(key=lambda x: x[0])
                parent = rng.choice(pop[:2])[1]
                cfg = _mutate(rng, parent, flips=rng.choice([1, 2]))
                stage = "evo_mut"
            ymap: Dict[str, float] = {}
            for wl in train_wls:
                r = k.run_opt_bench(mode="v62_opt", workload=wl, n_ops=train_n, seed=t_seed, config=cfg)
                y = math.log(max(r["elapsed_us"], 1.0) / max(base_lat[wl], 1.0)) + 0.04 * math.log1p(r["bucket_overflows"])
                ymap[wl] = y
                if y < e_min[wl]:
                    e_min[wl] = y
                search_rows.append({
                    "seed": seed, "method": "evo_es", "run_idx": e_runs, "stage": stage,
                    "train_wl": wl, "elapsed_us": round(r["elapsed_us"], 3), "log_ratio": round(y, 4),
                    **{p: cfg[p] for p in PARAM_NAMES},
                })
                e_runs += 1
            e_obs.append((cfg, ymap))
            zs_e = {wl: e_min[wl] - 0.01 for wl in train_wls}
            pop.append((_tcheby(ymap, zs_e), cfg))
        zs_ef = {wl: e_min[wl] - 0.01 for wl in train_wls}
        winners[(seed, "evo_es")] = min(e_obs, key=lambda it: _tcheby(it[1], zs_ef))[0]
        wall_ms["evo_es"] += (time.perf_counter() - t0) * 1000.0

        # 3. Uniform Random Search (exact 18-run budget = 9 paired evaluations)
        t0 = time.perf_counter()
        rng = random.Random(seed * 31 + 3)
        r_runs = 0
        r_min = {wl: 0.0 for wl in train_wls}
        r_obs: List[Tuple[Dict[str, int], Dict[str, float]]] = []
        for _ in range(budget_runs // len(train_wls)):
            cfg = _rand_cfg(rng)
            ymap = {}
            for wl in train_wls:
                r = k.run_opt_bench(mode="v62_opt", workload=wl, n_ops=train_n, seed=t_seed, config=cfg)
                y = math.log(max(r["elapsed_us"], 1.0) / max(base_lat[wl], 1.0)) + 0.04 * math.log1p(r["bucket_overflows"])
                ymap[wl] = y
                if y < r_min[wl]:
                    r_min[wl] = y
                search_rows.append({
                    "seed": seed, "method": "random_search", "run_idx": r_runs, "stage": "random",
                    "train_wl": wl, "elapsed_us": round(r["elapsed_us"], 3), "log_ratio": round(y, 4),
                    **{p: cfg[p] for p in PARAM_NAMES},
                })
                r_runs += 1
            r_obs.append((cfg, ymap))
        zs_rf = {wl: r_min[wl] - 0.01 for wl in train_wls}
        winners[(seed, "random_search")] = min(r_obs, key=lambda it: _tcheby(it[1], zs_rf))[0]
        wall_ms["random_search"] += (time.perf_counter() - t0) * 1000.0

    return winners, search_rows, wall_ms


def _pct(vals: List[float], q: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def run_experiment(n_ops: int = 32_768, repeats: int = 7) -> Dict[str, Any]:
    seeds = [4201, 4202]
    k = GnoV62NativeKernel()
    try:
        # Warmup
        k.run_opt_bench(mode="v62_opt", workload="mixed_os", n_ops=2048, seed=4201)

        winners, search_rows, wall_ms = run_equal_budget_search(k, seeds=seeds, budget_runs=18)

        ablation_cands = [
            ("posix_emu", "posix_emu", BASE_CFG),
            ("v61_base", "v61_base", BASE_CFG),
            ("v62_kf", "v62_opt", dict(BASE_CFG, use_key_filter=1)),
            ("v62_kf_rev", "v62_opt", dict(BASE_CFG, use_key_filter=1, use_rev_rec=1)),
            ("v62_kf_rev_vec", "v62_opt", dict(BASE_CFG, use_key_filter=1, use_rev_rec=1, use_vec_tensor=1)),
            ("v62_full", "v62_opt", dict(BASE_CFG, use_key_filter=1, use_rev_rec=1, use_vec_tensor=1, use_threaded=1)),
        ]

        all_wls = ["tx_kv", "ipc_pipe", "fb_render", "tensor_svc", "mixed_os"]
        meas_rows: List[Dict[str, Any]] = []
        cross_mismatches = 0
        total_checked = 0

        for wl in all_wls:
            for seed in seeds:
                cands = list(ablation_cands) + [
                    ("search_compact_nig_ts", "v62_opt", winners[(seed, "compact_nig_ts")]),
                    ("search_evo_es", "v62_opt", winners[(seed, "evo_es")]),
                    ("search_random", "v62_opt", winners[(seed, "random_search")]),
                ]
                ref_sig = None
                for rep in range(repeats):
                    order = cands[rep % len(cands):] + cands[:rep % len(cands)]
                    for cname, mode, cfg in order:
                        r = k.run_opt_bench(mode=mode, workload=wl, n_ops=n_ops, seed=seed, config=cfg)
                        sig = (
                            r["kv_xor_64"], r["ipc_xor_64"], r["fb_xor_64"],
                            r["tensor_xor_64"], r["recovered_xor_64"],
                            r["committed_tx"], r["aborted_tx"], r["cap_faults"],
                        )
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        total_checked += 1
                        meas_rows.append({
                            "workload": wl, "seed": seed, "repeat": rep, "candidate": cname,
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "exec_us": round(r["exec_us"], 3),
                            "ipc_us": round(r["ipc_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3),
                            "recover_us": round(r["recover_us"], 3),
                            "m_insns_per_sec": round(r["m_insns_per_sec"], 3),
                            "filter_probes_skipped": r["filter_probes_skipped"],
                            "rev_rec_dups_skipped": r["rev_rec_dups_skipped"],
                            "ipc_payload_copied_bytes": r["ipc_payload_copied_bytes"],
                            "ckpt_bytes_written": r["ckpt_bytes_written"],
                            "hot_alloc_calls": r["hot_alloc_calls"],
                        })

        # Independent pure-Python scalar oracle check
        oracle_mismatches = 0
        oracle_checked = 0
        for wl in all_wls:
            for seed in seeds:
                o = eval_uni_python_oracle(workload=wl, n_ops=2048, seed=seed, num_epochs=8)
                for _, mode, cfg in ablation_cands:
                    r = k.run_opt_bench(mode=mode, workload=wl, n_ops=2048, seed=seed, config=cfg)
                    ok = (
                        r["kv_xor_64"] == o["kv_xor_64"]
                        and r["ipc_xor_64"] == o["ipc_xor_64"]
                        and r["fb_xor_64"] == o["fb_xor_64"]
                        and r["tensor_xor_64"] == o["tensor_xor_64"]
                        and r["recovered_xor_64"] == o["recovered_xor_64"]
                        and r["cap_faults"] == o["cap_faults"]
                    )
                    if not ok:
                        oracle_mismatches += 1
                    oracle_checked += 1

        meas_csv = os.path.join(OUT_DIR, "measurements-v62.csv")
        with open(meas_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
            w.writeheader()
            w.writerows(meas_rows)

        search_csv = os.path.join(OUT_DIR, "search-v62.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            w.writeheader()
            w.writerows(search_rows)

        def _sha12(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(
            f"GNO-UNI-OPT v6.2 Verification | cross_mismatches={cross_mismatches}/{total_checked} | "
            f"oracle_mismatches={oracle_mismatches}/{oracle_checked} | physical_gpu_ready=false"
        )
        print(
            f"Artifacts SHA256 | measurements-v62.csv={_sha12(meas_csv)} ({len(meas_rows)} rows) | "
            f"search-v62.csv={_sha12(search_csv)} ({len(search_rows)} rows) | "
            f"v62_kernel.c={_sha12(os.path.join(OUT_DIR, 'v62_kernel.c'))}"
        )
        print("Search wall_ms:", {m: round(v, 1) for m, v in wall_ms.items()})
        for seed in seeds:
            for m in ("compact_nig_ts", "evo_es", "random_search"):
                c = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:14s}: nb={c['num_buckets']} q={c['probe_quad']} "
                    f"kf={c['use_key_filter']} rr={c['use_rev_rec']} vt={c['use_vec_tensor']} th={c['use_threaded']}"
                )

        cand_names = [c[0] for c in ablation_cands] + ["search_compact_nig_ts", "search_evo_es", "search_random"]
        for wl in all_wls:
            tag = "UNSEEN HOLDOUT" if wl in ("ipc_pipe", "fb_render", "mixed_os") else "TRAIN-FAMILY (4x scale)"
            print(f"\n--- Workload: {wl} [{tag}] (n_ops={n_ops}, E=8, 14 samples/cand) ---")
            wrows = [r for r in meas_rows if r["workload"] == wl]
            p50_posix = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "posix_emu")
            p50_v61 = statistics.median(r["elapsed_us"] for r in wrows if r["candidate"] == "v61_base")
            for cname in cand_names:
                crows = [r for r in wrows if r["candidate"] == cname]
                vals = [r["elapsed_us"] for r in crows]
                p50 = statistics.median(vals)
                p95 = _pct(vals, 0.95)
                p99 = _pct(vals, 0.99)
                ex = statistics.median(r["exec_us"] for r in crows)
                ip = statistics.median(r["ipc_us"] for r in crows)
                ck = statistics.median(r["ckpt_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                fskip = crows[0]["filter_probes_skipped"]
                dskip = crows[0]["rev_rec_dups_skipped"]
                print(
                    f"  {cname:22s} P50={p50:7.1f}us P95={p95:7.1f}us P99={p99:7.1f}us "
                    f"({p50_posix/p50:5.2f}x POSIX, {p50_v61/p50:4.2f}x v6.1) "
                    f"exec={ex:6.1f} ipc={ip:6.1f} ckpt={ck:4.1f} rec={rc:5.1f} fskip={fskip:6d} dskip={dskip:5d}"
                )
        return {"cross_mismatches": cross_mismatches, "oracle_mismatches": oracle_mismatches}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
