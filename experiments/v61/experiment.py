"""GPU-Native OS v6.1 (`GNO-PIPE16`) Experiment Harness:
256B 16-Way AVX-512F SIMD16 vs 128B 8-Way AVX-512VL, Software-Pipelined Prefetch,
Branchless Dense Fast-Path & Scale-Invariant Minimax Bandit (`mm_nig_ts_v61`, d = 12).
"""
import csv
import hashlib
import math
import os
import platform
import subprocess
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v61.runtime import (
    GnoV61NativeKernel,
    emit_v61_cuda_megakernel,
    eval_pipe16_python_oracle,
)

REGIME_NAMES = {
    1: "massive_sparse_ipc_8ckpt",
    2: "hot_overwrite_ipc_8ckpt",
    0: "mixed_skew_ipc_8ckpt",
}

FIXED_KNOBS = {
    "rho_thresh_pct": 150,
    "pre_promote_rec": 1,
    "headroom_pct": 120,
    "ipc_ring_bits": 8,
}

SEARCH_DOMAINS = {
    "bucket_way": [8, 16],
    "load_factor_pct": [70, 80, 85],
    "prefetch_dist": [0, 4, 8],
    "probe_step_mode": [0, 2],
    "filter_gran": [1, 2],
    "promote_thresh": [8, 16, 32],
    "skew_mult": [8, 12, 16],
    "hash_fn": [0, 1, 2],
}


def _enumerate_space() -> List[Dict[str, int]]:
    out: List[Dict[str, int]] = []
    for bw in SEARCH_DOMAINS["bucket_way"]:
        for lf in SEARCH_DOMAINS["load_factor_pct"]:
            for pf in SEARCH_DOMAINS["prefetch_dist"]:
                for psm in SEARCH_DOMAINS["probe_step_mode"]:
                    for fg in SEARCH_DOMAINS["filter_gran"]:
                        for pt in SEARCH_DOMAINS["promote_thresh"]:
                            for sm in SEARCH_DOMAINS["skew_mult"]:
                                for hf in SEARCH_DOMAINS["hash_fn"]:
                                    c = dict(FIXED_KNOBS)
                                    c.update({
                                        "bucket_way": bw,
                                        "load_factor_pct": lf,
                                        "prefetch_dist": pf,
                                        "probe_step_mode": psm,
                                        "filter_gran": fg,
                                        "promote_thresh": pt,
                                        "skew_mult": sm,
                                        "hash_fn": hf,
                                    })
                                    out.append(c)
    return out


def _encode_ord12(c: Dict[str, int]) -> np.ndarray:
    """Compact-ordinal + orthogonal quadratic + Helmert + way*lf interaction (d = 12)."""
    z_way = -1.0 if c["bucket_way"] == 8 else 1.0
    alpha = c["load_factor_pct"] / 100.0
    z_lf = 0.6 * (1.0 / (1.0 - alpha) - 5.0)  # exact {-1, 0, +1}
    z_pf = (c["prefetch_dist"] - 4.0) / 4.0
    z_step = float(c["probe_step_mode"] - 1)  # {-1, +1}
    z_fg = float(2 * c["filter_gran"] - 3)    # {-1, +1}
    z_prom = math.log2(c["promote_thresh"] / 16.0)  # {-1, 0, +1}
    z_prom2 = (3.0 * z_prom * z_prom - 2.0) / math.sqrt(2.0)
    z_skew = (c["skew_mult"] - 12.0) / 4.0
    hf = c["hash_fn"]
    if hf == 0:
        zh1, zh2 = -1.0, -1.0 / math.sqrt(3.0)
    elif hf == 1:
        zh1, zh2 = 1.0, -1.0 / math.sqrt(3.0)
    else:
        zh1, zh2 = 0.0, 2.0 / math.sqrt(3.0)
    z_way_lf = z_way * z_lf
    return np.array([1.0, z_way, z_lf, z_pf, z_step, z_fg, z_prom, z_prom2, z_skew, zh1, zh2, z_way_lf], dtype=np.float64)


def _encode_onehot(c: Dict[str, int]) -> np.ndarray:
    feats = [1.0]
    for k, dom in SEARCH_DOMAINS.items():
        v = c[k]
        for dv in dom:
            feats.append(1.0 if v == dv else 0.0)
    return np.array(feats, dtype=np.float64)


class _NigModel:
    def __init__(self, lambdas: np.ndarray, a0: float = 2.0, b0: float = 0.02):
        d = len(lambdas)
        self.mu = np.zeros(d, dtype=np.float64)
        self.lam = np.diag(lambdas.astype(np.float64))
        self.a = a0
        self.b = b0

    def update(self, x: np.ndarray, y: float) -> None:
        lam_new = self.lam + np.outer(x, x)
        rhs = self.lam @ self.mu + x * y
        mu_new = np.linalg.solve(lam_new, rhs)
        quad_old = float(self.mu @ (self.lam @ self.mu))
        quad_new = float(mu_new @ (lam_new @ mu_new))
        self.b = max(1e-6, self.b + 0.5 * (y * y + quad_old - quad_new))
        self.a += 0.5
        self.lam = lam_new
        self.mu = mu_new

    def sample_theta(self, rng: np.random.Generator) -> np.ndarray:
        sigma2 = 1.0 / rng.gamma(self.a, 1.0 / self.b)
        cov = sigma2 * np.linalg.inv(self.lam)
        cov = 0.5 * (cov + cov.T)
        try:
            L = np.linalg.cholesky(cov + 1e-9 * np.eye(len(self.mu)))
        except np.linalg.LinAlgError:
            vals, vecs = np.linalg.eigh(cov)
            vals = np.maximum(vals, 1e-9)
            L = vecs @ np.diag(np.sqrt(vals))
        return self.mu + L @ rng.standard_normal(len(self.mu))

    def sigma_hat(self) -> float:
        return math.sqrt(self.b / self.a)


def _select_stratified_maximin_3(
    space: List[Dict[str, int]], X_no_int: np.ndarray, rng: np.random.Generator, trials: int = 1200
) -> List[int]:
    """Select k_init = 3 stratified maximin indices covering all 3-level factors + way/lf crossover."""
    idx_map = {
        (c["bucket_way"], c["load_factor_pct"], c["prefetch_dist"], c["probe_step_mode"],
         c["filter_gran"], c["promote_thresh"], c["skew_mult"], c["hash_fn"]): i
        for i, c in enumerate(space)
    }
    best_trip = [0, 1, 2]
    best_score = (-1.0, -1e9)
    for _ in range(trials):
        lfs = list(rng.permutation([70, 80, 85]))
        pfs = list(rng.permutation([0, 4, 8]))
        pts = list(rng.permutation([8, 16, 32]))
        sms = list(rng.permutation([8, 12, 16]))
        hfs = list(rng.permutation([0, 1, 2]))
        bws = list(rng.permutation([8, 8, 16] if rng.random() < 0.5 else [8, 16, 16]))
        psms = list(rng.permutation([0, 2, 2] if rng.random() < 0.5 else [0, 0, 2]))
        fgs = list(rng.permutation([1, 2, 2] if rng.random() < 0.5 else [1, 1, 2]))
        has_w8_low = any(bws[j] == 8 and lfs[j] <= 80 for j in range(3))
        has_w16_hi = any(bws[j] == 16 and lfs[j] == 85 for j in range(3))
        if not (has_w8_low and has_w16_hi):
            continue
        trip = [
            idx_map[(int(bws[j]), int(lfs[j]), int(pfs[j]), int(psms[j]), int(fgs[j]), int(pts[j]), int(sms[j]), int(hfs[j]))]
            for j in range(3)
        ]
        M = X_no_int[trip]
        d01 = float(np.linalg.norm(M[0] - M[1]))
        d02 = float(np.linalg.norm(M[0] - M[2]))
        d12 = float(np.linalg.norm(M[1] - M[2]))
        min_d = min(d01, d02, d12)
        sign, logdet = np.linalg.slogdet(np.eye(M.shape[1]) + M.T @ M)
        sc = (min_d, float(logdet) if sign > 0 else -1e9)
        if sc > best_score:
            best_score = sc
            best_trip = trip
    return best_trip


def run_policy_search(
    k61: GnoV61NativeKernel,
    method: str,
    seed: int,
    space: List[Dict[str, int]],
    X_ord: np.ndarray,
    X_oh: np.ndarray,
    budget: int = 18,
    n_train_r0: int = 24_000,
    n_train_r2: int = 46_080,
) -> Tuple[Dict[str, int], List[Dict[str, Any]], float, int]:
    """Run B = 18 policy search on 2-scale training proxy (r0=24,000, r2=46,080)."""
    rng = np.random.default_rng(seed * 97 + (11 if method == "mm_nig_ts_v61" else (23 if method == "mm_nig_ts_onehot_v61" else 37)))
    t0 = time.perf_counter()
    trace: List[Dict[str, Any]] = []
    obs_r0: Dict[int, float] = {}
    obs_r2: Dict[int, float] = {}
    seen: set = set()
    rem = budget
    step = 0

    def eval_one(idx: int, reg: int) -> float:
        nonlocal rem, step
        n_ops = n_train_r0 if reg == 0 else n_train_r2
        r = k61.run_pipe16_bench(
            mode="v61_pipe16_simd16", workers=2, n_ops=n_ops, regime=reg, seed=seed, config=space[idx]
        )
        rem -= 1
        step += 1
        trace.append({
            "seed": seed,
            "method": method,
            "step": step,
            "regime": reg,
            "n_ops": n_ops,
            "cfg_idx": idx,
            "bucket_way": space[idx]["bucket_way"],
            "load_factor_pct": space[idx]["load_factor_pct"],
            "prefetch_dist": space[idx]["prefetch_dist"],
            "probe_step_mode": space[idx]["probe_step_mode"],
            "filter_gran": space[idx]["filter_gran"],
            "promote_thresh": space[idx]["promote_thresh"],
            "skew_mult": space[idx]["skew_mult"],
            "hash_fn": space[idx]["hash_fn"],
            "elapsed_us": round(r["elapsed_us"], 3),
            "bucket_overflows": r["bucket_overflows"],
        })
        return r["elapsed_us"]

    if method == "random_1x_multi_v61":
        picks = rng.choice(len(space), size=budget // 2, replace=False)
        for idx in picks:
            i = int(idx)
            seen.add(i)
            obs_r0[i] = eval_one(i, 0)
            obs_r2[i] = eval_one(i, 2)
        m0 = float(np.median(list(obs_r0.values())))
        m2 = float(np.median(list(obs_r2.values())))
        best_i = min(obs_r0.keys(), key=lambda i: max(math.log(obs_r0[i] / m0), math.log(obs_r2[i] / m2)))
        return space[best_i], trace, (time.perf_counter() - t0) * 1000.0, len(seen)

    is_ord = (method == "mm_nig_ts_v61")
    X = X_ord if is_ord else X_oh
    if is_ord:
        lambdas = np.array([0.01, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 2.0], dtype=np.float64)
        init_idxs = _select_stratified_maximin_3(space, X_ord[:, 1:], rng)
    else:
        lambdas = np.ones(X.shape[1], dtype=np.float64)
        lambdas[0] = 0.01
        init_idxs = [int(i) for i in rng.choice(len(space), size=3, replace=False)]

    m0_model = _NigModel(lambdas)
    m2_model = _NigModel(lambdas)

    for idx in init_idxs:
        seen.add(idx)
        obs_r0[idx] = eval_one(idx, 0)
        obs_r2[idx] = eval_one(idx, 2)

    med0 = float(np.median([obs_r0[i] for i in init_idxs]))
    med2 = float(np.median([obs_r2[i] for i in init_idxs]))

    for idx in init_idxs:
        m0_model.update(X[idx], math.log(obs_r0[idx] / med0))
        m2_model.update(X[idx], math.log(obs_r2[idx] / med2))

    def j_score(i: int) -> float:
        return max(math.log(obs_r0[i] / med0), math.log(obs_r2[i] / med2))

    both_idxs = list(init_idxs)
    j_star = min(j_score(i) for i in both_idxs)

    while rem >= 2:
        th0 = m0_model.sample_theta(rng)
        th2 = m2_model.sample_theta(rng)
        preds = np.maximum(X @ th0, X @ th2)
        for s_i in seen:
            preds[s_i] = 1e9
        cand = int(np.argmin(preds))
        seen.add(cand)

        lat0 = eval_one(cand, 0)
        obs_r0[cand] = lat0
        y0 = math.log(lat0 / med0)
        m0_model.update(X[cand], y0)

        delta_prune = max(math.log(1.03), 1.28 * m0_model.sigma_hat())
        if is_ord and y0 > j_star + delta_prune:
            continue

        lat2 = eval_one(cand, 2)
        obs_r2[cand] = lat2
        y2 = math.log(lat2 / med2)
        m2_model.update(X[cand], y2)
        both_idxs.append(cand)
        j_star = min(j_star, max(y0, y2))

    if rem == 1:
        unpaired = [i for i in obs_r0 if i not in obs_r2]
        if unpaired:
            best_u = min(unpaired, key=lambda i: math.log(obs_r0[i] / med0))
            lat2 = eval_one(best_u, 2)
            obs_r2[best_u] = lat2
            both_idxs.append(best_u)
        else:
            best_i = min(both_idxs, key=j_score)
            eval_one(best_i, 2)

    best_i = min(both_idxs, key=j_score)
    return space[best_i], trace, (time.perf_counter() - t0) * 1000.0, len(seen)


def _sha256_prefix(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()[:12]


def _pctl(vals: List[float], q: float) -> float:
    return float(np.percentile(vals, q))


def main() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    cuda_path = os.path.join(out_dir, "gno_v61_pipe16_megakernel.cu")
    cuda_sha = emit_v61_cuda_megakernel(cuda_path)
    print(f"[v6.1] Emitted CUDA megakernel: {cuda_path} (sha256={cuda_sha})")

    k60 = GnoV60NativeKernel()
    k61 = GnoV61NativeKernel()

    try:
        oracle_mismatches = 0
        for seed in (3001, 3002):
            for reg in (1, 2, 0):
                orc = eval_pipe16_python_oracle(n_ops=9_600, regime=reg, seed=seed)
                r16 = k61.run_pipe16_bench(
                    mode="v61_pipe16_simd16", workers=2, n_ops=9_600, regime=reg, seed=seed,
                    config={"bucket_way": 16, "load_factor_pct": 85, "prefetch_dist": 4, "probe_step_mode": 2, "filter_gran": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                )
                if (r16["read_xor_64"], r16["ipc_xor_64"], r16["recovered_xor_64"]) != (orc["read_xor_64"], orc["ipc_xor_64"], orc["recovered_xor_64"]):
                    oracle_mismatches += 1
        print(f"[v6.1] Pure-Python oracle mismatches: {oracle_mismatches} / 6")
        assert oracle_mismatches == 0

        rank_46k, rank_184k = {}, {}
        for tau0 in (8, 16, 32):
            cfg = {"bucket_way": 16, "load_factor_pct": 85, "prefetch_dist": 4, "probe_step_mode": 2, "filter_gran": 2, "promote_thresh": tau0, "skew_mult": 12, "pre_promote_rec": 1}
            t46 = [k61.run_pipe16_bench("v61_pipe16_simd16", 2, 46_080, 2, 3001, cfg)["elapsed_us"] for _ in range(3)]
            t184 = [k61.run_pipe16_bench("v61_pipe16_simd16", 2, 184_320, 2, 3001, cfg)["elapsed_us"] for _ in range(3)]
            rank_46k[tau0] = float(np.median(t46))
            rank_184k[tau0] = float(np.median(t184))
        print(f"[v6.1] Rank-preservation check (hot_overwrite): N=46k {rank_46k} | N=184k {rank_184k}")

        space = _enumerate_space()
        X_ord = np.vstack([_encode_ord12(c) for c in space])
        X_oh = np.vstack([_encode_onehot(c) for c in space])
        print(f"[v6.1] Search space |X| = {len(space)}, d_ord = {X_ord.shape[1]}, d_onehot = {X_oh.shape[1]}")

        search_winners: Dict[Tuple[int, str], Dict[str, int]] = {}
        search_stats: Dict[str, Dict[str, List[float]]] = {
            m: {"wall_ms": [], "distinct": []}
            for m in ("mm_nig_ts_v61", "mm_nig_ts_onehot_v61", "random_1x_multi_v61")
        }
        all_search_rows: List[Dict[str, Any]] = []

        for seed in (3001, 3002):
            for method in ("mm_nig_ts_v61", "mm_nig_ts_onehot_v61", "random_1x_multi_v61"):
                win_cfg, tr, wall_ms, n_dist = run_policy_search(k61, method, seed, space, X_ord, X_oh)
                search_winners[(seed, method)] = win_cfg
                search_stats[method]["wall_ms"].append(wall_ms)
                search_stats[method]["distinct"].append(float(n_dist))
                all_search_rows.extend(tr)
                print(f"  [search seed={seed}] {method:22s}: wall={wall_ms:5.1f}ms distinct={n_dist:2d} winner=way{win_cfg['bucket_way']}_lf{win_cfg['load_factor_pct']}_pf{win_cfg['prefetch_dist']}_pt{win_cfg['promote_thresh']}_psm{win_cfg['probe_step_mode']}_fg{win_cfg['filter_gran']}_sm{win_cfg['skew_mult']}_hf{win_cfg['hash_fn']}")

        search_csv = os.path.join(out_dir, "search-v61.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(all_search_rows[0].keys()))
            wcsv.writeheader()
            wcsv.writerows(all_search_rows)

        v60_anchor_cfg = {"bucket_way": 8, "filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1}

        def build_candidates(seed: int) -> List[Tuple[str, str, Dict[str, int]]]:
            return [
                ("posix_pipe_criu", "posix", {}),
                ("v60_w8_adapt_lf80", "v60", v60_anchor_cfg),
                ("v61_w8_avx512_pf0_lf80", "v61", dict(FIXED_KNOBS, bucket_way=8, load_factor_pct=80, prefetch_dist=0, probe_step_mode=2, filter_gran=2, promote_thresh=16, skew_mult=12, hash_fn=0)),
                ("v61_w8_avx512_pf4_lf80", "v61", dict(FIXED_KNOBS, bucket_way=8, load_factor_pct=80, prefetch_dist=4, probe_step_mode=2, filter_gran=2, promote_thresh=16, skew_mult=12, hash_fn=0)),
                ("v61_w16_avx512_pf0_lf80", "v61", dict(FIXED_KNOBS, bucket_way=16, load_factor_pct=80, prefetch_dist=0, probe_step_mode=2, filter_gran=2, promote_thresh=16, skew_mult=12, hash_fn=0)),
                ("v61_w16_avx512_pf4_lf80", "v61", dict(FIXED_KNOBS, bucket_way=16, load_factor_pct=80, prefetch_dist=4, probe_step_mode=2, filter_gran=2, promote_thresh=16, skew_mult=12, hash_fn=0)),
                ("v61_w16_avx512_pf4_lf85", "v61", dict(FIXED_KNOBS, bucket_way=16, load_factor_pct=85, prefetch_dist=4, probe_step_mode=2, filter_gran=2, promote_thresh=16, skew_mult=12, hash_fn=0)),
                ("v61_w16_lin_pf4_lf85", "v61", dict(FIXED_KNOBS, bucket_way=16, load_factor_pct=85, prefetch_dist=4, probe_step_mode=0, filter_gran=2, promote_thresh=16, skew_mult=12, hash_fn=0)),
                ("search_mm_nig_ts_v61", "v61", search_winners[(seed, "mm_nig_ts_v61")]),
                ("search_mm_nig_ts_onehot_v61", "v61", search_winners[(seed, "mm_nig_ts_onehot_v61")]),
                ("search_random_1x_multi_v61", "v61", search_winners[(seed, "random_1x_multi_v61")]),
            ]

        rows: List[Dict[str, Any]] = []
        cross_mismatches = 0
        n_holdout = 184_320
        repeats = 7

        for reg in (1, 2, 0):
            rname = REGIME_NAMES[reg]
            for seed in (3001, 3002):
                cands = build_candidates(seed)
                ref_xors = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, kind, cfg in order:
                        if kind == "posix":
                            r = k61.run_pipe16_bench("posix_pipe_criu", 1, n_holdout, reg, seed, {})
                            bway, pf = 0, 0
                        elif kind == "v60":
                            r = k60.run_wide8_bench("v60_wide8_simd8", 2, n_holdout, reg, seed, cfg)
                            bway, pf = r["bucket_way_used"], 0
                        else:
                            r = k61.run_pipe16_bench("v61_pipe16_simd16", 2, n_holdout, reg, seed, cfg)
                            bway, pf = r["bucket_way_used"], r["prefetch_dist_used"]
                        xors = (r["read_xor_64"], r["ipc_xor_64"], r["recovered_xor_64"])
                        if ref_xors is None:
                            ref_xors = xors
                        elif xors != ref_xors:
                            cross_mismatches += 1
                        rows.append({
                            "seed": seed,
                            "regime": rname,
                            "repeat": rep,
                            "candidate": cname,
                            "workers": r["workers_used"],
                            "bucket_way": bway,
                            "prefetch_dist": pf,
                            "n_ops": r["n_ops"],
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "exec_us": round(r["exec_us"], 3),
                            "ipc_us": round(r["ipc_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3),
                            "recover_us": round(r["recover_us"], 3),
                            "m_ops_per_sec": round(r["m_ops_per_sec"], 3),
                            "retained_bytes": r["retained_bytes"],
                            "written_bytes": r["written_bytes"],
                            "bucket_overflows": r["bucket_overflows"],
                            "adaptive_quad_selected": r["adaptive_quad_selected"],
                            "pages_promoted_exec": r["pages_promoted_exec"],
                            "pages_promoted_rec": r["pages_promoted_rec"],
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })

        print(f"[v6.1] Cross-kernel mismatches: {cross_mismatches} / {len(rows)}")
        assert cross_mismatches == 0

        meas_csv = os.path.join(out_dir, "measurements-v61.csv")
        with open(meas_csv, "w", newline="", encoding="utf-8") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wcsv.writeheader()
            wcsv.writerows(rows)

        cand_order = [c[0] for c in build_candidates(3001)]
        for reg in (1, 2, 0):
            rname = REGIME_NAMES[reg]
            print(f"\n=== {rname} (N={n_holdout}, 14 interleaved samples/cand) ===")
            p50_posix = _pctl([r["elapsed_us"] for r in rows if r["regime"] == rname and r["candidate"] == "posix_pipe_criu"], 50)
            p50_v60 = _pctl([r["elapsed_us"] for r in rows if r["regime"] == rname and r["candidate"] == "v60_w8_adapt_lf80"], 50)
            for cname in cand_order:
                sub = [r for r in rows if r["regime"] == rname and r["candidate"] == cname]
                el = [r["elapsed_us"] for r in sub]
                p50 = _pctl(el, 50)
                p95 = _pctl(el, 95)
                iqr = _pctl(el, 75) - _pctl(el, 25)
                ex = _pctl([r["exec_us"] for r in sub], 50)
                rc = _pctl([r["recover_us"] for r in sub], 50)
                ovf = int(round(_pctl([r["bucket_overflows"] for r in sub], 50)))
                print(
                    f"  {cname:28s} P50={p50:9.2f} (P95={p95:8.1f} IQR={iqr:7.1f}) "
                    f"vsPOSIX={p50_posix/p50:5.2f}x vsV60={p50_v60/p50:4.2f}x "
                    f"exec={ex:7.1f} rec={rc:6.1f} ovf={ovf:5d}"
                )

        print(
            f"\n[v6.1] Checksums: measurements-v61.csv={_sha256_prefix(meas_csv)} ({len(rows)} rows), "
            f"search-v61.csv={_sha256_prefix(search_csv)} ({len(all_search_rows)} rows), "
            f"gno_v61_pipe16_megakernel.cu={cuda_sha}"
        )
        for m, st in search_stats.items():
            print(f"  search_stats {m:22s}: avg_wall_ms={np.mean(st['wall_ms']):.1f} avg_distinct={np.mean(st['distinct']):.1f}")
    finally:
        k60.close()
        k61.close()


if __name__ == "__main__":
    main()
