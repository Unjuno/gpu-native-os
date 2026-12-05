"""GPU-Native OS v4.9 Experiment: Parallel Crash Recovery & Adaptive Sparse-to-Dense Page Promotion."""
import csv
import hashlib
import math
import os
import random
from typing import Any, Dict, List, Tuple
import numpy as np

from experiments.v49.runtime import (
    GnoV49NativeKernel,
    eval_hybrid_python_oracle,
    emit_v49_cuda_megakernel,
)

SEARCH_SPACE = {
    "promote_thresh": [16, 32, 64, 128, 999],
    "rho_thresh_pct": [125, 150, 200, 999],
    "headroom_pct": [105, 120, 140],
    "damping_exp": [75, 85, 100],
    "hash_fn": [0, 1, 2],
    "ipc_ring_bits": [6, 8, 10],
}
PARAM_KEYS = list(SEARCH_SPACE.keys())


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    cfg = {k: rng.choice(SEARCH_SPACE[k]) for k in PARAM_KEYS}
    cfg["table_bits"] = 11
    return cfg


def _eval_train_multi_scale(
    kernel: GnoV49NativeKernel,
    cfg: Dict[str, int],
    seed: int,
    oracles: Dict[int, Dict[str, Any]],
) -> Tuple[float, float, float, int]:
    lat_sum, ret_sum, wr_sum, prom_sum = 0.0, 0.0, 0.0, 0
    for n_ops in (23_040, 61_440):
        r = kernel.run_hybrid_bench(
            mode="v49_hybrid_mp_rec", workers=2, n_ops=n_ops, regime=0, seed=seed, config=cfg
        )
        orc = oracles[n_ops]
        assert r["read_xor_64"] == orc["read_xor_64"], "train read_xor mismatch"
        assert r["ipc_xor_64"] == orc["ipc_xor_64"], "train ipc_xor mismatch"
        assert r["recovered_xor_64"] == orc["recovered_xor_64"], "train rec_xor mismatch"
        assert r["cap_fault_cnt"] == orc["cap_fault_cnt"], "train cap_fault mismatch"
        assert r["ipc_payload_copied_bytes"] == 0
        assert r["recovery_rehashes"] == 0
        lat_sum += r["elapsed_us"]
        ret_sum += float(r["retained_bytes"])
        wr_sum += float(r["written_bytes"])
        prom_sum += int(r["pages_promoted_exec"]) + int(r["pages_promoted_rec"])
    return lat_sum / 2.0, ret_sum / 2.0, wr_sum / 2.0, prom_sum


def _pareto_loss(lat: float, ret: float, wr: float, ref: Tuple[float, float, float]) -> float:
    nl = lat / max(ref[0], 1.0)
    nr = ret / max(ref[1], 1.0)
    nw = wr / max(ref[2], 1.0)
    return 0.5 * (0.50 * nl + 0.35 * nr + 0.15 * nw) + 0.5 * max(0.50 * nl, 0.35 * nr, 0.15 * nw)


def _is_dom(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
    return (b[0] <= a[0] and b[1] <= a[1] and b[2] <= a[2]) and (
        b[0] < a[0] or b[1] < a[1] or b[2] < a[2]
    )


def _select_knee(records: List[Dict[str, Any]], ref: Tuple[float, float, float]) -> Dict[str, int]:
    objs = [(r["lat_us"], r["ret_b"], r["wr_b"]) for r in records]
    nd = [i for i, oi in enumerate(objs) if not any(_is_dom(oi, oj) for j, oj in enumerate(objs) if j != i)]
    if not nd:
        nd = list(range(len(records)))
    ml = min(objs[i][0] for i in nd)
    mr = min(objs[i][1] for i in nd)
    mw = min(objs[i][2] for i in nd)
    best_i, best_d = nd[0], float("inf")
    for i in nd:
        dl = (objs[i][0] - ml) / max(ref[0], 1.0)
        dr = (objs[i][1] - mr) / max(ref[1], 1.0)
        dw = (objs[i][2] - mw) / max(ref[2], 1.0)
        d = math.sqrt(0.50 * dl * dl + 0.35 * dr * dr + 0.15 * dw * dw)
        if d < best_d:
            best_d, best_i = d, i
    return dict(records[best_i]["cfg"])


def run_policy_search(
    kernel: GnoV49NativeKernel,
    strategy: str,
    seed: int,
    budget: int,
    oracles: Dict[int, Dict[str, Any]],
    ref: Tuple[float, float, float],
    trace_rows: List[Dict[str, Any]],
) -> Dict[str, int]:
    rng = random.Random(seed * 1013 + hash(strategy) % 991)
    records: List[Dict[str, Any]] = []
    stats: Dict[str, Dict[int, List[float]]] = {
        k: {v: [] for v in SEARCH_SPACE[k]} for k in PARAM_KEYS
    }

    for step in range(budget):
        if strategy == "random" or step < 6:
            cfg = _sample_random_cfg(rng)
        elif strategy == "latency_only_ucb":
            cfg = {"table_bits": 11}
            for k in PARAM_KEYS:
                best_v, best_u = None, -1e9
                for v in SEARCH_SPACE[k]:
                    xs = stats[k][v]
                    u = (1e6 + rng.random()) if not xs else (sum(xs) / len(xs) + 0.35 * math.sqrt(math.log(step + 2.0) / len(xs)))
                    if u > best_u:
                        best_u, best_v = u, v
                cfg[k] = best_v
        elif strategy == "mo_thompson":
            cfg = {"table_bits": 11}
            for k in PARAM_KEYS:
                best_v, best_d = None, -1e9
                for v in SEARCH_SPACE[k]:
                    xs = stats[k][v]
                    if not xs:
                        draw = rng.gauss(0.0, 1.0) + 1.0
                    else:
                        mean_r = sum(xs) / len(xs)
                        sd = max(0.05, float(np.std(xs)) if len(xs) > 1 else 0.25)
                        draw = rng.gauss(mean_r, sd / math.sqrt(len(xs)))
                    if draw > best_d:
                        best_d, best_v = draw, v
                cfg[k] = best_v
        elif strategy == "mo_nsga2":
            objs = [(r["lat_us"], r["ret_b"], r["wr_b"]) for r in records]
            nd = [records[i] for i, oi in enumerate(objs) if not any(_is_dom(oi, oj) for j, oj in enumerate(objs) if j != i)]
            pool = nd if len(nd) >= 2 else sorted(records, key=lambda x: x["mo_loss"])[:4]
            p1, p2 = rng.sample(pool, min(2, len(pool))) if len(pool) >= 2 else (pool[0], pool[0])
            cfg = {"table_bits": 11}
            for k in PARAM_KEYS:
                cfg[k] = p1["cfg"][k] if rng.random() < 0.5 else p2["cfg"][k]
            for mk in rng.sample(PARAM_KEYS, rng.choice([1, 2])):
                cfg[mk] = rng.choice(SEARCH_SPACE[mk])
        else:
            raise ValueError(strategy)

        lat, ret, wr, prom = _eval_train_multi_scale(kernel, cfg, seed, oracles)
        mo_loss = _pareto_loss(lat, ret, wr, ref)
        reward = -(lat / max(ref[0], 1.0)) if strategy == "latency_only_ucb" else -mo_loss
        for k in PARAM_KEYS:
            stats[k][cfg[k]].append(reward)

        records.append({"cfg": cfg, "lat_us": lat, "ret_b": ret, "wr_b": wr, "mo_loss": mo_loss})
        trace_rows.append({
            "seed": seed,
            "strategy": strategy,
            "step": step,
            "scales": "23040+61440",
            "promote_thresh": cfg["promote_thresh"],
            "rho_thresh_pct": cfg["rho_thresh_pct"],
            "headroom_pct": cfg["headroom_pct"],
            "damping_exp": cfg["damping_exp"],
            "hash_fn": cfg["hash_fn"],
            "ipc_ring_bits": cfg["ipc_ring_bits"],
            "lat_us": f"{lat:.3f}",
            "retained_bytes": int(round(ret)),
            "written_bytes": int(round(wr)),
            "mo_loss": f"{mo_loss:.4f}",
            "pages_promoted": prom,
        })

    if strategy == "latency_only_ucb":
        return dict(min(records, key=lambda x: x["lat_us"])["cfg"])
    elif strategy in ("random", "mo_thompson"):
        return dict(min(records, key=lambda x: x["mo_loss"])["cfg"])
    return _select_knee(records, ref)


def run_experiment() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    cu_path = os.path.join(out_dir, "gno_v49_hybrid_megakernel.cu")
    cu_sha = emit_v49_cuda_megakernel(cu_path)
    print(f"[v4.9] Emitted CUDA megakernel: {cu_path} (sha256={cu_sha}, physical_gpu_ready=false)")

    k = GnoV49NativeKernel()
    seeds = [1901, 1902]
    budget = 18
    n_holdout = 184_320
    repeats = 9
    regimes = [(1, "massive_sparse_ipc_8ckpt"), (2, "hot_overwrite_ipc_8ckpt")]

    search_rows: List[Dict[str, Any]] = []
    meas_rows: List[Dict[str, Any]] = []
    best_cfgs: Dict[int, Dict[str, Dict[str, int]]] = {}
    default_cfg = {
        "table_bits": 11,
        "rho_thresh_pct": 150,
        "promote_thresh": 32,
        "headroom_pct": 120,
        "damping_exp": 85,
        "hash_fn": 0,
        "ipc_ring_bits": 8,
    }

    try:
        for seed in seeds:
            train_oracles = {n: eval_hybrid_python_oracle(n_ops=n, regime=0, seed=seed) for n in (23_040, 61_440)}
            ref = _eval_train_multi_scale(k, default_cfg, seed, train_oracles)[:3]
            best_cfgs[seed] = {}
            for strat in ("random", "latency_only_ucb", "mo_thompson", "mo_nsga2"):
                cfg = run_policy_search(k, strat, seed, budget, train_oracles, ref, search_rows)
                best_cfgs[seed][strat] = cfg
                print(
                    f"[Search seed={seed} strat={strat:16s}] "
                    f"pth={cfg['promote_thresh']:3d} rho={cfg['rho_thresh_pct']:3d} "
                    f"hr={cfg['headroom_pct']} damp={cfg['damping_exp']} hfn={cfg['hash_fn']} ring={cfg['ipc_ring_bits']}"
                )

        for seed in seeds:
            for reg_id, reg_name in regimes:
                orc = eval_hybrid_python_oracle(n_ops=n_holdout, regime=reg_id, seed=seed)
                candidates = [
                    ("posix_pipe_criu", "posix_pipe_criu", 1, default_cfg),
                    ("v48_sparse_1t_rec", "v48_sparse_1t_rec", 2, default_cfg),
                    ("v49_hybrid_p32", "v49_hybrid_mp_rec", 2, default_cfg),
                    ("search_random", "v49_hybrid_mp_rec", 2, best_cfgs[seed]["random"]),
                    ("search_latency_ucb", "v49_hybrid_mp_rec", 2, best_cfgs[seed]["latency_only_ucb"]),
                    ("search_mo_thompson", "v49_hybrid_mp_rec", 2, best_cfgs[seed]["mo_thompson"]),
                    ("search_mo_nsga2", "v49_hybrid_mp_rec", 2, best_cfgs[seed]["mo_nsga2"]),
                ]
                for rep in range(repeats):
                    order = candidates if (rep % 2 == 0) else list(reversed(candidates))
                    for cname, mode_name, workers, cfg in order:
                        r = k.run_hybrid_bench(
                            mode=mode_name, workers=workers, n_ops=n_holdout,
                            regime=reg_id, seed=seed, config=cfg,
                        )
                        assert r["read_xor_64"] == orc["read_xor_64"], f"{cname} read_xor mismatch"
                        assert r["ipc_xor_64"] == orc["ipc_xor_64"], f"{cname} ipc_xor mismatch"
                        assert r["recovered_xor_64"] == orc["recovered_xor_64"], f"{cname} rec_xor mismatch"
                        assert r["fault_cnt"] == orc["fault_cnt"]
                        assert r["cap_fault_cnt"] == orc["cap_fault_cnt"]
                        if mode_name != "posix_pipe_criu":
                            assert r["ipc_payload_copied_bytes"] == 0
                            assert r["recovery_rehashes"] == 0

                        meas_rows.append({
                            "seed": seed,
                            "regime": reg_name,
                            "repeat": rep,
                            "candidate": cname,
                            "workers": workers,
                            "n_ops": n_holdout,
                            "elapsed_us": f"{r['elapsed_us']:.3f}",
                            "ipc_us": f"{r['ipc_us']:.3f}",
                            "ckpt_us": f"{r['ckpt_us']:.3f}",
                            "recover_us": f"{r['recover_us']:.3f}",
                            "m_ops_per_sec": f"{r['m_ops_per_sec']:.3f}",
                            "retained_bytes": r["retained_bytes"],
                            "written_bytes": r["written_bytes"],
                            "pages_promoted_exec": r["pages_promoted_exec"],
                            "pages_promoted_rec": r["pages_promoted_rec"],
                            "compactions": r["compactions"],
                            "exec_rehashes": r["exec_rehashes"],
                            "recovery_rehashes": r["recovery_rehashes"],
                            "read_xor_hex": f"0x{r['read_xor_64']:016x}",
                            "ipc_xor_hex": f"0x{r['ipc_xor_64']:016x}",
                            "recovered_xor_hex": f"0x{r['recovered_xor_64']:016x}",
                        })
    finally:
        k.close()

    search_csv = os.path.join(out_dir, "search-v49.csv")
    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    meas_csv = os.path.join(out_dir, "measurements-v49.csv")
    with open(meas_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    s_sha = hashlib.sha256(open(search_csv, "rb").read()).hexdigest()[:12]
    m_sha = hashlib.sha256(open(meas_csv, "rb").read()).hexdigest()[:12]
    print(f"[v4.9] Saved search-v49.csv (sha256={s_sha}, rows={len(search_rows)})")
    print(f"[v4.9] Saved measurements-v49.csv (sha256={m_sha}, rows={len(meas_rows)})")

    for _, reg_name in regimes:
        print(f"\n=== Unseen Holdout: {reg_name} (N={n_holdout}, E=8 ckpts, 18 samples/cand) ===")
        sub = [r for r in meas_rows if r["regime"] == reg_name]
        criu_p50 = float(np.percentile([float(r["elapsed_us"]) for r in sub if r["candidate"] == "posix_pipe_criu"], 50))
        for cname in [
            "posix_pipe_criu", "v48_sparse_1t_rec", "v49_hybrid_p32",
            "search_random", "search_latency_ucb", "search_mo_thompson", "search_mo_nsga2",
        ]:
            cs = [r for r in sub if r["candidate"] == cname]
            el = [float(r["elapsed_us"]) for r in cs]
            ip = [float(r["ipc_us"]) for r in cs]
            ck = [float(r["ckpt_us"]) for r in cs]
            rc = [float(r["recover_us"]) for r in cs]
            ret = int(np.median([int(r["retained_bytes"]) for r in cs]))
            wr = int(np.median([int(r["written_bytes"]) for r in cs]))
            pe = int(np.median([int(r["pages_promoted_exec"]) for r in cs]))
            pr = int(np.median([int(r["pages_promoted_rec"]) for r in cs]))
            cmp_n = int(np.median([int(r["compactions"]) for r in cs]))
            p50, p95, p99 = np.percentile(el, [50, 95, 99])
            print(
                f"{cname:20s} | P50={p50:9.2f} P95={p95:9.2f} P99={p99:9.2f} "
                f"| ipc={np.median(ip):7.2f} ckpt={np.median(ck):7.2f} rec={np.median(rc):7.2f} "
                f"| sp={criu_p50/p50:5.2f}x | ret={ret:8d} wr={wr:9d} prom={pe:3d}/{pr:3d} comp={cmp_n:3d}"
            )


if __name__ == "__main__":
    run_experiment()
