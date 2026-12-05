"""GPU-Native OS v4.8 Experiment: Zero-Copy Capability IPC & Multi-Objective Pareto Search."""
import csv
import hashlib
import math
import os
import random
from typing import Any, Dict, List, Tuple
import numpy as np

from experiments.v48.runtime import (
    GnoV48NativeKernel,
    eval_ipc_python_oracle,
    emit_v48_cuda_megakernel,
)

SEARCH_SPACE = {
    "rho_thresh_pct": [125, 150, 200, 999],
    "headroom_pct": [105, 120, 140],
    "damping_exp": [75, 85, 100],
    "hash_fn": [0, 1, 2],
    "tlb_bits": [4, 5, 6],
    "ipc_ring_bits": [6, 8, 10],
}
PARAM_KEYS = list(SEARCH_SPACE.keys())


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    cfg = {k: rng.choice(SEARCH_SPACE[k]) for k in PARAM_KEYS}
    cfg["table_bits"] = 11
    return cfg


def _cfg_tuple(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return tuple(int(cfg[k]) for k in PARAM_KEYS)


def _eval_train_multi_scale(
    kernel: GnoV48NativeKernel,
    cfg: Dict[str, int],
    seed: int,
    oracles: Dict[int, Dict[str, Any]],
) -> Tuple[float, float, float, int]:
    """Evaluate candidate on 2 training scales (N=23,040 and N=61,440), returning (lat_us, ret_b, wr_b, comp)."""
    lat_sum = 0.0
    ret_sum = 0.0
    wr_sum = 0.0
    comp_sum = 0
    for n_ops in (23_040, 61_440):
        r = kernel.run_ipc_bench(
            mode="gno_v48_zerocopy_mp", workers=2, n_ops=n_ops, regime=0, seed=seed, config=cfg
        )
        orc = oracles[n_ops]
        assert r["read_xor_64"] == orc["read_xor_64"], "train read_xor mismatch"
        assert r["ipc_xor_64"] == orc["ipc_xor_64"], "train ipc_xor mismatch"
        assert r["recovered_xor_64"] == orc["recovered_xor_64"], "train recovered_xor mismatch"
        assert r["cap_fault_cnt"] == orc["cap_fault_cnt"], "train cap_fault_cnt mismatch"
        assert r["ipc_payload_copied_bytes"] == 0, "train zero-copy violated"
        assert r["recovery_rehashes"] == 0, "train recovery_rehashes != 0"
        lat_sum += r["elapsed_us"]
        ret_sum += float(r["retained_bytes"])
        wr_sum += float(r["written_bytes"])
        comp_sum += int(r["compactions"])
    return lat_sum / 2.0, ret_sum / 2.0, wr_sum / 2.0, comp_sum


def _pareto_chebyshev_loss(lat: float, ret: float, wr: float, ref: Tuple[float, float, float]) -> float:
    """Balanced multi-objective scalarization (Chebyshev + weighted sum) relative to reference."""
    n_lat = lat / max(ref[0], 1.0)
    n_ret = ret / max(ref[1], 1.0)
    n_wr = wr / max(ref[2], 1.0)
    w_sum = 0.50 * n_lat + 0.35 * n_ret + 0.15 * n_wr
    cheb = max(0.50 * n_lat, 0.35 * n_ret, 0.15 * n_wr)
    return 0.5 * w_sum + 0.5 * cheb


def _is_dominated(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
    """True if b dominates a (all <= and at least one <)."""
    return (b[0] <= a[0] and b[1] <= a[1] and b[2] <= a[2]) and (
        b[0] < a[0] or b[1] < a[1] or b[2] < a[2]
    )


def _select_pareto_knee(records: List[Dict[str, Any]], ref: Tuple[float, float, float]) -> Dict[str, int]:
    """Select the knee point on the non-dominated Pareto front closest to the normalized ideal."""
    objs = [(r["lat_us"], r["ret_b"], r["wr_b"]) for r in records]
    nd_idx = []
    for i, oi in enumerate(objs):
        if not any(_is_dominated(oi, oj) for j, oj in enumerate(objs) if j != i):
            nd_idx.append(i)
    if not nd_idx:
        nd_idx = list(range(len(records)))

    min_l = min(objs[i][0] for i in nd_idx)
    min_r = min(objs[i][1] for i in nd_idx)
    min_w = min(objs[i][2] for i in nd_idx)

    best_i = nd_idx[0]
    best_dist = float("inf")
    for i in nd_idx:
        dl = (objs[i][0] - min_l) / max(ref[0], 1.0)
        dr = (objs[i][1] - min_r) / max(ref[1], 1.0)
        dw = (objs[i][2] - min_w) / max(ref[2], 1.0)
        dist = math.sqrt(0.50 * dl * dl + 0.35 * dr * dr + 0.15 * dw * dw)
        if dist < best_dist:
            best_dist = dist
            best_i = i
    return dict(records[best_i]["cfg"])


def run_policy_search(
    kernel: GnoV48NativeKernel,
    strategy: str,
    seed: int,
    budget: int,
    oracles: Dict[int, Dict[str, Any]],
    ref: Tuple[float, float, float],
    trace_rows: List[Dict[str, Any]],
) -> Dict[str, int]:
    rng = random.Random(seed * 1009 + hash(strategy) % 997)
    records: List[Dict[str, Any]] = []
    # Factorized statistics per parameter value for bandit strategies
    stats: Dict[str, Dict[int, List[float]]] = {
        k: {v: [] for v in SEARCH_SPACE[k]} for k in PARAM_KEYS
    }

    for step in range(budget):
        if strategy == "random" or step < 6:
            cfg = _sample_random_cfg(rng)
        elif strategy == "latency_only_ucb":
            cfg = {"table_bits": 11}
            for k in PARAM_KEYS:
                best_v, best_ucb = None, -1e9
                for v in SEARCH_SPACE[k]:
                    xs = stats[k][v]
                    if not xs:
                        ucb = 1e6 + rng.random()
                    else:
                        mean_r = sum(xs) / len(xs)
                        ucb = mean_r + 0.35 * math.sqrt(math.log(step + 2.0) / len(xs))
                    if ucb > best_ucb:
                        best_ucb, best_v = ucb, v
                cfg[k] = best_v
        elif strategy == "mo_thompson":
            cfg = {"table_bits": 11}
            for k in PARAM_KEYS:
                best_v, best_draw = None, -1e9
                for v in SEARCH_SPACE[k]:
                    xs = stats[k][v]
                    if not xs:
                        draw = rng.gauss(0.0, 1.0) + 1.0
                    else:
                        mean_r = sum(xs) / len(xs)
                        sd = max(0.05, float(np.std(xs)) if len(xs) > 1 else 0.25)
                        draw = rng.gauss(mean_r, sd / math.sqrt(len(xs)))
                    if draw > best_draw:
                        best_draw, best_v = draw, v
                cfg[k] = best_v
        elif strategy == "mo_nsga2":
            # Pick two parents from current non-dominated front (or top-4 by Pareto loss)
            objs = [(r["lat_us"], r["ret_b"], r["wr_b"]) for r in records]
            nd = [
                records[i] for i, oi in enumerate(objs)
                if not any(_is_dominated(oi, oj) for j, oj in enumerate(objs) if j != i)
            ]
            pool = nd if len(nd) >= 2 else sorted(records, key=lambda x: x["mo_loss"])[:4]
            p1, p2 = rng.sample(pool, min(2, len(pool))) if len(pool) >= 2 else (pool[0], pool[0])
            cfg = {"table_bits": 11}
            for k in PARAM_KEYS:
                cfg[k] = p1["cfg"][k] if rng.random() < 0.5 else p2["cfg"][k]
            # Mutate 1-2 parameters
            for mk in rng.sample(PARAM_KEYS, rng.choice([1, 2])):
                cfg[mk] = rng.choice(SEARCH_SPACE[mk])
        else:
            raise ValueError(strategy)

        lat, ret, wr, comp = _eval_train_multi_scale(kernel, cfg, seed, oracles)
        mo_loss = _pareto_chebyshev_loss(lat, ret, wr, ref)
        # Reward: higher is better
        reward = -(lat / max(ref[0], 1.0)) if strategy == "latency_only_ucb" else -mo_loss
        for k in PARAM_KEYS:
            stats[k][cfg[k]].append(reward)

        rec = {
            "cfg": cfg,
            "lat_us": lat,
            "ret_b": ret,
            "wr_b": wr,
            "mo_loss": mo_loss,
            "comp": comp,
        }
        records.append(rec)
        trace_rows.append({
            "seed": seed,
            "strategy": strategy,
            "step": step,
            "scales": "23040+61440",
            "rho_thresh_pct": cfg["rho_thresh_pct"],
            "headroom_pct": cfg["headroom_pct"],
            "damping_exp": cfg["damping_exp"],
            "hash_fn": cfg["hash_fn"],
            "tlb_bits": cfg["tlb_bits"],
            "ipc_ring_bits": cfg["ipc_ring_bits"],
            "lat_us": f"{lat:.3f}",
            "retained_bytes": int(round(ret)),
            "written_bytes": int(round(wr)),
            "mo_loss": f"{mo_loss:.4f}",
            "compactions": comp,
        })

    if strategy == "latency_only_ucb":
        return dict(min(records, key=lambda x: x["lat_us"])["cfg"])
    elif strategy == "random":
        return dict(min(records, key=lambda x: x["mo_loss"])["cfg"])
    elif strategy == "mo_thompson":
        return dict(min(records, key=lambda x: x["mo_loss"])["cfg"])
    else:
        return _select_pareto_knee(records, ref)


def run_experiment() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    cu_path = os.path.join(out_dir, "gno_v48_ipc_megakernel.cu")
    cu_sha = emit_v48_cuda_megakernel(cu_path)
    print(f"[v4.8] Emitted CUDA megakernel: {cu_path} (sha256={cu_sha}, physical_gpu_ready=false)")

    k = GnoV48NativeKernel()
    seeds = [1801, 1802]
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
        "headroom_pct": 120,
        "damping_exp": 85,
        "hash_fn": 0,
        "tlb_bits": 4,
        "ipc_ring_bits": 8,
    }

    try:
        for seed in seeds:
            train_oracles = {
                n: eval_ipc_python_oracle(n_ops=n, regime=0, seed=seed)
                for n in (23_040, 61_440)
            }
            ref = _eval_train_multi_scale(k, default_cfg, seed, train_oracles)[:3]
            best_cfgs[seed] = {}
            for strat in ("random", "latency_only_ucb", "mo_thompson", "mo_nsga2"):
                cfg = run_policy_search(k, strat, seed, budget, train_oracles, ref, search_rows)
                best_cfgs[seed][strat] = cfg
                print(
                    f"[Search seed={seed} strat={strat:16s}] "
                    f"rho={cfg['rho_thresh_pct']} hr={cfg['headroom_pct']} damp={cfg['damping_exp']} "
                    f"hfn={cfg['hash_fn']} tlb={cfg['tlb_bits']} ring={cfg['ipc_ring_bits']}"
                )

        # Unseen large-scale holdout evaluation (interleaved order per repeat)
        for seed in seeds:
            for reg_id, reg_name in regimes:
                orc = eval_ipc_python_oracle(n_ops=n_holdout, regime=reg_id, seed=seed)
                candidates = [
                    ("posix_pipe_criu", "posix_pipe_criu", 1, default_cfg),
                    ("v47_copy_ipc", "v47_copy_ipc_mp", 2, default_cfg),
                    ("v48_zerocopy_rho150", "gno_v48_zerocopy_mp", 2, default_cfg),
                    ("search_random", "gno_v48_zerocopy_mp", 2, best_cfgs[seed]["random"]),
                    ("search_latency_ucb", "gno_v48_zerocopy_mp", 2, best_cfgs[seed]["latency_only_ucb"]),
                    ("search_mo_thompson", "gno_v48_zerocopy_mp", 2, best_cfgs[seed]["mo_thompson"]),
                    ("search_mo_nsga2", "gno_v48_zerocopy_mp", 2, best_cfgs[seed]["mo_nsga2"]),
                ]
                for rep in range(repeats):
                    order = candidates if (rep % 2 == 0) else list(reversed(candidates))
                    for cname, mode_name, workers, cfg in order:
                        r = k.run_ipc_bench(
                            mode=mode_name, workers=workers, n_ops=n_holdout,
                            regime=reg_id, seed=seed, config=cfg,
                        )
                        assert r["read_xor_64"] == orc["read_xor_64"], f"{cname} read_xor mismatch"
                        assert r["ipc_xor_64"] == orc["ipc_xor_64"], f"{cname} ipc_xor mismatch"
                        assert r["recovered_xor_64"] == orc["recovered_xor_64"], f"{cname} rec_xor mismatch"
                        assert r["fault_cnt"] == orc["fault_cnt"], f"{cname} fault_cnt mismatch"
                        assert r["cap_fault_cnt"] == orc["cap_fault_cnt"], f"{cname} cap_fault_cnt mismatch"
                        assert r["ipc_msgs_committed"] == orc["ipc_msgs_committed"]
                        assert r["ipc_msgs_aborted"] == orc["ipc_msgs_aborted"]
                        if mode_name == "gno_v48_zerocopy_mp":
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
                            "ipc_payload_copied_bytes": r["ipc_payload_copied_bytes"],
                            "ipc_msgs_committed": r["ipc_msgs_committed"],
                            "ipc_msgs_aborted": r["ipc_msgs_aborted"],
                            "cap_fault_cnt": r["cap_fault_cnt"],
                            "compactions": r["compactions"],
                            "exec_rehashes": r["exec_rehashes"],
                            "recovery_rehashes": r["recovery_rehashes"],
                            "read_xor_hex": f"0x{r['read_xor_64']:016x}",
                            "ipc_xor_hex": f"0x{r['ipc_xor_64']:016x}",
                            "recovered_xor_hex": f"0x{r['recovered_xor_64']:016x}",
                        })
    finally:
        k.close()

    search_csv = os.path.join(out_dir, "search-v48.csv")
    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    meas_csv = os.path.join(out_dir, "measurements-v48.csv")
    with open(meas_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    s_sha = hashlib.sha256(open(search_csv, "rb").read()).hexdigest()[:12]
    m_sha = hashlib.sha256(open(meas_csv, "rb").read()).hexdigest()[:12]
    print(f"[v4.8] Saved search-v48.csv (sha256={s_sha}, rows={len(search_rows)})")
    print(f"[v4.8] Saved measurements-v48.csv (sha256={m_sha}, rows={len(meas_rows)})")

    # Summary table printout
    for _, reg_name in regimes:
        print(f"\n=== Unseen Holdout: {reg_name} (N={n_holdout}, E=8 ckpts, 18 samples/cand) ===")
        sub = [r for r in meas_rows if r["regime"] == reg_name]
        criu_p50 = float(np.percentile([float(r["elapsed_us"]) for r in sub if r["candidate"] == "posix_pipe_criu"], 50))
        for cname in [
            "posix_pipe_criu", "v47_copy_ipc", "v48_zerocopy_rho150",
            "search_random", "search_latency_ucb", "search_mo_thompson", "search_mo_nsga2",
        ]:
            cs = [r for r in sub if r["candidate"] == cname]
            el = [float(r["elapsed_us"]) for r in cs]
            ip = [float(r["ipc_us"]) for r in cs]
            ck = [float(r["ckpt_us"]) for r in cs]
            rc = [float(r["recover_us"]) for r in cs]
            ret = int(np.median([int(r["retained_bytes"]) for r in cs]))
            wr = int(np.median([int(r["written_bytes"]) for r in cs]))
            cp = int(np.median([int(r["ipc_payload_copied_bytes"]) for r in cs]))
            cmp_n = int(np.median([int(r["compactions"]) for r in cs]))
            p50, p95, p99 = np.percentile(el, [50, 95, 99])
            print(
                f"{cname:20s} | P50={p50:9.2f} P95={p95:9.2f} P99={p99:9.2f} "
                f"| ipc={np.median(ip):7.2f} ckpt={np.median(ck):7.2f} rec={np.median(rc):7.2f} "
                f"| sp={criu_p50/p50:5.2f}x | ret={ret:8d} wr={wr:9d} copy={cp:7d} comp={cmp_n:3d}"
            )


if __name__ == "__main__":
    run_experiment()
