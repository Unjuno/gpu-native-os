"""GPU-Native OS v5.0 Experiment: Persistent Worker Pool, Zero-Alloc Slab-Arena Recovery & Multi-Fidelity Search."""
import csv
import hashlib
import math
import os
import random
from typing import Any, Dict, List, Tuple
import numpy as np

from experiments.v50.runtime import (
    GnoV50NativeKernel,
    eval_arena_python_oracle,
    emit_v50_cuda_megakernel,
)

SEARCH_SPACE = {
    "promote_thresh": [8, 16, 32, 64, 999],
    "rho_thresh_pct": [125, 150, 200, 999],
    "pre_promote_rec": [0, 1],
    "headroom_pct": [105, 120, 140],
    "hash_fn": [0, 1, 2],
    "ipc_ring_bits": [6, 8, 10],
}
PARAM_KEYS = list(SEARCH_SPACE.keys())


def _sample_random_cfg(rng: random.Random) -> Dict[str, int]:
    cfg = {k: rng.choice(SEARCH_SPACE[k]) for k in PARAM_KEYS}
    cfg["table_bits"] = 11
    return cfg


def _eval_scales(
    kernel: GnoV50NativeKernel,
    cfg: Dict[str, int],
    seed: int,
    scales: Tuple[int, ...],
    oracles: Dict[int, Dict[str, Any]],
) -> Tuple[float, float, float, int]:
    lat_sum, ret_sum, wr_sum, prom_sum = 0.0, 0.0, 0.0, 0
    for n_ops in scales:
        r = kernel.run_arena_bench(
            mode="v50_arena_mp_rec", workers=2, n_ops=n_ops, regime=0, seed=seed, config=cfg
        )
        orc = oracles[n_ops]
        assert r["read_xor_64"] == orc["read_xor_64"], "train read_xor mismatch"
        assert r["ipc_xor_64"] == orc["ipc_xor_64"], "train ipc_xor mismatch"
        assert r["recovered_xor_64"] == orc["recovered_xor_64"], "train rec_xor mismatch"
        assert r["cap_fault_cnt"] == orc["cap_fault_cnt"], "train cap_fault mismatch"
        assert r["ipc_payload_copied_bytes"] == 0
        assert r["recovery_rehashes"] == 0
        assert r["recovery_alloc_calls"] == 0
        lat_sum += r["elapsed_us"]
        ret_sum += float(r["retained_bytes"])
        wr_sum += float(r["written_bytes"])
        prom_sum += int(r["pages_promoted_exec"]) + int(r["pages_promoted_rec"])
    k = float(len(scales))
    return lat_sum / k, ret_sum / k, wr_sum / k, prom_sum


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
    kernel: GnoV50NativeKernel,
    strategy: str,
    seed: int,
    budget: int,
    oracles: Dict[int, Dict[str, Any]],
    refs: Dict[str, Tuple[float, float, float]],
    trace_rows: List[Dict[str, Any]],
) -> Dict[str, int]:
    rng = random.Random(seed * 1019 + hash(strategy) % 983)
    records: List[Dict[str, Any]] = []
    stats: Dict[str, Dict[int, List[float]]] = {
        k: {v: [] for v in SEARCH_SPACE[k]} for k in PARAM_KEYS
    }

    if strategy == "mo_mf_thompson":
        step_id = 0
        s1_recs = []
        for s in range(24):
            if s < 8:
                cfg = _sample_random_cfg(rng)
            else:
                cfg = {"table_bits": 11}
                for k in PARAM_KEYS:
                    best_v, best_d = None, -1e9
                    for v in SEARCH_SPACE[k]:
                        xs = stats[k][v]
                        if not xs:
                            draw = rng.gauss(0.0, 1.0) + 1.0
                        else:
                            mean_r = sum(xs) / len(xs)
                            sd = max(0.04, float(np.std(xs)) if len(xs) > 1 else 0.20)
                            draw = rng.gauss(mean_r, sd / math.sqrt(len(xs)))
                        if draw > best_d:
                            best_d, best_v = draw, v
                    cfg[k] = best_v
            lat, ret, wr, prom = _eval_scales(kernel, cfg, seed, (15_360,), oracles)
            mo_loss = _pareto_loss(lat, ret, wr, refs["low"])
            for k in PARAM_KEYS:
                stats[k][cfg[k]].append(-mo_loss)
            s1_recs.append({"cfg": cfg, "lat_us": lat, "ret_b": ret, "wr_b": wr, "mo_loss": mo_loss})
            trace_rows.append({
                "seed": seed, "strategy": strategy, "step": step_id, "stage": "low_15360",
                "promote_thresh": cfg["promote_thresh"], "rho_thresh_pct": cfg["rho_thresh_pct"],
                "pre_promote_rec": cfg["pre_promote_rec"], "headroom_pct": cfg["headroom_pct"],
                "hash_fn": cfg["hash_fn"], "ipc_ring_bits": cfg["ipc_ring_bits"],
                "lat_us": f"{lat:.3f}", "retained_bytes": int(round(ret)),
                "written_bytes": int(round(wr)), "mo_loss": f"{mo_loss:.4f}", "pages_promoted": prom,
            })
            step_id += 1

        seen = set()
        top6 = []
        for r in sorted(s1_recs, key=lambda x: x["mo_loss"]):
            key = tuple(r["cfg"][k] for k in PARAM_KEYS)
            if key not in seen:
                seen.add(key)
                top6.append(r["cfg"])
            if len(top6) >= 6:
                break

        s2_recs = []
        for cfg in top6:
            lat, ret, wr, prom = _eval_scales(kernel, cfg, seed, (30_720,), oracles)
            mo_loss = _pareto_loss(lat, ret, wr, refs["mid"])
            s2_recs.append({"cfg": cfg, "lat_us": lat, "ret_b": ret, "wr_b": wr, "mo_loss": mo_loss})
            trace_rows.append({
                "seed": seed, "strategy": strategy, "step": step_id, "stage": "mid_30720",
                "promote_thresh": cfg["promote_thresh"], "rho_thresh_pct": cfg["rho_thresh_pct"],
                "pre_promote_rec": cfg["pre_promote_rec"], "headroom_pct": cfg["headroom_pct"],
                "hash_fn": cfg["hash_fn"], "ipc_ring_bits": cfg["ipc_ring_bits"],
                "lat_us": f"{lat:.3f}", "retained_bytes": int(round(ret)),
                "written_bytes": int(round(wr)), "mo_loss": f"{mo_loss:.4f}", "pages_promoted": prom,
            })
            step_id += 1

        top3 = [r["cfg"] for r in sorted(s2_recs, key=lambda x: x["mo_loss"])[:3]]
        best_cfg, best_med_loss = top3[0], float("inf")
        for cfg in top3:
            losses = []
            for rep in range(3):
                lat, ret, wr, prom = _eval_scales(kernel, cfg, seed, (23_040, 61_440), oracles)
                mo_loss = _pareto_loss(lat, ret, wr, refs["full"])
                losses.append(mo_loss)
                trace_rows.append({
                    "seed": seed, "strategy": strategy, "step": step_id, "stage": f"full_rep{rep}",
                    "promote_thresh": cfg["promote_thresh"], "rho_thresh_pct": cfg["rho_thresh_pct"],
                    "pre_promote_rec": cfg["pre_promote_rec"], "headroom_pct": cfg["headroom_pct"],
                    "hash_fn": cfg["hash_fn"], "ipc_ring_bits": cfg["ipc_ring_bits"],
                    "lat_us": f"{lat:.3f}", "retained_bytes": int(round(ret)),
                    "written_bytes": int(round(wr)), "mo_loss": f"{mo_loss:.4f}", "pages_promoted": prom,
                })
                step_id += 1
            med_loss = float(np.median(losses))
            if med_loss < best_med_loss:
                best_med_loss = med_loss
                best_cfg = dict(cfg)
        return best_cfg

    ref_full = refs["full"]
    for step in range(budget):
        if strategy == "random" or step < 6:
            cfg = _sample_random_cfg(rng)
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

        lat, ret, wr, prom = _eval_scales(kernel, cfg, seed, (23_040, 61_440), oracles)
        mo_loss = _pareto_loss(lat, ret, wr, ref_full)
        for k in PARAM_KEYS:
            stats[k][cfg[k]].append(-mo_loss)
        records.append({"cfg": cfg, "lat_us": lat, "ret_b": ret, "wr_b": wr, "mo_loss": mo_loss})
        trace_rows.append({
            "seed": seed, "strategy": strategy, "step": step, "stage": "full_23040+61440",
            "promote_thresh": cfg["promote_thresh"], "rho_thresh_pct": cfg["rho_thresh_pct"],
            "pre_promote_rec": cfg["pre_promote_rec"], "headroom_pct": cfg["headroom_pct"],
            "hash_fn": cfg["hash_fn"], "ipc_ring_bits": cfg["ipc_ring_bits"],
            "lat_us": f"{lat:.3f}", "retained_bytes": int(round(ret)),
            "written_bytes": int(round(wr)), "mo_loss": f"{mo_loss:.4f}", "pages_promoted": prom,
        })

    if strategy in ("random", "mo_thompson"):
        return dict(min(records, key=lambda x: x["mo_loss"])["cfg"])
    return _select_knee(records, ref_full)


def run_experiment() -> None:
    out_dir = os.path.dirname(os.path.abspath(__file__))
    cu_path = os.path.join(out_dir, "gno_v50_arena_megakernel.cu")
    cu_sha = emit_v50_cuda_megakernel(cu_path)
    print(f"[v5.0] Emitted CUDA megakernel: {cu_path} (sha256={cu_sha}, physical_gpu_ready=false)")

    k = GnoV50NativeKernel()
    seeds = [2001, 2002]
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
        "pre_promote_rec": 1,
        "headroom_pct": 120,
        "hash_fn": 0,
        "ipc_ring_bits": 8,
    }
    v49_cfg = dict(default_cfg, pre_promote_rec=0)

    try:
        for seed in seeds:
            train_oracles = {
                n: eval_arena_python_oracle(n_ops=n, regime=0, seed=seed)
                for n in (15_360, 23_040, 30_720, 61_440)
            }
            refs = {
                "low": _eval_scales(k, default_cfg, seed, (15_360,), train_oracles)[:3],
                "mid": _eval_scales(k, default_cfg, seed, (30_720,), train_oracles)[:3],
                "full": _eval_scales(k, default_cfg, seed, (23_040, 61_440), train_oracles)[:3],
            }
            best_cfgs[seed] = {}
            for strat in ("random", "mo_thompson", "mo_nsga2", "mo_mf_thompson"):
                cfg = run_policy_search(k, strat, seed, budget, train_oracles, refs, search_rows)
                best_cfgs[seed][strat] = cfg
                print(
                    f"[Search seed={seed} strat={strat:15s}] "
                    f"pth={cfg['promote_thresh']:3d} pre={cfg['pre_promote_rec']} "
                    f"rho={cfg['rho_thresh_pct']:3d} hr={cfg['headroom_pct']} "
                    f"hfn={cfg['hash_fn']} ring={cfg['ipc_ring_bits']}"
                )

        for seed in seeds:
            for reg_id, reg_name in regimes:
                orc = eval_arena_python_oracle(n_ops=n_holdout, regime=reg_id, seed=seed)
                candidates = [
                    ("posix_pipe_criu", "posix_pipe_criu", 1, default_cfg),
                    ("v49_alloc_p32", "v49_alloc_mp_rec", 2, v49_cfg),
                    ("v50_arena_p32", "v50_arena_mp_rec", 2, default_cfg),
                    ("search_random", "v50_arena_mp_rec", 2, best_cfgs[seed]["random"]),
                    ("search_mo_thompson", "v50_arena_mp_rec", 2, best_cfgs[seed]["mo_thompson"]),
                    ("search_mo_nsga2", "v50_arena_mp_rec", 2, best_cfgs[seed]["mo_nsga2"]),
                    ("search_mo_mf_thompson", "v50_arena_mp_rec", 2, best_cfgs[seed]["mo_mf_thompson"]),
                ]
                for rep in range(repeats):
                    order = candidates if (rep % 2 == 0) else list(reversed(candidates))
                    for cname, mode_name, workers, cfg in order:
                        r = k.run_arena_bench(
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
                        if mode_name == "v50_arena_mp_rec":
                            assert r["recovery_alloc_calls"] == 0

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
                            "recovery_alloc_calls": r["recovery_alloc_calls"],
                            "compactions": r["compactions"],
                            "exec_rehashes": r["exec_rehashes"],
                            "recovery_rehashes": r["recovery_rehashes"],
                            "read_xor_hex": f"0x{r['read_xor_64']:016x}",
                            "ipc_xor_hex": f"0x{r['ipc_xor_64']:016x}",
                            "recovered_xor_hex": f"0x{r['recovered_xor_64']:016x}",
                        })
    finally:
        k.close()

    search_csv = os.path.join(out_dir, "search-v50.csv")
    with open(search_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    meas_csv = os.path.join(out_dir, "measurements-v50.csv")
    with open(meas_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        w.writeheader()
        w.writerows(meas_rows)

    s_sha = hashlib.sha256(open(search_csv, "rb").read()).hexdigest()[:12]
    m_sha = hashlib.sha256(open(meas_csv, "rb").read()).hexdigest()[:12]
    print(f"[v5.0] Saved search-v50.csv (sha256={s_sha}, rows={len(search_rows)})")
    print(f"[v5.0] Saved measurements-v50.csv (sha256={m_sha}, rows={len(meas_rows)})")

    for _, reg_name in regimes:
        print(f"\n=== Unseen Holdout: {reg_name} (N={n_holdout}, E=8 ckpts, 18 samples/cand) ===")
        sub = [r for r in meas_rows if r["regime"] == reg_name]
        criu_p50 = float(np.percentile([float(r["elapsed_us"]) for r in sub if r["candidate"] == "posix_pipe_criu"], 50))
        for cname in [
            "posix_pipe_criu", "v49_alloc_p32", "v50_arena_p32",
            "search_random", "search_mo_thompson", "search_mo_nsga2", "search_mo_mf_thompson",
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
            al = int(np.median([int(r["recovery_alloc_calls"]) for r in cs]))
            p50, p95, p99 = np.percentile(el, [50, 95, 99])
            print(
                f"{cname:22s} | P50={p50:9.2f} P95={p95:9.2f} P99={p99:9.2f} "
                f"| ipc={np.median(ip):7.2f} ckpt={np.median(ck):7.2f} rec={np.median(rc):7.2f} "
                f"| sp={criu_p50/p50:5.2f}x | ret={ret:8d} wr={wr:9d} prom={pe:3d}/{pr:3d} rec_alloc={al:3d}"
            )


if __name__ == "__main__":
    run_experiment()
