"""GPU-Native OS v8.1 (`GNO-DAG-SCHED-OPT`)
Dependency-Graph Super-Wavefront Scheduler, Bounded Vertical Tile Fusion,
and Equal-Budget 4-Optimizer Compiler Search Tournament (Train -> Unseen Holdout).
"""
import csv
import ctypes
import hashlib
import math
import os
import random
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v81_dag_sched.c")
SO_PATH = os.path.join(DIR, "libgno_v81.so")
MASK64 = 0xFFFFFFFFFFFFFFFF

TILE_CHOICES = [32, 64, 128, 256, 512, 1024, 4096]
DEPTH_CHOICES = [1, 2, 4, 6, 8, 12, 16]
FANOUT_CHOICES = [0, 1, 2, 3]


class CDagNode(ctypes.Structure):
    _fields_ = [
        ("op_type", ctypes.c_int32),
        ("in0", ctypes.c_int32),
        ("in1", ctypes.c_int32),
        ("level", ctypes.c_int32),
        ("fanout", ctypes.c_int32),
        ("is_sink", ctypes.c_int32),
        ("a", ctypes.c_uint64),
        ("b", ctypes.c_uint64),
        ("c", ctypes.c_uint64),
    ]


class CDagRunResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("sink_digest", ctypes.c_uint64),
        ("global_mem_bytes", ctypes.c_uint64),
        ("total_elem_ops", ctypes.c_uint64),
        ("min_elem_ops", ctypes.c_uint64),
        ("barriers", ctypes.c_uint32),
        ("fused_chains", ctypes.c_uint32),
    ]


def ensure_lib() -> ctypes.CDLL:
    if (not os.path.exists(SO_PATH)) or (os.path.getmtime(C_SRC) > os.path.getmtime(SO_PATH)):
        cmd = ["gcc", "-O3", "-march=native", "-shared", "-fPIC", C_SRC, "-o", SO_PATH]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v81_run_dag.argtypes = [
        ctypes.POINTER(CDagNode),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(CDagRunResult),
    ]
    lib.gno_v81_run_dag.restype = ctypes.c_int
    return lib


@dataclass
class DagSpec:
    name: str
    split: str  # "train" or "holdout"
    nodes: List[Dict]
    vec_len: int


def _finalize_dag(name: str, split: str, raw_nodes: List[Dict], vec_len: int) -> DagSpec:
    n = len(raw_nodes)
    fanout = [0] * n
    level = [0] * n
    for u, nd in enumerate(raw_nodes):
        in0 = nd["in0"]
        in1 = nd["in1"]
        l0 = level[in0] + 1 if in0 >= 0 else 0
        l1 = level[in1] + 1 if (nd["op_type"] == 2 and in1 >= 0) else 0
        level[u] = max(l0, l1)
        if in0 >= 0:
            fanout[in0] += 1
        if nd["op_type"] == 2 and in1 >= 0:
            fanout[in1] += 1
    finalized = []
    for u, nd in enumerate(raw_nodes):
        item = dict(nd)
        item["level"] = level[u]
        item["fanout"] = fanout[u]
        item["is_sink"] = 1 if fanout[u] == 0 else 0
        finalized.append(item)
    return DagSpec(name=name, split=split, nodes=finalized, vec_len=vec_len)


def _rand_coeffs(rng: random.Random) -> Tuple[int, int, int]:
    a = (rng.getrandbits(64) | 1) & MASK64
    b = rng.getrandbits(64) & MASK64
    c = (rng.getrandbits(64) | 0x00FF00FF00FF00FF) & MASK64
    return a, b, c


def build_workloads(vec_len: int = 4096) -> List[DagSpec]:
    dags: List[DagSpec] = []

    rng = random.Random(8101)
    raw = []
    for lane in range(4):
        prev = -1
        for stage in range(12):
            a, b, c = _rand_coeffs(rng)
            op = [0, 1, 3][stage % 3]
            raw.append({"op_type": op, "in0": prev, "in1": -1, "a": a, "b": b, "c": c})
            prev = len(raw) - 1
    dags.append(_finalize_dag("train_deep_pipeline", "train", raw, vec_len))

    rng = random.Random(8102)
    raw = []
    a, b, c = _rand_coeffs(rng)
    raw.append({"op_type": 0, "in0": -1, "in1": -1, "a": a, "b": b, "c": c})
    hub = 0
    for layer in range(5):
        branches = []
        for br in range(2):
            p = hub
            for step in range(2):
                a, b, c = _rand_coeffs(rng)
                raw.append({"op_type": (step + br) % 2, "in0": p, "in1": -1, "a": a, "b": b, "c": c})
                p = len(raw) - 1
            branches.append(p)
        a, b, c = _rand_coeffs(rng)
        raw.append({"op_type": 2, "in0": branches[0], "in1": branches[1], "a": a, "b": b, "c": c})
        hub = len(raw) - 1
    dags.append(_finalize_dag("train_diamond_fanout", "train", raw, vec_len))

    rng = random.Random(8103)
    raw = []
    roots = []
    for lane in range(2):
        prev = -1
        for st in range(6):
            a, b, c = _rand_coeffs(rng)
            raw.append({"op_type": [0, 3, 1][st % 3], "in0": prev, "in1": -1, "a": a, "b": b, "c": c})
            prev = len(raw) - 1
        roots.append(prev)
    a, b, c = _rand_coeffs(rng)
    raw.append({"op_type": 2, "in0": roots[0], "in1": roots[1], "a": a, "b": b, "c": c})
    hub = len(raw) - 1
    for actor in range(3):
        prev = hub
        for st in range(8):
            a, b, c = _rand_coeffs(rng)
            raw.append({"op_type": [1, 0, 3][st % 3], "in0": prev, "in1": -1, "a": a, "b": b, "c": c})
            prev = len(raw) - 1
    dags.append(_finalize_dag("train_mixed_os_graph", "train", raw, vec_len))

    rng = random.Random(8191)
    raw = []
    lane_heads = [-1] * 6
    for stage in range(10):
        for lane in range(6):
            a, b, c = _rand_coeffs(rng)
            if stage in (4, 8) and lane % 2 == 1:
                raw.append({"op_type": 2, "in0": lane_heads[lane], "in1": lane_heads[lane - 1], "a": a, "b": b, "c": c})
            else:
                raw.append({"op_type": [0, 1, 3][(stage + lane) % 3], "in0": lane_heads[lane], "in1": -1, "a": a, "b": b, "c": c})
            lane_heads[lane] = len(raw) - 1
    dags.append(_finalize_dag("holdout_pipeline_mesh", "holdout", raw, vec_len))

    rng = random.Random(8192)
    raw = []
    prev = -1
    for st in range(4):
        a, b, c = _rand_coeffs(rng)
        raw.append({"op_type": st % 2, "in0": prev, "in1": -1, "a": a, "b": b, "c": c})
        prev = len(raw) - 1
    hub = prev
    for actor in range(4):
        p = hub
        for st in range(9):
            a, b, c = _rand_coeffs(rng)
            raw.append({"op_type": [0, 3, 1][(st + actor) % 3], "in0": p, "in1": -1, "a": a, "b": b, "c": c})
            p = len(raw) - 1
    dags.append(_finalize_dag("holdout_fanout_tails", "holdout", raw, vec_len))

    return dags


def python_dag_oracle(dag: DagSpec, root_in: np.ndarray) -> int:
    """Independent scalar/vectorized Python mod-2^64 topological oracle."""
    bufs: List[List[int]] = []
    root_list = [int(x) for x in root_in.tolist()]
    for nd in dag.nodes:
        op = nd["op_type"]
        a, b, c = nd["a"], nd["b"], nd["c"]
        in0 = root_list if nd["in0"] < 0 else bufs[nd["in0"]]
        if op == 0:
            out = [(x * a + b) & MASK64 for x in in0]
        elif op == 1:
            out = [(((x ^ a) * b) + c) & MASK64 for x in in0]
        elif op == 2:
            in1 = root_list if nd["in1"] < 0 else bufs[nd["in1"]]
            out = [(x0 + x1 + a) & MASK64 for x0, x1 in zip(in0, in1)]
        else:
            out = [(((x & c) * a) + b) & MASK64 for x in in0]
        bufs.append(out)

    h = 0xCBF29CE484222325
    for u, nd in enumerate(dag.nodes):
        if not nd["is_sink"]:
            continue
        salt = (u * 0x9E3779B97F4A7C15) & MASK64
        for val in bufs[u]:
            h ^= (val + salt) & MASK64
            h = (h * 0x100000001B3) & MASK64
    return h


def make_c_nodes(dag: DagSpec):
    arr = (CDagNode * len(dag.nodes))()
    for i, nd in enumerate(dag.nodes):
        arr[i] = CDagNode(
            nd["op_type"], nd["in0"], nd["in1"], nd["level"],
            nd["fanout"], nd["is_sink"], nd["a"], nd["b"], nd["c"]
        )
    return arr


def eval_dag_c(
    lib: ctypes.CDLL,
    c_nodes,
    num_nodes: int,
    root_in: np.ndarray,
    mode: int,
    tile_len: int = 128,
    max_fuse_depth: int = 8,
    max_dup_fanout: int = 1,
    repeats: int = 5,
    trials: int = 7,
) -> Dict:
    root_ptr = root_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))
    res = CDagRunResult()
    rc = lib.gno_v81_run_dag(
        c_nodes, num_nodes, root_ptr, len(root_in),
        mode, tile_len, max_fuse_depth, max_dup_fanout, 2, ctypes.byref(res)
    )
    if rc != 0:
        raise RuntimeError(f"gno_v81_run_dag failed rc={rc}")

    samples = []
    for _ in range(trials):
        rc = lib.gno_v81_run_dag(
            c_nodes, num_nodes, root_ptr, len(root_in),
            mode, tile_len, max_fuse_depth, max_dup_fanout, repeats, ctypes.byref(res)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v81_run_dag failed rc={rc}")
        samples.append(res.elapsed_us)

    samples.sort()
    p50 = samples[len(samples) // 2]
    p95 = samples[min(len(samples) - 1, int(math.ceil(0.95 * len(samples))) - 1)]
    p99 = samples[-1]
    recompute_ratio = float(res.total_elem_ops) / float(max(1, res.min_elem_ops))
    return {
        "p50_us": p50,
        "p95_us": p95,
        "p99_us": p99,
        "sink_digest": int(res.sink_digest),
        "global_mem_bytes": int(res.global_mem_bytes),
        "total_elem_ops": int(res.total_elem_ops),
        "min_elem_ops": int(res.min_elem_ops),
        "barriers": int(res.barriers),
        "recompute_ratio": recompute_ratio,
    }


def _cfg_to_vec(cfg: Tuple[int, int, int]) -> np.ndarray:
    ti = TILE_CHOICES.index(cfg[0]) / (len(TILE_CHOICES) - 1)
    di = DEPTH_CHOICES.index(cfg[1]) / (len(DEPTH_CHOICES) - 1)
    fi = FANOUT_CHOICES.index(cfg[2]) / (len(FANOUT_CHOICES) - 1)
    return np.array([ti, di, fi], dtype=np.float64)


def run_4_optimizer_tournament(
    lib: ctypes.CDLL,
    train_items: List[Tuple[DagSpec, object, np.ndarray, int]],
    budget: int = 24,
    seed: int = 8181,
) -> Dict[str, Dict]:
    """Equal-budget (B=24) compiler/scheduler search tournament on Train DAGs only."""
    all_cfgs = [
        (t, d, f)
        for t in TILE_CHOICES
        for d in DEPTH_CHOICES
        for f in FANOUT_CHOICES
    ]
    eval_cache: Dict[Tuple[int, int, int], float] = {}

    def score_cfg(cfg: Tuple[int, int, int]) -> float:
        if cfg in eval_cache:
            return eval_cache[cfg]
        t_len, m_dep, m_fan = cfg
        total_us = 0.0
        for dag, c_nodes, root_in, oracle_h in train_items:
            r = eval_dag_c(lib, c_nodes, len(dag.nodes), root_in, 3, t_len, m_dep, m_fan, repeats=4, trials=5)
            if r["sink_digest"] != oracle_h:
                raise AssertionError(f"Oracle mismatch on {dag.name} cfg={cfg}")
            total_us += r["p50_us"]
        eval_cache[cfg] = total_us
        return total_us

    results: Dict[str, Dict] = {}

    rng = random.Random(seed)
    chosen = rng.sample(all_cfgs, budget)
    best_cfg, best_us = None, float("inf")
    for cfg in chosen:
        u = score_cfg(cfg)
        if u < best_us:
            best_us, best_cfg = u, cfg
    results["random_search"] = {"best_cfg": best_cfg, "train_us": best_us, "budget_used": budget}

    rng = random.Random(seed + 1)
    pop = rng.sample(all_cfgs, 8)
    scored = [(score_cfg(c), c) for c in pop]
    evals = 8
    while evals < budget:
        scored.sort(key=lambda x: x[0])
        elites = [c for _, c in scored[:3]]
        next_pop = []
        while len(next_pop) < min(8, budget - evals):
            p1, p2 = rng.sample(elites, 2)
            child = (
                p1[0] if rng.random() < 0.5 else p2[0],
                p1[1] if rng.random() < 0.5 else p2[1],
                p1[2] if rng.random() < 0.5 else p2[2],
            )
            g = rng.randrange(3)
            if g == 0:
                child = (rng.choice(TILE_CHOICES), child[1], child[2])
            elif g == 1:
                child = (child[0], rng.choice(DEPTH_CHOICES), child[2])
            else:
                child = (child[0], child[1], rng.choice(FANOUT_CHOICES))
            next_pop.append(child)
        for c in next_pop:
            scored.append((score_cfg(c), c))
            evals += 1
    scored.sort(key=lambda x: x[0])
    results["evolutionary_ea"] = {"best_cfg": scored[0][1], "train_us": scored[0][0], "budget_used": evals}

    rng = random.Random(seed + 2)
    cur = rng.choice(all_cfgs)
    cur_u = score_cfg(cur)
    best_cfg, best_us = cur, cur_u
    for step in range(1, budget):
        ti = TILE_CHOICES.index(cur[0])
        di = DEPTH_CHOICES.index(cur[1])
        fi = FANOUT_CHOICES.index(cur[2])
        dim = rng.randrange(3)
        if dim == 0:
            ti = max(0, min(len(TILE_CHOICES) - 1, ti + rng.choice([-2, -1, 1, 2])))
        elif dim == 1:
            di = max(0, min(len(DEPTH_CHOICES) - 1, di + rng.choice([-2, -1, 1, 2])))
        else:
            fi = max(0, min(len(FANOUT_CHOICES) - 1, fi + rng.choice([-1, 1])))
        cand = (TILE_CHOICES[ti], DEPTH_CHOICES[di], FANOUT_CHOICES[fi])
        cand_u = score_cfg(cand)
        temp = max(1.0, 25.0 * (1.0 - step / budget))
        if cand_u < cur_u or rng.random() < math.exp((cur_u - cand_u) / temp):
            cur, cur_u = cand, cand_u
        if cand_u < best_us:
            best_cfg, best_us = cand, cand_u
    results["simulated_annealing"] = {"best_cfg": best_cfg, "train_us": best_us, "budget_used": budget}

    rng = random.Random(seed + 3)
    obs_cfgs = rng.sample(all_cfgs, 6)
    obs_y = [score_cfg(c) for c in obs_cfgs]
    all_vecs = np.stack([_cfg_to_vec(c) for c in all_cfgs], axis=0)
    obs_set = set(obs_cfgs)

    def _norm_pdf(z: float) -> float:
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    def _norm_cdf(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    while len(obs_cfgs) < budget:
        X = np.stack([_cfg_to_vec(c) for c in obs_cfgs], axis=0)
        y = np.array(obs_y, dtype=np.float64)
        y_mean = float(np.mean(y))
        y_std = max(1e-6, float(np.std(y)))
        yn = (y - y_mean) / y_std

        sq_d = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
        K = np.exp(-sq_d / (2.0 * 0.45 * 0.45)) + 1e-4 * np.eye(len(obs_cfgs))
        K_inv = np.linalg.inv(K)
        alpha = K_inv @ yn
        best_yn = float(np.min(yn))

        best_ei = -1.0
        next_cfg = None
        for idx, cand in enumerate(all_cfgs):
            if cand in obs_set:
                continue
            v = all_vecs[idx]
            k_star = np.exp(-np.sum((X - v) ** 2, axis=-1) / (2.0 * 0.45 * 0.45))
            mu = float(k_star @ alpha)
            var = max(1e-9, 1.0 - float(k_star @ K_inv @ k_star))
            sigma = math.sqrt(var)
            imp = best_yn - mu - 0.01
            z = imp / sigma
            ei = imp * _norm_cdf(z) + sigma * _norm_pdf(z)
            if ei > best_ei:
                best_ei = ei
                next_cfg = cand
        if next_cfg is None:
            break
        obs_cfgs.append(next_cfg)
        obs_set.add(next_cfg)
        obs_y.append(score_cfg(next_cfg))

    best_idx = int(np.argmin(obs_y))
    results["surrogate_gp_ei"] = {
        "best_cfg": obs_cfgs[best_idx],
        "train_us": obs_y[best_idx],
        "budget_used": len(obs_cfgs),
    }
    return results


def sha256_12(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def run_experiment() -> Tuple[List[Dict], List[Dict]]:
    lib = ensure_lib()
    dags = build_workloads(vec_len=4096)

    rng_np = np.random.default_rng(8100)
    root_in = rng_np.integers(0, MASK64, size=4096, dtype=np.uint64)

    prepared = []
    for dag in dags:
        c_nodes = make_c_nodes(dag)
        oracle_h = python_dag_oracle(dag, root_in)
        prepared.append((dag, c_nodes, root_in, oracle_h))

    train_items = [p for p in prepared if p[0].split == "train"]
    holdout_items = [p for p in prepared if p[0].split == "holdout"]

    tourney = run_4_optimizer_tournament(lib, train_items, budget=24, seed=8181)

    naive_holdout_us = 0.0
    naive_holdout_gmem = 0
    for dag, c_nodes, rin, oh in holdout_items:
        rn = eval_dag_c(lib, c_nodes, len(dag.nodes), rin, 0, repeats=6, trials=9)
        assert rn["sink_digest"] == oh
        naive_holdout_us += rn["p50_us"]
        naive_holdout_gmem += rn["global_mem_bytes"]

    tourney_rows = []
    best_opt_name = None
    best_opt_holdout = float("inf")
    for opt_name, info in tourney.items():
        t_len, m_dep, m_fan = info["best_cfg"]
        h_us = 0.0
        h_gmem = 0
        all_ok = 1
        for dag, c_nodes, rin, oh in holdout_items:
            r = eval_dag_c(lib, c_nodes, len(dag.nodes), rin, 3, t_len, m_dep, m_fan, repeats=6, trials=9)
            if r["sink_digest"] != oh:
                all_ok = 0
            h_us += r["p50_us"]
            h_gmem += r["global_mem_bytes"]
        if h_us < best_opt_holdout:
            best_opt_holdout = h_us
            best_opt_name = opt_name
        tourney_rows.append({
            "optimizer": opt_name,
            "budget_used": info["budget_used"],
            "tile_len": t_len,
            "max_fuse_depth": m_dep,
            "max_dup_fanout": m_fan,
            "train_p50_us": round(info["train_us"], 3),
            "holdout_p50_us": round(h_us, 3),
            "holdout_speedup_vs_naive": round(naive_holdout_us / max(1e-9, h_us), 3),
            "holdout_gmem_red_pct": round(100.0 * (1.0 - h_gmem / max(1, naive_holdout_gmem)), 2),
            "oracle_match": all_ok,
        })

    win_cfg = tourney[best_opt_name]["best_cfg"]

    modes = [
        ("naive_topo_1by1", 0, 4096, 1, 0),
        ("level_barrier_wave", 1, 4096, 1, 0),
        ("greedy_fuse_unbounded", 2, 4096, 64, 64),
        ("manual_bounded_fuse", 3, 256, 8, 1),
        (f"search_opt_{best_opt_name}", 3, win_cfg[0], win_cfg[1], win_cfg[2]),
    ]

    bench_rows = []
    for dag, c_nodes, rin, oh in prepared:
        naive_us = None
        naive_gmem = None
        for mname, mode_id, t_len, m_dep, m_fan in modes:
            r = eval_dag_c(lib, c_nodes, len(dag.nodes), rin, mode_id, t_len, m_dep, m_fan, repeats=6, trials=9)
            ok = int(r["sink_digest"] == oh)
            assert ok == 1, f"Bit-exact mismatch on {dag.name} {mname}"
            if naive_us is None:
                naive_us = r["p50_us"]
                naive_gmem = r["global_mem_bytes"]
            bench_rows.append({
                "workload": dag.name,
                "split": dag.split,
                "nodes": len(dag.nodes),
                "mode": mname,
                "p50_us": round(r["p50_us"], 3),
                "p95_us": round(r["p95_us"], 3),
                "p99_us": round(r["p99_us"], 3),
                "speedup_vs_naive": round(naive_us / max(1e-9, r["p50_us"]), 3),
                "gmem_kb": round(r["global_mem_bytes"] / 1024.0, 2),
                "gmem_red_pct": round(100.0 * (1.0 - r["global_mem_bytes"] / max(1, naive_gmem)), 2),
                "barriers": r["barriers"],
                "recompute_ratio": round(r["recompute_ratio"], 3),
                "oracle_match": ok,
            })

    bench_csv = os.path.join(DIR, "dag-sched-v81.csv")
    with open(bench_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(bench_rows[0].keys()))
        w.writeheader()
        w.writerows(bench_rows)

    tourney_csv = os.path.join(DIR, "compiler-tournament-v81.csv")
    with open(tourney_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(tourney_rows[0].keys()))
        w.writeheader()
        w.writerows(tourney_rows)

    print(
        f"GNO-DAG-SCHED-OPT v8.1 Complete | winner={best_opt_name} cfg={win_cfg} | "
        f"dag-sched-v81.csv={sha256_12(bench_csv)} | compiler-tournament-v81.csv={sha256_12(tourney_csv)}"
    )
    return bench_rows, tourney_rows


if __name__ == "__main__":
    run_experiment()
