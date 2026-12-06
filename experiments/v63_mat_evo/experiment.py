"""GPU-Native OS v6.3 (`GNO-MAT-EVO`) Experiment Suite."""
import csv
import hashlib
import json
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

from experiments.v63_mat_evo.runtime import (
    DEFAULT_V63_CFG,
    EXEC_AUTO,
    EXEC_DENSE,
    EXEC_SCALAR,
    EXEC_SPARSE,
    OP_ADD32,
    OP_ADD64,
    OP_ADDI64,
    OP_COPY,
    OP_HALT,
    OP_LD64,
    OP_MACI64,
    OP_MOVI,
    OP_MULI64,
    OP_SHR64,
    OP_ST64,
    OP_SUB64,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    OP_XOR64,
    GnoV63NativeKernel,
    emit_v63_cuda_megakernel,
    emit_v63_wgsl_kernel,
    eval_mat_evo_python_oracle,
    verify_formal_ring_equivalence_sympy,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SEARCH_SPACE: Dict[str, List[int]] = {
    "exec_mode": [EXEC_DENSE, EXEC_SPARSE, EXEC_AUTO],
    "fusion_window": [2, 4, 8, 16, 32],
    "sparsity_pct": [15, 30, 50, 100],
    "batch_size": [8, 16, 32, 64],
    "simd_width": [1, 4, 8],
    "workers": [1, 2],
}
PARAM_NAMES = list(SEARCH_SPACE.keys())


def gen_synthetic_program(seed: int, style: str, length: int = 96) -> List[Tuple[int, int, int, int, int]]:
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int, int]] = []
    affine_ops = [OP_ADD64, OP_SUB64, OP_ADDI64, OP_MULI64, OP_MACI64, OP_COPY, OP_MOVI]
    nonlin_ops = [OP_ADD32, OP_XOR64, OP_SHR64]

    for i in range(length):
        if style == "deep_fused_linear":
            if i > 0 and i % 32 == 0:
                prog.append((rng.choice(nonlin_ops), rng.randrange(16), rng.randrange(16), rng.randrange(16), rng.randint(1, 31)))
            else:
                op = rng.choice(affine_ops)
                rd = rng.randrange(8) if (i % 3 != 0) else rng.randrange(16)
                rs1 = rng.randrange(8) if (i % 2 == 0) else rng.randrange(16)
                rs2 = rng.randrange(8)
                imm = rng.choice([-7, -1, 1, 3, 5, 17, 255, 0x10001])
                prog.append((op, rd, rs1, rs2, imm))
        elif style == "mixed_tx_memory":
            mod = i % 12
            if mod == 0:
                prog.append((OP_TX_BEGIN, 0, 0, 0, 0))
            elif mod == 1:
                prog.append((OP_LD64, rng.randrange(8), rng.randrange(8), 0, rng.randint(0, 63)))
            elif mod == 9:
                prog.append((OP_ST64, 0, rng.randrange(8), rng.randrange(8), rng.randint(0, 63)))
            elif mod == 10:
                prog.append((OP_TX_ABORT if (i % 24 == 10) else OP_TX_COMMIT, 0, 0, 0, 0))
            elif mod == 11:
                prog.append((rng.choice(nonlin_ops), rng.randrange(8), rng.randrange(8), rng.randrange(8), rng.randint(1, 15)))
            else:
                op = rng.choice(affine_ops)
                prog.append((op, rng.randrange(8), rng.randrange(8), rng.randrange(8), rng.randint(-15, 31)))
        else:
            if i % 16 == 14:
                prog.append((OP_TX_BEGIN, 0, 0, 0, 0))
                prog.append((OP_ST64, 0, rng.randrange(4), rng.randrange(8), rng.randint(0, 31)))
                prog.append((OP_TX_ABORT if (i % 32 == 14) else OP_TX_COMMIT, 0, 0, 0, 0))
            elif i % 16 == 15:
                prog.append((rng.choice(nonlin_ops), rng.randrange(16), rng.randrange(16), rng.randrange(16), rng.randint(1, 31)))
            else:
                op = rng.choice(affine_ops)
                rd = rng.randrange(6)
                rs1 = rng.randrange(6)
                rs2 = rng.randrange(6)
                prog.append((op, rd, rs1, rs2, rng.choice([-3, 1, 3, 7, 13, 65537])))
    prog.append((OP_HALT, 0, 0, 0, 0))
    return prog


def run_property_fuzzing(k: GnoV63NativeKernel, n_programs: int = 100) -> Tuple[int, List[Dict[str, Any]]]:
    counterexamples: List[Dict[str, Any]] = []
    styles = ("sparse_affine_os_kernel", "deep_fused_linear", "mixed_tx_memory")
    for idx in range(n_programs):
        style = styles[idx % len(styles)]
        prog = gen_synthetic_program(seed=7000 + idx, style=style, length=32)
        ref = eval_mat_evo_python_oracle(prog, num_procs=8, seed=500 + idx)
        for mode in (EXEC_SCALAR, EXEC_DENSE, EXEC_SPARSE, EXEC_AUTO):
            cfg = dict(DEFAULT_V63_CFG, exec_mode=mode, fusion_window=16, batch_size=8, workers=1)
            got = k.run_batch(prog, num_procs=8, seed=500 + idx, config=cfg)
            if (
                got["reg_xor_64"] != ref["reg_xor_64"]
                or got["mem_xor_64"] != ref["mem_xor_64"]
                or got["total_tx_aborts"] != ref["total_tx_aborts"]
            ):
                counterexamples.append({"idx": idx, "style": style, "mode": mode, "got": got, "ref": ref})
    return len(counterexamples), counterexamples


def _encode_compact(cfg: Dict[str, int]) -> List[float]:
    return [
        1.0,
        1.0 if cfg["exec_mode"] == EXEC_SPARSE else 0.0,
        1.0 if cfg["exec_mode"] == EXEC_AUTO else 0.0,
        (math.log2(float(cfg["fusion_window"])) - 3.0) / 2.0,
        (cfg["sparsity_pct"] - 50.0) / 50.0,
        (math.log2(float(cfg["batch_size"])) - 4.5) / 1.5,
        (cfg["simd_width"] - 4.0) / 4.0,
        float(cfg["workers"]) - 1.5,
    ]


class CompactNIG:
    def __init__(self, d: int, lam0: float = 2.0):
        self.d = d
        self.mu = [0.0] * d
        self.V = [[(1.0 / lam0) if i == j else 0.0 for j in range(d)] for i in range(d)]
        self.a = 2.0
        self.b = 2.0 * (0.05 ** 2)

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

    def lcb(self, phi: List[float], beta: float = 1.0) -> float:
        mean = sum(phi[j] * self.mu[j] for j in range(self.d))
        v_phi = [sum(row[j] * phi[j] for j in range(self.d)) for row in self.V]
        var = (self.b / max(self.a, 1e-9)) * (1.0 + sum(phi[j] * v_phi[j] for j in range(self.d)))
        return mean - beta * math.sqrt(max(var, 1e-12))


def _rand_cfg(rng: random.Random) -> Dict[str, int]:
    return {p: rng.choice(SEARCH_SPACE[p]) for p in PARAM_NAMES}


def _mutate(rng: random.Random, cfg: Dict[str, int], steps: int = 1) -> Dict[str, int]:
    out = dict(cfg)
    for _ in range(steps):
        p = rng.choice(PARAM_NAMES)
        out[p] = rng.choice(SEARCH_SPACE[p])
    return out


def _eval_train_loss(k: GnoV63NativeKernel, cfg: Dict[str, int], train_progs: List[Any], base_lat: List[float]) -> float:
    losses = []
    for idx, prog in enumerate(train_progs):
        r = k.run_batch(prog, num_procs=128, seed=1001 + idx, config=cfg)
        losses.append(math.log(max(r["elapsed_us"], 1.0) / max(base_lat[idx], 1.0)))
    return 0.5 * (sum(losses) / len(losses)) + 0.5 * max(losses)


def run_search_comparison(
    k: GnoV63NativeKernel, seeds: List[int], budget: int = 24
) -> Tuple[Dict[Tuple[int, str], Dict[str, int]], List[Dict[str, Any]], Dict[str, float]]:
    train_progs = [
        gen_synthetic_program(seed=1001, style="sparse_affine_os_kernel", length=96),
        gen_synthetic_program(seed=1002, style="deep_fused_linear", length=96),
    ]
    base_lat = [k.run_batch(p, num_procs=128, seed=1001 + i, config=DEFAULT_V63_CFG)["elapsed_us"] for i, p in enumerate(train_progs)]

    winners: Dict[Tuple[int, str], Dict[str, int]] = {}
    rows: List[Dict[str, Any]] = []
    wall_ms: Dict[str, float] = {"evo_es_mu_lambda": 0.0, "bayes_nig_ucb": 0.0, "random_search": 0.0}

    for seed in seeds:
        t0 = time.perf_counter()
        rng = random.Random(seed * 17 + 1)
        pop: List[Tuple[float, Dict[str, int]]] = []
        for ev in range(6):
            c = dict(DEFAULT_V63_CFG) if ev == 0 else _rand_cfg(rng)
            loss = _eval_train_loss(k, c, train_progs, base_lat)
            pop.append((loss, c))
            rows.append({"seed": seed, "method": "evo_es_mu_lambda", "eval": ev, "loss": round(loss, 4), **c})
        ev_idx = 6
        while ev_idx < budget:
            pop.sort(key=lambda x: x[0])
            elites = pop[:4]
            offspring: List[Tuple[float, Dict[str, int]]] = []
            for _ in range(min(4, budget - ev_idx)):
                parent = rng.choice(elites)[1]
                child = _mutate(rng, parent, steps=1 if ev_idx > budget // 2 else 2)
                loss = _eval_train_loss(k, child, train_progs, base_lat)
                offspring.append((loss, child))
                rows.append({"seed": seed, "method": "evo_es_mu_lambda", "eval": ev_idx, "loss": round(loss, 4), **child})
                ev_idx += 1
            pop = sorted(elites + offspring, key=lambda x: x[0])[:6]
        wall_ms["evo_es_mu_lambda"] += (time.perf_counter() - t0) * 1000.0
        winners[(seed, "evo_es_mu_lambda")] = min(pop, key=lambda x: x[0])[1]

        t0 = time.perf_counter()
        rng = random.Random(seed * 17 + 2)
        d = len(_encode_compact(DEFAULT_V63_CFG))
        model = CompactNIG(d)
        obs: List[Tuple[float, Dict[str, int]]] = []
        for ev in range(budget):
            if ev == 0:
                c = dict(DEFAULT_V63_CFG)
            elif ev < 6:
                c = _rand_cfg(rng)
            else:
                pool = [_rand_cfg(rng) for _ in range(128)]
                c = min(pool, key=lambda cand: model.lcb(_encode_compact(cand), beta=0.8))
            loss = _eval_train_loss(k, c, train_progs, base_lat)
            model.update(_encode_compact(c), loss)
            obs.append((loss, c))
            rows.append({"seed": seed, "method": "bayes_nig_ucb", "eval": ev, "loss": round(loss, 4), **c})
        wall_ms["bayes_nig_ucb"] += (time.perf_counter() - t0) * 1000.0
        winners[(seed, "bayes_nig_ucb")] = min(obs, key=lambda x: x[0])[1]

        t0 = time.perf_counter()
        rng = random.Random(seed * 17 + 3)
        robs: List[Tuple[float, Dict[str, int]]] = []
        for ev in range(budget):
            c = _rand_cfg(rng)
            loss = _eval_train_loss(k, c, train_progs, base_lat)
            robs.append((loss, c))
            rows.append({"seed": seed, "method": "random_search", "eval": ev, "loss": round(loss, 4), **c})
        wall_ms["random_search"] += (time.perf_counter() - t0) * 1000.0
        winners[(seed, "random_search")] = min(robs, key=lambda x: x[0])[1]

    return winners, rows, wall_ms


def run_experiment() -> Dict[str, Any]:
    k = GnoV63NativeKernel()
    try:
        cu_sha = emit_v63_cuda_megakernel()
        wgsl_sha = emit_v63_wgsl_kernel()
        sympy_res = verify_formal_ring_equivalence_sympy()

        fuzz_fail, counterexamples = run_property_fuzzing(k, n_programs=100)
        if counterexamples:
            with open(os.path.join(OUT_DIR, "counterexamples-v63.json"), "w", encoding="utf-8") as f:
                json.dump(counterexamples, f, indent=2)

        seeds = [2901, 2902]
        winners, search_rows, wall_ms = run_search_comparison(k, seeds=seeds, budget=24)
        search_csv = os.path.join(OUT_DIR, "search-v63.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            w.writeheader()
            w.writerows(search_rows)

        holdouts = [
            ("sparse_affine_os_kernel", gen_synthetic_program(seed=9101, style="sparse_affine_os_kernel", length=128)),
            ("deep_fused_linear_chain", gen_synthetic_program(seed=9202, style="deep_fused_linear", length=128)),
            ("mixed_tx_memory_stress", gen_synthetic_program(seed=9303, style="mixed_tx_memory", length=128)),
        ]
        num_procs = 512
        repeats = 6
        meas_rows: List[Dict[str, Any]] = []
        cross_mismatches = 0

        for rname, prog in holdouts:
            for seed in seeds:
                cands = [
                    ("L0_scalar_ref", dict(DEFAULT_V63_CFG, exec_mode=EXEC_SCALAR, fusion_window=1, simd_width=1, workers=1)),
                    ("L1_dense_avx512", dict(DEFAULT_V63_CFG, exec_mode=EXEC_DENSE, fusion_window=16, simd_width=8, workers=2)),
                    ("L2_sparse_avx512", dict(DEFAULT_V63_CFG, exec_mode=EXEC_SPARSE, fusion_window=16, simd_width=8, workers=2)),
                    ("L3_auto_default", dict(DEFAULT_V63_CFG, exec_mode=EXEC_AUTO, fusion_window=16, simd_width=8, workers=2)),
                    ("search_evo_es", winners[(seed, "evo_es_mu_lambda")]),
                    ("search_bayes_nig", winners[(seed, "bayes_nig_ucb")]),
                    ("search_random", winners[(seed, "random_search")]),
                ]
                ref_sig = None
                for rep in range(repeats):
                    for cname, cfg in cands:
                        r = k.run_batch(prog, num_procs=num_procs, seed=seed, config=cfg)
                        sig = (r["reg_xor_64"], r["mem_xor_64"], r["total_tx_aborts"])
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        meas_rows.append({
                            "seed": seed, "regime": rname, "repeat": rep, "candidate": cname,
                            "num_procs": r["num_procs"], "elapsed_us": round(r["elapsed_us"], 3),
                            "compile_us": round(r["compile_us"], 3), "exec_us": round(r["exec_us"], 3),
                            "m_ops_per_sec": round(r["m_ops_per_sec"], 3),
                            "blocks_compiled": r["blocks_compiled"], "blocks_dense": r["blocks_dense"],
                            "blocks_sparse": r["blocks_sparse"], "total_nnz": r["total_nnz"],
                            "peak_mem_bytes": r["peak_mem_bytes"],
                            "reg_xor_hex": hex(r["reg_xor_64"]), "mem_xor_hex": hex(r["mem_xor_64"]),
                        })

        meas_csv = os.path.join(OUT_DIR, "measurements-v63.csv")
        with open(meas_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
            w.writeheader()
            w.writerows(meas_rows)

        print(f"GNO-MAT-EVO v6.3 done: fuzz_fail={fuzz_fail}, cross_mismatches={cross_mismatches}, cu={cu_sha}, wgsl={wgsl_sha}")
        return {"fuzz_fail": fuzz_fail, "cross_mismatches": cross_mismatches, "sympy": sympy_res}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
