"""v6.7 GNO-HD-ARCH: 9D Architectural Search (5,184 configs), Multi-Codec, Fault Isolation & Holdout Eval."""

from __future__ import annotations

import csv
import hashlib
import math
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .runtime import (
    CODEC_ADAPTIVE_BEST,
    CODEC_DELTA_VARINT,
    CODEC_RAW,
    CODEC_RLE_ZERO,
    FAULT_OOB_WRITE_ASID0,
    FAULT_OOB_WRITE_ASID2,
    MUTANT_BAD_FUSED_STEP,
    MUTANT_BAD_RLE_DECODE,
    NUM_ASIDS,
    GnoV67Runtime,
    MultiAsidWorkload,
    build_asid_workload,
    get_holdout_suite,
    get_train_suite,
    python_asid_oracle,
    run_sympy_ring_proofs,
)

_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Arch9D:
    layout: Tuple[int, int, int, int]
    gran: Tuple[int, int, int, int]
    codec: int


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return np.array([0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in z], dtype=np.float64)


def verify_all_safety_properties(rt: GnoV67Runtime) -> Dict[str, object]:
    ring_proofs = run_sympy_ring_proofs()
    assert all(ring_proofs.values()), f"Ring proof failed: {ring_proofs}"

    wl = build_asid_workload(
        "verify_4asid", "verify", [64, 64, 64, 64], [20, 17, 24, 15],
        [0.25, 0.10, 0.50, 0.05], clustered=True, seed=555,
    )
    py_out, py_hash = python_asid_oracle(wl)

    oracle_checks = 0
    oracle_mismatches = 0
    test_configs = [
        ((0, 0, 0, 0), (0, 0, 0, 0), CODEC_RAW),
        ((1, 0, 1, 0), (1, 1, 1, 1), CODEC_DELTA_VARINT),
        ((1, 1, 1, 1), (2, 2, 2, 2), CODEC_RLE_ZERO),
        ((0, 1, 0, 1), (0, 1, 2, 1), CODEC_ADAPTIVE_BEST),
        ((1, 1, 0, 0), (1, 2, 1, 0), CODEC_RLE_ZERO),
    ]
    for lay, gr, cod in test_configs:
        out_s, st = rt.run(wl, lay, gr, cod)
        oracle_checks += 1
        if int(st.state_hash) != py_hash or int(st.roundtrip_ok) != 1 or [int(x) for x in out_s] != py_out:
            oracle_mismatches += 1

    faults_contained = 0
    for f_id, bad_asid in ((FAULT_OOB_WRITE_ASID0, 0), (FAULT_OOB_WRITE_ASID2, 2)):
        out_f, st_f = rt.run(wl, (1, 1, 1, 1), (2, 2, 2, 2), CODEC_ADAPTIVE_BEST, fault_id=f_id)
        if int(st_f.fault_trapped) == 1 and int(st_f.roundtrip_ok) == 1:
            ok_iso = True
            base = 0
            for a in range(NUM_ASIDS):
                cap = int(wl.desc.asid_words[a])
                seg_obs = [int(x) for x in out_f[base : base + cap]]
                seg_exp = [int(x) for x in wl.init_state[base : base + cap]] if a == bad_asid else py_out[base : base + cap]
                if seg_obs != seg_exp:
                    ok_iso = False
                base += cap
            if ok_iso:
                faults_contained += 1

    mutants_killed = 0
    counterexamples: List[Dict[str, object]] = []
    for m_name, m_id, cod in (
        ("MUTANT_BAD_FUSED_STEP", MUTANT_BAD_FUSED_STEP, CODEC_RAW),
        ("MUTANT_BAD_RLE_DECODE", MUTANT_BAD_RLE_DECODE, CODEC_RLE_ZERO),
    ):
        _, st_m = rt.run(wl, (1, 1, 1, 1), (2, 2, 2, 2), cod, fault_id=m_id)
        h_bad = int(st_m.state_hash) != py_hash
        rt_bad = int(st_m.roundtrip_ok) != 1
        if h_bad or rt_bad:
            mutants_killed += 1
            counterexamples.append(
                {
                    "mutant": m_name,
                    "hash_mismatch": h_bad,
                    "roundtrip_fail": rt_bad,
                    "expected_hash": hex(py_hash),
                    "observed_hash": hex(int(st_m.state_hash)),
                }
            )

    return {
        "ring_proofs": ring_proofs,
        "oracle_checks": oracle_checks,
        "oracle_mismatches": oracle_mismatches,
        "faults_total": 2,
        "faults_contained": faults_contained,
        "mutants_total": 2,
        "mutants_killed": mutants_killed,
        "counterexamples": counterexamples,
    }


def _eval_arch_on_suite(
    rt: GnoV67Runtime,
    suite: List[MultiAsidWorkload],
    ref_p50: Dict[str, float],
    ref_hashes: Dict[str, int],
    arch: Arch9D,
    repeats: int = 3,
) -> float:
    scores: List[float] = []
    for wl in suite:
        raw_bytes = float(wl.total_words * 8)
        lats = []
        ck = int(raw_bytes)
        for _ in range(repeats):
            _, st = rt.run(wl, arch.layout, arch.gran, arch.codec)
            if int(st.state_hash) != ref_hashes[wl.name] or int(st.roundtrip_ok) != 1:
                raise AssertionError(f"Correctness violation on {wl.name}")
            lats.append(float(st.total_us))
            ck = int(st.ckpt_bytes)
        p50 = float(np.median(lats))
        j = 0.65 * (p50 / ref_p50[wl.name]) + 0.35 * (ck / raw_bytes)
        scores.append(j)
    return float(np.mean(scores))


def _sample_random_arch(rng: np.random.Generator) -> Arch9D:
    lay = tuple(int(x) for x in rng.integers(0, 2, size=NUM_ASIDS))
    gr = tuple(int(x) for x in rng.integers(0, 3, size=NUM_ASIDS))
    cod = int(rng.integers(0, 4))
    return Arch9D(layout=lay, gran=gr, codec=cod)


def _arch_to_vec(a: Arch9D) -> np.ndarray:
    return np.array(
        [float(x) for x in a.layout] + [float(x) / 2.0 for x in a.gran] + [float(a.codec) / 3.0],
        dtype=np.float64,
    )


def run_random_search(
    rt: GnoV67Runtime, suite: List[MultiAsidWorkload], ref_p50: Dict[str, float],
    ref_hashes: Dict[str, int], budget: int, seed: int,
) -> Tuple[Arch9D, float]:
    rng = np.random.default_rng(seed)
    best_a = None
    best_sc = float("inf")
    for _ in range(budget):
        a = _sample_random_arch(rng)
        sc = _eval_arch_on_suite(rt, suite, ref_p50, ref_hashes, a, repeats=3)
        if sc < best_sc:
            best_sc = sc
            best_a = a
    assert best_a is not None
    return best_a, best_sc


def run_evo_es(
    rt: GnoV67Runtime, suite: List[MultiAsidWorkload], ref_p50: Dict[str, float],
    ref_hashes: Dict[str, int], budget: int, seed: int,
) -> Tuple[Arch9D, float]:
    rng = np.random.default_rng(seed)
    pop_size = 6
    gens = max(1, budget // pop_size)
    pop = [_sample_random_arch(rng) for _ in range(pop_size)]
    best_a = pop[0]
    best_sc = float("inf")

    for _ in range(gens):
        scored = []
        for a in pop:
            sc = _eval_arch_on_suite(rt, suite, ref_p50, ref_hashes, a, repeats=3)
            scored.append((sc, a))
            if sc < best_sc:
                best_sc = sc
                best_a = a
        scored.sort(key=lambda x: x[0])
        next_pop = [scored[0][1], scored[1][1]]
        while len(next_pop) < pop_size:
            i1, i2 = rng.integers(0, len(scored), size=2)
            p1 = scored[min(int(i1), int(i2))][1]
            j1, j2 = rng.integers(0, len(scored), size=2)
            p2 = scored[min(int(j1), int(j2))][1]
            lay = [p1.layout[k] if rng.random() < 0.5 else p2.layout[k] for k in range(4)]
            gr = [p1.gran[k] if rng.random() < 0.5 else p2.gran[k] for k in range(4)]
            cod = p1.codec if rng.random() < 0.5 else p2.codec
            for k in range(4):
                if rng.random() < 0.20:
                    lay[k] = 1 - lay[k]
                if rng.random() < 0.25:
                    gr[k] = int(rng.integers(0, 3))
            if rng.random() < 0.25:
                cod = int(rng.integers(0, 4))
            next_pop.append(Arch9D(layout=tuple(lay), gran=tuple(gr), codec=cod))
        pop = next_pop
    return best_a, best_sc


def run_bayes_opt(
    rt: GnoV67Runtime, suite: List[MultiAsidWorkload], ref_p50: Dict[str, float],
    ref_hashes: Dict[str, int], budget: int, seed: int,
) -> Tuple[Arch9D, float]:
    rng = np.random.default_rng(seed)
    n_init = 8
    X_obs: List[np.ndarray] = []
    y_obs: List[float] = []
    seen = set()
    best_a = None
    best_sc = float("inf")

    for step in range(budget):
        if step < n_init:
            a = _sample_random_arch(rng)
            x = _arch_to_vec(a)
        else:
            X = np.vstack(X_obs)
            y = np.array(y_obs, dtype=np.float64)
            yn = (y - float(np.mean(y))) / (float(np.std(y)) + 1e-8)

            ell = 1.2
            noise = 1e-2
            sq_d = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
            K = np.exp(-0.5 * sq_d / (ell * ell)) + noise * np.eye(len(X))
            L = np.linalg.cholesky(K)
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, yn))

            cands = [_sample_random_arch(rng) for _ in range(384)]
            cand_X = np.vstack([_arch_to_vec(c) for c in cands])
            d_c = np.sum((cand_X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
            K_s = np.exp(-0.5 * d_c / (ell * ell))
            mu = K_s @ alpha
            v_mat = np.linalg.solve(L, K_s.T)
            sigma = np.sqrt(np.maximum(1e-9, 1.0 - np.sum(v_mat * v_mat, axis=0)))

            imp = float(np.min(yn)) - mu - 0.01
            z = imp / sigma
            ei = imp * _norm_cdf(z) + sigma * _norm_pdf(z)
            order = np.argsort(-ei)
            a = cands[int(order[0])]
            for idx_c in order:
                if cands[int(idx_c)] not in seen:
                    a = cands[int(idx_c)]
                    break
            x = _arch_to_vec(a)

        seen.add(a)
        sc = _eval_arch_on_suite(rt, suite, ref_p50, ref_hashes, a, repeats=3)
        X_obs.append(x)
        y_obs.append(sc)
        if sc < best_sc:
            best_sc = sc
            best_a = a

    assert best_a is not None
    return best_a, best_sc


def main() -> None:
    rt = GnoV67Runtime(sanitize=False)

    print("=== v6.7 GNO-HD-ARCH: Formal, Oracle, ASID Fault Isolation & Mutant Verification ===")
    ver = verify_all_safety_properties(rt)
    print(f"SymPy Z/2^64Z proofs: {ver['ring_proofs']}")
    print(f"Python ASID oracle  : {ver['oracle_mismatches']} / {ver['oracle_checks']} mismatches")
    print(f"ASID fault isolation: {ver['faults_contained']} / {ver['faults_total']} contained (0 sibling leaks)")
    print(f"Mutation kill rate  : {ver['mutants_killed']} / {ver['mutants_total']} killed")
    assert ver["oracle_mismatches"] == 0
    assert ver["faults_contained"] == ver["faults_total"]
    assert ver["mutants_killed"] == ver["mutants_total"]

    train_suite = get_train_suite(seed=201)
    train_ref_p50: Dict[str, float] = {}
    train_ref_hash: Dict[str, int] = {}
    for wl in train_suite:
        rt.run(wl, (0, 0, 0, 0), (0, 0, 0, 0), CODEC_RAW)
        lats = []
        for _ in range(5):
            _, st = rt.run(wl, (0, 0, 0, 0), (0, 0, 0, 0), CODEC_RAW)
            lats.append(float(st.total_us))
            train_ref_hash[wl.name] = int(st.state_hash)
        train_ref_p50[wl.name] = float(np.median(lats))

    budget = 36
    search_seeds = [11, 23, 37]
    search_rows: List[Dict[str, object]] = []
    best_by_method: Dict[str, Tuple[Arch9D, float]] = {}

    for method_name, fn in [
        ("random_search", run_random_search),
        ("evo_es", run_evo_es),
        ("bayes_opt", run_bayes_opt),
    ]:
        best_a_m = None
        best_sc_m = float("inf")
        for s in search_seeds:
            a, sc = fn(rt, train_suite, train_ref_p50, train_ref_hash, budget, s)
            search_rows.append(
                {
                    "method": method_name, "seed": s, "budget": budget,
                    "best_train_J": round(sc, 6),
                    "layout": "".join(str(x) for x in a.layout),
                    "gran": "".join(str(x) for x in a.gran),
                    "codec": a.codec,
                }
            )
            if sc < best_sc_m:
                best_sc_m = sc
                best_a_m = a
        assert best_a_m is not None
        best_by_method[method_name] = (best_a_m, best_sc_m)

    holdout_seeds = [909, 1009]
    repeats = 6
    candidates: List[Tuple[str, Arch9D]] = [
        ("scalar_aos_raw", Arch9D((0, 0, 0, 0), (0, 0, 0, 0), CODEC_RAW)),
        ("wave2t_aos_varint", Arch9D((0, 0, 0, 0), (1, 1, 1, 1), CODEC_DELTA_VARINT)),
        ("fused4_soa_rle", Arch9D((1, 1, 1, 1), (2, 2, 2, 2), CODEC_RLE_ZERO)),
        ("arch_random", best_by_method["random_search"][0]),
        ("arch_evo_es", best_by_method["evo_es"][0]),
        ("arch_bayes_opt", best_by_method["bayes_opt"][0]),
    ]

    raw_rows: List[Dict[str, object]] = []
    for h_seed in holdout_seeds:
        for wl in get_holdout_suite(seed=h_seed):
            _, st_ref = rt.run(wl, (0, 0, 0, 0), (0, 0, 0, 0), CODEC_RAW)
            ref_h = int(st_ref.state_hash)
            raw_b = float(wl.total_words * 8)
            for cname, arch in candidates:
                rt.run(wl, arch.layout, arch.gran, arch.codec)
                for rep in range(repeats):
                    _, st = rt.run(wl, arch.layout, arch.gran, arch.codec)
                    assert int(st.state_hash) == ref_h and int(st.roundtrip_ok) == 1
                    raw_rows.append(
                        {
                            "workload": wl.name, "seed": h_seed, "repeat": rep,
                            "candidate": cname, "total_us": float(st.total_us),
                            "ckpt_bytes": int(st.ckpt_bytes),
                            "comp_ratio": raw_b / float(st.ckpt_bytes),
                            "chosen_codec": int(st.chosen_codec),
                        }
                    )

    wl_names = [
        "holdout_asid_asymmetric", "holdout_asid_clustered_pages",
        "holdout_asid_dense_92", "holdout_asid_ultra_sparse",
    ]
    summary_rows: List[Dict[str, object]] = []
    for wn in wl_names:
        ref_p50_w = float(
            np.median([r["total_us"] for r in raw_rows if r["workload"] == wn and r["candidate"] == "scalar_aos_raw"])
        )
        for cname, _ in candidates:
            sub = [r for r in raw_rows if r["workload"] == wn and r["candidate"] == cname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50, p95, p99 = [float(x) for x in np.percentile(lats, [50, 95, 99])]
            ck = int(sub[0]["ckpt_bytes"])
            summary_rows.append(
                {
                    "workload": wn, "candidate": cname, "samples": len(sub),
                    "p50_us": round(p50, 2), "p95_us": round(p95, 2), "p99_us": round(p99, 2),
                    "speedup": round(ref_p50_w / p50, 3), "ckpt_bytes": ck,
                    "comp_ratio": round(float(sub[0]["comp_ratio"]), 3),
                    "chosen_codec": int(sub[0]["chosen_codec"]),
                    "composite_J": round(0.65 * (p50 / ref_p50_w) + 0.35 * (ck / (2048.0 * 8.0)), 4),
                }
            )

    with (_DIR / "search_comparison-v67.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        w.writeheader()
        w.writerows(search_rows)

    with (_DIR / "measurements_summary-v67.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print(f"Done on {platform.machine()} / {gcc_ver} / Python {platform.python_version()}")


if __name__ == "__main__":
    main()
