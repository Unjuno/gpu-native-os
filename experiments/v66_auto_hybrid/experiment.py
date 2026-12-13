"""v6.6 GNO-AUTO-HYBRID: Full Autonomous Verification, 3-Way Policy Search & Holdout Benchmark."""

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
    COMP_ADAPTIVE,
    COMP_DELTA_VARINT,
    COMP_RAW,
    MODE_DAG_WAVE_2T,
    MODE_HYBRID_ADAPT,
    MODE_OPT_SPEC_2T,
    MODE_SEQ_REF,
    MUTANT_BAD_PARENT_XOR,
    MUTANT_BAD_VARINT,
    MUTANT_NONE,
    MUTANT_SKIP_LAST_TASK,
    GnoV66Runtime,
    WorkloadDAG,
    build_workload,
    get_holdout_suite,
    get_train_suite,
    python_dag_oracle,
    run_sympy_formal_proofs,
)

_DIR = Path(__file__).resolve().parent
RAW_CKPT_BYTES = 1024 * 8  # 8,192 B


@dataclass(frozen=True)
class PolicyConfig:
    tau_wave: int
    tau_dirty: float
    spec_chunk: int


def _sha256_prefix(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _norm_pdf(z: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: np.ndarray) -> np.ndarray:
    return np.array([0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0))) for v in z], dtype=np.float64)


def verify_oracle_and_mutants(rt: GnoV66Runtime) -> Dict[str, object]:
    sympy_res = run_sympy_formal_proofs()
    assert all(sympy_res.values()), f"SymPy proof failed: {sympy_res}"

    oracle_mismatches = 0
    oracle_checks = 0
    wl_small = build_workload(
        "oracle_mixed_64",
        "verify",
        [32, 8, 16, 8],
        0.25,
        work_iters=64,
        num_words=512,
        seed=999,
    )
    py_state, py_hash = python_dag_oracle(wl_small)
    for exec_mode in (MODE_SEQ_REF, MODE_DAG_WAVE_2T, MODE_OPT_SPEC_2T, MODE_HYBRID_ADAPT):
        for comp_mode in (COMP_RAW, COMP_DELTA_VARINT, COMP_ADAPTIVE):
            out_s, st = rt.run(wl_small, exec_mode, comp_mode, tau_wave=16, tau_dirty=0.50, spec_chunk=16)
            oracle_checks += 1
            if int(st.state_hash) != py_hash or int(st.roundtrip_ok) != 1 or [int(x) for x in out_s] != py_state:
                oracle_mismatches += 1

    mutants = [
        ("MUTANT_SKIP_LAST_TASK", MUTANT_SKIP_LAST_TASK, MODE_HYBRID_ADAPT, COMP_ADAPTIVE),
        ("MUTANT_BAD_VARINT", MUTANT_BAD_VARINT, MODE_HYBRID_ADAPT, COMP_DELTA_VARINT),
        ("MUTANT_BAD_PARENT_XOR", MUTANT_BAD_PARENT_XOR, MODE_SEQ_REF, COMP_RAW),
    ]
    killed = 0
    counterexamples: List[Dict[str, object]] = []
    for m_name, m_id, emode, cmode in mutants:
        _, st_m = rt.run(wl_small, emode, cmode, tau_wave=16, tau_dirty=0.50, spec_chunk=16, mutant_id=m_id)
        hash_bad = int(st_m.state_hash) != py_hash
        rt_bad = int(st_m.roundtrip_ok) != 1
        if hash_bad or rt_bad:
            killed += 1
            counterexamples.append(
                {
                    "mutant": m_name,
                    "hash_mismatch": hash_bad,
                    "roundtrip_fail": rt_bad,
                    "expected_hash": hex(py_hash),
                    "observed_hash": hex(int(st_m.state_hash)),
                }
            )

    return {
        "sympy_proofs": sympy_res,
        "oracle_checks": oracle_checks,
        "oracle_mismatches": oracle_mismatches,
        "mutants_total": len(mutants),
        "mutants_killed": killed,
        "counterexamples": counterexamples,
    }


def _evaluate_policy_on_suite(
    rt: GnoV66Runtime,
    suite: List[WorkloadDAG],
    ref_p50: Dict[str, float],
    ref_hashes: Dict[str, int],
    pol: PolicyConfig,
    repeats: int = 3,
) -> Tuple[float, Dict[str, float]]:
    scores: List[float] = []
    per_wl: Dict[str, float] = {}
    for wl in suite:
        latencies: List[float] = []
        ckpt_b = RAW_CKPT_BYTES
        for _ in range(repeats):
            _, st = rt.run(
                wl,
                MODE_HYBRID_ADAPT,
                COMP_ADAPTIVE,
                tau_wave=pol.tau_wave,
                tau_dirty=pol.tau_dirty,
                spec_chunk=pol.spec_chunk,
            )
            if int(st.state_hash) != ref_hashes[wl.name] or int(st.roundtrip_ok) != 1:
                raise AssertionError(f"Correctness violation during search on {wl.name}")
            latencies.append(float(st.total_us))
            ckpt_b = int(st.ckpt_bytes)
        p50 = float(np.median(latencies))
        norm_lat = p50 / ref_p50[wl.name]
        norm_mem = ckpt_b / float(RAW_CKPT_BYTES)
        j = 0.70 * norm_lat + 0.30 * norm_mem
        scores.append(j)
        per_wl[wl.name] = j
    return float(np.mean(scores)), per_wl


def _sample_random_policy(rng: np.random.Generator) -> PolicyConfig:
    tau_wave = int(rng.choice([4, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 160]))
    tau_dirty = float(round(float(rng.uniform(0.05, 0.95)), 3))
    spec_chunk = int(rng.choice([16, 32, 64, 96, 128]))
    return PolicyConfig(tau_wave=tau_wave, tau_dirty=tau_dirty, spec_chunk=spec_chunk)


def run_random_search(
    rt: GnoV66Runtime,
    train_suite: List[WorkloadDAG],
    ref_p50: Dict[str, float],
    ref_hashes: Dict[str, int],
    budget: int,
    seed: int,
) -> Tuple[PolicyConfig, float, List[float]]:
    rng = np.random.default_rng(seed)
    best_pol = None
    best_score = float("inf")
    trace: List[float] = []
    for _ in range(budget):
        pol = _sample_random_policy(rng)
        sc, _ = _evaluate_policy_on_suite(rt, train_suite, ref_p50, ref_hashes, pol, repeats=3)
        if sc < best_score:
            best_score = sc
            best_pol = pol
        trace.append(best_score)
    assert best_pol is not None
    return best_pol, best_score, trace


def run_evo_es(
    rt: GnoV66Runtime,
    train_suite: List[WorkloadDAG],
    ref_p50: Dict[str, float],
    ref_hashes: Dict[str, int],
    budget: int,
    seed: int,
) -> Tuple[PolicyConfig, float, List[float]]:
    rng = np.random.default_rng(seed)
    pop_size = 6
    gens = max(1, budget // pop_size)
    pop: List[PolicyConfig] = [_sample_random_policy(rng) for _ in range(pop_size)]
    best_pol = pop[0]
    best_score = float("inf")
    trace: List[float] = []

    for _g in range(gens):
        scored: List[Tuple[float, PolicyConfig]] = []
        for pol in pop:
            sc, _ = _evaluate_policy_on_suite(rt, train_suite, ref_p50, ref_hashes, pol, repeats=3)
            scored.append((sc, pol))
            if sc < best_score:
                best_score = sc
                best_pol = pol
            trace.append(best_score)
        scored.sort(key=lambda x: x[0])
        elites = [scored[0][1], scored[1][1]]
        next_pop = list(elites)
        while len(next_pop) < pop_size:
            i1, i2 = rng.integers(0, len(scored), size=2)
            parent = scored[min(int(i1), int(i2))][1]
            tw = int(np.clip(parent.tau_wave + int(rng.normal(0, 16)), 4, 160))
            td = float(np.clip(round(parent.tau_dirty + float(rng.normal(0, 0.12)), 3), 0.05, 0.95))
            sc_c = int(np.clip(parent.spec_chunk + int(rng.choice([-16, 0, 16])), 16, 128))
            next_pop.append(PolicyConfig(tau_wave=tw, tau_dirty=td, spec_chunk=sc_c))
        pop = next_pop
    return best_pol, best_score, trace


def _pol_to_vec(pol: PolicyConfig) -> np.ndarray:
    return np.array(
        [
            (pol.tau_wave - 4.0) / (160.0 - 4.0),
            (pol.tau_dirty - 0.05) / (0.95 - 0.05),
            (pol.spec_chunk - 16.0) / (128.0 - 16.0),
        ],
        dtype=np.float64,
    )


def _vec_to_pol(v: np.ndarray) -> PolicyConfig:
    tw = int(np.clip(round(4.0 + float(v[0]) * 156.0), 4, 160))
    td = float(np.clip(round(0.05 + float(v[1]) * 0.90, 3), 0.05, 0.95))
    sc_c = int(np.clip(round(16.0 + float(v[2]) * 112.0), 16, 128))
    return PolicyConfig(tau_wave=tw, tau_dirty=td, spec_chunk=sc_c)


def run_bayes_opt(
    rt: GnoV66Runtime,
    train_suite: List[WorkloadDAG],
    ref_p50: Dict[str, float],
    ref_hashes: Dict[str, int],
    budget: int,
    seed: int,
) -> Tuple[PolicyConfig, float, List[float]]:
    rng = np.random.default_rng(seed)
    n_init = 6
    X_obs: List[np.ndarray] = []
    y_obs: List[float] = []
    best_pol = None
    best_score = float("inf")
    trace: List[float] = []

    for step in range(budget):
        if step < n_init:
            pol = _sample_random_policy(rng)
            x = _pol_to_vec(pol)
        else:
            X = np.vstack(X_obs)
            y = np.array(y_obs, dtype=np.float64)
            y_mean = float(np.mean(y))
            y_std = float(np.std(y)) + 1e-8
            yn = (y - y_mean) / y_std

            ell = 0.35
            noise = 1e-2
            sq_dists = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
            K = np.exp(-0.5 * sq_dists / (ell * ell)) + noise * np.eye(len(X))
            L = np.linalg.cholesky(K)
            alpha = np.linalg.solve(L.T, np.linalg.solve(L, yn))

            cand_X = rng.uniform(0.0, 1.0, size=(256, 3))
            d_cand = np.sum((cand_X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
            K_s = np.exp(-0.5 * d_cand / (ell * ell))
            mu = K_s @ alpha
            v_mat = np.linalg.solve(L, K_s.T)
            var = np.maximum(1e-9, 1.0 - np.sum(v_mat * v_mat, axis=0))
            sigma = np.sqrt(var)

            best_yn = float(np.min(yn))
            imp = best_yn - mu - 0.01
            z = imp / sigma
            ei = imp * _norm_cdf(z) + sigma * _norm_pdf(z)
            best_idx = int(np.argmax(ei))
            x = cand_X[best_idx]
            pol = _vec_to_pol(x)

        sc, _ = _evaluate_policy_on_suite(rt, train_suite, ref_p50, ref_hashes, pol, repeats=3)
        X_obs.append(x)
        y_obs.append(sc)
        if sc < best_score:
            best_score = sc
            best_pol = pol
        trace.append(best_score)

    assert best_pol is not None
    return best_pol, best_score, trace


def main() -> None:
    rt = GnoV66Runtime(sanitize=False)

    print("=== v6.6 GNO-AUTO-HYBRID: Formal, Oracle & Mutation Verification ===")
    ver = verify_oracle_and_mutants(rt)
    print(f"SymPy proofs        : {ver['sympy_proofs']}")
    print(f"Python DAG oracle   : {ver['oracle_mismatches']} / {ver['oracle_checks']} mismatches")
    print(f"Mutation kill rate  : {ver['mutants_killed']} / {ver['mutants_total']} killed")
    for ce in ver["counterexamples"]:
        print(f"  Counterexample    : {ce}")
    assert ver["oracle_mismatches"] == 0
    assert ver["mutants_killed"] == ver["mutants_total"]

    train_suite = get_train_suite(seed=101, work_iters=512)
    train_ref_p50: Dict[str, float] = {}
    train_ref_hash: Dict[str, int] = {}
    for wl in train_suite:
        rt.run(wl, MODE_SEQ_REF, COMP_RAW)
        lats = []
        for _ in range(5):
            _, st = rt.run(wl, MODE_SEQ_REF, COMP_RAW)
            lats.append(float(st.total_us))
            train_ref_hash[wl.name] = int(st.state_hash)
        train_ref_p50[wl.name] = float(np.median(lats))

    budget = 24
    search_seeds = [17, 29]
    search_rows: List[Dict[str, object]] = []
    best_by_method: Dict[str, Tuple[PolicyConfig, float]] = {}

    print("\n=== 3-Way Policy Search on Training Suite (Budget=24 evals/seed, 2 seeds) ===")
    for method_name, fn in [
        ("random_search", run_random_search),
        ("evo_es", run_evo_es),
        ("bayes_opt", run_bayes_opt),
    ]:
        best_pol_m = None
        best_sc_m = float("inf")
        for s in search_seeds:
            pol, sc, _trace = fn(rt, train_suite, train_ref_p50, train_ref_hash, budget, s)
            search_rows.append(
                {
                    "method": method_name,
                    "seed": s,
                    "budget": budget,
                    "best_train_score": round(sc, 6),
                    "tau_wave": pol.tau_wave,
                    "tau_dirty": pol.tau_dirty,
                    "spec_chunk": pol.spec_chunk,
                }
            )
            if sc < best_sc_m:
                best_sc_m = sc
                best_pol_m = pol
        assert best_pol_m is not None
        best_by_method[method_name] = (best_pol_m, best_sc_m)
        print(
            f"  {method_name:14s} -> best_train_J={best_sc_m:.4f} "
            f"(tau_wave={best_pol_m.tau_wave}, tau_dirty={best_pol_m.tau_dirty:.3f}, spec_chunk={best_pol_m.spec_chunk})"
        )

    holdout_seeds = [707, 809]
    repeats = 6
    candidates = [
        ("seq_ref_raw", MODE_SEQ_REF, COMP_RAW, 32, 0.50, 64),
        ("dag_wave_2T_raw", MODE_DAG_WAVE_2T, COMP_RAW, 2, 0.50, 64),
        ("dag_wave_2T_comp", MODE_DAG_WAVE_2T, COMP_DELTA_VARINT, 2, 0.50, 64),
        ("opt_spec_2T_comp", MODE_OPT_SPEC_2T, COMP_DELTA_VARINT, 32, 0.50, 64),
        (
            "hybrid_random",
            MODE_HYBRID_ADAPT,
            COMP_ADAPTIVE,
            best_by_method["random_search"][0].tau_wave,
            best_by_method["random_search"][0].tau_dirty,
            best_by_method["random_search"][0].spec_chunk,
        ),
        (
            "hybrid_evo_es",
            MODE_HYBRID_ADAPT,
            COMP_ADAPTIVE,
            best_by_method["evo_es"][0].tau_wave,
            best_by_method["evo_es"][0].tau_dirty,
            best_by_method["evo_es"][0].spec_chunk,
        ),
        (
            "hybrid_bayes_opt",
            MODE_HYBRID_ADAPT,
            COMP_ADAPTIVE,
            best_by_method["bayes_opt"][0].tau_wave,
            best_by_method["bayes_opt"][0].tau_dirty,
            best_by_method["bayes_opt"][0].spec_chunk,
        ),
    ]

    meas_rows: List[Dict[str, object]] = []
    cross_mismatches = 0
    rt_failures = 0

    for h_seed in holdout_seeds:
        holdout_suite = get_holdout_suite(seed=h_seed, work_iters=512)
        for wl in holdout_suite:
            _, st_ref = rt.run(wl, MODE_SEQ_REF, COMP_RAW)
            ref_h = int(st_ref.state_hash)
            for cname, emode, cmode, tw, td, sc_c in candidates:
                rt.run(wl, emode, cmode, tau_wave=tw, tau_dirty=td, spec_chunk=sc_c)
                for rep in range(repeats):
                    _, st = rt.run(wl, emode, cmode, tau_wave=tw, tau_dirty=td, spec_chunk=sc_c)
                    if int(st.state_hash) != ref_h:
                        cross_mismatches += 1
                    if int(st.roundtrip_ok) != 1:
                        rt_failures += 1
                    recomp_rate = (
                        float(st.recomputed_tasks) / float(st.total_exec_ops)
                        if st.total_exec_ops > 0
                        else 0.0
                    )
                    comp_ratio = float(RAW_CKPT_BYTES) / float(st.ckpt_bytes)
                    meas_rows.append(
                        {
                            "workload": wl.name,
                            "seed": h_seed,
                            "repeat": rep,
                            "candidate": cname,
                            "exec_us": round(float(st.exec_us), 3),
                            "ckpt_us": round(float(st.ckpt_us), 3),
                            "total_us": round(float(st.total_us), 3),
                            "recomp_rate": round(recomp_rate, 6),
                            "parallel_waves": int(st.parallel_waves),
                            "inline_waves": int(st.inline_waves),
                            "ckpt_bytes": int(st.ckpt_bytes),
                            "comp_ratio": round(comp_ratio, 4),
                            "dirty_words": int(st.dirty_words),
                            "used_compression": int(st.used_compression),
                            "roundtrip_ok": int(st.roundtrip_ok),
                            "state_hash": hex(int(st.state_hash)),
                        }
                    )

    assert cross_mismatches == 0, f"Cross-kernel mismatches: {cross_mismatches}"
    assert rt_failures == 0, f"Roundtrip failures: {rt_failures}"

    meas_csv = _DIR / "measurements-v66.csv"
    with meas_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meas_rows)

    search_csv = _DIR / "search_comparison-v66.csv"
    with search_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
        writer.writeheader()
        writer.writerows(search_rows)

    print("\n=== Unseen Holdout Suite Results (12 samples/cand/workload, physical_gpu_ready=false) ===")
    wl_names = [
        "holdout_hourglass_os",
        "holdout_irregular_burst",
        "holdout_dense_stress",
        "holdout_deep_critical",
    ]
    cand_j_totals: Dict[str, List[float]] = {c[0]: [] for c in candidates}

    for wn in wl_names:
        ref_lats = [r["total_us"] for r in meas_rows if r["workload"] == wn and r["candidate"] == "seq_ref_raw"]
        ref_p50_w = float(np.median(ref_lats))
        print(f"\nWorkload: {wn} (seq_ref_raw P50 = {ref_p50_w:.1f} us)")
        for cname, *_ in candidates:
            sub = [r for r in meas_rows if r["workload"] == wn and r["candidate"] == cname]
            lats = np.array([r["total_us"] for r in sub], dtype=np.float64)
            p50 = float(np.percentile(lats, 50))
            p95 = float(np.percentile(lats, 95))
            p99 = float(np.percentile(lats, 99))
            sp = ref_p50_w / p50
            recomp = float(np.mean([r["recomp_rate"] for r in sub])) * 100.0
            ck_b = int(sub[0]["ckpt_bytes"])
            cr = float(sub[0]["comp_ratio"])
            j_val = 0.70 * (p50 / ref_p50_w) + 0.30 * (ck_b / float(RAW_CKPT_BYTES))
            cand_j_totals[cname].append(j_val)
            print(
                f"  {cname:18s} | P50={p50:6.1f} P95={p95:6.1f} P99={p99:6.1f} us "
                f"| {sp:4.2f}x | recomp={recomp:4.2f}% | ckpt={ck_b:6d} B ({cr:5.2f}x) | J={j_val:.4f}"
            )

    print("\n=== Aggregate Unseen Holdout Composite Score J (lower is better; seq_ref_raw=1.0000) ===")
    for cname, jlist in sorted(cand_j_totals.items(), key=lambda kv: float(np.mean(kv[1]))):
        print(f"  {cname:18s} : mean_J = {float(np.mean(jlist)):.4f}")

    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    print("\n=== Metadata & SHA-256 Checksums ===")
    print(f"Host                : {platform.machine()} / {gcc_ver} / Python {platform.python_version()}")
    print(f"Cross-kernel check  : {cross_mismatches} / {len(meas_rows)} mismatches, {rt_failures} roundtrip fails")
    print(f"measurements-v66.csv: {_sha256_prefix(meas_csv)} ({len(meas_rows)} rows)")
    print(f"search_comp-v66.csv : {_sha256_prefix(search_csv)} ({len(search_rows)} rows)")
    print(f"megakernel.cu       : {_sha256_prefix(_DIR / 'gno_v66_hybrid_adaptive_megakernel.cu')}")


if __name__ == "__main__":
    main()
