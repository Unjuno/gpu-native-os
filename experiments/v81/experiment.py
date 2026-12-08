"""Paired interleaved A/B benchmark suite and train/held-out-test evolutionary
policy search for v8.1 GNO-HYBRID-TENSOR-ISA.
"""

from __future__ import annotations

import csv
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from experiments.v81.runtime import (
    EXEC_AUTO,
    EXEC_DENSE_SIMD,
    EXEC_SCALAR,
    EXEC_SPARSE_CSR,
    EXEC_V80_COMPAT,
    MODE_NAMES,
    POW_AUTO,
    POW_FORCE,
    POW_OFF,
    PolicyConfig,
    build_and_load_lib,
    emit_cuda_hybrid_megakernel,
    gen_affine_block,
    gen_mixed_program,
    run_v81_bench,
)


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    category: str
    instrs: List[Tuple[int, int, int, int]]
    loop_iters: int
    batch_size: int
    tx_abort_every: int
    seed: int


def build_benchmark_workloads(batch_size: int = 1024) -> List[WorkloadSpec]:
    return [
        # 1. Pure affine v8.0-comparable benchmarks (H2)
        WorkloadSpec("fillin_k384", "pure_affine", gen_affine_block(384, active_regs=63, seed=101), 1, batch_size, 10, 42),
        WorkloadSpec("hot16_k1024", "pure_affine", gen_affine_block(1024, active_regs=16, seed=102), 1, batch_size, 10, 42),
        WorkloadSpec("dense_k4096", "pure_affine", gen_affine_block(4096, active_regs=63, seed=103), 1, batch_size, 10, 42),
        WorkloadSpec("dense_k8192", "pure_affine", gen_affine_block(8192, active_regs=63, seed=104), 1, batch_size, 10, 42),
        # 2. Iterated affine loop benchmarks for O(log T) M^T exponentiation (H3)
        WorkloadSpec("loop_sparse_t2", "affine_loop", gen_affine_block(64, active_regs=16, seed=201), 2, batch_size, 10, 42),
        WorkloadSpec("loop_hot16_t16", "affine_loop", gen_affine_block(128, active_regs=16, seed=202), 16, batch_size, 10, 42),
        WorkloadSpec("loop_hot16_t64", "affine_loop", gen_affine_block(128, active_regs=16, seed=203), 64, batch_size, 10, 42),
        WorkloadSpec("loop_hot16_t256", "affine_loop", gen_affine_block(128, active_regs=16, seed=204), 256, batch_size, 10, 42),
        WorkloadSpec("loop_dense_t64", "affine_loop", gen_affine_block(256, active_regs=63, seed=205), 64, batch_size, 10, 42),
        # 3. Mixed affine + non-linear OS kernel programs (H4)
        WorkloadSpec("mixed_branchy_k512", "mixed_hybrid", gen_mixed_program(32, affine_len=14, barrier_len=2, active_regs=63, seed=301), 1, batch_size, 10, 42),
        WorkloadSpec("mixed_hot16_k2048", "mixed_hybrid", gen_mixed_program(4, affine_len=508, barrier_len=4, active_regs=16, seed=302), 1, batch_size, 10, 42),
        WorkloadSpec("mixed_crypto_k4096", "mixed_hybrid", gen_mixed_program(4, affine_len=1016, barrier_len=8, active_regs=63, seed=303), 1, batch_size, 10, 42),
    ]


def exact_two_sided_sign_p(wins: int, n: int) -> float:
    if n == 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def run_crossover_benchmark(reps: int = 15, batch_size: int = 1024, out_csv: Path | None = None) -> List[Dict[str, object]]:
    lib = build_and_load_lib()
    workloads = build_benchmark_workloads(batch_size=batch_size)
    modes = [EXEC_SCALAR, EXEC_SPARSE_CSR, EXEC_DENSE_SIMD, EXEC_AUTO, EXEC_V80_COMPAT]
    pol = PolicyConfig()

    rows: List[Dict[str, object]] = []
    for wl in workloads:
        # Warmup
        for m in modes:
            run_v81_bench(wl.instrs, wl.loop_iters, wl.batch_size, m, pol, wl.tx_abort_every, wl.seed, lib=lib)

        samples: Dict[int, List[Tuple[float, float, float, float, float, int, int, int, int, int]]] = {m: [] for m in modes}
        digests: Dict[int, int] = {}

        # Paired interleaved execution across all 5 modes per rep
        for r in range(reps):
            order = modes[r % len(modes):] + modes[:r % len(modes)]
            for m in order:
                res = run_v81_bench(wl.instrs, wl.loop_iters, wl.batch_size, m, pol, wl.tx_abort_every, wl.seed, lib=lib)
                digests[m] = res.state_xor_64
                samples[m].append((
                    res.total_us,
                    res.compile_us,
                    res.exec_us,
                    res.tx_abort_us,
                    res.g_eff_ops_per_sec,
                    res.mode_selected,
                    res.used_matrix_pow,
                    res.mat_pow_muls,
                    res.nnz,
                    res.dirty_regs,
                ))

        # Verify bit-identical digest across all 5 modes
        ref_digest = digests[EXEC_SCALAR]
        for m, dg in digests.items():
            if dg != ref_digest:
                raise AssertionError(
                    f"Digest mismatch on {wl.name}: scalar=0x{ref_digest:016x} vs {MODE_NAMES[m]}=0x{dg:016x}"
                )

        scalar_med = statistics.median(s[0] for s in samples[EXEC_SCALAR])
        v80_med = statistics.median(s[0] for s in samples[EXEC_V80_COMPAT])
        auto_vs_v80_wins = sum(
            1 for a, b in zip(samples[EXEC_AUTO], samples[EXEC_V80_COMPAT]) if a[0] < b[0]
        )
        auto_vs_v80_p = exact_two_sided_sign_p(auto_vs_v80_wins, reps)

        for m in modes:
            sc = samples[m]
            tot_med = statistics.median(s[0] for s in sc)
            comp_med = statistics.median(s[1] for s in sc)
            exec_med = statistics.median(s[2] for s in sc)
            abort_med = statistics.median(s[3] for s in sc)
            gops_med = statistics.median(s[4] for s in sc)
            rows.append({
                "workload": wl.name,
                "category": wl.category,
                "n_instr": len(wl.instrs),
                "loop_iters": wl.loop_iters,
                "batch_size": wl.batch_size,
                "mode": MODE_NAMES[m],
                "mode_selected": MODE_NAMES[sc[0][5]],
                "used_matrix_pow": sc[0][6],
                "mat_pow_muls": sc[0][7],
                "nnz": sc[0][8],
                "dirty_regs": sc[0][9],
                "compile_us": round(comp_med, 2),
                "exec_us": round(exec_med, 2),
                "tx_abort_us": round(abort_med, 2),
                "total_us": round(tot_med, 2),
                "speedup_vs_scalar": round(scalar_med / tot_med, 3),
                "speedup_vs_v80": round(v80_med / tot_med, 3),
                "auto_vs_v80_wins": auto_vs_v80_wins if m == EXEC_AUTO else "",
                "auto_vs_v80_p": round(auto_vs_v80_p, 6) if m == EXEC_AUTO else "",
                "g_eff_ops_per_sec": round(gops_med, 3),
                "state_xor_64": f"0x{ref_digest:016x}",
            })

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return rows


def run_evolutionary_policy_search(reps: int = 7, batch_size: int = 1024, out_csv: Path | None = None) -> List[Dict[str, object]]:
    """Train/Held-out-test policy search over (density_thresh_permille, fillin_bias, pow_min_iters, delta_rollback)."""
    lib = build_and_load_lib()

    # Strictly disjoint Train vs Held-Out Test workload suites (different seeds, K, T, active_regs)
    train_suite = [
        WorkloadSpec("tr_fillin", "train", gen_affine_block(320, active_regs=63, seed=1001), 1, batch_size, 10, 77),
        WorkloadSpec("tr_hot16", "train", gen_affine_block(768, active_regs=16, seed=1002), 1, batch_size, 10, 77),
        WorkloadSpec("tr_dense", "train", gen_affine_block(3072, active_regs=63, seed=1003), 1, batch_size, 10, 77),
        WorkloadSpec("tr_loop_t32", "train", gen_affine_block(96, active_regs=16, seed=1004), 32, batch_size, 10, 77),
        WorkloadSpec("tr_mixed", "train", gen_mixed_program(4, affine_len=640, barrier_len=4, active_regs=32, seed=1005), 1, batch_size, 10, 77),
    ]
    test_suite = [
        WorkloadSpec("te_fillin", "test", gen_affine_block(448, active_regs=63, seed=2001), 1, batch_size, 10, 99),
        WorkloadSpec("te_hot16", "test", gen_affine_block(1280, active_regs=16, seed=2002), 1, batch_size, 10, 99),
        WorkloadSpec("te_dense", "test", gen_affine_block(6144, active_regs=63, seed=2003), 1, batch_size, 10, 99),
        WorkloadSpec("te_loop_t48", "test", gen_affine_block(112, active_regs=16, seed=2004), 48, batch_size, 10, 99),
        WorkloadSpec("te_mixed", "test", gen_mixed_program(6, affine_len=512, barrier_len=6, active_regs=24, seed=2005), 1, batch_size, 10, 99),
    ]

    candidates = [
        ("v80_baseline", EXEC_V80_COMPAT, PolicyConfig(350, 16, POW_OFF, 4, 0)),
        ("v81_default", EXEC_AUTO, PolicyConfig(350, 16, POW_AUTO, 4, 1)),
        ("v81_dense_eager", EXEC_AUTO, PolicyConfig(200, 16, POW_AUTO, 4, 1)),
        ("v81_sparse_prefer", EXEC_AUTO, PolicyConfig(550, 16, POW_AUTO, 4, 1)),
        ("v81_low_bias", EXEC_AUTO, PolicyConfig(350, 0, POW_AUTO, 4, 1)),
        ("v81_high_bias", EXEC_AUTO, PolicyConfig(350, 128, POW_AUTO, 4, 1)),
        ("v81_pow_eager", EXEC_AUTO, PolicyConfig(350, 16, POW_AUTO, 2, 1)),
        ("v81_pow_off", EXEC_AUTO, PolicyConfig(350, 16, POW_OFF, 4, 1)),
        ("v81_no_delta", EXEC_AUTO, PolicyConfig(350, 16, POW_AUTO, 4, 0)),
        ("v81_tuned_cand", EXEC_AUTO, PolicyConfig(250, 32, POW_AUTO, 3, 1)),
    ]

    def eval_suite(suite: Sequence[WorkloadSpec], mode: int, pol: PolicyConfig) -> Tuple[float, Dict[str, float]]:
        # Geometric mean of total_us across suite
        meds: Dict[str, float] = {}
        for wl in suite:
            run_v81_bench(wl.instrs, wl.loop_iters, wl.batch_size, mode, pol, wl.tx_abort_every, wl.seed, lib=lib)
            ts = [
                run_v81_bench(wl.instrs, wl.loop_iters, wl.batch_size, mode, pol, wl.tx_abort_every, wl.seed, lib=lib).total_us
                for _ in range(reps)
            ]
            meds[wl.name] = statistics.median(ts)
        geomean = math.exp(sum(math.log(v) for v in meds.values()) / len(meds))
        return geomean, meds

    results: List[Dict[str, object]] = []
    train_base_gm = None
    test_base_gm = None

    for name, mode, pol in candidates:
        tr_gm, _ = eval_suite(train_suite, mode, pol)
        te_gm, _ = eval_suite(test_suite, mode, pol)
        if name == "v80_baseline":
            train_base_gm = tr_gm
            test_base_gm = te_gm
        results.append({
            "candidate": name,
            "density_thresh_permille": pol.density_thresh_permille,
            "fillin_bias": pol.fillin_bias,
            "pow_mode": pol.pow_mode,
            "pow_min_iters": pol.pow_min_iters,
            "delta_rollback": pol.delta_rollback,
            "train_geomean_us": round(tr_gm, 2),
            "test_geomean_us": round(te_gm, 2),
            "train_speedup_vs_v80": round((train_base_gm or tr_gm) / tr_gm, 3),
            "test_speedup_vs_v80": round((test_base_gm or te_gm) / te_gm, 3),
        })

    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    return results


def main() -> None:
    here = Path(__file__).resolve().parent
    cu_path = emit_cuda_hybrid_megakernel(here / "gno_v81_hybrid_tensor_isa_megakernel.cu")
    print(f"Emitted CUDA reference megakernel: {cu_path}")

    print("\n=== v8.1 Crossover & A/B Benchmark (B=1024, reps=15) ===")
    rows = run_crossover_benchmark(reps=15, batch_size=1024, out_csv=here / "crossover-v81.csv")
    for row in rows:
        if row["mode"] in ("scalar", "auto", "v80_compat"):
            print(
                f"{row['workload']:<20} {row['mode']:<11} sel={row['mode_selected']:<10} "
                f"pow={row['used_matrix_pow']} comp={row['compile_us']:>7.2f}us "
                f"exec={row['exec_us']:>8.2f}us tot={row['total_us']:>8.2f}us "
                f"vs_sc={row['speedup_vs_scalar']:>6.2f}x vs_v80={row['speedup_vs_v80']:>5.2f}x"
            )

    print("\n=== v8.1 Train vs Held-Out Test Policy Search (B=1024, reps=7) ===")
    evo = run_evolutionary_policy_search(reps=7, batch_size=1024, out_csv=here / "evolution-v81.csv")
    for r in evo:
        print(
            f"{r['candidate']:<18} train={r['train_geomean_us']:>7.2f}us ({r['train_speedup_vs_v80']:>5.2f}x) "
            f"test={r['test_geomean_us']:>7.2f}us ({r['test_speedup_vs_v80']:>5.2f}x)"
        )


if __name__ == "__main__":
    main()
