"""CLI runner for v9.0 GNO-UNIFIED-OCC-SCC-IR crossover, ablation, and policy search comparison."""

from __future__ import annotations

import argparse

from .experiment import run_crossover_and_ablation, run_policy_search_comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v9.0 GNO-UNIFIED-OCC-SCC-IR experiments.")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=11)
    parser.add_argument("--search-reps", type=int, default=5)
    parser.add_argument("--budget", type=int, default=16)
    args = parser.parse_args()

    print("=== v9.0 Paired AB/BA Crossover & Ablation ===")
    xrows = run_crossover_and_ablation(batch_size=args.batch, reps=args.reps)
    for r in xrows:
        print(
            f"{r['workload']:26s} | taint:{r['taint_v86']}->{r['taint_v90']} | "
            f"v86:{r['v86_indep_us']:8.1f} -> v90:{r['v90_full_us']:8.1f} us "
            f"({r['vs_v86']:.3f}x vs v86, {r['vs_scalar']:.3f}x vs scalar, wins={r['v90_wins_v86']}, p={r['sign_p']}) | "
            f"scc={r['scc_fused']}/{r['scc_staged']} rho={r['max_rho_milli']} ooo={r['ooo_commits']}"
        )

    print("\n=== v9.0 Equal-Budget 4-Way Policy Search (Train vs Held-Out Test) ===")
    srows = run_policy_search_comparison(batch_size=args.batch, reps=args.search_reps, budget=args.budget)
    for r in srows:
        print(
            f"{r['method']:22s} | b={r['budget']:2d} | {r['policy']:24s} | "
            f"Tr={r['train_geomean_us']:7.1f} ({r['train_vs_scalar']:.3f}x) | "
            f"Te={r['test_geomean_us']:7.1f} ({r['test_vs_scalar']:.3f}x, worst={r['test_worst_vs_scalar']:.3f}x)"
        )


if __name__ == "__main__":
    main()
