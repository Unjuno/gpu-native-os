"""CLI entry point for v8.9 GNO-SCC-ADAPTIVE-DISPATCH-IR benchmarks and policy search."""

from __future__ import annotations

import argparse
from pathlib import Path

from .experiment import (
    run_ablation_benchmarks_v89,
    run_search_comparison_v89,
    write_csv,
)
from .runtime import CostPolicyV89


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v8.9 GNO-SCC-ADAPTIVE-DISPATCH-IR benchmarks")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--cal-reps", type=int, default=5)
    parser.add_argument("--budget", type=int, default=24)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent

    print("=== 1. v8.9 Ablation & Boundary Benchmarks (v8.7 vs v8.8 vs AmpOnly vs GateOnly vs v8.9 Full) ===")
    ab_rows = run_ablation_benchmarks_v89(batch_size=args.batch, reps=args.reps, policy=CostPolicyV89())
    write_csv(out_dir / "ablation-v89.csv", ab_rows)
    for r in ab_rows:
        print(
            f"{r['program']:30s} E={r['epochs']:2d} rho={r['rho']:4.2f} "
            f"v87={r['v87_us']:8.1f}us v88={r['v88_us']:8.1f}us "
            f"amp={r['v89_amp_us']:8.1f}us ({r['amp_vs_v88']:.3f}x) "
            f"gate={r['v89_gate_us']:8.1f}us ({r['gate_vs_v88']:.3f}x) "
            f"v89={r['v89_full_us']:8.1f}us (vs87={r['v89_vs_v87']:.3f}x vs88={r['v89_vs_v88']:.3f}x) "
            f"f/s={r['fused_staged']} alloc={r['bcache_allocs_88_89']} bmuls={r['bmuls_87_88_89']}"
        )

    print("\n=== 2. Equal-Budget 3-Way Search Comparison (Train -> Held-Out Test) ===")
    s_rows = run_search_comparison_v89(batch_size=args.batch, cal_reps=args.cal_reps, budget=args.budget)
    write_csv(out_dir / "search-comparison-v89.csv", s_rows)
    for r in s_rows:
        print(
            f"{r['method']:20s} {r['split']:13s} pol={r['policy']:30s} "
            f"no_reg={r['no_regress']}/{r['n_cases']} near={r['near_oracle']}/{r['n_cases']} "
            f"vs_dir={r['gmean_vs_direct']:.2f}x (min {r['worst_vs_direct']:.3f}x) "
            f"vs_or={r['gmean_vs_oracle']:.3f} (min {r['worst_vs_oracle']:.3f})"
        )


if __name__ == "__main__":
    main()
