"""CLI entry point for v8.8 GNO-SCC-FUSED-CACHE-IR benchmarks and policy search."""

from __future__ import annotations

import argparse
from pathlib import Path

from .experiment import (
    run_ablation_benchmarks_v88,
    run_search_comparison_v88,
    write_csv,
)
from .runtime import CostPolicyV88


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v8.8 GNO-SCC-FUSED-CACHE-IR benchmarks")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=9)
    parser.add_argument("--cal-reps", type=int, default=5)
    parser.add_argument("--budget", type=int, default=24)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent

    print("=== 1. v8.8 Ablation & Dynamic-CFG Benchmarks (v8.7 vs BucketOnly vs FusedOnly vs Full) ===")
    ab_rows = run_ablation_benchmarks_v88(batch_size=args.batch, reps=args.reps, policy=CostPolicyV88())
    write_csv(out_dir / "ablation-v88.csv", ab_rows)
    for r in ab_rows:
        print(
            f"{r['program']:30s} E={r['epochs']:2d} v87={r['v87_cached_us']:8.1f}us "
            f"bk={r['v88_bucket_only_us']:8.1f}us ({r['bucket_vs_v87']:.3f}x) "
            f"fu={r['v88_fused_only_us']:8.1f}us ({r['fused_vs_v87']:.3f}x) "
            f"full={r['v88_full_us']:8.1f}us ({r['full_vs_v87']:.3f}x) "
            f"bmuls={r['bucket_muls_v87']}->{r['bucket_muls_v88']} hits={r['bucket_hits']} "
            f"{r['v88_full_gops']:.2f} Gops/s"
        )

    print("\n=== 2. Equal-Budget 3-Way Search Comparison (Train -> Held-Out Test) ===")
    s_rows = run_search_comparison_v88(batch_size=args.batch, cal_reps=args.cal_reps, budget=args.budget)
    write_csv(out_dir / "search-comparison-v88.csv", s_rows)
    for r in s_rows:
        print(
            f"{r['method']:20s} {r['split']:13s} pol={r['policy']:24s} "
            f"no_reg={r['no_regress']}/{r['n_cases']} near={r['near_oracle']}/{r['n_cases']} "
            f"vs_dir={r['gmean_vs_direct']:.2f}x (min {r['worst_vs_direct']:.3f}x) "
            f"vs_or={r['gmean_vs_oracle']:.3f} (min {r['worst_vs_oracle']:.3f})"
        )


if __name__ == "__main__":
    main()
