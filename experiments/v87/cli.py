"""CLI entry point for v8.7 GNO-SCC-CACHED-CFG-IR benchmarks and policy search."""

from __future__ import annotations

import argparse
from pathlib import Path

from .experiment import (
    run_cached_cfg_benchmarks,
    run_epoch_scaling,
    run_search_comparison,
    write_csv,
)
from .runtime import CostPolicyV87


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v8.7 GNO-SCC-CACHED-CFG-IR benchmarks")
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=13)
    parser.add_argument("--cal-reps", type=int, default=5)
    parser.add_argument("--budget", type=int, default=24)
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent

    print("=== 1. Equal-Budget 3-Way Search Comparison (Train -> Held-Out Test) ===")
    search_rows = run_search_comparison(batch_size=args.batch, cal_reps=args.cal_reps, budget=args.budget)
    write_csv(out_dir / "search-comparison-v87.csv", search_rows)
    for r in search_rows:
        print(
            f"{r['method']:20s} {r['split']:13s} pol={r['policy']:24s} "
            f"no_reg={r['no_regress']}/{r['n_cases']} near={r['near_oracle']}/{r['n_cases']} "
            f"vs_dir={r['gmean_vs_direct']:.2f}x (min {r['worst_vs_direct']:.3f}x) "
            f"vs_or={r['gmean_vs_oracle']:.3f} (min {r['worst_vs_oracle']:.3f})"
        )

    print("\n=== 2. Multi-Epoch Cached Dynamic-CFG & Boundary Benchmarks ===")
    bench_rows = run_cached_cfg_benchmarks(batch_size=args.batch, reps=args.reps, policy=CostPolicyV87())
    write_csv(out_dir / "cached-cfg-epochs-v87.csv", bench_rows)
    for r in bench_rows:
        print(
            f"{r['program']:32s} E={r['epochs']:2d} unc={r['auto4_uncached_us']:8.1f}us "
            f"cac={r['auto4_cached_us']:8.1f}us ({r['cached_vs_uncached']:.2f}x vs unc, "
            f"{r['cached_vs_direct']:.2f}x vs dir, {r['cached_vs_simt']:.3f}x vs simt) "
            f"tiers={r['tiers_DSYB']} hits=({r['plan_hits']},{r['basis_hits']}) "
            f"muls={r['muls_uncached']}->{r['muls_cached']} {r['cached_gops']:.2f} Gops/s"
        )

    print("\n=== 3. Multi-Epoch Amortization Scaling (E=1, 4, 16, 64) ===")
    scale_rows = run_epoch_scaling(batch_size=args.batch, reps=max(7, args.reps - 2), policy=CostPolicyV87())
    write_csv(out_dir / "epoch-scaling-v87.csv", scale_rows)
    for r in scale_rows:
        print(
            f"{r['program']:26s} E={r['epochs']:2d} unc={r['auto4_uncached_us']:9.1f}us "
            f"cac={r['auto4_cached_us']:9.1f}us ({r['cached_vs_uncached']:.2f}x vs unc, "
            f"{r['cached_vs_simt']:.3f}x vs simt) comp={r['compile_uncached_us']:.1f}->{r['compile_cached_us']:.1f}us "
            f"muls={r['muls_uncached']}->{r['muls_cached']}"
        )


if __name__ == "__main__":
    main()
