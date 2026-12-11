"""CLI entry point for v9.6 (GNO-REG2SCC-EPOCH-OS-IR) benchmarks and policy search."""

from __future__ import annotations

import argparse

from .experiment import (
    DIR,
    build_benchmark_streams,
    run_paired_stream_benchmark,
    run_policy_search_compare,
    write_stream_csv,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run v9.6 Reg2SCC + Churn-Epoch + Lazy Cycle SCC OS stream benchmarks.")
    ap.add_argument("--reps", type=int, default=9, help="Paired AB/BA repetitions per stream.")
    ap.add_argument("--budget", type=int, default=16, help="Evaluation budget for policy search.")
    ap.add_argument("--tier", choices=["native", "avx2", "scalar"], default="native")
    ap.add_argument("--skip-search", action="store_true")
    args = ap.parse_args()

    streams = build_benchmark_streams()
    rows = run_paired_stream_benchmark(streams, reps=args.reps, tier=args.tier, verify_oracle=True)
    stream_csv = DIR / "stream-v96.csv"
    write_stream_csv(rows, stream_csv)

    print("=== v9.6 Paired AB/BA Multi-Program OS Stream Benchmark (CPU-emulated, physical_gpu_ready=false) ===")
    for r in rows:
        print(
            f"{r['stream']:30s} | M0={r['m0_scalar_us']:8.1f}us | M1(v90)={r['m1_v90_unified_us']:7.1f}us | "
            f"M2(v93)={r['m2_v93_costmodel_us']:7.1f}us | M3(v95)={r['m3_v95_depth_wcc_us']:7.1f}us | "
            f"M4(v96)={r['m4_v96_reg2scc_us']:7.1f}us | "
            f"M4/M3={r['speedup_m4_vs_m3']:5.3f}x ({r['m4_vs_m3_wins']}, p={r['p_m4_vs_m3']}) | "
            f"M4/M2={r['speedup_m4_vs_m2']:5.3f}x ({r['m4_vs_m2_wins']}, p={r['p_m4_vs_m2']}) | "
            f"ip2={r['m4_inplace_2scc_ops']} ep_sup={r['m4_churn_epoch_sup']} "
            f"lz_b={r['m4_cyc_scc_built']}/sk={r['m4_cyc_scc_skipped']}"
        )
    print(f"Wrote {stream_csv}")

    if not args.skip_search:
        srows = run_policy_search_compare(budget=args.budget, tier=args.tier)
        search_csv = DIR / "search-compare-v96.csv"
        write_stream_csv(srows, search_csv)
        print("\n=== v9.6 Separated Train (7) vs. Held-Out Test (8) Policy Search ===")
        for sr in srows:
            print(
                f"{sr['method']:22s} | train={sr['train_geomean_us']:7.1f}us ({sr['train_geomean_vs_m0']:5.3f}x, worst={sr['train_worst_vs_m0']:5.3f}x) | "
                f"test={sr['test_geomean_us']:7.1f}us ({sr['test_geomean_vs_m0']:5.3f}x, worst={sr['test_worst_vs_m0']:5.3f}x) | "
                f"cfg={sr['cfg']}"
            )
        print(f"Wrote {search_csv}")


if __name__ == "__main__":
    main()
