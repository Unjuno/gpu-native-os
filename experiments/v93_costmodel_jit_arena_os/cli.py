"""CLI entry point for v9.3 (GNO-COSTMODEL-JIT-ARENA-OS-IR) benchmarks and policy search."""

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
    ap = argparse.ArgumentParser(description="Run v9.3 cost-model JIT + pre-sized WaveArena OS stream benchmarks.")
    ap.add_argument("--reps", type=int, default=9, help="Paired AB/BA repetitions per stream.")
    ap.add_argument("--budget", type=int, default=16, help="Evaluation budget for policy search.")
    ap.add_argument("--tier", choices=["native", "avx2", "scalar"], default="native")
    ap.add_argument("--skip-search", action="store_true")
    args = ap.parse_args()

    streams = build_benchmark_streams()
    rows = run_paired_stream_benchmark(streams, reps=args.reps, tier=args.tier, verify_oracle=True)
    stream_csv = DIR / "stream-v93.csv"
    write_stream_csv(rows, stream_csv)

    print("=== v9.3 Paired AB/BA Multi-Program OS Stream Benchmark (CPU-emulated, physical_gpu_ready=false) ===")
    for r in rows:
        print(
            f"{r['stream']:26s} | M0={r['m0_scalar_us']:8.1f}us | M1(v86)={r['m1_v86_cold_us']:7.1f}us | "
            f"M2(v91)={r['m2_v91_eager_us']:7.1f}us | M3(v92)={r['m3_v92_lazy_us']:7.1f}us | "
            f"M4(v93)={r['m4_v93_costmodel_us']:7.1f}us | "
            f"M4/M2={r['speedup_m4_vs_m2']:5.3f}x ({r['m4_vs_m2_wins']}, p={r['p_m4_vs_m2']}) | "
            f"M4/M3={r['speedup_m4_vs_m3']:5.3f}x ({r['m4_vs_m3_wins']}, p={r['p_m4_vs_m3']}) | "
            f"allocs(M2/M3/M4)={r['m2_allocs']}/{r['m3_allocs']}/{r['m4_allocs']} | "
            f"t0/upg/dir={r['m4_tier0']}/{r['m4_tier1_upg']}/{r['m4_tier1_dir']}"
        )
    print(f"Wrote {stream_csv}")

    if not args.skip_search:
        srows = run_policy_search_compare(budget=args.budget, tier=args.tier)
        search_csv = DIR / "search-compare-v93.csv"
        write_stream_csv(srows, search_csv)
        print("\n=== v9.3 Separated Train (4) vs. Held-Out Test (4) Policy Search ===")
        for sr in srows:
            print(
                f"{sr['method']:22s} | train={sr['train_geomean_us']:7.1f}us ({sr['train_geomean_vs_m0']:5.3f}x, worst={sr['train_worst_vs_m0']:5.3f}x) | "
                f"test={sr['test_geomean_us']:7.1f}us ({sr['test_geomean_vs_m0']:5.3f}x, worst={sr['test_worst_vs_m0']:5.3f}x) | "
                f"cfg={sr['cfg']}"
            )
        print(f"Wrote {search_csv}")


if __name__ == "__main__":
    main()
