"""CLI entry point for v9.8 (GNO-V98-SLIMPLAN-TRIPBUCKET-OCCMASK-OS-IR) benchmarks and policy search."""

from __future__ import annotations

import argparse
import math

from .experiment import (
    DIR,
    build_benchmark_streams,
    run_paired_stream_benchmark,
    run_policy_search_compare,
    write_stream_csv,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run v9.8 Reg4SCC + Direct Composite-Power + Zero-Copy Blind-Write benchmarks.")
    ap.add_argument("--reps", type=int, default=9, help="Paired AB/BA repetitions per stream.")
    ap.add_argument("--budget", type=int, default=16, help="Evaluation budget for policy search.")
    ap.add_argument("--tier", choices=["native", "avx2", "scalar"], default="native")
    ap.add_argument("--skip-search", action="store_true")
    args = ap.parse_args()

    streams = build_benchmark_streams()
    rows = run_paired_stream_benchmark(streams, reps=args.reps, tier=args.tier, verify_oracle=True)
    stream_csv = DIR / "stream-v98.csv"
    write_stream_csv(rows, stream_csv)

    print("=== v9.8 Paired AB/BA Multi-Program OS Stream Benchmark (CPU-emulated, physical_gpu_ready=false) ===")
    for r in rows:
        print(
            f"{r['stream']:36s} | M0={r['m0_scalar_us']:8.1f}us | M1={r['m1_v90_unified_us']:7.1f}us | "
            f"M2={r['m2_v93_costmodel_us']:7.1f}us | M3(v97)={r['m3_v97_reg4scc_us']:7.1f}us | "
            f"M4(v98)={r['m4_v98_slimplan_us']:7.1f}us | "
            f"M4/M3={r['speedup_m4_vs_m3']:5.3f}x ({r['m4_vs_m3_wins']}, p={r['p_m4_vs_m3']}) | "
            f"3s={r['m4_3scc_ops']} 4s={r['m4_4scc_ops']} dp_sv={r['m4_dpow_saved']} zc={r['m4_zc_blind_saved']}"
        )

    def _gm(col: str) -> float:
        vals = [float(r[col]) for r in rows]
        return math.exp(sum(math.log(v) for v in vals) / len(vals))

    gm0, gm1, gm2, gm3, gm4 = (
        _gm("m0_scalar_us"),
        _gm("m1_v90_unified_us"),
        _gm("m2_v93_costmodel_us"),
        _gm("m3_v97_reg4scc_us"),
        _gm("m4_v98_slimplan_us"),
    )
    print(
        f"GEOMEAN ({len(rows)} streams) | M0={gm0:.2f}us | M1={gm1:.2f}us | M2={gm2:.2f}us | "
        f"M3(v97)={gm3:.2f}us | M4(v98)={gm4:.2f}us | M4/M3={gm3/gm4:.3f}x | M4/M0={gm0/gm4:.3f}x"
    )
    print(f"Wrote {stream_csv}")

    if not args.skip_search:
        srows = run_policy_search_compare(budget=args.budget, tier=args.tier)
        search_csv = DIR / "search-compare-v98.csv"
        write_stream_csv(srows, search_csv)
        print("\n=== v9.8 Separated Train (10) vs. Held-Out Test (11) Policy Search ===")
        for sr in srows:
            print(
                f"{sr['method']:22s} | train={sr['train_geomean_us']:7.1f}us ({sr['train_geomean_vs_m0']:5.3f}x, worst={sr['train_worst_vs_m0']:5.3f}x) | "
                f"test={sr['test_geomean_us']:7.1f}us ({sr['test_geomean_vs_m0']:5.3f}x, worst={sr['test_worst_vs_m0']:5.3f}x) | "
                f"cfg={sr['cfg']}"
            )
        print(f"Wrote {search_csv}")


if __name__ == "__main__":
    main()
