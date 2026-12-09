"""CLI entry point for v8.4 GNO-SCC-TRIANGULAR-IR benchmarks and calibration."""

from __future__ import annotations

import argparse

from .experiment import run_all_benchmarks


def main() -> None:
    p = argparse.ArgumentParser(description="Run v8.4 GNO-SCC-TRIANGULAR-IR benchmarks")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--reps", type=int, default=15)
    args = p.parse_args()

    out = run_all_benchmarks(batch_size=args.batch_size, reps=args.reps)
    cm = out["best_cost_model"]
    print(f"Elapsed: {out['elapsed_s']:.2f}s")
    print(f"Selected CostModel (Train-only): w_sq={cm.w_sq_milli}, w_apply={cm.w_apply_milli}, w_compile={cm.w_compile_milli}")
    print("\n=== Calibration (v83_proxy vs selected) ===")
    for row in out["calibration_rows"]:
        if row["candidate"] == "v83_proxy" or (
            row["w_sq_milli"] == cm.w_sq_milli and row["w_apply_milli"] == cm.w_apply_milli
        ):
            print(row)
    print("\n=== Loop Matpow Highlights ===")
    for row in out["loop_rows"]:
        if row["T"] in (4, 16, 64, 1024):
            print(
                f"{row['workload']:22s} T={row['T']:4d} wcc={row['wcc_blocks']} scc={row['scc_blocks']} "
                f"reach={row['reach_blocks']:2d} | dir={row['direct_us']:>8s} v83={row['v83_wcc_us']:>7s} "
                f"auto={row['auto_us']:>7s} ({row['auto_sel']:7s}) | vs_dir={row['auto_vs_direct']:>7s} "
                f"vs_v83={row['auto_vs_v83']:>6s} | {row['auto_gops']} Gops/s"
            )
    print("\n=== Mixed IR ===")
    for row in out["mixed_rows"]:
        print(
            f"{row['workload']:22s} wcc={row['wcc_blocks']} scc={row['scc_blocks']} reach={row['reach_blocks']:2d} "
            f"| dir={row['direct_us']:>7s} v83={row['v83_wcc_us']:>7s} auto={row['auto_us']:>7s} "
            f"| vs_dir={row['auto_vs_direct']:>6s} vs_v83={row['auto_vs_v83']:>6s} "
            f"fused={row['auto_fused']} skip={row['auto_skipped']}"
        )


if __name__ == "__main__":
    main()
