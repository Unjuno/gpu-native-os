"""CLI entrypoint for v8.7 GNO-PATH-TAINT-CVAR-TENSOR-ISA."""

from __future__ import annotations

import argparse
from typing import Callable, Dict

from experiments.v87_path_taint_cvar.runtime import (
    ALL_MODES,
    MODE_NAMES,
    WorkloadSpec,
    build_and_load_lib_v87,
    build_atomic_min_max_watermark,
    build_cas_lockfree_claim,
    build_cycle3_untainted,
    build_kv_cold_tainted_mixed,
    build_kv_post_load_compute_branch,
    build_kv_tainted_mem_branch,
    build_kv_untainted,
    run_python_oracle_v87,
    run_workload_v87,
)

WORKLOAD_BUILDERS: Dict[str, Callable[..., WorkloadSpec]] = {
    "kv_untainted": build_kv_untainted,
    "kv_post_load_compute_branch": build_kv_post_load_compute_branch,
    "kv_tainted_mem_branch": build_kv_tainted_mem_branch,
    "kv_cold_tainted_mixed": build_kv_cold_tainted_mixed,
    "atomic_min_max_watermark": build_atomic_min_max_watermark,
    "cas_lockfree_claim": build_cas_lockfree_claim,
    "cycle3_untainted": build_cycle3_untainted,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v8.7 GNO-PATH-TAINT-CVAR-TENSOR-ISA workloads.")
    parser.add_argument(
        "--workload",
        choices=["all", *WORKLOAD_BUILDERS.keys()],
        default="all",
        help="Workload to run (default: all).",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--mem-words", type=int, default=256)
    parser.add_argument("--verify", action="store_true", help="Verify every mode against Pure-Python oracle.")
    args = parser.parse_args()

    lib = build_and_load_lib_v87()
    selected = list(WORKLOAD_BUILDERS.keys()) if args.workload == "all" else [args.workload]

    for name in selected:
        wl = WORKLOAD_BUILDERS[name](mem_words=args.mem_words, batch_size=args.batch_size)
        oracle_xor = (
            run_python_oracle_v87(
                wl.blocks,
                wl.init_pc,
                mem_words=wl.mem_words,
                max_steps=wl.max_steps,
                init_loop_cnt=wl.init_loop_cnt,
                seed=wl.seed,
            )
            if args.verify
            else None
        )
        print(f"=== {wl.name} (B={args.batch_size}, mem_words={args.mem_words}) ===")
        for mode in ALL_MODES:
            res = run_workload_v87(wl, mode=mode, lib=lib)
            status = "OK" if (oracle_xor is None or res.state_xor_64 == oracle_xor) else "MISMATCH"
            print(
                f"  mode={mode} ({MODE_NAMES[mode]:<18s}) "
                f"taint86={res.static_taint_v86} taint87={res.static_taint_refined} "
                f"indep={res.used_indep_set} pt={res.used_path_taint} "
                f"blind={res.used_blind_fastpath} gate={res.used_direct_serial_gate} "
                f"waves={res.waves:<3d} ooo={res.ooo_commits:<4d} "
                f"recomp={res.recompute_ratio:.3f} us={res.total_us:8.2f} [{status}]"
            )
            if status == "MISMATCH":
                raise RuntimeError(
                    f"Oracle mismatch on {wl.name} mode={mode}: "
                    f"got 0x{res.state_xor_64:016x}, expected 0x{oracle_xor:016x}"
                )


if __name__ == "__main__":
    main()
