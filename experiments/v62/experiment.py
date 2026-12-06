"""GPU-Native OS v6.2 (`GNO-MULTI-WARP`) Full Multi-ASID (32 MiB > L2) & 4-Tier SIMD16 Ablation Suite."""
import csv
import hashlib
import os
import statistics
from typing import Any, Dict, List, Tuple

from experiments.v62.runtime import (
    CAP_ALL,
    DEFAULT_V62_CFG,
    OP_ADD32,
    OP_ADD64,
    OP_BLT,
    OP_FB_PLOT,
    OP_HALT,
    OP_IPC_RECV,
    OP_IPC_SEND,
    OP_LD64,
    OP_MOVI,
    OP_ST64,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    OP_XOR64,
    SIMD_AVX2_8,
    SIMD_AVX512_16,
    SIMD_SCALAR,
    SIMD_SSE2_4,
    GnoV62NativeKernel,
    emit_v62_cuda_megakernel,
    emit_v62_wgsl_kernel,
    eval_multi_asid_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

REGIMES: List[Tuple[int, str]] = [
    (0, "multi_asid_hetero_skew_32x"),
    (1, "multi_asid_massive_sparse_32x"),
    (2, "multi_asid_hot_fb_ipc_32x"),
]


def build_cooperative_multi_asid_prog() -> List[Tuple[int, int, int, int, int]]:
    return [
        (OP_MOVI, 1, 0, 0, 16),
        (OP_MOVI, 2, 0, 0, 0),
        (OP_MOVI, 3, 0, 0, 1),
        (OP_ADD64, 4, 0, 3, 0),
        (OP_MOVI, 5, 0, 0, 0x13579),
        (OP_TX_BEGIN, 0, 0, 0, 0),
        (OP_LD64, 6, 2, 0, 0),
        (OP_ADD64, 5, 5, 6, 0),
        (OP_ADD32, 7, 5, 0, 0),
        (OP_XOR64, 8, 5, 7, 0),
        (OP_ST64, 0, 2, 8, 32),
        (OP_IPC_SEND, 0, 4, 8, 0),
        (OP_IPC_RECV, 9, 0, 0, 0),
        (OP_XOR64, 5, 5, 9, 0),
        (OP_FB_PLOT, 0, 2, 5, 0),
        (OP_TX_COMMIT, 0, 0, 0, 0),
        (OP_ADD64, 2, 2, 3, 0),
        (OP_BLT, 0, 2, 1, 5),
        (OP_TX_BEGIN, 0, 0, 0, 0),
        (OP_MOVI, 10, 0, 0, 0xBEEF),
        (OP_ST64, 0, 3, 10, 32),
        (OP_TX_ABORT, 0, 0, 0, 0),
        (OP_LD64, 11, 3, 0, 32),
        (OP_HALT, 0, 0, 0, 0),
    ]


def run_experiment() -> Dict[str, Any]:
    k = GnoV62NativeKernel()
    try:
        cu_sha = emit_v62_cuda_megakernel()
        wgsl_sha = emit_v62_wgsl_kernel()

        prog = build_cooperative_multi_asid_prog()
        ref_isa = eval_multi_asid_python_oracle(prog, num_asids=16, max_steps=2048, cap_perms=CAP_ALL, seed=2901)
        isa_mismatches = 0
        for tier in (SIMD_SCALAR, SIMD_SSE2_4, SIMD_AVX2_8, SIMD_AVX512_16):
            cfg = dict(DEFAULT_V62_CFG, simd_tier=tier)
            got = k.run_multi_asid_isa(prog, num_asids=16, max_steps=2048, cap_perms=CAP_ALL, seed=2901, config=cfg)
            if got != ref_isa:
                isa_mismatches += 1

        n_ops_per_asid = 6_144
        seeds = [2901, 2902]
        repeats = 4

        cands = [
            ("posix_32asid_cow", "posix_multi_asid", dict(DEFAULT_V62_CFG, simd_tier=SIMD_SCALAR, autopilot=0)),
            ("v62_scalar16_fixed", "v62_simd16", dict(DEFAULT_V62_CFG, simd_tier=SIMD_SCALAR, autopilot=0, promote_thresh=16)),
            ("v62_sse2_4_fixed", "v62_simd16", dict(DEFAULT_V62_CFG, simd_tier=SIMD_SSE2_4, autopilot=0, promote_thresh=16)),
            ("v62_avx2_8_fixed", "v62_simd16", dict(DEFAULT_V62_CFG, simd_tier=SIMD_AVX2_8, autopilot=0, promote_thresh=16)),
            ("v62_avx512_16_fixed", "v62_simd16", dict(DEFAULT_V62_CFG, simd_tier=SIMD_AVX512_16, autopilot=0, promote_thresh=16)),
            ("v62_avx512_autopilot", "v62_simd16", dict(DEFAULT_V62_CFG, simd_tier=SIMD_AVX512_16, autopilot=1, promote_thresh=32)),
        ]

        meas_rows: List[Dict[str, Any]] = []
        cross_mismatches = 0
        total_checked = 0

        for reg_id, rname in REGIMES:
            for seed in seeds:
                ref_sig = None
                for rep in range(repeats):
                    for cname, mode_str, cfg in cands:
                        r = k.run_multi_bench(mode=mode_str, n_ops_per_asid=n_ops_per_asid, regime=reg_id, seed=seed, config=cfg)
                        sig = (r["read_xor_64"], r["ipc_xor_64"], r["recovered_xor_64"], r["fb_xor_64"])
                        if ref_sig is None:
                            ref_sig = sig
                        elif sig != ref_sig:
                            cross_mismatches += 1
                        total_checked += 1
                        meas_rows.append({
                            "seed": seed, "regime": rname, "repeat": rep, "candidate": cname,
                            "num_asids": r["num_asids"], "n_ops_total": r["n_ops_total"],
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "exec_us": round(r["exec_us"], 3), "ipc_us": round(r["ipc_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3), "recover_us": round(r["recover_us"], 3),
                            "m_ops_per_sec": round(r["m_ops_per_sec"], 3),
                            "retained_bytes": r["retained_bytes"], "written_bytes": r["written_bytes"],
                            "bucket_overflows": r["bucket_overflows"],
                            "pages_promoted": r["pages_promoted"],
                            "autopilot_switches": r["autopilot_switches"],
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                            "fb_xor_hex": hex(r["fb_xor_64"]),
                        })

        meas_csv = os.path.join(OUT_DIR, "measurements-v62.csv")
        with open(meas_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(meas_rows[0].keys()))
            writer.writeheader()
            writer.writerows(meas_rows)

        def _sha(p: str) -> str:
            with open(p, "rb") as fp:
                return hashlib.sha256(fp.read()).hexdigest()[:12]

        print("=== GNO-MULTI-WARP v6.2 Verification & Benchmark Report (physical_gpu_ready = false) ===")
        print(f"Multi-ASID ISA Oracle Checks: {isa_mismatches} / 4 mismatches")
        print(f"Cross-Kernel Bit-Exactness:   {cross_mismatches} / {total_checked} mismatches")
        print(f"SHA256: measurements-v62.csv={_sha(meas_csv)} ({len(meas_rows)} rows), cu={cu_sha}, wgsl={wgsl_sha}")
        return {"isa_mismatches": isa_mismatches, "cross_mismatches": cross_mismatches}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
