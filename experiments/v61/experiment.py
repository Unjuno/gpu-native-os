"""GPU-Native OS v6.1 (`GNO-UNI`) Reproducible Experiment & Cross-Backend Verification Suite.

Compares:
  1. `posix_emu`  : Copy-based POSIX/CRIU/pipe/host-staging baseline
  2. `uni_scalar` : GNO-UNI Unified Capability Arena Fabric (scalar 16-way probe)
  3. `uni_simd16` : GNO-UNI Unified Capability Arena Fabric (AVX-512 / AVX2 16-way SIMD probe)

Across 5 workloads (all compiled to GNO-ISA v2 64-bit bytecode):
  - `tx_kv`      : Transactional KV store + O(1) slot-direct undo + O(K_dirty) epoch recovery
  - `ipc_pipe`   : Zero-copy capability IPC pipeline + live capability revocation fault isolation
  - `fb_render`  : Direct GPU framebuffer compositor (64x64 RGBA32)
  - `tensor_svc` : Unified-arena tensor MAC compute service (zero host-device copy boundary)
  - `mixed_os`   : All 4 heterogeneous OS services interleaved on one unified kernel
"""
import csv
import hashlib
import os
import statistics
from typing import Any, Dict, List

from experiments.v61.runtime import (
    GnoV61NativeKernel,
    eval_uni_python_oracle,
    get_backend_digests,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

WORKLOADS = ["tx_kv", "ipc_pipe", "fb_render", "tensor_svc", "mixed_os"]
MODES = ["posix_emu", "uni_scalar", "uni_simd16"]


def _sha12(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def run_experiment(n_ops: int = 32_768, repeats: int = 7) -> Dict[str, Any]:
    seeds = [4101, 4102]
    cfg = {
        "num_actors": 32,
        "num_buckets": 1024,
        "probe_quad": 0,
        "num_epochs": 8,
        "workers": 1,
    }
    k = GnoV61NativeKernel()
    try:
        # Warmup JIT/cache
        for m in MODES:
            k.run_uni_bench(mode=m, workload="mixed_os", n_ops=2048, seed=4101, config=cfg)

        rows: List[Dict[str, Any]] = []
        cross_mismatches = 0
        total_checked = 0

        for wl in WORKLOADS:
            for seed in seeds:
                ref_hashes = None
                for rep in range(repeats):
                    # Interleave mode order across repeats to cancel thermal/clock drift
                    order = MODES[rep % len(MODES):] + MODES[:rep % len(MODES)]
                    for mode in order:
                        r = k.run_uni_bench(
                            mode=mode, workload=wl, n_ops=n_ops, seed=seed, config=cfg
                        )
                        sig = (
                            r["kv_xor_64"],
                            r["ipc_xor_64"],
                            r["fb_xor_64"],
                            r["tensor_xor_64"],
                            r["recovered_xor_64"],
                            r["committed_tx"],
                            r["aborted_tx"],
                            r["cap_faults"],
                            r["ipc_msgs_delivered"],
                            r["fb_pixels_written"],
                            r["tensor_macs"],
                        )
                        if ref_hashes is None:
                            ref_hashes = sig
                        elif sig != ref_hashes:
                            cross_mismatches += 1
                        total_checked += 1

                        rows.append({
                            "workload": wl,
                            "seed": seed,
                            "repeat": rep,
                            "mode": mode,
                            "simd_width_bits": r["simd_width_bits"],
                            "n_insns": r["n_insns"],
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "exec_us": round(r["exec_us"], 3),
                            "ipc_us": round(r["ipc_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3),
                            "recover_us": round(r["recover_us"], 3),
                            "m_insns_per_sec": round(r["m_insns_per_sec"], 3),
                            "ipc_payload_copied_bytes": r["ipc_payload_copied_bytes"],
                            "ckpt_bytes_written": r["ckpt_bytes_written"],
                            "hot_alloc_calls": r["hot_alloc_calls"],
                            "cap_faults": r["cap_faults"],
                            "kv_xor_hex": hex(r["kv_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "fb_xor_hex": hex(r["fb_xor_64"]),
                            "tensor_xor_hex": hex(r["tensor_xor_64"]),
                            "rec_xor_hex": hex(r["recovered_xor_64"]),
                        })

        # Independent pure-Python scalar oracle check across all 5 workloads x 2 seeds
        oracle_mismatches = 0
        oracle_checked = 0
        for wl in WORKLOADS:
            for seed in seeds:
                o = eval_uni_python_oracle(workload=wl, n_ops=2048, seed=seed, num_epochs=8)
                for mode in MODES:
                    r = k.run_uni_bench(mode=mode, workload=wl, n_ops=2048, seed=seed, config=cfg)
                    ok = (
                        r["kv_xor_64"] == o["kv_xor_64"]
                        and r["ipc_xor_64"] == o["ipc_xor_64"]
                        and r["fb_xor_64"] == o["fb_xor_64"]
                        and r["tensor_xor_64"] == o["tensor_xor_64"]
                        and r["recovered_xor_64"] == o["recovered_xor_64"]
                        and r["cap_faults"] == o["cap_faults"]
                        and r["committed_tx"] == o["committed_tx"]
                        and r["aborted_tx"] == o["aborted_tx"]
                    )
                    if not ok:
                        oracle_mismatches += 1
                    oracle_checked += 1

        csv_path = os.path.join(OUT_DIR, "measurements-v61.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        digests = get_backend_digests()
        print(
            f"GNO-UNI v6.1 Verification | cross_mismatches={cross_mismatches}/{total_checked} | "
            f"oracle_mismatches={oracle_mismatches}/{oracle_checked} | physical_gpu_ready=false"
        )
        print(
            f"Artifacts SHA256 | measurements-v61.csv={_sha12(csv_path)} ({len(rows)} rows) | "
            f"c11={digests['c11_simd']} cuda={digests['cuda_sm70_sm90']} wgsl={digests['webgpu_wgsl']}"
        )

        summary: Dict[str, Any] = {}
        for wl in WORKLOADS:
            print(f"\n--- Workload: {wl} (n_ops={n_ops}, E=8, {len(seeds)*repeats} samples/mode) ---")
            wl_rows = [r for r in rows if r["workload"] == wl]
            p50_posix = statistics.median(r["elapsed_us"] for r in wl_rows if r["mode"] == "posix_emu")
            summary[wl] = {}
            for mode in MODES:
                mrows = [r for r in wl_rows if r["mode"] == mode]
                vals = sorted(r["elapsed_us"] for r in mrows)
                p50 = statistics.median(vals)
                q1, q3 = vals[len(vals) // 4], vals[(3 * len(vals)) // 4]
                iqr = q3 - q1
                ex = statistics.median(r["exec_us"] for r in mrows)
                ip = statistics.median(r["ipc_us"] for r in mrows)
                ck = statistics.median(r["ckpt_us"] for r in mrows)
                rc = statistics.median(r["recover_us"] for r in mrows)
                cp = mrows[0]["ipc_payload_copied_bytes"]
                ckb = mrows[0]["ckpt_bytes_written"]
                al = mrows[0]["hot_alloc_calls"]
                simd_b = mrows[0]["simd_width_bits"]
                sp = p50_posix / p50 if p50 > 0 else 0.0
                summary[wl][mode] = {
                    "p50": p50, "iqr": iqr, "speedup_vs_posix": sp,
                    "exec_us": ex, "ipc_us": ip, "ckpt_us": ck, "rec_us": rc,
                    "copied_bytes": cp, "ckpt_bytes": ckb, "hot_allocs": al,
                }
                print(
                    f"  {mode:12s} ({simd_b:3d}b) P50={p50:8.2f}us (IQR={iqr:6.1f}) "
                    f"[{sp:5.2f}x POSIX] exec={ex:6.1f} ipc={ip:5.1f} ckpt={ck:5.1f} rec={rc:5.1f} "
                    f"| copy={cp:7d}B ckptB={ckb:7d}B allocs={al:5d}"
                )
        return {
            "cross_mismatches": cross_mismatches,
            "oracle_mismatches": oracle_mismatches,
            "summary": summary,
        }
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
