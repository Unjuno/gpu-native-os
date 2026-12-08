"""Benchmark harness for GPU-Native OS v8.3 (`GNO-BLOCKDIAG-IR`)."""
import csv
import json
import os
import platform
import time
from typing import Any, Dict, List

import numpy as np

from .runtime import (
    MODE_NAMES,
    GnoV83BlockDiagIR,
    emit_v83_cuda_spec,
    eval_v83_python_oracle,
    generate_blockdiag_loop_body,
    generate_blockdiag_mixed_program,
)

DIR = os.path.dirname(os.path.abspath(__file__))


def _pct(vals: List[float], q: float) -> float:
    return float(np.percentile(np.array(vals, dtype=np.float64), q))


def run_v83_experiment(batch_size: int = 1024, reps: int = 15) -> Dict[str, Any]:
    t0 = time.time()
    cuda_meta = emit_v83_cuda_spec()
    ir = GnoV83BlockDiagIR()

    # H1: Multi-subsystem loops touching ALL 63 registers in C scrambled WCC blocks
    loop_topologies = [
        ("blocks_8x8_d63", [8, 8, 8, 8, 8, 8, 8, 7], 128),
        ("blocks_4x16_d63", [16, 16, 16, 15], 128),
        ("blocks_2x32_d63", [32, 31], 128),
        ("mono_1x63_d63", [63], 128),
        ("mono_1x32_d32", [32], 64),
    ]
    loop_rows: List[Dict[str, Any]] = []
    for name, bsz, k_body in loop_topologies:
        body = generate_blockdiag_loop_body(k_body, bsz, seed=8301 + len(bsz) * 17, permute=True)
        for T in (1, 4, 16, 64, 256, 1024):
            if T <= 64:
                py_xor = eval_v83_python_oracle(body, iters=T, batch_size=16, tx_abort_every=10, seed=8301)
                for m in ("direct", "v82_subblock", "blockdiag", "auto"):
                    chk = ir.run_loop_bench(body, iters=T, batch_size=16, mode=m, tx_abort_every=10, seed=8301)
                    assert chk["state_xor_64"] == py_xor, f"Oracle mismatch {name} T={T} mode={m}"

            modes = ["direct", "v82_subblock", "blockdiag", "auto"]
            t_tot = {m: [] for m in modes}
            t_cmp = {m: [] for m in modes}
            meta_m: Dict[str, Dict[str, Any]] = {}
            for m in modes:
                ir.run_loop_bench(body, iters=T, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8301)
            for r in range(reps):
                order = modes if (r & 1) == 0 else list(reversed(modes))
                for m in order:
                    res = ir.run_loop_bench(body, iters=T, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8301)
                    t_tot[m].append(res["total_us"])
                    t_cmp[m].append(res["compile_us"])
                    meta_m[m] = res
            assert len({meta_m[m]["state_xor_64"] for m in modes}) == 1, f"Loop XOR mismatch {name} T={T}"

            d_p50 = _pct(t_tot["direct"], 50)
            v82_p50 = _pct(t_tot["v82_subblock"], 50)
            bd_p50 = _pct(t_tot["blockdiag"], 50)
            au_p50 = _pct(t_tot["auto"], 50)
            for m in modes:
                p50 = _pct(t_tot[m], 50)
                c50 = _pct(t_cmp[m], 50)
                mm = meta_m[m]
                loop_rows.append({
                    "topology": name,
                    "k_body": k_body,
                    "active_dim": int(mm["active_dim"]),
                    "n_blocks": int(mm["n_blocks"]),
                    "max_block_dim": int(mm["max_block_dim"]),
                    "iters": T,
                    "batch_size": batch_size,
                    "mode_req": m,
                    "mode_sel": MODE_NAMES[int(mm["mode_selected"])],
                    "compile_p50_us": round(c50, 2),
                    "total_p50_us": round(p50, 2),
                    "total_p95_us": round(_pct(t_tot[m], 95), 2),
                    "speedup_vs_direct": round(d_p50 / max(1e-6, p50), 2),
                    "speedup_vs_v82": round(v82_p50 / max(1e-6, p50), 2),
                    "g_eff_ops_p50": round((k_body * T * batch_size) / (p50 * 1e3), 3),
                })
            print(
                f"[LOOP {name:15s} blk={meta_m['blockdiag']['n_blocks']} T={T:4d}] "
                f"dir={d_p50:8.1f}us | v82={v82_p50:6.1f}us | bd={bd_p50:6.1f}us ({v82_p50/bd_p50:5.2f}x vs v82) | "
                f"auto({MODE_NAMES[int(meta_m['auto']['mode_selected'])]:9s})={au_p50:6.1f}us ({d_p50/au_p50:6.2f}x vs dir)"
            )

    # H2 / H3: Mixed IR with decoupled subsystems + dense D=64 specialization check
    mixed_cases = [
        ("mixed_fillin_L128", 4, 128, [63], 4),
        ("mixed_multi8x8_L1024", 4, 1024, [8, 8, 8, 8, 8, 8, 8, 7], 4),
        ("mixed_multi4x16_L1024", 4, 1024, [16, 16, 16, 15], 4),
        ("mixed_hot16_L1024", 4, 1024, [16], 4),
        ("mixed_dense_L4096", 2, 4096, [63], 4),
    ]
    mixed_rows: List[Dict[str, Any]] = []
    for name, n_seg, lin_l, bsz, nl_l in mixed_cases:
        prog = generate_blockdiag_mixed_program(n_seg, lin_l, bsz, nl_len=nl_l, seed=8301 + lin_l)
        py_xor = eval_v83_python_oracle(prog, iters=1, batch_size=16, tx_abort_every=10, seed=8301)
        for m in ("direct", "v82_subblock", "auto"):
            chk = ir.run_mixed_ir_bench(prog, batch_size=16, mode=m, tx_abort_every=10, seed=8301)
            assert chk["state_xor_64"] == py_xor, f"Oracle mismatch mixed {name} mode={m}"

        modes = ["direct", "v82_subblock", "auto"]
        t_tot = {m: [] for m in modes}
        t_cmp = {m: [] for m in modes}
        meta_m = {}
        for m in modes:
            ir.run_mixed_ir_bench(prog, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8301)
        for r in range(reps):
            order = modes if (r & 1) == 0 else list(reversed(modes))
            for m in order:
                res = ir.run_mixed_ir_bench(prog, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8301)
                t_tot[m].append(res["total_us"])
                t_cmp[m].append(res["compile_us"])
                meta_m[m] = res
        assert meta_m["direct"]["state_xor_64"] == meta_m["v82_subblock"]["state_xor_64"] == meta_m["auto"]["state_xor_64"]

        d_p50 = _pct(t_tot["direct"], 50)
        v82_p50 = _pct(t_tot["v82_subblock"], 50)
        v83_p50 = _pct(t_tot["auto"], 50)
        v82_c = _pct(t_cmp["v82_subblock"], 50)
        v83_c = _pct(t_cmp["auto"], 50)
        mixed_rows.append({
            "workload": name,
            "n_instr": len(prog),
            "n_blocks": int(meta_m["auto"]["n_blocks"]),
            "max_block_dim": int(meta_m["auto"]["max_block_dim"]),
            "v83_fused": int(meta_m["auto"]["n_fused_segments"]),
            "v83_gate_skipped": int(meta_m["auto"]["n_gate_skipped"]),
            "direct_p50_us": round(d_p50, 2),
            "v82_p50_us": round(v82_p50, 2),
            "v82_compile_us": round(v82_c, 2),
            "v83_p50_us": round(v83_p50, 2),
            "v83_compile_us": round(v83_c, 2),
            "v83_p95_us": round(_pct(t_tot["auto"], 95), 2),
            "v83_vs_direct": round(d_p50 / max(1e-6, v83_p50), 2),
            "v83_vs_v82": round(v82_p50 / max(1e-6, v83_p50), 2),
        })
        print(
            f"[MIXED {name:21s} blk={meta_m['auto']['n_blocks']}] direct={d_p50:7.1f}us | "
            f"v82={v82_p50:7.1f}us (cmp={v82_c:5.1f}) | v83={v83_p50:7.1f}us (cmp={v83_c:5.1f}) | "
            f"vs_dir={d_p50/v83_p50:5.2f}x | vs_v82={v82_p50/v83_p50:5.2f}x"
        )

    loop_csv = os.path.join(DIR, "blockdiag-matpow-v83.csv")
    with open(loop_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(loop_rows[0].keys()))
        w.writeheader()
        w.writerows(loop_rows)

    mixed_csv = os.path.join(DIR, "mixed-ir-v83.csv")
    with open(mixed_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mixed_rows[0].keys()))
        w.writeheader()
        w.writerows(mixed_rows)

    return {
        "host": platform.platform(),
        "physical_gpu_ready": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "cuda": cuda_meta,
        "blockdiag_matpow_csv": loop_csv,
        "mixed_ir_csv": mixed_csv,
    }


if __name__ == "__main__":
    meta = run_v83_experiment()
    print(json.dumps(meta, indent=2))
