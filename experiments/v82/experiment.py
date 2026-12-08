"""Benchmark harness for GPU-Native OS v8.2 (`GNO-SUBBLOCK-IR`)."""
import csv
import json
import os
import platform
import time
from typing import Any, Dict, List

import numpy as np

from .runtime import (
    MODE_NAMES,
    GnoV82SubblockIR,
    emit_v82_cuda_spec,
    eval_v82_python_oracle,
    generate_mixed_program,
    generate_subspace_loop_body,
)

DIR = os.path.dirname(os.path.abspath(__file__))


def _pct(vals: List[float], q: float) -> float:
    return float(np.percentile(np.array(vals, dtype=np.float64), q))


def run_v82_experiment(batch_size: int = 1024, reps: int = 15) -> Dict[str, Any]:
    t0 = time.time()
    cuda_meta = emit_v82_cuda_spec()
    ir = GnoV82SubblockIR()

    # H1 / H3: Mixed linear/non-linear IR (paired AB/BA: direct vs v81_auto vs v82_auto)
    mixed_cases = [
        ("mixed_short_L16", 8, 16, 4, 16),
        ("mixed_fillin_L128", 4, 128, 4, 63),
        ("mixed_hot8_L512", 4, 512, 4, 8),
        ("mixed_hot16_L1024", 4, 1024, 4, 16),
        ("mixed_dense_L4096", 2, 4096, 4, 63),
    ]
    mixed_rows: List[Dict[str, Any]] = []
    for name, n_seg, lin_l, nl_l, hregs in mixed_cases:
        prog = generate_mixed_program(n_seg, lin_l, nl_l, hot_regs=hregs, seed=8201 + lin_l)
        py_xor = eval_v82_python_oracle(prog, iters=1, batch_size=16, tx_abort_every=10, seed=8201)
        for m in ("direct", "v81_auto", "auto"):
            chk = ir.run_mixed_ir_bench(prog, batch_size=16, mode=m, tx_abort_every=10, seed=8201)
            assert chk["state_xor_64"] == py_xor, f"Oracle mismatch mixed {name} mode={m}"

        modes = ["direct", "v81_auto", "auto"]
        t_tot = {m: [] for m in modes}
        t_cmp = {m: [] for m in modes}
        meta_m: Dict[str, Dict[str, Any]] = {}
        for m in modes:
            ir.run_mixed_ir_bench(prog, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8201)
        for r in range(reps):
            order = modes if (r & 1) == 0 else list(reversed(modes))
            for m in order:
                res = ir.run_mixed_ir_bench(prog, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8201)
                t_tot[m].append(res["total_us"])
                t_cmp[m].append(res["compile_us"])
                meta_m[m] = res
        assert meta_m["direct"]["state_xor_64"] == meta_m["v81_auto"]["state_xor_64"] == meta_m["auto"]["state_xor_64"]

        d_p50 = _pct(t_tot["direct"], 50)
        v81_p50 = _pct(t_tot["v81_auto"], 50)
        v82_p50 = _pct(t_tot["auto"], 50)
        v81_c = _pct(t_cmp["v81_auto"], 50)
        v82_c = _pct(t_cmp["auto"], 50)
        mixed_rows.append({
            "workload": name,
            "n_instr": len(prog),
            "hot_regs": hregs,
            "batch_size": batch_size,
            "n_segments": int(meta_m["auto"]["n_segments"]),
            "v82_fused": int(meta_m["auto"]["n_fused_segments"]),
            "v82_gate_skipped": int(meta_m["auto"]["n_gate_skipped"]),
            "direct_p50_us": round(d_p50, 2),
            "v81_auto_p50_us": round(v81_p50, 2),
            "v81_compile_p50_us": round(v81_c, 2),
            "v82_auto_p50_us": round(v82_p50, 2),
            "v82_compile_p50_us": round(v82_c, 2),
            "v82_p95_us": round(_pct(t_tot["auto"], 95), 2),
            "v82_vs_direct": round(d_p50 / max(1e-6, v82_p50), 2),
            "v82_vs_v81": round(v81_p50 / max(1e-6, v82_p50), 2),
        })
        print(
            f"[MIXED {name:17s}] direct={d_p50:7.1f}us | v81={v81_p50:7.1f}us (cmp={v81_c:5.1f}) | "
            f"v82={v82_p50:7.1f}us (cmp={v82_c:5.1f}) | vs_direct={d_p50/v82_p50:5.2f}x | vs_v81={v81_p50/v82_p50:5.2f}x"
        )

    # H2: Subspace-compressed O(log T) binary matrix exponentiation across active_dim d in {8, 16, 32, 63}
    loop_rows: List[Dict[str, Any]] = []
    for hregs in (8, 16, 32, 63):
        body = generate_subspace_loop_body(n_instr=32, hot_regs=hregs, seed=8201 + hregs, non_contiguous=(hregs < 63))
        for T in (1, 4, 16, 64, 256, 1024):
            if T <= 64:
                py_xor = eval_v82_python_oracle(body, iters=T, batch_size=16, tx_abort_every=10, seed=8201)
                for m in ("direct", "full64_matpow", "subblock", "auto"):
                    chk = ir.run_loop_bench(body, iters=T, batch_size=16, mode=m, tx_abort_every=10, seed=8201)
                    assert chk["state_xor_64"] == py_xor, f"Oracle mismatch d={hregs} T={T} mode={m}"

            modes = ["direct", "full64_matpow", "subblock", "auto"]
            t_tot = {m: [] for m in modes}
            t_cmp = {m: [] for m in modes}
            meta_m = {}
            for m in modes:
                ir.run_loop_bench(body, iters=T, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8201)
            for r in range(reps):
                order = modes if (r & 1) == 0 else list(reversed(modes))
                for m in order:
                    res = ir.run_loop_bench(body, iters=T, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8201)
                    t_tot[m].append(res["total_us"])
                    t_cmp[m].append(res["compile_us"])
                    meta_m[m] = res
            xors = {meta_m[m]["state_xor_64"] for m in modes}
            assert len(xors) == 1, f"Loop XOR mismatch d={hregs} T={T}"

            d_p50 = _pct(t_tot["direct"], 50)
            f64_p50 = _pct(t_tot["full64_matpow"], 50)
            sb_p50 = _pct(t_tot["subblock"], 50)
            au_p50 = _pct(t_tot["auto"], 50)
            for m in modes:
                p50 = _pct(t_tot[m], 50)
                c50 = _pct(t_cmp[m], 50)
                mm = meta_m[m]
                loop_rows.append({
                    "hot_regs": hregs,
                    "active_dim": int(mm["active_dim"]),
                    "k_body": 32,
                    "iters": T,
                    "batch_size": batch_size,
                    "mode_req": m,
                    "mode_sel": MODE_NAMES[int(mm["mode_selected"])],
                    "compile_p50_us": round(c50, 2),
                    "total_p50_us": round(p50, 2),
                    "total_p95_us": round(_pct(t_tot[m], 95), 2),
                    "speedup_vs_direct": round(d_p50 / max(1e-6, p50), 2),
                    "speedup_vs_full64": round(f64_p50 / max(1e-6, p50), 2),
                    "g_eff_ops_p50": round((32 * T * batch_size) / (p50 * 1e3), 3),
                })
            print(
                f"[LOOP d={meta_m['auto']['active_dim']:2d} T={T:4d}] direct={d_p50:7.1f}us | "
                f"full64={f64_p50:6.1f}us | subblk={sb_p50:6.1f}us ({f64_p50/sb_p50:5.2f}x vs f64) | "
                f"auto({MODE_NAMES[int(meta_m['auto']['mode_selected'])]:8s})={au_p50:6.1f}us ({d_p50/au_p50:6.2f}x vs dir)"
            )

    mixed_csv = os.path.join(DIR, "mixed-ir-v82.csv")
    with open(mixed_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mixed_rows[0].keys()))
        w.writeheader()
        w.writerows(mixed_rows)

    loop_csv = os.path.join(DIR, "subblock-matpow-v82.csv")
    with open(loop_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(loop_rows[0].keys()))
        w.writeheader()
        w.writerows(loop_rows)

    return {
        "host": platform.platform(),
        "physical_gpu_ready": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "cuda": cuda_meta,
        "mixed_ir_csv": mixed_csv,
        "subblock_matpow_csv": loop_csv,
    }


if __name__ == "__main__":
    meta = run_v82_experiment()
    print(json.dumps(meta, indent=2))
