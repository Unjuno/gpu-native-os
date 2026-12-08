"""Benchmark harness for GPU-Native OS v8.1 (`GNO-MATPOW-IR`)."""
import csv
import json
import os
import platform
import time
from typing import Any, Dict, List

import numpy as np

from .runtime import (
    MODE_NAMES,
    GnoV81MatpowIR,
    emit_v81_cuda_spec,
    eval_v81_python_oracle,
    generate_loop_body,
    generate_mixed_program,
)

DIR = os.path.dirname(os.path.abspath(__file__))


def _pct(vals: List[float], q: float) -> float:
    return float(np.percentile(np.array(vals, dtype=np.float64), q))


def run_v81_experiment(batch_size: int = 1024, reps: int = 15) -> Dict[str, Any]:
    t0 = time.time()
    cuda_meta = emit_v81_cuda_spec()
    ir = GnoV81MatpowIR()

    body = generate_loop_body(n_instr=32, seed=8101)
    loop_rows: List[Dict[str, Any]] = []
    for T in (1, 4, 16, 64, 256, 1024):
        if T <= 64:
            py_xor = eval_v81_python_oracle(body, iters=T, batch_size=16, tx_abort_every=10, seed=8101)
            for m in ("direct", "matpow", "auto"):
                chk = ir.run_loop_bench(body, iters=T, batch_size=16, mode=m, tx_abort_every=10, seed=8101)
                assert chk["state_xor_64"] == py_xor, f"Oracle mismatch loop T={T} mode={m}"

        modes = ["direct", "matpow", "auto"]
        t_tot = {m: [] for m in modes}
        meta_m: Dict[str, Dict[str, Any]] = {}
        ref_xor = None
        for m in modes:
            ir.run_loop_bench(body, iters=T, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8101)
        for r in range(reps):
            order = modes if (r & 1) == 0 else list(reversed(modes))
            for m in order:
                res = ir.run_loop_bench(body, iters=T, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8101)
                if ref_xor is None:
                    ref_xor = res["state_xor_64"]
                else:
                    assert res["state_xor_64"] == ref_xor, f"Loop XOR mismatch T={T} mode={m}"
                t_tot[m].append(res["total_us"])
                meta_m[m] = res

        d_p50 = _pct(t_tot["direct"], 50)
        mp_p50 = _pct(t_tot["matpow"], 50)
        au_p50 = _pct(t_tot["auto"], 50)
        for m in modes:
            p50 = _pct(t_tot[m], 50)
            mm = meta_m[m]
            loop_rows.append({
                "k_body": 32,
                "iters": T,
                "batch_size": batch_size,
                "mode_req": m,
                "mode_sel": MODE_NAMES[int(mm["mode_selected"])],
                "nnz_final": int(mm["nnz_final"]),
                "compile_us": round(mm["compile_us"], 2),
                "total_p50_us": round(p50, 2),
                "total_p95_us": round(_pct(t_tot[m], 95), 2),
                "total_p99_us": round(_pct(t_tot[m], 99), 2),
                "speedup_vs_direct": round(d_p50 / max(1e-6, p50), 2),
                "g_eff_ops_p50": round((32 * T * batch_size) / (p50 * 1e3), 3),
            })
        print(
            f"[LOOP T={T:4d}] direct={d_p50:8.1f}us | matpow={mp_p50:6.1f}us ({d_p50/mp_p50:6.2f}x) | "
            f"auto({MODE_NAMES[int(meta_m['auto']['mode_selected'])]:6s})={au_p50:6.1f}us ({d_p50/au_p50:6.2f}x)"
        )

    mixed_cases = [
        ("mixed_short_L16", 8, 16, 4, 16),
        ("mixed_fillin_L128", 4, 128, 4, 63),
        ("mixed_hot16_L1024", 4, 1024, 4, 16),
        ("mixed_dense_L4096", 2, 4096, 4, 63),
    ]
    mixed_rows: List[Dict[str, Any]] = []
    for name, n_seg, lin_l, nl_l, hregs in mixed_cases:
        prog = generate_mixed_program(n_seg, lin_l, nl_l, hot_regs=hregs, seed=8201 + lin_l)
        py_xor = eval_v81_python_oracle(prog, iters=1, batch_size=16, tx_abort_every=10, seed=8201)
        for m in ("direct", "auto"):
            chk = ir.run_mixed_ir_bench(prog, batch_size=16, mode=m, tx_abort_every=10, seed=8201)
            assert chk["state_xor_64"] == py_xor, f"Oracle mismatch mixed {name} mode={m}"

        t_tot = {"direct": [], "auto": []}
        meta_m = {}
        for m in ("direct", "auto"):
            ir.run_mixed_ir_bench(prog, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8201)
        for r in range(reps):
            order = ("direct", "auto") if (r & 1) == 0 else ("auto", "direct")
            for m in order:
                res = ir.run_mixed_ir_bench(prog, batch_size=batch_size, mode=m, tx_abort_every=10, seed=8201)
                t_tot[m].append(res["total_us"])
                meta_m[m] = res
        assert meta_m["direct"]["state_xor_64"] == meta_m["auto"]["state_xor_64"]
        d_p50 = _pct(t_tot["direct"], 50)
        a_p50 = _pct(t_tot["auto"], 50)
        mixed_rows.append({
            "workload": name,
            "n_instr": len(prog),
            "batch_size": batch_size,
            "n_segments": int(meta_m["auto"]["n_segments"]),
            "n_fused_segments": int(meta_m["auto"]["n_fused_segments"]),
            "direct_p50_us": round(d_p50, 2),
            "auto_p50_us": round(a_p50, 2),
            "auto_p95_us": round(_pct(t_tot["auto"], 95), 2),
            "speedup_vs_direct": round(d_p50 / max(1e-6, a_p50), 2),
        })
        print(
            f"[MIXED {name:17s}] segs={meta_m['auto']['n_segments']:2d} fused={meta_m['auto']['n_fused_segments']} | "
            f"direct={d_p50:7.1f}us | auto={a_p50:7.1f}us ({d_p50/a_p50:5.2f}x)"
        )

    loop_csv = os.path.join(DIR, "matpow-v81.csv")
    with open(loop_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(loop_rows[0].keys()))
        w.writeheader()
        w.writerows(loop_rows)

    mixed_csv = os.path.join(DIR, "mixed-ir-v81.csv")
    with open(mixed_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mixed_rows[0].keys()))
        w.writeheader()
        w.writerows(mixed_rows)

    return {
        "host": platform.platform(),
        "physical_gpu_ready": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "cuda": cuda_meta,
        "matpow_csv": loop_csv,
        "mixed_ir_csv": mixed_csv,
    }


if __name__ == "__main__":
    meta = run_v81_experiment()
    print(json.dumps(meta, indent=2))
