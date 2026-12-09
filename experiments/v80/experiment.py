"""Benchmark & granularity-crossover study for GPU-Native OS v8.0 (`GNO-TENSOR-ISA`)."""
import csv
import json
import os
import platform
import time
from typing import Any, Dict, List

import numpy as np

from .runtime import (
    MODE_NAMES,
    GnoV80TensorISA,
    emit_v80_cuda_spec,
    eval_v80_python_oracle,
    generate_program,
)

DIR = os.path.dirname(os.path.abspath(__file__))


def _pct(vals: List[float], q: float) -> float:
    return float(np.percentile(np.array(vals, dtype=np.float64), q))


def run_v80_experiment(batch_size: int = 1024, reps: int = 15, density_thresh_permille: int = 400) -> Dict[str, Any]:
    t0 = time.time()
    cuda_meta = emit_v80_cuda_spec()
    isa = GnoV80TensorISA()

    workloads = [
        ("sparse_k64", 64, "sparse"),
        ("fillin_k192", 192, "dense"),
        ("fillin_k384", 384, "dense"),
        ("hot16_k1024", 1024, "hot16"),
        ("dense_k4096", 4096, "dense"),
        ("dense_k8192", 8192, "dense"),
    ]

    rows: List[Dict[str, Any]] = []
    for name, k_len, prof in workloads:
        prog = generate_program(k_len, mix_profile=prof, seed=8001 + k_len)

        py_xor = eval_v80_python_oracle(prog, batch_size=16, tx_abort_every=10, seed=8001)
        for m in ("scalar", "sparse_csr", "dense_simd", "auto"):
            chk = isa.run_bench(prog, batch_size=16, mode=m, density_thresh_permille=density_thresh_permille, tx_abort_every=10, seed=8001)
            assert chk["state_xor_64"] == py_xor, f"Oracle mismatch on {name} mode={m}"

        modes = ["scalar", "sparse_csr", "dense_simd", "auto"]
        t_tot: Dict[str, List[float]] = {m: [] for m in modes}
        t_exec: Dict[str, List[float]] = {m: [] for m in modes}
        meta_m: Dict[str, Dict[str, Any]] = {}
        ref_xor = None

        for m in modes:
            isa.run_bench(prog, batch_size=batch_size, mode=m, density_thresh_permille=density_thresh_permille, tx_abort_every=10, seed=8001)

        for r in range(reps):
            order = modes if (r & 1) == 0 else list(reversed(modes))
            for m in order:
                res = isa.run_bench(prog, batch_size=batch_size, mode=m, density_thresh_permille=density_thresh_permille, tx_abort_every=10, seed=8001)
                if ref_xor is None:
                    ref_xor = res["state_xor_64"]
                else:
                    assert res["state_xor_64"] == ref_xor, f"Cross-mode XOR mismatch on {name} mode={m}"
                t_tot[m].append(res["total_us"])
                t_exec[m].append(res["exec_us"])
                meta_m[m] = res

        sc_p50 = _pct(t_tot["scalar"], 50)
        for m in modes:
            p50 = _pct(t_tot[m], 50)
            p95 = _pct(t_tot[m], 95)
            p99 = _pct(t_tot[m], 99)
            exec_p50 = _pct(t_exec[m], 50)
            sp = sc_p50 / max(1e-6, p50)
            mm = meta_m[m]
            row = {
                "workload": name,
                "n_instr": k_len,
                "batch_size": batch_size,
                "nnz": int(mm["nnz"]),
                "density": round(mm["density"], 4),
                "mode_req": m,
                "mode_sel": MODE_NAMES[int(mm["mode_selected"])],
                "compile_us": round(mm["compile_us"], 2),
                "exec_p50_us": round(exec_p50, 2),
                "total_p50_us": round(p50, 2),
                "total_p95_us": round(p95, 2),
                "total_p99_us": round(p99, 2),
                "speedup_vs_scalar": round(sp, 2),
                "g_eff_ops_p50": round((k_len * batch_size) / (p50 * 1e3), 3),
                "avx512_active": int(mm["avx512_active"]),
            }
            rows.append(row)
        print(
            f"[{name:11s} nnz={meta_m['auto']['nnz']:4d} dens={meta_m['auto']['density']:.3f}] "
            f"scalar={sc_p50:6.1f}us | csr={_pct(t_tot['sparse_csr'], 50):6.1f}us ({sc_p50/_pct(t_tot['sparse_csr'],50):5.2f}x) | "
            f"dense={_pct(t_tot['dense_simd'], 50):6.1f}us ({sc_p50/_pct(t_tot['dense_simd'],50):5.2f}x) | "
            f"auto({MODE_NAMES[int(meta_m['auto']['mode_selected'])]:10s})={_pct(t_tot['auto'], 50):6.1f}us ({sc_p50/_pct(t_tot['auto'],50):5.2f}x)"
        )

    csv_path = os.path.join(DIR, "crossover-v80.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    return {
        "host": platform.platform(),
        "physical_gpu_ready": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "cuda": cuda_meta,
        "crossover_csv": csv_path,
    }


if __name__ == "__main__":
    meta = run_v80_experiment()
    print(json.dumps(meta, indent=2))
