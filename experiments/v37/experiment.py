"""GPU-Native OS v3.7 Experiment Harness:
  - Verifies H3 (bit-exact multi-tenant collective reductions against independent scalar Python AST oracle)
  - Measures H1 (Head-of-Line blocking elimination: FIFO vs GNO-SCHED Preemptive P0 latency)
  - Measures H2 (Zero-register-spill tile preemption overhead vs Static Monolithic)
  - Saves raw per-repeat measurements (`measurements-v37.csv`), SM70+ CUDA megakernel
    (`gno_v37_preemptive_megakernel.cu`), and framebuffer terminal PNG (`gno_v37_terminal.png`).
"""
import csv
import hashlib
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v33.runtime import compile_gnoc_v33
from experiments.v34.runtime import eval_nstage_ast_reference
from experiments.v37.runtime import GnoV37NativeKernel, emit_v37_preemptive_cuda_source
from experiments.v37.shell import GnoShellV37


def _median(vals: list[float]) -> float:
    return float(statistics.median(vals))


def _p99(vals: list[float]) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, int(0.99 * len(s)))
    return float(s[idx])


def run_v37_experiment(
    bg_tasks: int = 2_097_152,
    rt_tasks: int = 4_096,
    quantum: int = 4_096,
    repeats: int = 15,
    save_artifacts: bool = True,
) -> dict:
    v37_dir = Path(__file__).resolve().parent
    k = GnoV37NativeKernel(mode="opt")
    try:
        sh = GnoShellV37(k, boot_banner=True, use_native_exec=True)

        p0_src = k.read_file("/home/clamp.gnoc").decode("ascii")
        p3_srcs = [
            k.read_file("/home/producer.gnoc").decode("ascii"),
            k.read_file("/home/consumer.gnoc").decode("ascii"),
            k.read_file("/home/scorer.gnoc").decode("ascii"),
        ]
        p0_blob = compile_gnoc_v33(p0_src)
        p3_blobs = [compile_gnoc_v33(s) for s in p3_srcs]

        oracle_p0 = eval_nstage_ast_reference([p0_src], n_tasks=rt_tasks)
        oracle_p3_small = eval_nstage_ast_reference(p3_srcs, n_tasks=16_384)
        for mode in ("fifo", "preemptive", "static"):
            chk = k.run_sched_scenario(
                [p0_blob], p3_blobs, mode=mode,
                bg_tasks=16_384, rt_tasks=rt_tasks, quantum=2_048,
                inject_pct=25, publish_shm=False,
            )
            for key_c, key_o in (
                ("sum", "r0_sum"),
                ("xor", "r0_xor"),
                ("min", "r0_min"),
                ("max", "r0_max"),
                ("count_nz", "r0_count_nz"),
            ):
                assert chk["p0"][key_c] == oracle_p0[key_o], (
                    f"P0 {mode} {key_c} mismatch: {chk['p0'][key_c]} != {oracle_p0[key_o]}"
                )
                assert chk["p3"][key_c] == oracle_p3_small[key_o], (
                    f"P3 {mode} {key_c} mismatch: {chk['p3'][key_c]} != {oracle_p3_small[key_o]}"
                )

        modes = ("fifo", "preemptive", "static")
        for m in modes:
            k.run_sched_scenario(
                [p0_blob], p3_blobs, mode=m,
                bg_tasks=bg_tasks, rt_tasks=rt_tasks, quantum=quantum,
                inject_pct=25, publish_shm=False,
            )

        rows: list[dict] = []
        ref_p0_sum = None
        ref_p3_sum = None
        for rep in range(repeats):
            order = modes if (rep % 2 == 0) else tuple(reversed(modes))
            for m in order:
                r = k.run_sched_scenario(
                    [p0_blob], p3_blobs, mode=m,
                    bg_tasks=bg_tasks, rt_tasks=rt_tasks, quantum=quantum,
                    inject_pct=25, publish_shm=(rep == repeats - 1),
                )
                if ref_p0_sum is None:
                    ref_p0_sum = r["p0"]["sum"]
                    ref_p3_sum = r["p3"]["sum"]
                else:
                    assert r["p0"]["sum"] == ref_p0_sum, f"P0 sum drift in {m} rep {rep}"
                    assert r["p3"]["sum"] == ref_p3_sum, f"P3 sum drift in {m} rep {rep}"
                rows.append({
                    "repeat": rep,
                    "mode": m,
                    "workers": r["workers"],
                    "bg_tasks": bg_tasks,
                    "rt_tasks": rt_tasks,
                    "quantum": quantum,
                    "p0_turnaround_us": f"{r['p0']['turnaround_us']:.3f}",
                    "p0_wait_us": f"{r['p0']['wait_us']:.3f}",
                    "p3_turnaround_us": f"{r['p3']['turnaround_us']:.3f}",
                    "makespan_us": f"{r['makespan_us']:.3f}",
                    "p3_preemptions": r["p3_preemptions"],
                    "p0_sum_hex": f"0x{r['p0']['sum']:08x}",
                    "p3_sum_hex": f"0x{r['p3']['sum']:08x}",
                })

        by_mode = {m: [r for r in rows if r["mode"] == m] for m in modes}
        summary = {}
        for m in modes:
            p0_lats = [float(r["p0_turnaround_us"]) for r in by_mode[m]]
            p0_waits = [float(r["p0_wait_us"]) for r in by_mode[m]]
            p3_lats = [float(r["p3_turnaround_us"]) for r in by_mode[m]]
            m_lats = [float(r["makespan_us"]) for r in by_mode[m]]
            preempts = [int(r["p3_preemptions"]) for r in by_mode[m]]
            summary[m] = {
                "p0_p50_us": _median(p0_lats),
                "p0_p99_us": _p99(p0_lats),
                "p0_wait_p50_us": _median(p0_waits),
                "p3_p50_us": _median(p3_lats),
                "makespan_p50_us": _median(m_lats),
                "preemptions_p50": int(statistics.median(preempts)),
                "workers": int(by_mode[m][0]["workers"]),
            }

        p0_speedup = summary["fifo"]["p0_p50_us"] / max(summary["preemptive"]["p0_p50_us"], 1e-6)
        overhead_pct = (
            (summary["preemptive"]["makespan_p50_us"] - summary["static"]["makespan_p50_us"])
            / max(summary["static"]["makespan_p50_us"], 1e-6)
            * 100.0
        )

        shm_p0 = k.shm_read("p0_preemptive")
        shm_p3 = k.shm_read("p3_preemptive")
        assert shm_p0 is not None and shm_p0["sum"] == ref_p0_sum
        assert shm_p3 is not None and shm_p3["sum"] == ref_p3_sum

        if save_artifacts:
            csv_path = v37_dir / "measurements-v37.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            cu_path = v37_dir / "gno_v37_preemptive_megakernel.cu"
            cu_src = emit_v37_preemptive_cuda_source()
            cu_path.write_text(cu_src, encoding="utf-8")

            sh.execute("sh /home/sched_demo.sh", echo_prompt=True)
            png_path = v37_dir / "gno_v37_terminal.png"
            k.save_png(str(png_path), scale=2)

            csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:12]
            cu_sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
        else:
            csv_sha = ""
            cu_sha = ""

        result = {
            "physical_gpu_ready": False,
            "workers": summary["preemptive"]["workers"],
            "bg_tasks": bg_tasks,
            "rt_tasks": rt_tasks,
            "quantum": quantum,
            "repeats": repeats,
            "summary": summary,
            "p0_speedup_vs_fifo": p0_speedup,
            "makespan_overhead_vs_static_pct": overhead_pct,
            "p0_sum_hex": f"0x{ref_p0_sum:08x}",
            "p3_sum_hex": f"0x{ref_p3_sum:08x}",
            "oracle_exact": True,
            "shm_channels": len(k.shm_list()),
            "csv_sha256": csv_sha,
            "cu_sha256": cu_sha,
        }
        return result
    finally:
        k.close()


if __name__ == "__main__":
    res = run_v37_experiment(save_artifacts=True)
    s = res["summary"]
    print("=== GPU-Native OS v3.7 (GNO-SCHED + GNO-SHM) ===")
    print(f"Workers: {res['workers']} | BG={res['bg_tasks']} | RT={res['rt_tasks']} | Q={res['quantum']} | physical_gpu_ready={res['physical_gpu_ready']}")
    for m in ("fifo", "preemptive", "static"):
        sm = s[m]
        print(
            f"  {m:10s}: P0_P50={sm['p0_p50_us']:7.2f}us (P99={sm['p0_p99_us']:7.2f}us, wait={sm['p0_wait_p50_us']:6.2f}us) | "
            f"P3_P50={sm['p3_p50_us']:7.2f}us | makespan={sm['makespan_p50_us']:7.2f}us | preempts={sm['preemptions_p50']}"
        )
    print(f"H1 P0 Speedup (Preemptive vs FIFO)     : {res['p0_speedup_vs_fifo']:.2f}x")
    print(f"H2 Makespan Overhead (vs Static)       : {res['makespan_overhead_vs_static_pct']:+.2f}%")
    print(f"H3 Oracle Exactness & SHM ({res['shm_channels']} ch)    : PASS (P0={res['p0_sum_hex']}, P3={res['p3_sum_hex']})")
    print(f"Artifacts SHA-256: csv={res['csv_sha256']} cu={res['cu_sha256']}")
