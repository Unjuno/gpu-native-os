"""GPU-Native OS v4.1 Experiment Harness:
  - H1: Zero-host-roundtrip self-hosting speedup (inkernel_c11_selfhost vs host_python_shell)
  - H2: Sub-microsecond per-command OS syscall latency (< 0.50 us/cmd, > 2.0 M cmds/s)
  - H3: 100% bit-exact equivalence against independent pure-Python PySelfHostOracle
  - Saves `measurements-v41.csv`, `gno_v41_selfhost_megakernel.cu`, and `gno_v41_terminal.png`.
"""
import csv
import hashlib
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v41.runtime import (
    GnoV41NativeKernel,
    PySelfHostOracle,
    build_selfhost_workload,
    emit_v41_selfhost_cuda_source,
)
from experiments.v41.shell import GnoShellV41


def _median(vals: list[float]) -> float:
    return float(statistics.median(vals))


def run_v41_experiment(
    n_cmds: int = 1000,
    repeats: int = 15,
    save_artifacts: bool = True,
) -> dict:
    v41_dir = Path(__file__).resolve().parent
    cmds = build_selfhost_workload(n_cmds)
    oracle = PySelfHostOracle().exec_batch(cmds)

    k = GnoV41NativeKernel(mode="opt")
    try:
        sh = GnoShellV41(k, boot_banner=True, use_native_exec=True)

        k.run_selfhost_host_python(cmds)
        k.run_selfhost_inkernel(cmds)

        rows: list[dict] = []
        modes = ("host_python_shell", "inkernel_c11_selfhost")
        for rep in range(repeats):
            order = modes if (rep % 2 == 0) else tuple(reversed(modes))
            for m in order:
                r = k.run_selfhost_host_python(cmds) if m == "host_python_shell" else k.run_selfhost_inkernel(cmds)
                assert r["cmds_executed"] == oracle["cmds_executed"], f"{m} cmds mismatch"
                assert r["file_count"] == oracle["file_count"], f"{m} file_count mismatch"
                assert r["sync_count"] == oracle["sync_count"], f"{m} sync_count mismatch"
                assert r["out_hash"] == oracle["out_hash"], (
                    f"{m} out_hash mismatch: 0x{r['out_hash']:08x} != 0x{oracle['out_hash']:08x}"
                )
                rows.append({
                    "repeat": rep,
                    "mode": m,
                    "cmds_executed": r["cmds_executed"],
                    "elapsed_us": f"{r['elapsed_us']:.3f}",
                    "us_per_cmd": f"{r['us_per_cmd']:.4f}",
                    "m_cmds_per_sec": f"{r['m_cmds_per_sec']:.3f}",
                    "file_count": r["file_count"],
                    "sync_count": r["sync_count"],
                    "out_hash_hex": f"0x{r['out_hash']:08x}",
                })

        by_mode = {m: [r for r in rows if r["mode"] == m] for m in modes}
        summary = {}
        for m in modes:
            elaps = [float(r["elapsed_us"]) for r in by_mode[m]]
            upc = [float(r["us_per_cmd"]) for r in by_mode[m]]
            mcps = [float(r["m_cmds_per_sec"]) for r in by_mode[m]]
            summary[m] = {
                "elapsed_p50_us": _median(elaps),
                "us_per_cmd_p50": _median(upc),
                "m_cmds_per_sec_p50": _median(mcps),
            }

        speedup = summary["host_python_shell"]["elapsed_p50_us"] / max(summary["inkernel_c11_selfhost"]["elapsed_p50_us"], 1e-6)

        if save_artifacts:
            csv_path = v41_dir / "measurements-v41.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            cu_path = v41_dir / "gno_v41_selfhost_megakernel.cu"
            cu_path.write_text(emit_v41_selfhost_cuda_source(), encoding="utf-8")

            sh.execute("sh /home/v41_demo.sh", echo_prompt=True)
            png_path = v41_dir / "gno_v41_terminal.png"
            k.save_png(str(png_path), scale=2)

            csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:12]
            cu_sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
        else:
            csv_sha = ""
            cu_sha = ""

        return {
            "physical_gpu_ready": False,
            "n_cmds": n_cmds,
            "repeats": repeats,
            "summary": summary,
            "speedup": speedup,
            "oracle": oracle,
            "csv_sha256": csv_sha,
            "cu_sha256": cu_sha,
        }
    finally:
        k.close()


if __name__ == "__main__":
    res = run_v41_experiment(save_artifacts=True)
    s = res["summary"]
    print("=== GPU-Native OS v4.1 (GNO-SELF In-Kernel Self-Hosting Shell Ring) ===")
    print(f"Commands: {res['n_cmds']} | Repeats: {res['repeats']} | physical_gpu_ready={res['physical_gpu_ready']}")
    for m in ("host_python_shell", "inkernel_c11_selfhost"):
        sm = s[m]
        print(
            f"  {m:22s}: P50={sm['elapsed_p50_us']:7.2f}us | {sm['us_per_cmd_p50']:6.4f}us/cmd | {sm['m_cmds_per_sec_p50']:6.2f} M cmds/s"
        )
    print(f"H1 Speedup (In-Kernel vs Host Python): {res['speedup']:.2f}x")
    print(f"H2 Sub-Microsecond Latency           : {s['inkernel_c11_selfhost']['us_per_cmd_p50']:.4f} us/cmd")
    print(f"H3 Oracle Exactness                  : PASS (files={res['oracle']['file_count']}, syncs={res['oracle']['sync_count']}, hash=0x{res['oracle']['out_hash']:08x})")
    print(f"Artifacts SHA-256: csv={res['csv_sha256']} cu={res['cu_sha256']}")
