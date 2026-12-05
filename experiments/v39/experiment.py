"""GPU-Native OS v3.9 Experiment Harness:
  - H1: Flat-SoA branchless AVX-512 + multi-SM packet rate vs branching AoS sk_buff baseline
  - H2: Multi-core scaling (soa_predicated_mp vs soa_predicated_1t) on 1,048,576 packets
  - H3: 100% bit-exact classification & RSS flow-hash against independent pure-Python oracle
  - Saves `measurements-v39.csv`, `gno_v39_net_megakernel.cu`, and `gno_v39_terminal.png`.
"""
import csv
import hashlib
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v39.runtime import (
    GnoV39NativeKernel,
    emit_v39_net_cuda_source,
    eval_net_python_oracle,
)
from experiments.v39.shell import GnoShellV39


def _median(vals: list[float]) -> float:
    return float(statistics.median(vals))


def run_v39_experiment(
    n_packets: int = 1_048_576,
    repeats: int = 15,
    save_artifacts: bool = True,
) -> dict:
    v39_dir = Path(__file__).resolve().parent
    k = GnoV39NativeKernel(mode="opt")
    try:
        sh = GnoShellV39(k, boot_banner=True, use_native_exec=True)

        oracle = eval_net_python_oracle(n_packets=16_384)
        for m in ("aos_scalar_branch", "soa_predicated_1t", "soa_predicated_mp"):
            chk = k.run_net_bench(mode=m, n_packets=16_384)
            for key in ("allow_cnt", "drop_cnt", "redir_cnt", "allow_bytes", "flow_xor"):
                assert chk[key] == oracle[key], f"{m} {key} mismatch: {chk[key]} != {oracle[key]}"

        modes = ("aos_scalar_branch", "soa_predicated_1t", "soa_predicated_mp")
        for m in modes:
            k.run_net_bench(mode=m, n_packets=n_packets)

        rows: list[dict] = []
        ref = None
        for rep in range(repeats):
            order = modes if (rep % 2 == 0) else tuple(reversed(modes))
            for m in order:
                r = k.run_net_bench(mode=m, n_packets=n_packets)
                if ref is None:
                    ref = (r["allow_cnt"], r["drop_cnt"], r["redir_cnt"], r["allow_bytes"], r["flow_xor"])
                else:
                    cur = (r["allow_cnt"], r["drop_cnt"], r["redir_cnt"], r["allow_bytes"], r["flow_xor"])
                    assert cur == ref, f"Result drift in {m} rep {rep}: {cur} != {ref}"
                rows.append({
                    "repeat": rep,
                    "mode": m,
                    "workers": r["workers"],
                    "n_packets": r["n_packets"],
                    "elapsed_us": f"{r['elapsed_us']:.3f}",
                    "mpps": f"{r['mpps']:.3f}",
                    "allow_cnt": r["allow_cnt"],
                    "drop_cnt": r["drop_cnt"],
                    "redir_cnt": r["redir_cnt"],
                    "allow_bytes": r["allow_bytes"],
                    "flow_xor_hex": f"0x{r['flow_xor']:08x}",
                })

        by_mode = {m: [r for r in rows if r["mode"] == m] for m in modes}
        summary = {}
        for m in modes:
            elaps = [float(r["elapsed_us"]) for r in by_mode[m]]
            mpps = [float(r["mpps"]) for r in by_mode[m]]
            summary[m] = {
                "elapsed_p50_us": _median(elaps),
                "mpps_p50": _median(mpps),
                "workers": int(by_mode[m][0]["workers"]),
            }

        spd_vs_aos = summary["aos_scalar_branch"]["elapsed_p50_us"] / max(summary["soa_predicated_mp"]["elapsed_p50_us"], 1e-6)
        mp_scaling = summary["soa_predicated_1t"]["elapsed_p50_us"] / max(summary["soa_predicated_mp"]["elapsed_p50_us"], 1e-6)

        if save_artifacts:
            csv_path = v39_dir / "measurements-v39.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            cu_path = v39_dir / "gno_v39_net_megakernel.cu"
            cu_path.write_text(emit_v39_net_cuda_source(), encoding="utf-8")

            sh.execute("sh /home/net_demo.sh", echo_prompt=True)
            png_path = v39_dir / "gno_v39_terminal.png"
            k.save_png(str(png_path), scale=2)

            csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:12]
            cu_sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
        else:
            csv_sha = ""
            cu_sha = ""

        return {
            "physical_gpu_ready": False,
            "workers": summary["soa_predicated_mp"]["workers"],
            "n_packets": n_packets,
            "repeats": repeats,
            "summary": summary,
            "speedup_vs_aos": spd_vs_aos,
            "mp_scaling": mp_scaling,
            "allow_cnt": ref[0],
            "drop_cnt": ref[1],
            "redir_cnt": ref[2],
            "allow_bytes": ref[3],
            "flow_xor_hex": f"0x{ref[4]:08x}",
            "csv_sha256": csv_sha,
            "cu_sha256": cu_sha,
        }
    finally:
        k.close()


if __name__ == "__main__":
    res = run_v39_experiment(save_artifacts=True)
    s = res["summary"]
    print("=== GPU-Native OS v3.9 (GNO-NET Flat-SoA Zero-Copy Dataplane) ===")
    print(f"Workers: {res['workers']} | Packets: {res['n_packets']} | physical_gpu_ready={res['physical_gpu_ready']}")
    for m in ("aos_scalar_branch", "soa_predicated_1t", "soa_predicated_mp"):
        sm = s[m]
        print(f"  {m:18s}: P50={sm['elapsed_p50_us']:8.2f}us | {sm['mpps_p50']:8.1f} Mpps ({sm['workers']}T)")
    print(f"H1 Speedup vs AoS scalar branch : {res['speedup_vs_aos']:.2f}x")
    print(f"H2 Multi-Core Scaling (MP/1T)   : {res['mp_scaling']:.2f}x")
    print(f"H3 Oracle Exactness             : PASS (ALLOW={res['allow_cnt']}, DROP={res['drop_cnt']}, REDIR={res['redir_cnt']}, xor={res['flow_xor_hex']})")
    print(f"Artifacts SHA-256: csv={res['csv_sha256']} cu={res['cu_sha256']}")
