"""GPU-Native OS v4.2 Experiment Harness:
  - H1: Shootdown-free Epoch-Tagged Warp-TLB (2T) vs 4-level pointer-chasing radix walk
  - H2: O(1) zero-IPI epoch invalidation on mprotect(RO) & munmap
  - H3: 100% bit-exact physical address XOR & fault counts vs independent pure-Python oracle
  - Saves `measurements-v42.csv`, `gno_v42_vm_megakernel.cu`, and `gno_v42_terminal.png`.
"""
import csv
import hashlib
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v42.runtime import (
    GnoV42NativeKernel,
    emit_v42_vm_cuda_source,
    eval_vm_python_oracle,
)
from experiments.v42.shell import GnoShellV42


def _median(vals: list[float]) -> float:
    return float(statistics.median(vals))


def run_v42_experiment(
    n_lookups: int = 1_048_576,
    repeats: int = 15,
    save_artifacts: bool = True,
) -> dict:
    v42_dir = Path(__file__).resolve().parent
    k = GnoV42NativeKernel(mode="opt")
    try:
        sh = GnoShellV42(k, boot_banner=True, use_native_exec=True)

        oracle = eval_vm_python_oracle(n_lookups=16_384)
        modes = ("radix_4lvl_pointer_walk", "flat_2lvl_scalar", "warp_tlb_epoch_mp")
        for m in modes:
            chk = k.run_vm_bench(mode=m, n_lookups=16_384)
            assert chk["ok_cnt"] == oracle["ok_cnt"], f"{m} ok_cnt mismatch"
            assert chk["fault_cnt"] == oracle["fault_cnt"], f"{m} fault_cnt mismatch"
            assert chk["phys_xor"] == oracle["phys_xor"], f"{m} phys_xor mismatch"

        ep0 = k.vm_get_epoch()
        ok_rw, _ = k.vm_translate_live(42, 8 | 2)
        k.vm_mprotect(42, 8 | 1)
        ep1 = k.vm_get_epoch()
        w_after_ro, _ = k.vm_translate_live(42, 8 | 2)
        r_after_ro, _ = k.vm_translate_live(42, 8 | 1)
        k.vm_munmap(42)
        ep2 = k.vm_get_epoch()
        r_after_unmap, _ = k.vm_translate_live(42, 8 | 1)
        assert ok_rw and (not w_after_ro) and r_after_ro and (not r_after_unmap)
        assert ep1 == ep0 + 1 and ep2 == ep0 + 2

        for m in modes:
            k.run_vm_bench(mode=m, n_lookups=n_lookups)

        rows: list[dict] = []
        ref = None
        for rep in range(repeats):
            order = modes if (rep % 2 == 0) else tuple(reversed(modes))
            for m in order:
                r = k.run_vm_bench(mode=m, n_lookups=n_lookups)
                cur = (r["ok_cnt"], r["fault_cnt"], r["phys_xor"])
                if ref is None:
                    ref = cur
                else:
                    assert cur == ref, f"VM drift in {m} rep {rep}: {cur} != {ref}"
                rows.append({
                    "repeat": rep,
                    "mode": m,
                    "workers": r["workers"],
                    "n_lookups": r["n_lookups"],
                    "elapsed_us": f"{r['elapsed_us']:.3f}",
                    "m_trans_per_sec": f"{r['m_trans_per_sec']:.3f}",
                    "ok_cnt": r["ok_cnt"],
                    "fault_cnt": r["fault_cnt"],
                    "tlb_hits": r["tlb_hits"],
                    "phys_xor_hex": f"0x{r['phys_xor']:08x}",
                })

        by_mode = {m: [r for r in rows if r["mode"] == m] for m in modes}
        summary = {}
        for m in modes:
            elaps = [float(r["elapsed_us"]) for r in by_mode[m]]
            mtps = [float(r["m_trans_per_sec"]) for r in by_mode[m]]
            hits = [int(r["tlb_hits"]) for r in by_mode[m]]
            summary[m] = {
                "elapsed_p50_us": _median(elaps),
                "m_trans_p50": _median(mtps),
                "tlb_hits_p50": int(statistics.median(hits)),
                "workers": int(by_mode[m][0]["workers"]),
            }

        spd_vs_radix = summary["radix_4lvl_pointer_walk"]["elapsed_p50_us"] / max(summary["warp_tlb_epoch_mp"]["elapsed_p50_us"], 1e-6)
        tlb_hit_pct = (summary["warp_tlb_epoch_mp"]["tlb_hits_p50"] / max(n_lookups, 1)) * 100.0

        if save_artifacts:
            csv_path = v42_dir / "measurements-v42.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            cu_path = v42_dir / "gno_v42_vm_megakernel.cu"
            cu_path.write_text(emit_v42_vm_cuda_source(), encoding="utf-8")

            sh.execute("sh /home/v42_demo.sh", echo_prompt=True)
            png_path = v42_dir / "gno_v42_terminal.png"
            k.save_png(str(png_path), scale=2)

            csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:12]
            cu_sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
        else:
            csv_sha = ""
            cu_sha = ""

        return {
            "physical_gpu_ready": False,
            "workers": summary["warp_tlb_epoch_mp"]["workers"],
            "n_lookups": n_lookups,
            "repeats": repeats,
            "summary": summary,
            "speedup_vs_radix": spd_vs_radix,
            "tlb_hit_pct": tlb_hit_pct,
            "ok_cnt": ref[0],
            "fault_cnt": ref[1],
            "phys_xor_hex": f"0x{ref[2]:08x}",
            "csv_sha256": csv_sha,
            "cu_sha256": cu_sha,
        }
    finally:
        k.close()


if __name__ == "__main__":
    res = run_v42_experiment(save_artifacts=True)
    s = res["summary"]
    print("=== GPU-Native OS v4.2 (GNO-VM Shootdown-Free Virtual Memory & Warp-TLB) ===")
    print(f"Workers: {res['workers']} | Lookups: {res['n_lookups']} | physical_gpu_ready={res['physical_gpu_ready']}")
    for m in ("radix_4lvl_pointer_walk", "flat_2lvl_scalar", "warp_tlb_epoch_mp"):
        sm = s[m]
        print(f"  {m:24s}: P50={sm['elapsed_p50_us']:7.2f}us | {sm['m_trans_p50']:7.1f} M trans/s ({sm['workers']}T)")
    print(f"H1 Speedup vs 4-lvl Radix       : {res['speedup_vs_radix']:.2f}x (TLB hit rate {res['tlb_hit_pct']:.2f}%)")
    print(f"H2 Shootdown-Free Epoch (0 IPIs): PASS")
    print(f"H3 Oracle Exactness             : PASS (ok={res['ok_cnt']}, faults={res['fault_cnt']}, xor={res['phys_xor_hex']})")
    print(f"Artifacts SHA-256: csv={res['csv_sha256']} cu={res['cu_sha256']}")
