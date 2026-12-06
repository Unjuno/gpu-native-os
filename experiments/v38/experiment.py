"""GPU-Native OS v3.8 Experiment Harness:
  - H1: Warp-Coalesced 2-Level Bitmap Slab Allocator vs Mutex Free-List & Scalar Atomic Bitmap
  - H2: Zero duplicate grants & zero leaked blocks across 262,144 concurrent alloc/free pairs
  - H3: O(1) generation-tagged capability safety (100% UAF & Double-Free rejection) vs PyBitmapSlabOracle
  - Saves `measurements-v38.csv`, `gno_v38_mm_megakernel.cu`, and `gno_v38_terminal.png`.
"""
import csv
import hashlib
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v38.runtime import (
    GnoV38NativeKernel,
    PyBitmapSlabOracle,
    emit_v38_mm_cuda_source,
)
from experiments.v38.shell import GnoShellV38


def _median(vals: list[float]) -> float:
    return float(statistics.median(vals))


def _verify_capability_oracle(k: GnoV38NativeKernel) -> dict:
    """Verify exact lock-step equivalence with independent pure-Python PyBitmapSlabOracle."""
    oracle = PyBitmapSlabOracle(4096)
    handles_c = []
    handles_o = []
    for i in range(128):
        hc = k.mm_cap_alloc()
        ho = oracle.alloc()
        assert hc == ho, f"Alloc handle mismatch at {i}: 0x{hc:x} != 0x{ho:x}"
        val = (i * 0x9E3779B1 + 17) & 0xFFFFFFFF
        assert k.mm_cap_write(hc, val) is oracle.write(ho, val)
        rc_c, v_c = k.mm_cap_read(hc)
        rc_o, v_o = oracle.read(ho)
        assert rc_c == rc_o and v_c == v_o == val
        handles_c.append(hc)
        handles_o.append(ho)

    uaf_caught = 0
    dfree_caught = 0
    for hc, ho in zip(handles_c, handles_o):
        assert k.mm_cap_free(hc) is oracle.free(ho) is True
        rc_c, _ = k.mm_cap_read(hc)
        rc_o, _ = oracle.read(ho)
        assert rc_c is False and rc_o is False
        assert k.mm_cap_write(hc, 0x12345678) is False and oracle.write(ho, 0x12345678) is False
        uaf_caught += 2
        assert k.mm_cap_free(hc) is False and oracle.free(ho) is False
        dfree_caught += 1

    h_new_c = k.mm_cap_alloc()
    h_new_o = oracle.alloc()
    assert h_new_c == h_new_o
    assert (h_new_c >> 32) == 2
    assert k.mm_cap_write(handles_c[0], 0xBAD) is False
    assert k.mm_cap_free(h_new_c) is True and oracle.free(h_new_o) is True
    assert k.mm_free_blocks() == 4096 and len(oracle.free_set) == 4096
    return {"uaf_caught": uaf_caught + 1, "dfree_caught": dfree_caught, "oracle_exact": True}


def run_v38_experiment(
    total_ops: int = 262_144,
    repeats: int = 15,
    save_artifacts: bool = True,
) -> dict:
    v38_dir = Path(__file__).resolve().parent
    k = GnoV38NativeKernel(mode="opt")
    try:
        sh = GnoShellV38(k, boot_banner=True, use_native_exec=True)

        cap_chk = _verify_capability_oracle(k)

        modes = ("mutex_freelist", "atomic_scalar", "warp_coalesced")
        for m in modes:
            k.run_mm_bench(mode=m, total_ops=total_ops)

        rows: list[dict] = []
        for rep in range(repeats):
            order = modes if (rep % 2 == 0) else tuple(reversed(modes))
            for m in order:
                r = k.run_mm_bench(mode=m, total_ops=total_ops)
                assert r["duplicate_grants"] == 0, f"Duplicate grant in {m} rep {rep}"
                assert r["leaked_blocks"] == 0, f"Leaked blocks in {m} rep {rep}"
                assert r["free_after"] == 4096, f"Free count mismatch in {m} rep {rep}"
                rows.append({
                    "repeat": rep,
                    "mode": m,
                    "workers": r["workers"],
                    "total_ops": r["total_ops"],
                    "elapsed_us": f"{r['elapsed_us']:.3f}",
                    "mops_per_sec": f"{r['mops_per_sec']:.3f}",
                    "atomic_ops": r["atomic_ops"],
                    "duplicate_grants": r["duplicate_grants"],
                    "leaked_blocks": r["leaked_blocks"],
                    "free_after": r["free_after"],
                })

        by_mode = {m: [r for r in rows if r["mode"] == m] for m in modes}
        summary = {}
        for m in modes:
            elaps = [float(r["elapsed_us"]) for r in by_mode[m]]
            mops = [float(r["mops_per_sec"]) for r in by_mode[m]]
            aops = [int(r["atomic_ops"]) for r in by_mode[m]]
            summary[m] = {
                "elapsed_p50_us": _median(elaps),
                "mops_p50": _median(mops),
                "atomic_ops_p50": int(statistics.median(aops)),
                "workers": int(by_mode[m][0]["workers"]),
                "total_ops": int(by_mode[m][0]["total_ops"]),
            }

        spd_vs_mutex = summary["mutex_freelist"]["elapsed_p50_us"] / max(summary["warp_coalesced"]["elapsed_p50_us"], 1e-6)
        spd_vs_scalar = summary["atomic_scalar"]["elapsed_p50_us"] / max(summary["warp_coalesced"]["elapsed_p50_us"], 1e-6)
        atomic_reduction = summary["atomic_scalar"]["atomic_ops_p50"] / max(summary["warp_coalesced"]["atomic_ops_p50"], 1)

        if save_artifacts:
            csv_path = v38_dir / "measurements-v38.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            cu_path = v38_dir / "gno_v38_mm_megakernel.cu"
            cu_path.write_text(emit_v38_mm_cuda_source(), encoding="utf-8")

            sh.execute("sh /home/mm_demo.sh", echo_prompt=True)
            png_path = v38_dir / "gno_v38_terminal.png"
            k.save_png(str(png_path), scale=2)

            csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()[:12]
            cu_sha = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:12]
        else:
            csv_sha = ""
            cu_sha = ""

        return {
            "physical_gpu_ready": False,
            "workers": summary["warp_coalesced"]["workers"],
            "total_ops": summary["warp_coalesced"]["total_ops"],
            "repeats": repeats,
            "summary": summary,
            "speedup_vs_mutex": spd_vs_mutex,
            "speedup_vs_scalar": spd_vs_scalar,
            "atomic_reduction": atomic_reduction,
            "cap_safety": cap_chk,
            "csv_sha256": csv_sha,
            "cu_sha256": cu_sha,
        }
    finally:
        k.close()


if __name__ == "__main__":
    res = run_v38_experiment(save_artifacts=True)
    s = res["summary"]
    print("=== GPU-Native OS v3.8 (GNO-MM Warp-Coalesced Slab Allocator) ===")
    print(f"Workers: {res['workers']} | Ops: {res['total_ops']} alloc+free pairs | physical_gpu_ready={res['physical_gpu_ready']}")
    for m in ("mutex_freelist", "atomic_scalar", "warp_coalesced"):
        sm = s[m]
        print(
            f"  {m:15s}: P50={sm['elapsed_p50_us']:8.2f}us | {sm['mops_p50']:7.2f} M pairs/s | atomics={sm['atomic_ops_p50']}"
        )
    print(f"H1 Speedup vs mutex_freelist : {res['speedup_vs_mutex']:.2f}x")
    print(f"H1 Speedup vs atomic_scalar  : {res['speedup_vs_scalar']:.2f}x ({res['atomic_reduction']:.1f}x fewer atomics)")
    print(f"H2 Conservation (dup=0, leak=0, free=4096): PASS")
    print(f"H3 Capability Safety vs Oracle: PASS (UAF={res['cap_safety']['uaf_caught']}, DFREE={res['cap_safety']['dfree_caught']})")
    print(f"Artifacts SHA-256: csv={res['csv_sha256']} cu={res['cu_sha256']}")
