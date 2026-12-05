"""GPU-Native OS v4.0 Unified 5-Pillar Scorecard & Hardware Verification Harness."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.v40.runtime import GnoV40NativeKernel, audit_cuda_megakernels
from experiments.v40.shell import GnoShellV40


def run_v40_scorecard(quick: bool = False, save_artifacts: bool = True) -> dict:
    v40_dir = Path(__file__).resolve().parent
    repo_root = v40_dir.parents[1]
    k = GnoV40NativeKernel(mode="opt")
    try:
        sh = GnoShellV40(k, boot_banner=True, use_native_exec=True)
        sc = k.run_unified_sysbench(quick=quick)
        aud = audit_cuda_megakernels(repo_root)
        sc["cuda_audit"] = {
            "files_present": sum(1 for a in aud if a["exists"]),
            "files_expected": len(aud),
            "total_cuda_loc": sum(a["lines"] for a in aud if a["exists"]),
            "files": aud,
        }
        assert sc["all_oracles_exact"] is True, "One or more pillar oracles failed!"
        assert sc["cuda_audit"]["files_present"] == sc["cuda_audit"]["files_expected"], "Missing CUDA megakernel files!"

        if save_artifacts:
            sc_path = v40_dir / "scorecard-v40.json"
            sc_path.write_text(json.dumps(sc, indent=2) + "\n", encoding="utf-8")
            sc["scorecard_sha256"] = hashlib.sha256(sc_path.read_bytes()).hexdigest()[:12]

            sh.execute("sh /home/v40_demo.sh", echo_prompt=True)
            png_path = v40_dir / "gno_v40_terminal.png"
            k.save_png(str(png_path), scale=2)
        return sc
    finally:
        k.close()


if __name__ == "__main__":
    sc = run_v40_scorecard(quick=False, save_artifacts=True)
    p = sc["pillars"]
    print("=== GPU-Native OS v4.0 Unified 5-Pillar Scorecard ===")
    print(f"Hardware: {sc['hardware']['os']} | cores={sc['hardware']['online_cores']} | physical_gpu_ready={sc['hardware']['physical_gpu_ready']}")
    print(f"  1. Compute DAG-MP : {p['compute_mp_dag']['m_tasks_per_sec']:7.1f} M tasks/s ({p['compute_mp_dag']['elapsed_us']:6.2f}us)")
    print(f"  2. Preempt SCHED  : P0={p['preemptive_sched_shm']['preempt_p0_us']:6.2f}us ({p['preemptive_sched_shm']['p0_speedup']:5.1f}x vs FIFO)")
    print(f"  3. Slab MM-Warp   : {p['mm_slab_capability']['m_pairs_per_sec']:7.1f} M pairs/s ({p['mm_slab_capability']['speedup_vs_mutex']:4.1f}x vs mutex)")
    print(f"  4. Net SoA-MP     : {p['net_soa_dataplane']['mpps']:7.1f} Mpps ({p['net_soa_dataplane']['speedup_vs_aos']:4.2f}x vs AoS)")
    print(f"  5. FSIMG + GFX    : img={p['storage_fsimg_gfx']['sparse_img_bytes']}B | gfx={p['storage_fsimg_gfx']['gfx_dirty_raster_us']:.2f}us")
    print(f"CUDA Audit: {sc['cuda_audit']['files_present']}/{sc['cuda_audit']['files_expected']} files ({sc['cuda_audit']['total_cuda_loc']} LOC) | All Oracles Exact: {sc['all_oracles_exact']}")
    print(f"Scorecard SHA-256: {sc.get('scorecard_sha256', '')}")
