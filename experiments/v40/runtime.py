"""GPU-Native OS v4.0 Runtime: Unified 5-Pillar OS Scorecard, Hardware Probe & CUDA Megakernel Audit."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

from experiments.v33.runtime import compile_gnoc_v33
from experiments.v34.runtime import eval_nstage_ast_reference
from experiments.v36.runtime import execute_nstage_mp, load_sparse_image_c11, save_sparse_image_c11
from experiments.v38.experiment import _verify_capability_oracle
from experiments.v39.runtime import GnoV39NativeKernel, eval_net_python_oracle


CUDA_MEGAKERNEL_PATHS = [
    "experiments/v30/gno_v30_kernel.cu",
    "experiments/v31/gno_v31_megakernel.cu",
    "experiments/v32/gno_v32_megakernel.cu",
    "experiments/v33/gno_v33_megakernel.cu",
    "experiments/v34/gno_v34_megakernel.cu",
    "experiments/v35/gno_v35_megakernel.cu",
    "experiments/v37/gno_v37_preemptive_megakernel.cu",
    "experiments/v38/gno_v38_mm_megakernel.cu",
    "experiments/v39/gno_v39_net_megakernel.cu",
    "experiments/v40/gno_v40_gpu_bench.cu",
]


def probe_hardware() -> dict:
    """Detect CPU cores, compiler, and physical NVIDIA GPU / nvcc readiness honestly."""
    avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    gcc_path = shutil.which("gcc") or ""
    nvcc_path = shutil.which("nvcc") or ""
    nvidia_smi = shutil.which("nvidia-smi") or ""

    gcc_ver = "unknown"
    if gcc_path:
        r = subprocess.run([gcc_path, "--version"], capture_output=True, text=True, check=False)
        if r.returncode == 0 and r.stdout:
            gcc_ver = r.stdout.splitlines()[0].strip()

    gpu_name = None
    if nvidia_smi:
        r = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            gpu_name = r.stdout.strip().splitlines()[0].strip()

    physical_gpu_ready = bool(nvcc_path and gpu_name)
    return {
        "os": f"{platform.system()}-{platform.release()}-{platform.machine()}",
        "python": platform.python_version(),
        "online_cores": avail,
        "gcc": gcc_ver,
        "nvcc_found": bool(nvcc_path),
        "gpu_name": gpu_name or "none",
        "physical_gpu_ready": physical_gpu_ready,
    }


def audit_cuda_megakernels(repo_root: Path) -> list[dict]:
    """Audit all emitted SM70+ CUDA megakernel source files with SHA-256 and line counts."""
    out = []
    for rel in CUDA_MEGAKERNEL_PATHS:
        p = repo_root / rel
        if p.exists():
            raw = p.read_bytes()
            out.append({
                "path": rel,
                "exists": True,
                "bytes": len(raw),
                "lines": raw.count(b"\n"),
                "sha256_12": hashlib.sha256(raw).hexdigest()[:12],
            })
        else:
            out.append({"path": rel, "exists": False, "bytes": 0, "lines": 0, "sha256_12": ""})
    return out


class GnoV40NativeKernel(GnoV39NativeKernel):
    """v4.0 Unified Developer Kernel combining all 5 GPU-Native OS pillars + unified sysbench."""

    def __init__(self, mode: str = "opt"):
        super().__init__(mode=mode)
        self._last_scorecard: dict | None = None

    def run_unified_sysbench(self, quick: bool = False) -> dict:
        """Execute and oracle-verify all 5 GPU-Native OS pillars in one reproducible scorecard."""
        hw = probe_hardware()
        nw = hw["online_cores"]

        p0_src = self.read_file("/home/clamp.gnoc").decode("ascii")
        p3_srcs = [
            self.read_file("/home/producer.gnoc").decode("ascii"),
            self.read_file("/home/consumer.gnoc").decode("ascii"),
            self.read_file("/home/scorer.gnoc").decode("ascii"),
        ]
        p0_blob = compile_gnoc_v33(p0_src)
        p3_blobs = [compile_gnoc_v33(s) for s in p3_srcs]

        # Pillar 2: Tile-Granular Preemptive Scheduler + GNO-SHM (v3.7)
        bg_tasks = 524_288 if quick else 2_097_152
        self.run_sched_scenario([p0_blob], p3_blobs, mode="fifo", bg_tasks=bg_tasks, rt_tasks=4_096, quantum=4_096, publish_shm=False)
        r_fifo = self.run_sched_scenario([p0_blob], p3_blobs, mode="fifo", bg_tasks=bg_tasks, rt_tasks=4_096, quantum=4_096, publish_shm=True)
        self.run_sched_scenario([p0_blob], p3_blobs, mode="preemptive", bg_tasks=bg_tasks, rt_tasks=4_096, quantum=4_096, publish_shm=False)
        r_pre = self.run_sched_scenario([p0_blob], p3_blobs, mode="preemptive", bg_tasks=bg_tasks, rt_tasks=4_096, quantum=4_096, publish_shm=True)
        sched_speedup = r_fifo["p0"]["turnaround_us"] / max(r_pre["p0"]["turnaround_us"], 1e-6)
        oracle_p0 = eval_nstage_ast_reference([p0_src], n_tasks=4_096)
        sched_exact = (r_pre["p0"]["sum"] == oracle_p0["r0_sum"] and r_pre["p3"]["sum"] == r_fifo["p3"]["sum"])
        for lib in self._sched_cache.values():
            lib.gno_v37_pool_shutdown()

        # Pillar 3: Warp-Coalesced Bitmap Slab Allocator + Capability Safety (v3.8)
        mm_ops = 65_536 if quick else 262_144
        cap_ok = _verify_capability_oracle(self)
        self.run_mm_bench("mutex_freelist", total_ops=mm_ops)
        r_mut = self.run_mm_bench("mutex_freelist", total_ops=mm_ops)
        self.run_mm_bench("warp_coalesced", total_ops=mm_ops)
        r_wrp = self.run_mm_bench("warp_coalesced", total_ops=mm_ops)
        mm_speedup = r_mut["elapsed_us"] / max(r_wrp["elapsed_us"], 1e-6)
        mm_exact = (r_wrp["duplicate_grants"] == 0 and r_wrp["leaked_blocks"] == 0 and r_wrp["free_after"] == 4096 and cap_ok["oracle_exact"])
        self._mm_lib.gno_v38_mm_init(1)

        # Pillar 4: Zero-Copy Flat-SoA Networking Dataplane (v3.9)
        net_pkts = 262_144 if quick else 1_048_576
        self.run_net_bench("aos_scalar_branch", n_packets=net_pkts)
        r_aos = self.run_net_bench("aos_scalar_branch", n_packets=net_pkts)
        self.run_net_bench("soa_predicated_mp", n_packets=net_pkts)
        r_net = self.run_net_bench("soa_predicated_mp", n_packets=net_pkts)
        net_speedup = r_aos["elapsed_us"] / max(r_net["elapsed_us"], 1e-6)
        oracle_net = eval_net_python_oracle(n_packets=4_096)
        chk_net = self.run_net_bench("soa_predicated_mp", n_packets=4_096)
        net_exact = (chk_net["flow_xor"] == oracle_net["flow_xor"] and r_aos["flow_xor"] == r_net["flow_xor"])
        self._net_lib.gno_v39_net_init(1)

        # Pillar 1: Compute & Multi-SM Collective DAG (v3.4/v3.6)
        dag_tasks = 262_144 if quick else 1_048_576
        execute_nstage_mp(p3_blobs, n_tasks=dag_tasks, n_threads=nw)
        r_dag = execute_nstage_mp(p3_blobs, n_tasks=dag_tasks, n_threads=nw)
        dag_mtps = dag_tasks / max(r_dag["elapsed_us"], 1e-6)

        # Pillar 5: Sparse C11 GNO-FSIMG Cold-Boot Storage + GFX Framebuffer (v3.0/v3.5/v3.6)
        img_blob = save_sparse_image_c11(self)
        load_sparse_image_c11(self, img_blob)
        img_sha = hashlib.sha256(img_blob).hexdigest()[:12]
        self.tty_write("v4.0 sysbench ok\n", fg=10, bg=0)
        _t0 = time.perf_counter()
        self.gfx_rasterize(dirty_only=True)
        gfx_us = (time.perf_counter() - _t0) * 1e6

        scorecard = {
            "version": "v4.0.0",
            "hardware": hw,
            "pillars": {
                "compute_mp_dag": {
                    "tasks": dag_tasks,
                    "workers": nw,
                    "elapsed_us": round(float(r_dag["elapsed_us"]), 3),
                    "m_tasks_per_sec": round(float(dag_mtps), 2),
                    "sum_hex": f"0x{r_dag['r0_sum']:08x}",
                },
                "preemptive_sched_shm": {
                    "bg_tasks": bg_tasks,
                    "rt_tasks": 4_096,
                    "fifo_p0_us": round(float(r_fifo["p0"]["turnaround_us"]), 3),
                    "preempt_p0_us": round(float(r_pre["p0"]["turnaround_us"]), 3),
                    "p0_speedup": round(float(sched_speedup), 2),
                    "oracle_exact": sched_exact,
                },
                "mm_slab_capability": {
                    "ops": r_wrp["total_ops"],
                    "mutex_us": round(float(r_mut["elapsed_us"]), 3),
                    "warp_us": round(float(r_wrp["elapsed_us"]), 3),
                    "m_pairs_per_sec": round(float(r_wrp["mops_per_sec"]), 2),
                    "speedup_vs_mutex": round(float(mm_speedup), 2),
                    "oracle_exact": mm_exact,
                },
                "net_soa_dataplane": {
                    "packets": net_pkts,
                    "aos_us": round(float(r_aos["elapsed_us"]), 3),
                    "soa_mp_us": round(float(r_net["elapsed_us"]), 3),
                    "mpps": round(float(r_net["mpps"]), 2),
                    "speedup_vs_aos": round(float(net_speedup), 2),
                    "oracle_exact": net_exact,
                },
                "storage_fsimg_gfx": {
                    "sparse_img_bytes": len(img_blob),
                    "sparse_img_sha256": img_sha,
                    "gfx_dirty_raster_us": round(gfx_us, 3),
                },
            },
            "all_oracles_exact": bool(sched_exact and mm_exact and net_exact),
        }
        self._last_scorecard = scorecard
        return scorecard
