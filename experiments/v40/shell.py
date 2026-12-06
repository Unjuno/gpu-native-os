"""GPU-Native OS v4.0 Shell (`GNO-Shell v4.0`) with `sysinfo`, `sysbench`, and `cuda_audit`."""
from pathlib import Path

from experiments.v39.shell import GnoShellV39
from experiments.v40.runtime import audit_cuda_megakernels, probe_hardware


DEFAULT_V40_SCRIPT = """# GPU-Native OS v4.0: Unified 5-Pillar Developer Platform & Hardware Scorecard
sysinfo
cuda_audit
sysbench quick
"""


class GnoShellV40(GnoShellV39):
    """v4.0 Shell adding `sysinfo`, `sysbench [quick|full]`, and `cuda_audit`."""

    def __init__(
        self,
        kernel,
        boot_banner: bool = True,
        use_native_exec: bool = True,
        boot_image_bytes: bytes = None,
    ):
        super().__init__(
            kernel,
            boot_banner=False,
            use_native_exec=use_native_exec,
            boot_image_bytes=boot_image_bytes,
        )
        self.k.write_file("/home/v40_demo.sh", DEFAULT_V40_SCRIPT.encode("ascii"))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v4.0.0       | 5-Pillar Developer Platform + Physical GPU Kit\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: sysinfo | sysbench [quick|full] | cuda_audit | net_bench | mm_bench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("sysinfo", "sysbench", "cuda_audit"):
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write("gno@gpu", fg=10, bg=0)
                self.k.tty_write(":", fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write("$ ", fg=11, bg=0)
                self.k.tty_write(cmdline + "\n", fg=15, bg=0)

            if cmd == "sysinfo":
                hw = probe_hardware()
                lines = [
                    f"GNO-OS v4.0.0 | cores={hw['online_cores']} | physical_gpu_ready={hw['physical_gpu_ready']} (gpu={hw['gpu_name']})",
                    f"  compiler={hw['gcc']} | nvcc={hw['nvcc_found']} | py={hw['python']}",
                    "  pillars : VFS/FSIMG + TTY/GFX + GNO-C/DAG/MP + GNO-SCHED/SHM + GNO-MM + GNO-NET",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty:
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            if cmd == "cuda_audit":
                repo_root = Path(__file__).resolve().parents[2]
                aud = audit_cuda_megakernels(repo_root)
                present = [a for a in aud if a["exists"]]
                total_lines = sum(a["lines"] for a in present)
                lines = [
                    f"SM70+ CUDA Megakernel Audit: {len(present)}/{len(aud)} files ({total_lines} LOC total)",
                    "  Build on GPU: make -C experiments/v40 gpu-bench ARCH=sm_70",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=11)
                if not suppress_tty:
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            quick = (len(args) >= 1 and args[0].lower() == "quick")
            sc = self.k.run_unified_sysbench(quick=quick)
            p = sc["pillars"]
            lines = [
                f"GNO-OS v4.0 5-Pillar Scorecard (oracles_exact={sc['all_oracles_exact']}, gpu={sc['hardware']['physical_gpu_ready']}):",
                f"  1. Compute DAG-MP : {p['compute_mp_dag']['m_tasks_per_sec']:7.1f} M tasks/s ({p['compute_mp_dag']['elapsed_us']:6.2f}us, 0B DRAM)",
                f"  2. Preempt SCHED  : P0={p['preemptive_sched_shm']['preempt_p0_us']:6.2f}us ({p['preemptive_sched_shm']['p0_speedup']:5.1f}x vs FIFO)",
                f"  3. Slab MM-Warp   : {p['mm_slab_capability']['m_pairs_per_sec']:7.1f} M pairs/s ({p['mm_slab_capability']['speedup_vs_mutex']:4.1f}x vs mutex)",
                f"  4. Net SoA-MP     : {p['net_soa_dataplane']['mpps']:7.1f} Mpps ({p['net_soa_dataplane']['speedup_vs_aos']:4.2f}x vs AoS)",
                f"  5. FSIMG + GFX    : img={p['storage_fsimg_gfx']['sparse_img_bytes']}B | gfx={p['storage_fsimg_gfx']['gfx_dirty_raster_us']:.2f}us",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    self._println(ln, fg=11 if i == 0 else 10)
            if not suppress_tty:
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
