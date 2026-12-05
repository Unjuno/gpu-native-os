"""GPU-Native OS v3.8 Shell (`GNO-Shell v3.8`) with `free`, `mem`, `mm_bench`, and `mm_test`."""
import os

from experiments.v37.shell import GnoShellV37


DEFAULT_V38_SCRIPT = """# GPU-Native OS v3.8: Warp-Coalesced 2-Level Bitmap Slab Allocator + Capability Safety
free
mm_test
mm_bench 262144
free
"""


class GnoShellV38(GnoShellV37):
    """v3.8 Shell adding `free` / `mem`, `mm_bench [ops]`, and `mm_test`."""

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
        self.k.write_file("/home/mm_demo.sh", DEFAULT_V38_SCRIPT.encode("ascii"))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v3.8.0-mm    | Warp-Coalesced Bitmap Slab Allocator (GNO-MM)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: free | mem | mm_bench [ops] | mm_test | sched_bench | shm | dag_mp\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("free", "mem", "mm_bench", "mm_test"):
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write("gno@gpu", fg=10, bg=0)
                self.k.tty_write(":", fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write("$ ", fg=11, bg=0)
                self.k.tty_write(cmdline + "\n", fg=15, bg=0)

            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd in ("free", "mem"):
                free_blks = self.k.mm_free_blocks()
                used_blks = 4096 - free_blks
                lines = [
                    f"GNO-MM Arena: 4096 x 256B slabs (1024 KiB) | free={free_blks} ({free_blks*256//1024} KiB) used={used_blks}",
                    "  Layout: 64 superblocks x 64-bit atomic L2 bitmap | O(1) gen-tagged capabilities",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty:
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            if cmd == "mm_test":
                h = self.k.mm_cap_alloc()
                ok_w = self.k.mm_cap_write(h, 0xCAFEBABE)
                ok_r, val = self.k.mm_cap_read(h)
                ok_f1 = self.k.mm_cap_free(h)
                uaf_r, _ = self.k.mm_cap_read(h)
                uaf_w = self.k.mm_cap_write(h, 0xDEAD0001)
                dfree = self.k.mm_cap_free(h)
                passed = ok_w and ok_r and (val == 0xCAFEBABE) and ok_f1 and (not uaf_r) and (not uaf_w) and (not dfree)
                ln = (
                    f"GNO-MM Capability Safety: PASS={passed} | handle=0x{h:016x} "
                    f"UAF_rejected={not uaf_r and not uaf_w} DFREE_rejected={not dfree}"
                )
                if not suppress_tty:
                    self._println(ln, fg=10 if passed else 9)
                    self.k.gfx_rasterize(dirty_only=True)
                return ln

            ops = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 262_144
            self.k.run_mm_bench("mutex_freelist", total_ops=ops)
            r_mut = self.k.run_mm_bench("mutex_freelist", total_ops=ops)
            self.k.run_mm_bench("atomic_scalar", total_ops=ops)
            r_sca = self.k.run_mm_bench("atomic_scalar", total_ops=ops)
            self.k.run_mm_bench("warp_coalesced", total_ops=ops)
            r_wrp = self.k.run_mm_bench("warp_coalesced", total_ops=ops)

            spd_mut = (r_mut["elapsed_us"] / r_wrp["elapsed_us"]) if r_wrp["elapsed_us"] > 0 else 1.0
            spd_sca = (r_sca["elapsed_us"] / r_wrp["elapsed_us"]) if r_wrp["elapsed_us"] > 0 else 1.0
            lines = [
                f"GNO-MM Bench ({r_wrp['total_ops']} alloc+free pairs, {avail}T):",
                f"  mutex_freelist : {r_mut['elapsed_us']:8.2f}us | {r_mut['mops_per_sec']:6.2f} M/s | atomics={r_mut['atomic_ops']}",
                f"  atomic_scalar  : {r_sca['elapsed_us']:8.2f}us | {r_sca['mops_per_sec']:6.2f} M/s | atomics={r_sca['atomic_ops']}",
                f"  warp_coalesced : {r_wrp['elapsed_us']:8.2f}us | {r_wrp['mops_per_sec']:6.2f} M/s | atomics={r_wrp['atomic_ops']} ({spd_mut:.1f}x vs mutex, {spd_sca:.1f}x vs scalar)",
                f"  Conservation   : dup={r_wrp['duplicate_grants']} leaked={r_wrp['leaked_blocks']} free={r_wrp['free_after']}/4096",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    fg = 11 if i == 0 else (10 if i == 3 else 7)
                    self._println(ln, fg=fg)
            pid = self.next_pid
            self.next_pid += 1
            self.proc_history.append((pid, f"MM-{avail}T", "warp_coalesced", r_wrp["total_ops"], r_wrp["checksum"], r_wrp["elapsed_us"]))
            if not suppress_tty:
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
