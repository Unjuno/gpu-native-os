"""GPU-Native OS v4.2 Shell (`GNO-Shell v4.2`) with `vmstat`, `vm_test`, and `vm_bench`."""
import os

from experiments.v41.shell import GnoShellV41


DEFAULT_V42_SCRIPT = """# GPU-Native OS v4.2: Shootdown-Free Epoch-Tagged Virtual Memory & Warp-TLB (GNO-VM)
vmstat
vm_test
vm_bench 1048576
vmstat
"""


class GnoShellV42(GnoShellV41):
    """v4.2 Shell adding `vmstat`, `vm_test`, and `vm_bench [n_lookups]`."""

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
        self.k.write_file("/home/v42_demo.sh", DEFAULT_V42_SCRIPT.encode("ascii"))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v4.2.0-vm    | Shootdown-Free Epoch Virtual Memory (GNO-VM)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: vmstat | vm_test | vm_bench [N] | selfhost_bench | sysbench | net_bench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("vmstat", "vm_test", "vm_bench"):
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write("gno@gpu", fg=10, bg=0)
                self.k.tty_write(":", fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write("$ ", fg=11, bg=0)
                self.k.tty_write(cmdline + "\n", fg=15, bg=0)

            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd == "vmstat":
                ep = self.k.vm_get_epoch()
                lines = [
                    f"GNO-VM: 4,096 x 4 KiB pages (16 MiB/ASID) | 64-entry Warp-TLB | epoch={ep} (0 IPIs)",
                    "  Mapping: [0..2047]=RW | [2048..3071]=RO | [3072..4095]=UNMAPPED",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty:
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            if cmd == "vm_test":
                ep0 = self.k.vm_get_epoch()
                ok_rw, p42 = self.k.vm_translate_live(42, 8 | 2)
                self.k.vm_mprotect(42, 8 | 1)
                ep1 = self.k.vm_get_epoch()
                w_after_ro, _ = self.k.vm_translate_live(42, 8 | 2)
                r_after_ro, _ = self.k.vm_translate_live(42, 8 | 1)
                self.k.vm_munmap(42)
                ep2 = self.k.vm_get_epoch()
                r_after_unmap, _ = self.k.vm_translate_live(42, 8 | 1)
                passed = (
                    ok_rw and (not w_after_ro) and r_after_ro and (not r_after_unmap)
                    and (ep1 == ep0 + 1) and (ep2 == ep0 + 2)
                )
                ln = (
                    f"GNO-VM Shootdown-Free Test: PASS={passed} | phys=0x{p42:x} "
                    f"epoch {ep0}->{ep1}->{ep2} | RO_w_blocked={not w_after_ro} UNMAP_r_blocked={not r_after_unmap}"
                )
                if not suppress_tty:
                    self._println(ln, fg=10 if passed else 9)
                    self.k.gfx_rasterize(dirty_only=True)
                return ln

            n_lookups = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 1_048_576
            self.k.run_vm_bench("radix_4lvl_pointer_walk", n_lookups=n_lookups)
            r_rad = self.k.run_vm_bench("radix_4lvl_pointer_walk", n_lookups=n_lookups)
            self.k.run_vm_bench("flat_2lvl_scalar", n_lookups=n_lookups)
            r_flt = self.k.run_vm_bench("flat_2lvl_scalar", n_lookups=n_lookups)
            self.k.run_vm_bench("warp_tlb_epoch_mp", n_lookups=n_lookups)
            r_tlb = self.k.run_vm_bench("warp_tlb_epoch_mp", n_lookups=n_lookups)

            spd = r_rad["elapsed_us"] / max(r_tlb["elapsed_us"], 1e-6)
            exact = (
                r_rad["ok_cnt"] == r_flt["ok_cnt"] == r_tlb["ok_cnt"]
                and r_rad["fault_cnt"] == r_flt["fault_cnt"] == r_tlb["fault_cnt"]
                and r_rad["phys_xor"] == r_flt["phys_xor"] == r_tlb["phys_xor"]
            )
            hit_pct = (r_tlb["tlb_hits"] / max(n_lookups, 1)) * 100.0
            lines = [
                f"GNO-VM Bench ({n_lookups} virtual translations, {avail}T):",
                f"  radix_4lvl_walk   : {r_rad['elapsed_us']:7.2f}us | {r_rad['m_trans_per_sec']:7.1f} M/s",
                f"  flat_2lvl_scalar  : {r_flt['elapsed_us']:7.2f}us | {r_flt['m_trans_per_sec']:7.1f} M/s",
                f"  warp_tlb_epoch_mp : {r_tlb['elapsed_us']:7.2f}us | {r_tlb['m_trans_per_sec']:7.1f} M/s | {spd:5.2f}x vs 4-lvl (TLB hit {hit_pct:.1f}%)",
                f"  Bit-exact={exact} | ok={r_tlb['ok_cnt']} faults={r_tlb['fault_cnt']} xor=0x{r_tlb['phys_xor']:08x}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    fg = 11 if i == 0 else (10 if i == 3 else 7)
                    self._println(ln, fg=fg)
            if not suppress_tty:
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
