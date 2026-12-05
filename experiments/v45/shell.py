"""GPU-Native OS v4.5 Shell (`GNO-Shell v4.5`) with `adaptstat` and `adapt_bench`."""
import os

try:
    from experiments.v44.shell import GnoShellV44 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner=True, use_native_exec=True, boot_image_bytes=None):
            self.k = kernel
            self.cmd_count = 0
        def _println(self, text: str, fg: int = 7) -> None:
            pass
        def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
            return ""
        def execute(self, script: str, echo_prompt: bool = True) -> str:
            out = []
            for ln in script.splitlines():
                r = self._run_single(ln, echo_prompt=echo_prompt, suppress_tty=True)
                if r:
                    out.append(r)
            return "\n".join(out)


DEFAULT_V45_SCRIPT = """# GPU-Native OS v4.5: O(K_dirty) Adaptive Checkpoint & Zero-Rehash Recovery (GNO-ADAPT)
adaptstat
adapt_bench 46080
"""


class GnoShellV45(_BaseShell):
    """v4.5 Shell adding `adaptstat` and `adapt_bench [n_ops]`."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True, boot_image_bytes: bytes = None):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec, boot_image_bytes=boot_image_bytes)
        if hasattr(self.k, "write_file"):
            self.k.write_file("/home/v45_demo.sh", DEFAULT_V45_SCRIPT.encode("ascii"))
            self.k.wal_commit_sparse()
        if boot_banner and hasattr(self.k, "tty_clear"):
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v4.5.0-adapt | O(K_dirty) Checkpoint & Zero-Rehash (GNO-ADAPT)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: adaptstat | adapt_bench [N] | snap_bench | cow_bench | vm_bench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd, args = parts[0].lower(), parts[1:]

        if cmd in ("adaptstat", "adapt_bench"):
            self.cmd_count += 1
            cwd = self.k.pwd() if hasattr(self.k, "pwd") else "/"
            if echo_prompt and not suppress_tty and hasattr(self.k, "tty_write"):
                self.k.tty_write(f"gno@gpu:{cwd}$ {cmdline}\n", fg=15, bg=0)
            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd == "adaptstat":
                lines = [
                    "GNO-ADAPT: O(K_dirty) compact dirty-slot checkpointing (0 empty-slot scans)",
                    "  Recovery: header-guided exact next_pow2 pre-sizing (recovery_rehashes = 0 at all scales)",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            n_ops = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 46_080
            cfg11 = {"table_bits": 11, "hash_fn": 0, "tlb_bits": 4, "tile_size": 2, "prefetch_dist": 8}
            self.k.run_adapt_bench("v44_scan_mp", n_ops=n_ops, regime=1, config=cfg11)
            r44 = self.k.run_adapt_bench("v44_scan_mp", n_ops=n_ops, regime=1, config=cfg11)
            self.k.run_adapt_bench("gno_adapt_mp", n_ops=n_ops, regime=1, config=cfg11)
            r45 = self.k.run_adapt_bench("gno_adapt_mp", n_ops=n_ops, regime=1, config=cfg11)
            exact = (r44["read_xor_64"] == r45["read_xor_64"] and r44["recovered_xor_64"] == r45["recovered_xor_64"])
            lines = [
                f"GNO-ADAPT Bench ({r45['n_ops']} ops, table_bits=11 stress, {avail}T):",
                f"  v44_scan_mp  : {r44['elapsed_us']:7.1f}us (ckpt={r44['ckpt_us']:6.1f}us rec={r44['recover_us']:6.1f}us) | scan={r44['ckpt_slots_scanned']} rec_rh={r44['recovery_rehashes']}",
                f"  gno_adapt_mp : {r45['elapsed_us']:7.1f}us (ckpt={r45['ckpt_us']:6.1f}us rec={r45['recover_us']:6.1f}us) | scan={r45['ckpt_slots_scanned']} rec_rh={r45['recovery_rehashes']}",
                f"  Bit-exact={exact} | Zero-Rehash-Recovery={r45['recovery_rehashes'] == 0}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    self._println(ln, fg=10 if i == 3 else 7)
            if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
