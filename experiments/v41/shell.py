"""GPU-Native OS v4.1 Shell (`GNO-Shell v4.1`) with `sh_native` and `selfhost_bench`."""
from experiments.v40.shell import GnoShellV40
from experiments.v41.runtime import build_selfhost_workload


DEFAULT_V41_SCRIPT = """# GPU-Native OS v4.1: In-Kernel Self-Hosting Shell & Syscall Ring (GNO-SELF)
sysinfo
selfhost_bench 1000
sh_native /home/native_batch.sh
"""

DEFAULT_NATIVE_BATCH = """write /hello.txt gpu_native_selfhost
cat /hello.txt
echo kernel_parsed_zero_host
ls
sync
"""


class GnoShellV41(GnoShellV40):
    """v4.1 Shell adding `sh_native <path>` and `selfhost_bench [n_cmds]`."""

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
        self.k.write_file("/home/v41_demo.sh", DEFAULT_V41_SCRIPT.encode("ascii"))
        self.k.write_file("/home/native_batch.sh", DEFAULT_NATIVE_BATCH.encode("ascii"))
        self.k.wal_commit_sparse()
        if boot_banner:
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v4.1.0-self  | In-Kernel Self-Hosting Shell Ring (GNO-SELF)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: selfhost_bench [N] | sh_native <file> | sysbench | net_bench | mm_bench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("sh_native", "selfhost_bench"):
            self.cmd_count += 1
            cwd = self.k.pwd()
            if echo_prompt and not suppress_tty:
                self.k.tty_write("gno@gpu", fg=10, bg=0)
                self.k.tty_write(":", fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write("$ ", fg=11, bg=0)
                self.k.tty_write(cmdline + "\n", fg=15, bg=0)

            if cmd == "sh_native":
                path = args[0] if args else "/home/native_batch.sh"
                raw = self.k.read_file(path)
                if raw is None:
                    ln = f"sh_native: file not found: {path}"
                    if not suppress_tty:
                        self._println(ln, fg=9)
                    return ln
                cmds = raw.decode("ascii", errors="ignore").splitlines()
                r = self.k.run_selfhost_inkernel(cmds)
                ln = (
                    f"GNO-SELF sh_native ({path}): {r['cmds_executed']} cmds in {r['elapsed_us']:.2f}us "
                    f"({r['us_per_cmd']:.3f}us/cmd) | files={r['file_count']} hash=0x{r['out_hash']:08x}"
                )
                if not suppress_tty:
                    self._println(ln, fg=10)
                    self.k.gfx_rasterize(dirty_only=True)
                return ln

            n_cmds = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 1000
            cmds = build_selfhost_workload(n_cmds)
            self.k.run_selfhost_host_python(cmds)
            r_py = self.k.run_selfhost_host_python(cmds)
            self.k.run_selfhost_inkernel(cmds)
            r_kn = self.k.run_selfhost_inkernel(cmds)
            spd = r_py["elapsed_us"] / max(r_kn["elapsed_us"], 1e-6)
            exact = (
                r_py["out_hash"] == r_kn["out_hash"]
                and r_py["file_count"] == r_kn["file_count"]
                and r_py["sync_count"] == r_kn["sync_count"]
            )
            lines = [
                f"GNO-SELF Bench ({n_cmds} mixed OS shell cmds, zero host FFI round-trips):",
                f"  host_python_shell     : {r_py['elapsed_us']:7.2f}us | {r_py['us_per_cmd']:6.3f}us/cmd | {r_py['m_cmds_per_sec']:5.2f} M cmds/s",
                f"  inkernel_c11_selfhost : {r_kn['elapsed_us']:7.2f}us | {r_kn['us_per_cmd']:6.3f}us/cmd | {r_kn['m_cmds_per_sec']:5.2f} M cmds/s ({spd:5.1f}x)",
                f"  Bit-exact={exact} | files={r_kn['file_count']} syncs={r_kn['sync_count']} hash=0x{r_kn['out_hash']:08x}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    fg = 11 if i == 0 else (10 if i == 2 else 7)
                    self._println(ln, fg=fg)
            if not suppress_tty:
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
