"""GPU-Native OS v4.3 Shell (`GNO-Shell v4.3`) with `cowstat`, `cow_test`, `cow_bench`, and `cow_search`."""
import os

try:
    from experiments.v42.shell import GnoShellV42 as _BaseShell
except Exception:
    class _BaseShell:  # Standalone fallback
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

from experiments.v43.experiment import run_three_way_search, verify_live_cow_isolation_and_abort


DEFAULT_V43_SCRIPT = """# GPU-Native OS v4.3: Trap-Free Copy-on-Write & Speculative Delta Versioning (GNO-COW)
cowstat
cow_test
cow_bench 65536
cowstat
"""


class GnoShellV43(_BaseShell):
    """v4.3 Shell adding `cowstat`, `cow_test`, `cow_bench [n_ops]`, and `cow_search`."""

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
        if hasattr(self.k, "write_file"):
            self.k.write_file("/home/v43_demo.sh", DEFAULT_V43_SCRIPT.encode("ascii"))
            self.k.wal_commit_sparse()
        if boot_banner and hasattr(self.k, "tty_clear"):
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v4.3.0-cow   | Trap-Free CoW & Speculative Delta OS (GNO-COW)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: cowstat | cow_test | cow_bench [N] | cow_search | vm_bench | sysbench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("cowstat", "cow_test", "cow_bench", "cow_search"):
            self.cmd_count += 1
            cwd = self.k.pwd() if hasattr(self.k, "pwd") else "/"
            if echo_prompt and not suppress_tty and hasattr(self.k, "tty_write"):
                self.k.tty_write("gno@gpu", fg=10, bg=0)
                self.k.tty_write(":", fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write("$ ", fg=11, bg=0)
                self.k.tty_write(cmdline + "\n", fg=15, bg=0)

            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd == "cowstat":
                ep1 = self.k.cow_live_get_epoch(1)
                lines = [
                    f"GNO-COW: 16 ASIDs (1 immutable parent + 15 forked children) | 1,024 x 4 KiB pages",
                    f"  L0 Speculative Overlay: 128-slot epoch-tagged (O(1) abort, 0B undo) | asid1_epoch={ep1}",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            if cmd == "cow_test":
                chk = verify_live_cow_isolation_and_abort(self.k)
                ln = (
                    f"GNO-COW Trap-Free Isolation & O(1) Abort Test: PASS={chk['passed']} | "
                    f"epoch {chk['ep0']}->{chk['ep1']}->{chk['ep2']} | 0 IPIs | 0B undo"
                )
                if not suppress_tty:
                    self._println(ln, fg=10 if chk["passed"] else 9)
                    if hasattr(self.k, "gfx_rasterize"):
                        self.k.gfx_rasterize(dirty_only=True)
                return ln

            if cmd == "cow_search":
                winners, _ = run_three_way_search(self.k, train_n_ops=16_384, seed=1301, budget=9, eval_repeats=2)
                lines = ["GNO-COW 3-Way Auto-Search (budget=9, N=16384):"]
                for st, info in winners.items():
                    lines.append(f"  {st:14s}: {info['train_p50_us']:7.2f}us | cfg={info['config']}")
                for i, ln in enumerate(lines):
                    if not suppress_tty:
                        self._println(ln, fg=11 if i == 0 else 7)
                if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            n_ops = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 65_536
            self.k.run_cow_bench("posix_cow_copy4k", n_ops=n_ops, regime=1)
            r_pos = self.k.run_cow_bench("posix_cow_copy4k", n_ops=n_ops, regime=1)
            self.k.run_cow_bench("flat_delta_scalar", n_ops=n_ops, regime=1)
            r_flt = self.k.run_cow_bench("flat_delta_scalar", n_ops=n_ops, regime=1)
            self.k.run_cow_bench("warp_coalesced_cow_mp", n_ops=n_ops, regime=1)
            r_wrp = self.k.run_cow_bench("warp_coalesced_cow_mp", n_ops=n_ops, regime=1)

            spd = r_pos["elapsed_us"] / max(r_wrp["elapsed_us"], 1e-6)
            b_red = r_pos["bytes_copied"] / max(r_wrp["bytes_copied"], 1)
            exact = (
                r_pos["read_xor_64"] == r_flt["read_xor_64"] == r_wrp["read_xor_64"]
                and r_pos["final_state_xor_64"] == r_flt["final_state_xor_64"] == r_wrp["final_state_xor_64"]
            )
            lines = [
                f"GNO-COW Bench ({r_wrp['n_ops']} ops, sparse_fork_storm, {avail}T):",
                f"  posix_cow_copy4k      : {r_pos['elapsed_us']:9.2f}us | {r_pos['m_ops_per_sec']:6.1f} Mops/s | {r_pos['bytes_copied']} B copied",
                f"  flat_delta_scalar     : {r_flt['elapsed_us']:9.2f}us | {r_flt['m_ops_per_sec']:6.1f} Mops/s | {r_flt['bytes_copied']} B copied",
                f"  warp_coalesced_cow_mp : {r_wrp['elapsed_us']:9.2f}us | {r_wrp['m_ops_per_sec']:6.1f} Mops/s | {spd:5.1f}x faster | {b_red:5.1f}x less bytes",
                f"  Bit-exact={exact} | rxor=0x{r_wrp['read_xor_64']:016x}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    fg = 11 if i == 0 else (10 if i == 4 else 7)
                    self._println(ln, fg=fg)
            if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
