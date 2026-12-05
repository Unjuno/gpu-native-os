"""GPU-Native OS v4.7 Shell (`GNO-Shell v4.7`) with `compactstat` and `compact_bench`."""
import os

try:
    from experiments.v46.shell import GnoShellV46 as _BaseShell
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

from experiments.v47.runtime import eval_compact_python_oracle


DEFAULT_V47_SCRIPT = """# GPU-Native OS v4.7: Adaptive Epoch Compaction & Lock-Free DAG Scheduler (GNO-COMPACT)
compactstat
compact_bench 46080 2 1701
"""


class GnoShellV47(_BaseShell):
    """v4.7 Shell adding `compactstat` and `compact_bench [n_ops] [regime] [seed]`."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True, boot_image_bytes: bytes = None):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec, boot_image_bytes=boot_image_bytes)
        if hasattr(self.k, "write_file"):
            self.k.write_file("/home/v47_demo.sh", DEFAULT_V47_SCRIPT.encode("ascii"))
            self.k.wal_commit_sparse()
        if boot_banner and hasattr(self.k, "tty_clear"):
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v4.7.0-compact | Adaptive Compaction & DAG (GNO-COMPACT)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: compactstat | compact_bench [N] | flow_bench | adapt_bench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd, args = parts[0].lower(), parts[1:]

        if cmd in ("compactstat", "compact_bench"):
            self.cmd_count += 1
            cwd = self.k.pwd() if hasattr(self.k, "pwd") else "/"
            if echo_prompt and not suppress_tty and hasattr(self.k, "tty_write"):
                self.k.tty_write(f"gno@gpu:{cwd}$ {cmdline}\n", fg=15, bg=0)
            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd == "compactstat":
                lines = [
                    "GNO-COMPACT: Write-Amplification-Triggered Epoch Compaction (E=8 checkpoints)",
                    "  Scheduler: Lock-free Fork-Tree DAG Ready Queue (zero global Phase-0->1 barrier)",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            n_ops = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 46_080
            regime = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 2
            seed = int(args[2]) if len(args) >= 3 and args[2].isdigit() else 1701
            oracle = eval_compact_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r46 = self.k.run_compact_bench("v46_uncompacted_mp", n_ops=n_ops, regime=regime, seed=seed)
            r47 = self.k.run_compact_bench("gno_compact_mp", n_ops=n_ops, regime=regime, seed=seed)
            exact = (
                r47["read_xor_64"] == oracle["read_xor_64"]
                and r47["recovered_xor_64"] == oracle["recovered_xor_64"]
                and r47["fault_cnt"] == oracle["fault_cnt"]
            )
            lines = [
                f"GNO-COMPACT Bench ({r47['n_ops']} ops, regime={regime}, E=8 ckpts, {avail}T):",
                f"  v46_uncompacted : {r46['elapsed_us']:7.1f}us (ckpt={r46['ckpt_us']:6.1f}us rec={r46['recover_us']:6.1f}us) | retained={r46['retained_bytes']}B",
                f"  gno_compact_mp  : {r47['elapsed_us']:7.1f}us (ckpt={r47['ckpt_us']:6.1f}us rec={r47['recover_us']:6.1f}us) | retained={r47['retained_bytes']}B compactions={r47['compactions']}",
                f"  Bit-exact={exact} | Zero-Rehash-Recovery={r47['recovery_rehashes'] == 0}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    self._println(ln, fg=10 if i == 3 else 7)
            if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
