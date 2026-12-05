"""GPU-Native OS v5.0 Shell (`GNO-Shell v5.0`) with `arenastat` and `arena_bench`."""
import os

try:
    from experiments.v49.shell import GnoShellV49 as _BaseShell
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

from experiments.v50.runtime import eval_arena_python_oracle


DEFAULT_V50_SCRIPT = """# GPU-Native OS v5.0: Persistent Worker Pool & Zero-Alloc Slab-Arena Recovery (GNO-ARENA)
arenastat
arena_bench 46080 2 2001
"""


class GnoShellV50(_BaseShell):
    """v5.0 Shell adding `arenastat` and `arena_bench [n_ops] [regime] [seed]`."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True, boot_image_bytes: bytes = None):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec, boot_image_bytes=boot_image_bytes)
        if hasattr(self.k, "write_file"):
            try:
                self.k.write_file("/home/v50_demo.sh", DEFAULT_V50_SCRIPT.encode("ascii"))
                self.k.wal_commit_sparse()
            except Exception:
                pass
        if boot_banner and hasattr(self.k, "tty_clear"):
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v5.0.0-arena | Persistent Pool & Zero-Alloc Recovery (GNO-ARENA)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: arenastat | arena_bench [N] | hybrid_bench | ipc_bench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd, args = parts[0].lower(), parts[1:]

        if cmd in ("arenastat", "arena_bench"):
            self.cmd_count += 1
            cwd = self.k.pwd() if hasattr(self.k, "pwd") else "/"
            if echo_prompt and not suppress_tty and hasattr(self.k, "tty_write"):
                self.k.tty_write(f"gno@gpu:{cwd}$ {cmdline}\n", fg=15, bg=0)
            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd == "arenastat":
                lines = [
                    "GNO-ARENA: Persistent Worker Pool + Generation-Stamped Slab Arena (Zero-Alloc Recovery)",
                    "  Recovery: 2-Pass Pre-Promoted Direct-Dense Scatter (0 malloc/calloc/free in replay)",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            n_ops = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 46_080
            regime = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 2
            seed = int(args[2]) if len(args) >= 3 and args[2].isdigit() else 2001
            oracle = eval_arena_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r49 = self.k.run_arena_bench("v49_alloc_mp_rec", n_ops=n_ops, regime=regime, seed=seed)
            r50 = self.k.run_arena_bench("v50_arena_mp_rec", n_ops=n_ops, regime=regime, seed=seed)
            exact = (
                r50["read_xor_64"] == oracle["read_xor_64"]
                and r50["ipc_xor_64"] == oracle["ipc_xor_64"]
                and r50["recovered_xor_64"] == oracle["recovered_xor_64"]
                and r50["cap_fault_cnt"] == oracle["cap_fault_cnt"]
                and r50["fault_cnt"] == oracle["fault_cnt"]
            )
            lines = [
                f"GNO-ARENA Bench ({r50['n_ops']} ops, regime={regime}, E=8 ckpts, {avail}T):",
                f"  v49_alloc_mp_rec : {r49['elapsed_us']:7.1f}us (rec={r49['recover_us']:6.1f}us) | rec_allocs={r49['recovery_alloc_calls']}",
                f"  v50_arena_mp_rec : {r50['elapsed_us']:7.1f}us (rec={r50['recover_us']:6.1f}us) | rec_allocs={r50['recovery_alloc_calls']}",
                f"  Bit-exact={exact} | Zero-Copy={r50['ipc_payload_copied_bytes'] == 0} | Zero-Alloc-Rec={r50['recovery_alloc_calls'] == 0}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    self._println(ln, fg=10 if i == 3 else 7)
            if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
