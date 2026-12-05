"""GPU-Native OS v4.9 Shell (`GNO-Shell v4.9`) with `hybridstat` and `hybrid_bench`."""
import os

try:
    from experiments.v48.shell import GnoShellV48 as _BaseShell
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

from experiments.v49.runtime import eval_hybrid_python_oracle


DEFAULT_V49_SCRIPT = """# GPU-Native OS v4.9: Parallel Crash Recovery & Adaptive Sparse-to-Dense Promotion (GNO-HYBRID)
hybridstat
hybrid_bench 46080 2 1901
"""


class GnoShellV49(_BaseShell):
    """v4.9 Shell adding `hybridstat` and `hybrid_bench [n_ops] [regime] [seed]`."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True, boot_image_bytes: bytes = None):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec, boot_image_bytes=boot_image_bytes)
        if hasattr(self.k, "write_file"):
            try:
                self.k.write_file("/home/v49_demo.sh", DEFAULT_V49_SCRIPT.encode("ascii"))
                self.k.wal_commit_sparse()
            except Exception:
                pass
        if boot_banner and hasattr(self.k, "tty_clear"):
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v4.9.0-hybrid | Parallel Recovery & Page Promotion (GNO-HYBRID)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: hybridstat | hybrid_bench [N] | ipc_bench | compact_bench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd, args = parts[0].lower(), parts[1:]

        if cmd in ("hybridstat", "hybrid_bench"):
            self.cmd_count += 1
            cwd = self.k.pwd() if hasattr(self.k, "pwd") else "/"
            if echo_prompt and not suppress_tty and hasattr(self.k, "tty_write"):
                self.k.tty_write(f"gno@gpu:{cwd}$ {cmdline}\n", fg=15, bg=0)
            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd == "hybridstat":
                lines = [
                    "GNO-HYBRID: Adaptive Sparse-to-Dense Page Promotion + Parallel Work-Stealing Recovery",
                    "  Hierarchy: SparseL1 (cold/sparse pages) <-> 4 KiB Dense Slabs (hot pages >= promote_thresh)",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            n_ops = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 46_080
            regime = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 2
            seed = int(args[2]) if len(args) >= 3 and args[2].isdigit() else 1901
            oracle = eval_hybrid_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r48 = self.k.run_hybrid_bench("v48_sparse_1t_rec", n_ops=n_ops, regime=regime, seed=seed)
            r49 = self.k.run_hybrid_bench("v49_hybrid_mp_rec", n_ops=n_ops, regime=regime, seed=seed)
            exact = (
                r49["read_xor_64"] == oracle["read_xor_64"]
                and r49["ipc_xor_64"] == oracle["ipc_xor_64"]
                and r49["recovered_xor_64"] == oracle["recovered_xor_64"]
                and r49["cap_fault_cnt"] == oracle["cap_fault_cnt"]
                and r49["fault_cnt"] == oracle["fault_cnt"]
            )
            lines = [
                f"GNO-HYBRID Bench ({r49['n_ops']} ops, regime={regime}, E=8 ckpts, {avail}T):",
                f"  v48_sparse_1t_rec : {r48['elapsed_us']:7.1f}us (rec={r48['recover_us']:6.1f}us) | promoted={r48['pages_promoted_exec']}/{r48['pages_promoted_rec']}",
                f"  v49_hybrid_mp_rec : {r49['elapsed_us']:7.1f}us (rec={r49['recover_us']:6.1f}us) | promoted={r49['pages_promoted_exec']}/{r49['pages_promoted_rec']}",
                f"  Bit-exact={exact} | Zero-Copy={r49['ipc_payload_copied_bytes'] == 0} | Zero-Rehash-Recovery={r49['recovery_rehashes'] == 0}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    self._println(ln, fg=10 if i == 3 else 7)
            if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
