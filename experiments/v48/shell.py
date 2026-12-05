"""GPU-Native OS v4.8 Shell (`GNO-Shell v4.8`) with `ipcstat` and `ipc_bench`."""
import os

try:
    from experiments.v47.shell import GnoShellV47 as _BaseShell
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

from experiments.v48.runtime import eval_ipc_python_oracle


DEFAULT_V48_SCRIPT = """# GPU-Native OS v4.8: Zero-Copy Capability IPC & Pareto Search (GNO-IPC)
ipcstat
ipc_bench 46080 2 1801
"""


class GnoShellV48(_BaseShell):
    """v4.8 Shell adding `ipcstat` and `ipc_bench [n_ops] [regime] [seed]`."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True, boot_image_bytes: bytes = None):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec, boot_image_bytes=boot_image_bytes)
        if hasattr(self.k, "write_file"):
            try:
                self.k.write_file("/home/v48_demo.sh", DEFAULT_V48_SCRIPT.encode("ascii"))
                self.k.wal_commit_sparse()
            except Exception:
                pass
        if boot_banner and hasattr(self.k, "tty_clear"):
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v4.8.0-ipc | Zero-Copy Capability IPC & Pareto Search (GNO-IPC)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: ipcstat | ipc_bench [N] | compact_bench | flow_bench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd, args = parts[0].lower(), parts[1:]

        if cmd in ("ipcstat", "ipc_bench"):
            self.cmd_count += 1
            cwd = self.k.pwd() if hasattr(self.k, "pwd") else "/"
            if echo_prompt and not suppress_tty and hasattr(self.k, "tty_write"):
                self.k.tty_write(f"gno@gpu:{cwd}$ {cmdline}\n", fg=15, bg=0)
            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd == "ipcstat":
                lines = [
                    "GNO-IPC: Zero-Copy Capability-Gated Cross-ASID Ring IPC (16B descriptors, 512B slices)",
                    "  Safety: Transactional Outbox Rollback + Generation-Stamped Capability Revocation",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            n_ops = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 46_080
            regime = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 2
            seed = int(args[2]) if len(args) >= 3 and args[2].isdigit() else 1801
            oracle = eval_ipc_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            rcopy = self.k.run_ipc_bench("v47_copy_ipc_mp", n_ops=n_ops, regime=regime, seed=seed)
            rzc = self.k.run_ipc_bench("gno_v48_zerocopy_mp", n_ops=n_ops, regime=regime, seed=seed)
            exact = (
                rzc["read_xor_64"] == oracle["read_xor_64"]
                and rzc["ipc_xor_64"] == oracle["ipc_xor_64"]
                and rzc["recovered_xor_64"] == oracle["recovered_xor_64"]
                and rzc["cap_fault_cnt"] == oracle["cap_fault_cnt"]
                and rzc["fault_cnt"] == oracle["fault_cnt"]
            )
            lines = [
                f"GNO-IPC Bench ({rzc['n_ops']} ops, regime={regime}, E=8 ckpts, {avail}T):",
                f"  v47_copy_ipc_mp     : {rcopy['elapsed_us']:7.1f}us (ipc={rcopy['ipc_us']:6.1f}us) | copied={rcopy['ipc_payload_copied_bytes']}B",
                f"  gno_v48_zerocopy_mp : {rzc['elapsed_us']:7.1f}us (ipc={rzc['ipc_us']:6.1f}us) | copied={rzc['ipc_payload_copied_bytes']}B cap_faults={rzc['cap_fault_cnt']}",
                f"  Bit-exact={exact} | Zero-Copy={rzc['ipc_payload_copied_bytes'] == 0} | Zero-Rehash-Recovery={rzc['recovery_rehashes'] == 0}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    self._println(ln, fg=10 if i == 3 else 7)
            if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
