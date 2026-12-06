"""GPU-Native OS v4.4 Shell (`GNO-Shell v4.4`) with `snapstat`, `snap_bench`, and `snap_search`."""
import os

try:
    from experiments.v43.shell import GnoShellV43 as _BaseShell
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

from experiments.v44.experiment import run_four_way_search


DEFAULT_V44_SCRIPT = """# GPU-Native OS v4.4: Unified VM + Hierarchical CoW + Zero-Freeze Checkpointing (GNO-SNAP)
snapstat
snap_bench 30720
"""


class GnoShellV44(_BaseShell):
    """v4.4 Shell adding `snapstat`, `snap_bench [n_ops]`, and `snap_search`."""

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
            self.k.write_file("/home/v44_demo.sh", DEFAULT_V44_SCRIPT.encode("ascii"))
            self.k.wal_commit_sparse()
        if boot_banner and hasattr(self.k, "tty_clear"):
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v4.4.0-snap  | Unified VM + CoW + Zero-Freeze Snap (GNO-SNAP)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: snapstat | snap_bench [N] | snap_search | cow_bench | vm_bench | sysbench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("snapstat", "snap_bench", "snap_search"):
            self.cmd_count += 1
            cwd = self.k.pwd() if hasattr(self.k, "pwd") else "/"
            if echo_prompt and not suppress_tty and hasattr(self.k, "tty_write"):
                self.k.tty_write("gno@gpu", fg=10, bg=0)
                self.k.tty_write(":", fg=7, bg=0)
                self.k.tty_write(cwd, fg=12, bg=0)
                self.k.tty_write("$ ", fg=11, bg=0)
                self.k.tty_write(cmdline + "\n", fg=15, bg=0)

            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd == "snapstat":
                lines = [
                    "GNO-SNAP: 3-Gen Fork Tree (root->5 Gen-1->10 Gen-2) + 0-IPI Warp-TLB + 16B Sparse Snapshot",
                    "  Crash Recovery: zero stop-the-world dump, deterministic replay from persisted delta stream",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            if cmd == "snap_search":
                winners, _ = run_four_way_search(self.k, train_n_ops=15_360, seed=1401, budget=8, eval_repeats=2)
                lines = ["GNO-SNAP 4-Way Auto-Search (budget=8, N=15360):"]
                for st, info in winners.items():
                    lines.append(f"  {st:18s}: {info['train_p50_us']:7.2f}us | cfg={info['config']}")
                for i, ln in enumerate(lines):
                    if not suppress_tty:
                        self._println(ln, fg=11 if i == 0 else 7)
                if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            n_ops = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 30_720
            self.k.run_snap_bench("posix_criu_4k", n_ops=n_ops, regime=1)
            r_criu = self.k.run_snap_bench("posix_criu_4k", n_ops=n_ops, regime=1)
            self.k.run_snap_bench("gno_snap_scalar", n_ops=n_ops, regime=1)
            r_scl = self.k.run_snap_bench("gno_snap_scalar", n_ops=n_ops, regime=1)
            self.k.run_snap_bench("gno_snap_unified_mp", n_ops=n_ops, regime=1)
            r_mp = self.k.run_snap_bench("gno_snap_unified_mp", n_ops=n_ops, regime=1)

            spd = r_criu["elapsed_us"] / max(r_mp["elapsed_us"], 1e-6)
            b_red = r_criu["snapshot_bytes"] / max(r_mp["snapshot_bytes"], 1)
            exact = (
                r_criu["read_xor_64"] == r_scl["read_xor_64"] == r_mp["read_xor_64"]
                and r_criu["recovered_xor_64"] == r_scl["recovered_xor_64"] == r_mp["recovered_xor_64"]
                and r_criu["fault_cnt"] == r_scl["fault_cnt"] == r_mp["fault_cnt"]
            )
            lines = [
                f"GNO-SNAP Bench ({r_mp['n_ops']} ops, multi_gen_fork_snap, {avail}T):",
                f"  posix_criu_4k       : {r_criu['elapsed_us']:8.1f}us (ckpt={r_criu['ckpt_us']:7.1f}us rec={r_criu['recover_us']:6.1f}us) | {r_criu['snapshot_bytes']} B",
                f"  gno_snap_scalar     : {r_scl['elapsed_us']:8.1f}us (ckpt={r_scl['ckpt_us']:7.1f}us rec={r_scl['recover_us']:6.1f}us) | {r_scl['snapshot_bytes']} B",
                f"  gno_snap_unified_mp : {r_mp['elapsed_us']:8.1f}us | {spd:5.1f}x faster | {b_red:5.1f}x smaller snapshot",
                f"  Crash-Recovery Bit-exact={exact} | faults={r_mp['fault_cnt']} | rec_xor=0x{r_mp['recovered_xor_64']:016x}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    fg = 11 if i == 0 else (10 if i == 4 else 7)
                    self._println(ln, fg=fg)
            if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
