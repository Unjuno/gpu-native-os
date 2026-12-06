"""GPU-Native OS v4.6 Shell (`GNO-Shell v4.6`) with `flowstat` and `flow_bench`."""
import os

try:
    from experiments.v45.shell import GnoShellV45 as _BaseShell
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

from experiments.v46.runtime import eval_flow_python_oracle


DEFAULT_V46_SCRIPT = """# GPU-Native OS v4.6: Predictive Sizing & Incremental Epoch-Delta Checkpointing (GNO-FLOW)
flowstat
flow_bench 46080
"""


class GnoShellV46(_BaseShell):
    """v4.6 Shell adding `flowstat` and `flow_bench [n_ops] [regime] [seed]`."""

    def __init__(self, kernel, boot_banner: bool = True, use_native_exec: bool = True, boot_image_bytes: bytes = None):
        super().__init__(kernel, boot_banner=False, use_native_exec=use_native_exec, boot_image_bytes=boot_image_bytes)
        if hasattr(self.k, "write_file"):
            self.k.write_file("/home/v46_demo.sh", DEFAULT_V46_SCRIPT.encode("ascii"))
            self.k.wal_commit_sparse()
        if boot_banner and hasattr(self.k, "tty_clear"):
            self.k.tty_clear()
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("  GPU-Native OS v4.6.0-flow | Predictive Sizing & Epoch-Delta Ckpt (GNO-FLOW)\n", fg=14, bg=0)
            self.k.tty_write("================================================================================\n", fg=4, bg=0)
            self.k.tty_write("Ready: flowstat | flow_bench [N] | adapt_bench | snap_bench | cow_bench\n\n", fg=10, bg=0)
            self.k.gfx_rasterize(dirty_only=False)

    def _run_single(self, cmdline: str, echo_prompt: bool = True, suppress_tty: bool = False) -> str:
        cmdline = cmdline.strip()
        if not cmdline or cmdline.startswith("#"):
            return ""
        parts = cmdline.split()
        cmd, args = parts[0].lower(), parts[1:]

        if cmd in ("flowstat", "flow_bench"):
            self.cmd_count += 1
            cwd = self.k.pwd() if hasattr(self.k, "pwd") else "/"
            if echo_prompt and not suppress_tty and hasattr(self.k, "tty_write"):
                self.k.tty_write(f"gno@gpu:{cwd}$ {cmdline}\n", fg=15, bg=0)
            avail = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)

            if cmd == "flowstat":
                lines = [
                    "GNO-FLOW: Online cross-ASID predictive L1 table pre-sizing + single-jump growth",
                    "  Checkpointing: O(K_epoch_dirty) incremental 3-epoch delta chain + zero-rehash recovery",
                ]
                for ln in lines:
                    if not suppress_tty:
                        self._println(ln, fg=14)
                if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                    self.k.gfx_rasterize(dirty_only=True)
                return "\n".join(lines)

            n_ops = int(args[0]) if len(args) >= 1 and args[0].isdigit() else 46_080
            regime = int(args[1]) if len(args) >= 2 and args[1].isdigit() else 1
            seed = int(args[2]) if len(args) >= 3 and args[2].isdigit() else 1601
            oracle = eval_flow_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            cfg11 = {"table_bits": 11, "headroom_pct": 120, "damping_exp": 85, "hash_fn": 0, "tlb_bits": 4, "tile_size": 2, "prefetch_dist": 8}
            r45 = self.k.run_flow_bench("v45_full_ckpt_mp", n_ops=n_ops, regime=regime, seed=seed, config=cfg11)
            r46 = self.k.run_flow_bench("gno_flow_mp", n_ops=n_ops, regime=regime, seed=seed, config=cfg11)
            exact = (
                r46["read_xor_64"] == oracle["read_xor_64"]
                and r46["recovered_xor_64"] == oracle["recovered_xor_64"]
                and r46["fault_cnt"] == oracle["fault_cnt"]
            )
            lines = [
                f"GNO-FLOW Bench ({r46['n_ops']} ops, regime={regime}, table_bits=11 stress, {avail}T):",
                f"  v45_full_ckpt : {r45['elapsed_us']:7.1f}us (ckpt={r45['ckpt_us']:6.1f}us rec={r45['recover_us']:6.1f}us) | bytes={r45['snapshot_bytes']} exec_rh={r45['exec_rehashes']}",
                f"  gno_flow_mp   : {r46['elapsed_us']:7.1f}us (ckpt={r46['ckpt_us']:6.1f}us rec={r46['recover_us']:6.1f}us) | bytes={r46['snapshot_bytes']} exec_rh={r46['exec_rehashes']} rec_rh={r46['recovery_rehashes']}",
                f"  Bit-exact={exact} | Zero-Rehash-Recovery={r46['recovery_rehashes'] == 0}",
            ]
            for i, ln in enumerate(lines):
                if not suppress_tty:
                    self._println(ln, fg=10 if i == 3 else 7)
            if not suppress_tty and hasattr(self.k, "gfx_rasterize"):
                self.k.gfx_rasterize(dirty_only=True)
            return "\n".join(lines)

        return super()._run_single(cmdline, echo_prompt=echo_prompt, suppress_tty=suppress_tty)
