"""Interactive shell extension for GPU-Native OS v5.1 (`GNO-SCALE`)."""
from typing import Optional
from experiments.v51.runtime import GnoV51NativeKernel, eval_scale_python_oracle

try:
    from experiments.v50.shell import GnoShellV50 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV51(_BaseShell):
    """v5.1 Shell adding `scalestat` and `scale_bench` commands."""

    def __init__(self, kernel: Optional[GnoV51NativeKernel] = None, boot_banner: bool = True):
        if kernel is None:
            kernel = GnoV51NativeKernel()
        self._v51_kernel = kernel
        super().__init__(kernel, boot_banner=boot_banner)

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        head = parts[0].lower()
        if head == "scalestat":
            return (
                "GNO-SCALE v5.1 | Unified 16B Packed Exec+Rec Arena | "
                "Dual-Gate Scale-Invariant Promotion (d_min + skew_mult) | "
                "O(1) Pass-0 Skip | physical_gpu_ready=false"
            )
        if head == "scale_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 2101
            cfg = {"promote_thresh": 16, "skew_mult": 8, "pre_promote_rec": 1}
            oracle = eval_scale_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v51_kernel.run_scale_bench(
                mode="v51_scale_packed", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
            )
            exact = (
                r["read_xor_64"] == oracle["read_xor_64"]
                and r["ipc_xor_64"] == oracle["ipc_xor_64"]
                and r["recovered_xor_64"] == oracle["recovered_xor_64"]
            )
            return (
                f"GNO-SCALE v5.1 bench n_ops={n_ops} regime={regime} seed={seed} | "
                f"elapsed={r['elapsed_us']:.1f}us rec={r['recover_us']:.1f}us | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-ExecP1={r['exec_p1_alloc_calls'] == 0} "
                f"Zero-Alloc-Rec={r['recovery_alloc_calls'] == 0} "
                f"Pass0-Skips={r['rec_pass0_skips']} Prom={r['pages_promoted_exec']}/{r['pages_promoted_rec']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
