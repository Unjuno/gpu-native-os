"""Interactive shell extension for GPU-Native OS v5.2 (`GNO-ZERO`)."""
from typing import Optional
from experiments.v52.runtime import GnoV52NativeKernel, eval_zero_python_oracle

try:
    from experiments.v51.shell import GnoShellV51 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV52(_BaseShell):
    """v5.2 Shell adding `zerostat` and `zero_bench` commands."""

    def __init__(self, kernel: Optional[GnoV52NativeKernel] = None, boot_banner: bool = True):
        if kernel is None:
            kernel = GnoV52NativeKernel()
        self._v52_kernel = kernel
        super().__init__(kernel, boot_banner=boot_banner)

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        head = parts[0].lower()
        if head == "zerostat":
            return (
                "GNO-ZERO v5.2 | All-Phase Zero-Alloc & Zero-Rehash Persistent Kernel | "
                "Gen-1 Arena Bank + 32K Hot-Cold Packed Arena | Minimax skew_mult>=8 | "
                "physical_gpu_ready=false"
            )
        if head == "zero_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 2201
            cfg = {"promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1}
            oracle = eval_zero_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v52_kernel.run_zero_bench(
                mode="v52_zero_allphase", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
            )
            exact = (
                r["read_xor_64"] == oracle["read_xor_64"]
                and r["ipc_xor_64"] == oracle["ipc_xor_64"]
                and r["recovered_xor_64"] == oracle["recovered_xor_64"]
            )
            zero_all = (
                r["exec_p0_alloc_calls"] == 0
                and r["exec_p1_alloc_calls"] == 0
                and r["recovery_alloc_calls"] == 0
                and r["exec_rehashes"] == 0
                and r["recovery_rehashes"] == 0
            )
            return (
                f"GNO-ZERO v5.2 bench n_ops={n_ops} regime={regime} seed={seed} | "
                f"elapsed={r['elapsed_us']:.1f}us rec={r['recover_us']:.1f}us | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-AllPhase={zero_all} "
                f"Pass0-Skips={r['rec_pass0_skips']} Prom={r['pages_promoted_exec']}/{r['pages_promoted_rec']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
