"""Interactive shell extension for GPU-Native OS v5.3 (`GNO-CLINE`)."""
from typing import Optional
from experiments.v53.runtime import GnoV53NativeKernel, eval_cline_python_oracle

try:
    from experiments.v52.shell import GnoShellV52 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV53(_BaseShell):
    """v5.3 Shell adding `clinestat` and `cline_bench` commands."""

    def __init__(self, kernel: Optional[GnoV53NativeKernel] = None, boot_banner: bool = True):
        if kernel is None:
            kernel = GnoV53NativeKernel()
        self._v53_kernel = kernel
        super().__init__(kernel, boot_banner=boot_banner)

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        head = parts[0].lower()
        if head == "clinestat":
            return (
                "GNO-CLINE v5.3 | 128B Cache-Line Dirty Bitmap + Combined-Clean Recovery Fast-Path | "
                "All-Phase Zero-Alloc & Zero-Rehash | physical_gpu_ready=false"
            )
        if head == "cline_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 2301
            cfg = {"promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1}
            oracle = eval_cline_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v53_kernel.run_cline_bench(
                mode="v53_cline_fast", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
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
                f"GNO-CLINE v5.3 bench n_ops={n_ops} regime={regime} seed={seed} | "
                f"elapsed={r['elapsed_us']:.1f}us ipc={r['ipc_us']:.1f}us rec={r['recover_us']:.1f}us | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-AllPhase={zero_all} "
                f"CLine-IPC-Skips={r['cline_ipc_chunks_skipped']} CLine-Rec-Skips={r['cline_rec_probes_skipped']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
