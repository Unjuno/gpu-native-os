"""Interactive shell extension for GPU-Native OS v6.1 (`GNO-DIRECT`)."""
from typing import Optional
from experiments.v61.runtime import GnoV61NativeKernel, eval_direct_python_oracle

try:
    from experiments.v60.shell import GnoShellV60 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV61(_BaseShell):
    """v6.1 Shell adding `directstat` and `direct_bench` commands."""

    def __init__(self, kernel: Optional[GnoV61NativeKernel] = None, boot_banner: bool = True):
        if kernel is None:
            kernel = GnoV61NativeKernel()
        self._v61_kernel = kernel
        super().__init__(kernel, boot_banner=boot_banner)

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        head = parts[0].lower()
        if head == "directstat":
            return (
                "GNO-DIRECT v6.1 | Zero-imul SoA Dense Pool + Direct Page Pointers + "
                "epoch_bm<=dirty_bm + Scale-Invariant Promotion | physical_gpu_ready=false"
            )
        if head == "direct_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3001
            cfg = {
                "promote_thresh": 16,
                "skew_mult": 12,
                "pre_promote_rec": 1,
                "filter_gran": 2,
                "load_factor_pct": 80,
                "probe_step_mode": 2,
                "pf_dist": 0,
                "scale_promote": 1,
            }
            oracle = eval_direct_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v61_kernel.run_direct_bench(
                mode="v61_direct", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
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
                f"GNO-DIRECT v6.1 bench n_ops={n_ops} regime={regime} seed={seed} | "
                f"elapsed={r['elapsed_us']:.1f}us exec={r['exec_us']:.1f}us ipc={r['ipc_us']:.1f}us rec={r['recover_us']:.1f}us | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-AllPhase={zero_all} "
                f"Overflows={r['bucket_overflows']} AdaptiveQuad={r['adaptive_quad_selected']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
