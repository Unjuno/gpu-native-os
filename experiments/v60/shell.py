"""Interactive shell extension for GPU-Native OS v6.0 (`GNO-WIDE8`)."""
from typing import Optional
from experiments.v60.runtime import GnoV60NativeKernel, eval_wide8_python_oracle

try:
    from experiments.v59.shell import GnoShellV59 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV60(_BaseShell):
    """v6.0 Shell adding `wide8stat` and `wide8_bench` commands."""

    def __init__(self, kernel: Optional[GnoV60NativeKernel] = None, boot_banner: bool = True):
        if kernel is None:
            kernel = GnoV60NativeKernel()
        self._v60_kernel = kernel
        super().__init__(kernel, boot_banner=boot_banner)

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        head = parts[0].lower()
        if head == "wide8stat":
            return (
                "GNO-WIDE8 v6.0 | 128B 8-Way L2-Sector-Aligned SIMD8 Arena + "
                "4x ILP Recovery + Compact-Ordinal Bandit (d=11) | physical_gpu_ready=false"
            )
        if head == "wide8_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3001
            cfg = {
                "bucket_way": 8,
                "load_factor_pct": 80,
                "probe_step_mode": 2,
                "filter_gran": 2,
                "promote_thresh": 16,
                "skew_mult": 12,
                "pre_promote_rec": 1,
            }
            oracle = eval_wide8_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v60_kernel.run_wide8_bench(
                mode="v60_wide8_simd8", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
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
                f"GNO-WIDE8 v6.0 bench n_ops={n_ops} regime={regime} seed={seed} | "
                f"way={r['bucket_way_used']} elapsed={r['elapsed_us']:.1f}us exec={r['exec_us']:.1f}us "
                f"ipc={r['ipc_us']:.1f}us rec={r['recover_us']:.1f}us ovf={r['bucket_overflows']} | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-AllPhase={zero_all}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
