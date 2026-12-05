"""Interactive shell extension for GPU-Native OS v5.7 (`GNO-FUSE`)."""
from typing import Optional
from experiments.v57.runtime import GnoV57NativeKernel, eval_fuse_python_oracle

try:
    from experiments.v56.shell import GnoShellV56 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV57(_BaseShell):
    """v5.7 Shell adding `fusestat` and `fuse_bench` commands."""

    def __init__(self, kernel: Optional[GnoV57NativeKernel] = None, boot_banner: bool = True):
        if kernel is None:
            kernel = GnoV57NativeKernel()
        self._v57_kernel = kernel
        super().__init__(kernel, boot_banner=boot_banner)

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        head = parts[0].lower()
        if head == "fusestat":
            return (
                "GNO-FUSE v5.7 | Fused 16B PageMeta57 + 64B 4-Way SIMD Bucketed Arena + "
                "4x ILP IPC/Recovery | physical_gpu_ready=false"
            )
        if head == "fuse_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 2701
            cfg = {
                "promote_thresh": 16,
                "skew_mult": 12,
                "pre_promote_rec": 1,
                "filter_gran": 2,
                "load_factor_pct": 70,
                "probe_step_mode": 0,
            }
            oracle = eval_fuse_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v57_kernel.run_fuse_bench(
                mode="v57_fuse_simd4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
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
                f"GNO-FUSE v5.7 bench n_ops={n_ops} regime={regime} seed={seed} | "
                f"elapsed={r['elapsed_us']:.1f}us exec={r['exec_us']:.1f}us ipc={r['ipc_us']:.1f}us rec={r['recover_us']:.1f}us | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-AllPhase={zero_all} "
                f"Bucket-Overflows={r['bucket_overflows']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
