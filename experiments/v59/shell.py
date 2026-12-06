"""Interactive shell extension for GPU-Native OS v5.9 (`GNO-HOIST`)."""
from typing import Optional
from experiments.v59.runtime import GnoV59NativeKernel, eval_hoist_python_oracle

try:
    from experiments.v58.shell import GnoShellV58 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV59(_BaseShell):
    """v5.9 Shell adding `hoiststat` and `hoist_bench` commands."""

    def __init__(self, kernel: Optional[GnoV59NativeKernel] = None, boot_banner: bool = True):
        if kernel is None:
            kernel = GnoV59NativeKernel()
        self._v59_kernel = kernel
        super().__init__(kernel, boot_banner=boot_banner)

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        head = parts[0].lower()
        if head == "hoiststat":
            return (
                "GNO-HOIST v5.9 | Loop-Hoisted Branchless SIMD4 Probing + "
                "Hybrid SoA sector_bm (8KiB) + 8B ExecMeta59 | physical_gpu_ready=false"
            )
        if head == "hoist_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 2901
            cfg = {
                "promote_thresh": 16,
                "skew_mult": 12,
                "pre_promote_rec": 1,
                "filter_gran": 2,
                "load_factor_pct": 70,
                "probe_step_mode": 2,
            }
            oracle = eval_hoist_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v59_kernel.run_hoist_bench(
                mode="v59_hoist_simd4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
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
                f"GNO-HOIST v5.9 bench n_ops={n_ops} regime={regime} seed={seed} | "
                f"elapsed={r['elapsed_us']:.1f}us exec={r['exec_us']:.1f}us ipc={r['ipc_us']:.1f}us rec={r['recover_us']:.1f}us | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-AllPhase={zero_all} "
                f"AdaptiveQuad={r['adaptive_quad_selected']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
