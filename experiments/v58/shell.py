"""Interactive shell extension for GPU-Native OS v5.8 (`GNO-SPLIT`)."""
from typing import Optional
from experiments.v58.runtime import GnoV58NativeKernel, eval_split_python_oracle

try:
    from experiments.v57.shell import GnoShellV57 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV58(_BaseShell):
    """v5.8 Shell adding `splitstat` and `split_bench` commands."""

    def __init__(self, kernel: Optional[GnoV58NativeKernel] = None, boot_banner: bool = True):
        if kernel is None:
            kernel = GnoV58NativeKernel()
        self._v58_kernel = kernel
        super().__init__(kernel, boot_banner=boot_banner)

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        head = parts[0].lower()
        if head == "splitstat":
            return (
                "GNO-SPLIT v5.8 | Hybrid SoA sector_bm (8KiB) + 8B ExecMeta58 + "
                "L1 dense_bm Guard + Adaptive SIMD4 Probing | physical_gpu_ready=false"
            )
        if head == "split_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 2801
            cfg = {
                "promote_thresh": 16,
                "skew_mult": 12,
                "pre_promote_rec": 1,
                "filter_gran": 2,
                "load_factor_pct": 70,
                "probe_step_mode": 2,
            }
            oracle = eval_split_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v58_kernel.run_split_bench(
                mode="v58_split_simd4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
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
                f"GNO-SPLIT v5.8 bench n_ops={n_ops} regime={regime} seed={seed} | "
                f"elapsed={r['elapsed_us']:.1f}us exec={r['exec_us']:.1f}us ipc={r['ipc_us']:.1f}us rec={r['recover_us']:.1f}us | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-AllPhase={zero_all} "
                f"AdaptiveQuad={r['adaptive_quad_selected']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
