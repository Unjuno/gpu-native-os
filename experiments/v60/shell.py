"""Interactive shell extension for GPU-Native OS v6.0 (`GNO-SPEC`)."""
from typing import Optional
from experiments.v60.runtime import GnoV60NativeKernel, eval_spec_python_oracle

try:
    from experiments.v59.shell import GnoShellV59 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV60(_BaseShell):
    """v6.0 Shell adding `specstat` and `spec_bench` commands."""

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
        if head == "specstat":
            return (
                "GNO-SPEC v6.0 | Static Loop Specialization + 1-Load Flat dense_slot (2KiB) + "
                "AVX-512DQ mix64 + Zero-Malloc CkptSlab | physical_gpu_ready=false"
            )
        if head == "spec_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3001
            mode = parts[4] if len(parts) > 4 else "v60_spec_b4"
            cfg = {
                "promote_thresh": 16,
                "skew_mult": 12,
                "pre_promote_rec": 1,
                "filter_gran": 2,
                "load_factor_pct": 70,
                "probe_step_mode": 2,
            }
            oracle = eval_spec_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v60_kernel.run_spec_bench(
                mode=mode, workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
            )
            exact = (
                r["read_xor_64"] == oracle["read_xor_64"]
                and r["ipc_xor_64"] == oracle["ipc_xor_64"]
                and r["recovered_xor_64"] == oracle["recovered_xor_64"]
            )
            zero_all = (
                r["exec_p0_alloc_calls"] == 0
                and r["exec_p1_alloc_calls"] == 0
                and r["ckpt_alloc_calls"] == 0
                and r["recovery_alloc_calls"] == 0
                and r["exec_rehashes"] == 0
                and r["recovery_rehashes"] == 0
            )
            return (
                f"GNO-SPEC v6.0 bench mode={mode} n_ops={n_ops} regime={regime} seed={seed} | "
                f"elapsed={r['elapsed_us']:.1f}us exec={r['exec_us']:.1f}us ipc={r['ipc_us']:.1f}us "
                f"ckpt={r['ckpt_us']:.1f}us rec={r['recover_us']:.1f}us | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-4Phase={zero_all} AVX512Batches={r['avx512_mix_batches']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
