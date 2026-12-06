"""Interactive shell extension for GPU-Native OS v6.1 (`GNO-PREFETCH`)."""
from typing import Optional
from experiments.v61.runtime import GnoV61NativeKernel, eval_pf_python_oracle

try:
    from experiments.v60.shell import GnoShellV60 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV61(_BaseShell):
    """v6.1 Shell adding `pfstat` and `pf_bench` commands."""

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
        if head == "pfstat":
            return (
                "GNO-PREFETCH v6.1 | Union-Aliased 512KiB Slab + Lookahead Prefetch + "
                "AVX-512DQ Batched Exec Read-XOR + Adaptive B4/B8 | physical_gpu_ready=false"
            )
        if head == "pf_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            mode = parts[4] if len(parts) > 4 else "v61_pf_adapt"
            cfg = {
                "promote_thresh": 16,
                "skew_mult": 12,
                "pre_promote_rec": 1,
                "filter_gran": 2,
                "load_factor_pct": 70,
                "probe_step_mode": 2,
                "prefetch_dist": 4,
                "adaptive_b8_mode": 2,
            }
            oracle = eval_pf_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v61_kernel.run_pf_bench(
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
                f"GNO-PREFETCH v6.1 bench mode={mode} n_ops={n_ops} regime={regime} seed={seed} | "
                f"elapsed={r['elapsed_us']:.1f}us exec={r['exec_us']:.1f}us ipc={r['ipc_us']:.1f}us "
                f"ckpt={r['ckpt_us']:.1f}us rec={r['recover_us']:.1f}us | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-4Phase={zero_all} SlabKiB={r['arena_slab_bytes'] // 1024} "
                f"ExecReadVec={r['exec_read_vec_batches']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
