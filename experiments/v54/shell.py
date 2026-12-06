"""Interactive shell extension for GPU-Native OS v5.4 (`GNO-SECTOR`)."""
from typing import Optional
from experiments.v54.runtime import GnoV54NativeKernel, eval_sector_python_oracle

try:
    from experiments.v53.shell import GnoShellV53 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV54(_BaseShell):
    """v5.4 Shell adding `sectorstat` and `sector_bench` commands."""

    def __init__(self, kernel: Optional[GnoV54NativeKernel] = None, boot_banner: bool = True):
        if kernel is None:
            kernel = GnoV54NativeKernel()
        self._v54_kernel = kernel
        super().__init__(kernel, boot_banner=boot_banner)

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        head = parts[0].lower()
        if head == "sectorstat":
            return (
                "GNO-SECTOR v5.4 | 64B L2-Sector Dirty Bitmap + Inline-Epoch PackedKV + "
                "O(1) Slot-Direct Undo + Adaptive Sparse Reset | physical_gpu_ready=false"
            )
        if head == "sector_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 2401
            cfg = {
                "promote_thresh": 16,
                "skew_mult": 12,
                "pre_promote_rec": 1,
                "filter_gran": 2,
                "load_factor_pct": 55,
            }
            oracle = eval_sector_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self._v54_kernel.run_sector_bench(
                mode="v54_sector_fast", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg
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
                f"GNO-SECTOR v5.4 bench n_ops={n_ops} regime={regime} seed={seed} | "
                f"elapsed={r['elapsed_us']:.1f}us ipc={r['ipc_us']:.1f}us rec={r['recover_us']:.1f}us | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc-AllPhase={zero_all} "
                f"Sector-IPC-Skips={r['filter_ipc_chunks_skipped']} "
                f"Sector-Rec-Skips={r['filter_rec_probes_skipped']} "
                f"Slot-Undos={r['slot_direct_undos']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
