"""GPU-Native OS v7.3 (`GNO-SIMT16`) Interactive Shell."""
from typing import Dict, Optional

from experiments.v73.runtime import (
    GnoV73NativeKernel,
    MODE_MAP,
    eval_simt16_python_oracle,
)

_HASH_FN_NAMES: Dict[int, str] = {
    0: "fib_low",
    1: "murmur3",
    2: "fnv1a",
    3: "fib_high",
}


class V73Shell:
    def __init__(self, kernel: Optional[GnoV73NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV73NativeKernel()
        self._owns_kernel = kernel is None
        self._posix_mode = "v73_posix" if "v73_posix" in MODE_MAP else "posix_pipe_criu"
        if boot_banner:
            print(
                "GPU-Native OS v7.3 (GNO-SIMT16) — SIMT-Predicated Branchless Dense Execution "
                "& Dual-Line Write-Intent Phase-A Recovery Prefetch"
            )

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op in ("gtstat", "simt16stat"):
            out = (
                "GNO-SIMT16 v7.3: SIMT-Predicated Branchless Dense-Page Execution (pred_dense_exec_mode=1) | "
                "Dual-Line Write-Intent Phase-A Recovery Prefetch on Older Segments (rec_pf_val_all_mode=1) | "
                "Lazy Dense Bitmap + 4 KiB L1-Resident Epoch Slot Bitmap | physical_gpu_ready=false"
            )
        elif op in ("gt_bench", "simt16_bench"):
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode=self._posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v73_gt_b16", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            if n_ops <= 19_200:
                oracle = eval_simt16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
                bit_ok = bit_ok and (
                    rg["read_xor_64"] == oracle["read_xor_64"]
                    and rg["ipc_xor_64"] == oracle["ipc_xor_64"]
                    and rg["recovered_xor_64"] == oracle["recovered_xor_64"]
                )
            hname = _HASH_FN_NAMES.get(int(rg["hash_fn_used"]), str(rg["hash_fn_used"]))
            out = (
                f"simt16_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-SIMT16={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Hash={hname} PredOps={rg['pred_dense_ops']} PredBatches={rg['pred_dense_batches']} "
                f"OlderValPf={rg['rec_pf_older_val_lines']} Ovf={rg['bucket_overflows']} "
                f"Bit-exact={bit_ok} Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024}"
            )
        elif op == "simt16_oracle":
            n_ops = int(parts[1]) if len(parts) > 1 else 3_840
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            o = eval_simt16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            out = (
                f"simt16_oracle N={n_ops} R={regime} S={seed} | "
                f"read_xor={hex(o['read_xor_64'])} ipc_xor={hex(o['ipc_xor_64'])} "
                f"rec_xor={hex(o['recovered_xor_64'])} faults={o['fault_cnt']} cap_faults={o['cap_fault_cnt']}"
            )
        else:
            out = f"Unknown command: {op} (available: simt16stat, simt16_bench, simt16_oracle)"
        if echo_prompt:
            print(f"gno73> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()


GnoShellV73 = V73Shell
