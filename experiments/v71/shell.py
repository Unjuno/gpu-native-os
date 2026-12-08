"""GPU-Native OS v7.1 (`GNO-DPTR16`) Interactive Shell."""
from typing import Dict, Optional

from experiments.v71.runtime import (
    GnoV71NativeKernel,
    MODE_MAP,
    eval_dptr16_python_oracle,
)

_HASH_FN_NAMES: Dict[int, str] = {
    0: "fib_low",
    1: "murmur3",
    2: "fnv1a",
    3: "fib_high",
}


class V71Shell:
    def __init__(self, kernel: Optional[GnoV71NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV71NativeKernel()
        self._owns_kernel = kernel is None
        self._posix_mode = "v71_posix" if "v71_posix" in MODE_MAP else "posix_pipe_criu"
        if boot_banner:
            print(
                "GPU-Native OS v7.1 (GNO-DPTR16) — Direct Dense Page Pointer Table, Cold-Outlined Epoch Mark, "
                "Decoupled Phase-A Recovery Prefetch & m4-First Phase-B Verification"
            )

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op in ("gtstat", "dptr16stat"):
            out = (
                "GNO-DPTR16 v7.1: Direct dense_ptr[] + Cold Epoch Mark (dense_ptr_mode=1) | "
                "Decoupled Phase-A Rec Prefetch + m4-First Phase-B (rec_pf_decoupled_mode=1) | "
                "Split-SoA + Dense-Hot Spec + Branchless Rec Commit + Incremental Fib-High IPC | physical_gpu_ready=false"
            )
        elif op in ("gt_bench", "dptr16_bench"):
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode=self._posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v71_gt_b16", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            if n_ops <= 19_200:
                oracle = eval_dptr16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
                bit_ok = bit_ok and (
                    rg["read_xor_64"] == oracle["read_xor_64"]
                    and rg["ipc_xor_64"] == oracle["ipc_xor_64"]
                    and rg["recovered_xor_64"] == oracle["recovered_xor_64"]
                )
            hname = _HASH_FN_NAMES.get(int(rg["hash_fn_used"]), str(rg["hash_fn_used"]))
            out = (
                f"dptr16_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-DPTR16={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Hash={hname} DensePtrB={rg['dense_ptr_spec_batches']} "
                f"DensePtrW={rg['dense_ptr_writes']} EpMiss={rg['dense_ptr_epoch_misses']} "
                f"RecPfDecB={rg['rec_pf_decoupled_batches']} RecPfValL={rg['rec_pf_val_lines']} "
                f"Ovf={rg['bucket_overflows']} Bit-exact={bit_ok} "
                f"Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024}"
            )
        elif op == "dptr16_oracle":
            n_ops = int(parts[1]) if len(parts) > 1 else 3_840
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            o = eval_dptr16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            out = (
                f"dptr16_oracle N={n_ops} R={regime} S={seed} | "
                f"read_xor={hex(o['read_xor_64'])} ipc_xor={hex(o['ipc_xor_64'])} "
                f"rec_xor={hex(o['recovered_xor_64'])} faults={o['fault_cnt']} cap_faults={o['cap_fault_cnt']}"
            )
        else:
            out = f"Unknown command: {op} (available: dptr16stat, dptr16_bench, dptr16_oracle)"
        if echo_prompt:
            print(f"gno71> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()


GnoShellV71 = V71Shell
