"""GPU-Native OS v6.9 (`GNO-DENSE16`) Interactive Shell."""
from typing import Dict, Optional

from experiments.v69.runtime import (
    GnoV69NativeKernel,
    MODE_MAP,
    eval_dense16_python_oracle,
)

_HASH_FN_NAMES: Dict[int, str] = {
    0: "fib_low",
    1: "murmur3",
    2: "fnv1a",
    3: "fib_high",
}


class V69Shell:
    def __init__(self, kernel: Optional[GnoV69NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV69NativeKernel()
        self._owns_kernel = kernel is None
        self._posix_mode = "v69_posix" if "v69_posix" in MODE_MAP else "posix_pipe_criu"
        if boot_banner:
            print(
                "GPU-Native OS v6.9 (GNO-DENSE16) — Dense-First Write Dispatch, Epoch-Subset Elision, "
                "Merged pd==0 Commit, Incremental Fib-High IPC & Strength-Reduced Recovery Verification"
            )

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op in ("gtstat", "dense16stat"):
            out = (
                "GNO-DENSE16 v6.9: Dense-First + Epoch-Subset Elision + Merged pd==0 (dense_opt_mode=1) | "
                "Incremental Fib-High IPC + Hoisted Dense + SR Rec Verify + Dense-Hybrid Unique (ipc_rec_opt_mode=1) | "
                "Compact 16B Undo + Parent Dense-Free + Multi-Seg Batch-16 Replay | physical_gpu_ready=false"
            )
        elif op in ("gt_bench", "dense16_bench"):
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode=self._posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v69_gt_b16", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            if n_ops <= 19_200:
                oracle = eval_dense16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
                bit_ok = bit_ok and (
                    rg["read_xor_64"] == oracle["read_xor_64"]
                    and rg["ipc_xor_64"] == oracle["ipc_xor_64"]
                    and rg["recovered_xor_64"] == oracle["recovered_xor_64"]
                )
            hname = _HASH_FN_NAMES.get(int(rg["hash_fn_used"]), str(rg["hash_fn_used"]))
            out = (
                f"dense16_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-DENSE16={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Hash={hname} DenseEpHits={rg['dense_epoch_fast_hits']} "
                f"IpcIncSec={rg['ipc_inc_hash_sectors']} RecSrPages={rg['rec_sr_ver_pages']} "
                f"Ovf={rg['bucket_overflows']} "
                f"Bit-exact={bit_ok} Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024}"
            )
        elif op == "dense16_oracle":
            n_ops = int(parts[1]) if len(parts) > 1 else 3_840
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            o = eval_dense16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            out = (
                f"dense16_oracle N={n_ops} R={regime} S={seed} | "
                f"read_xor={hex(o['read_xor_64'])} ipc_xor={hex(o['ipc_xor_64'])} "
                f"rec_xor={hex(o['recovered_xor_64'])} faults={o['fault_cnt']} cap_faults={o['cap_fault_cnt']}"
            )
        else:
            out = f"Unknown command: {op} (available: dense16stat, dense16_bench, dense16_oracle)"
        if echo_prompt:
            print(f"gno69> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()


GnoShellV69 = V69Shell
