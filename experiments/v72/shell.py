"""GPU-Native OS v7.2 (`GNO-LAZYBM16`) Interactive Shell."""
from typing import Dict, Optional

from experiments.v72.runtime import (
    GnoV72NativeKernel,
    MODE_MAP,
    eval_lazybm16_python_oracle,
)

_HASH_FN_NAMES: Dict[int, str] = {
    0: "fib_low",
    1: "murmur3",
    2: "fnv1a",
    3: "fib_high",
}


class V72Shell:
    def __init__(self, kernel: Optional[GnoV72NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV72NativeKernel()
        self._owns_kernel = kernel is None
        self._posix_mode = "v72_posix" if "v72_posix" in MODE_MAP else "posix_pipe_criu"
        if boot_banner:
            print(
                "GPU-Native OS v7.2 (GNO-LAZYBM16) — Branchless Lazy Dense Bitmap + 8-Word POPCNT Sync "
                "& 4 KiB L1-Resident Sparse Epoch Slot Bitmap"
            )

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op in ("gtstat", "lazybm16stat"):
            out = (
                "GNO-LAZYBM16 v7.2: Branchless Lazy Dense Bitmap + 8-Word POPCNT Sync (lazy_dense_bm_mode=1) | "
                "4 KiB L1-Resident Epoch Slot Bitmap + Sparse Clear (epoch_slot_bm_mode=1) | "
                "Direct dense_ptr[] + Decoupled Phase-A Rec Prefetch + m4-First Phase-B | physical_gpu_ready=false"
            )
        elif op in ("gt_bench", "lazybm16_bench"):
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode=self._posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v72_gt_b16", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            if n_ops <= 19_200:
                oracle = eval_lazybm16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
                bit_ok = bit_ok and (
                    rg["read_xor_64"] == oracle["read_xor_64"]
                    and rg["ipc_xor_64"] == oracle["ipc_xor_64"]
                    and rg["recovered_xor_64"] == oracle["recovered_xor_64"]
                )
            hname = _HASH_FN_NAMES.get(int(rg["hash_fn_used"]), str(rg["hash_fn_used"]))
            out = (
                f"lazybm16_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-LAZYBM16={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Hash={hname} LazyW={rg['dense_lazy_writes']} MetaSyncs={rg['dense_meta_syncs']} "
                f"EpBmMarks={rg['epoch_bm_marks']} EpBmSparseClr={rg['epoch_bm_sparse_clears']} "
                f"Ovf={rg['bucket_overflows']} Bit-exact={bit_ok} "
                f"Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024}"
            )
        elif op == "lazybm16_oracle":
            n_ops = int(parts[1]) if len(parts) > 1 else 3_840
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            o = eval_lazybm16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            out = (
                f"lazybm16_oracle N={n_ops} R={regime} S={seed} | "
                f"read_xor={hex(o['read_xor_64'])} ipc_xor={hex(o['ipc_xor_64'])} "
                f"rec_xor={hex(o['recovered_xor_64'])} faults={o['fault_cnt']} cap_faults={o['cap_fault_cnt']}"
            )
        else:
            out = f"Unknown command: {op} (available: lazybm16stat, lazybm16_bench, lazybm16_oracle)"
        if echo_prompt:
            print(f"gno72> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()


GnoShellV72 = V72Shell
