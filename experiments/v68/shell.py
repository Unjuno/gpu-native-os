"""GPU-Native OS v6.8 (`GNO-PACK16`) Interactive Shell."""
from typing import Dict, Optional

from experiments.v68.runtime import (
    GnoV68NativeKernel,
    MODE_MAP,
    eval_pack16_python_oracle,
)

_HASH_FN_NAMES: Dict[int, str] = {
    0: "fib_low",
    1: "murmur3",
    2: "fnv1a",
    3: "fib_high",
}


class V68Shell:
    def __init__(self, kernel: Optional[GnoV68NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV68NativeKernel()
        self._owns_kernel = kernel is None
        self._posix_mode = "v68_posix" if "v68_posix" in MODE_MAP else "posix_pipe_criu"
        if boot_banner:
            print(
                "GPU-Native OS v6.8 (GNO-PACK16) — Compact 16B Undo, Parent Dense-Free Specialization, "
                "Multi-Segment Batch-16 Replay & PWL-Anchor OA-DF-SH"
            )

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op in ("gtstat", "pack16stat"):
            out = (
                "GNO-PACK16 v6.8: Compact 16B Undo + Parent Dense-Free Spec (parent_df_spec_mode=1) | "
                "Multi-Segment Batch-16 Pre-Hashed Replay (rec_batch16_mode=1) | "
                "Monotonic-Gen CmpGE + Flat-Slab Root | PWL-Anchor OA-DF-SH | physical_gpu_ready=false"
            )
        elif op in ("gt_bench", "pack16_bench"):
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode=self._posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v68_gt_b16", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            if n_ops <= 19_200:
                oracle = eval_pack16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
                bit_ok = bit_ok and (
                    rg["read_xor_64"] == oracle["read_xor_64"]
                    and rg["ipc_xor_64"] == oracle["ipc_xor_64"]
                    and rg["recovered_xor_64"] == oracle["recovered_xor_64"]
                )
            hname = _HASH_FN_NAMES.get(int(rg["hash_fn_used"]), str(rg["hash_fn_used"]))
            out = (
                f"pack16_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-PACK16={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Hash={hname} ParentDfAsids={rg['parent_df_spec_asids']} "
                f"RecB16Batches={rg['rec_batch16_multiseg_batches']} "
                f"RecRevSkips={rg['rec_rev_hit_skips']} RecVerM4Skips={rg['rec_ver_m4_fast_skips']} "
                f"Ovf={rg['bucket_overflows']} "
                f"Bit-exact={bit_ok} Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024}"
            )
        elif op == "pack16_oracle":
            n_ops = int(parts[1]) if len(parts) > 1 else 3_840
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            o = eval_pack16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            out = (
                f"pack16_oracle N={n_ops} R={regime} S={seed} | "
                f"read_xor={hex(o['read_xor_64'])} ipc_xor={hex(o['ipc_xor_64'])} "
                f"rec_xor={hex(o['recovered_xor_64'])} faults={o['fault_cnt']} cap_faults={o['cap_fault_cnt']}"
            )
        else:
            out = f"Unknown command: {op} (available: pack16stat, pack16_bench, pack16_oracle)"
        if echo_prompt:
            print(f"gno68> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()


GnoShellV68 = V68Shell
