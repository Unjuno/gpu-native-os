"""GPU-Native OS v7.0 (`GNO-ROBUST16`) Interactive Shell."""
from typing import Dict, Optional

from experiments.v70.runtime import (
    GnoV70NativeKernel,
    MODE_MAP,
    eval_robust16_python_oracle,
)

_HASH_FN_NAMES: Dict[int, str] = {
    0: "fib_low",
    1: "murmur3",
    2: "fnv1a",
    3: "fib_high",
}


class V70Shell:
    def __init__(self, kernel: Optional[GnoV70NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV70NativeKernel()
        self._owns_kernel = kernel is None
        self._posix_mode = "v70_posix" if "v70_posix" in MODE_MAP else "posix_pipe_criu"
        if boot_banner:
            print(
                "GPU-Native OS v7.0 (GNO-ROBUST16) — Dense-Hot Specialization, Branchless Recovery Commit, "
                "Dense-Hybrid Multi-Segment Reverse Skip & Phase-B Hoisted Dense-Free Verification"
            )

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op in ("gtstat", "robust16stat"):
            out = (
                "GNO-ROBUST16 v7.0: Dense-Hot Spec + Register-Hoisted Epoch Hits (dense_hot_spec_mode=1) | "
                "Branchless Rec Commit + Dense-Hybrid Multi-Seg Rev Skip + Hoisted Dense-Free Phase-B (rec_fast_opt_mode=1) | "
                "Split-SoA + Dense-First + Incremental Fib-High IPC + SR Rec Verify | physical_gpu_ready=false"
            )
        elif op in ("gt_bench", "robust16_bench"):
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode=self._posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v70_gt_b16", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            if n_ops <= 19_200:
                oracle = eval_robust16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
                bit_ok = bit_ok and (
                    rg["read_xor_64"] == oracle["read_xor_64"]
                    and rg["ipc_xor_64"] == oracle["ipc_xor_64"]
                    and rg["recovered_xor_64"] == oracle["recovered_xor_64"]
                )
            hname = _HASH_FN_NAMES.get(int(rg["hash_fn_used"]), str(rg["hash_fn_used"]))
            out = (
                f"robust16_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-ROBUST16={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Hash={hname} DenseHotB={rg['dense_hot_spec_batches']} "
                f"RecBlCom={rg['rec_branchless_commits']} RecDenseRevSkip={rg['rec_dense_rev_skips']} "
                f"RecVerDfBlk={rg['rec_ver_dense_free_blks']} Ovf={rg['bucket_overflows']} "
                f"Bit-exact={bit_ok} Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024}"
            )
        elif op == "robust16_oracle":
            n_ops = int(parts[1]) if len(parts) > 1 else 3_840
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            o = eval_robust16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            out = (
                f"robust16_oracle N={n_ops} R={regime} S={seed} | "
                f"read_xor={hex(o['read_xor_64'])} ipc_xor={hex(o['ipc_xor_64'])} "
                f"rec_xor={hex(o['recovered_xor_64'])} faults={o['fault_cnt']} cap_faults={o['cap_fault_cnt']}"
            )
        else:
            out = f"Unknown command: {op} (available: robust16stat, robust16_bench, robust16_oracle)"
        if echo_prompt:
            print(f"gno70> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()


GnoShellV70 = V70Shell
