"""GPU-Native OS v6.6 (`GNO-PIPE16`) Interactive Shell."""
from typing import Optional

from experiments.v66.runtime import GnoV66NativeKernel, HASH_FN_NAMES, MODE_MAP


class V66Shell:
    def __init__(self, kernel: Optional[GnoV66NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV66NativeKernel()
        self._owns_kernel = kernel is None
        self._posix_mode = "v66_posix" if "v66_posix" in MODE_MAP else "posix_pipe_criu"
        if boot_banner:
            print(
                "GPU-Native OS v6.6 (GNO-PIPE16) — 16-Wide Pipelined Pre-Hash Prefetch, "
                "Unique-Key Recovery Fastpath & Overflow-Aware DF-SH"
            )

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op in ("gtstat", "pipe16stat"):
            out = (
                "GNO-PIPE16 v6.6: 16-Wide Pipelined Pre-Hash Prefetch (PREHASH8 default) | "
                "Unique-Key Recovery Fastpath | Split-SoA B16 | Key-Gen-Only HWM | "
                "Overflow-Aware DF-SH | physical_gpu_ready=false"
            )
        elif op in ("gt_bench", "pipe16_bench"):
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode=self._posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v66_gt_b16", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            hname = HASH_FN_NAMES.get(int(rg["hash_fn_used"]), str(rg["hash_fn_used"]))
            out = (
                f"pipe16_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-PIPE16={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Hash={hname} PipeBatches={rg['pipe_prehash_batches']} RecUniq={rg['rec_unique_inserts']} "
                f"RecPF={rg['rec_pf_pages']} Ovf={rg['bucket_overflows']} "
                f"Bit-exact={bit_ok} Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024}"
            )
        else:
            out = f"Unknown command: {op} (available: pipe16stat, pipe16_bench)"
        if echo_prompt:
            print(f"gno66> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()


GnoShellV66 = V66Shell
