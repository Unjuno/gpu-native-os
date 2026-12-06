"""GPU-Native OS v6.4 (`GNO-ADAPT`) Interactive Shell."""
from typing import Optional
from experiments.v64.runtime import GnoV64NativeKernel, HASH_FN_NAMES


class GnoShellV64:
    def __init__(self, kernel: Optional[GnoV64NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV64NativeKernel()
        self._owns_kernel = kernel is None
        if boot_banner:
            print("GPU-Native OS v6.4 (GNO-ADAPT) — Overflow-Gated Adaptive B8, Specialized IPC & DF-SH")

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op in ("gtstat", "adaptstat"):
            out = (
                "GNO-ADAPT v6.4: Overflow-Gated Adaptive B8 (thresh=32) | Specialized IPC Consumer | "
                "Dense-Free TX Split | CPU PF_OFF Default | 64B-Padded Atomics | physical_gpu_ready=false"
            )
        elif op in ("gt_bench", "adapt_bench"):
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v64_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            hname = HASH_FN_NAMES.get(int(rg["hash_fn_used"]), str(rg["hash_fn_used"]))
            out = (
                f"adapt_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-ADAPT={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Hash={hname} B8Gate={rg['b8_gate_triggered']} IPC-FP={rg['ipc_fastpath_slices']} "
                f"Bit-exact={bit_ok} Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024}"
            )
        else:
            out = f"Unknown command: {op} (available: adaptstat, adapt_bench)"
        if echo_prompt:
            print(f"gno64> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()
