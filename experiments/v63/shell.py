"""GPU-Native OS v6.3 (`GNO-HASH`) Interactive Shell."""
from typing import Optional
from experiments.v63.runtime import GnoV63NativeKernel, HASH_FN_NAMES


class GnoShellV63:
    def __init__(self, kernel: Optional[GnoV63NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV63NativeKernel()
        self._owns_kernel = kernel is None
        if boot_banner:
            print("GPU-Native OS v6.3 (GNO-HASH) — Top-Bit Fibonacci Hash & Compile-Time Hash Specialization")

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op in ("gtstat", "hashstat"):
            out = (
                "GNO-HASH v6.3: Top-Bit Fibonacci Hash (>> 32-bucket_bits) | Compile-Time Hash Specialization | "
                "512 KiB HWM-Zeroed Union Slab | Telemetry-Gated Prefetch | AVX-512DQ mix64_x8 | physical_gpu_ready=false"
            )
        elif op in ("gt_bench", "hash_bench"):
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v63_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            hname = HASH_FN_NAMES.get(int(rg["hash_fn_used"]), str(rg["hash_fn_used"]))
            out = (
                f"gt_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-HASH={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Hash={hname} FastPath={rg['hash_fastpath_dispatches']} "
                f"Shift=[{rg['bucket_shift_min']},{rg['bucket_shift_max']}] "
                f"Bit-exact={bit_ok} Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024}"
            )
        else:
            out = f"Unknown command: {op} (available: gtstat, gt_bench)"
        if echo_prompt:
            print(f"gno63> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()
