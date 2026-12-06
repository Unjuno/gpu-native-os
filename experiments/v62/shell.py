"""GPU-Native OS v6.2 (`GNO-GATE`) Interactive Shell."""
from typing import Optional
from experiments.v62.runtime import GnoV62NativeKernel


class GnoShellV62:
    def __init__(self, kernel: Optional[GnoV62NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV62NativeKernel()
        self._owns_kernel = kernel is None
        if boot_banner:
            print("GPU-Native OS v6.2 (GNO-GATE) — Telemetry-Gated Prefetch & HWM Union Slab")

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op == "gtstat":
            out = (
                "GNO-GATE v6.2: 512 KiB HWM-Zeroed Union Slab | Compile-Time do_pf={0,1} | "
                "Telemetry-Gated Prefetch (ADAPT) | AVX-512DQ mix64_x8 | physical_gpu_ready=false"
            )
        elif op == "gt_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v62_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            out = (
                f"gt_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-GATE={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Bit-exact={bit_ok} Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024} "
                f"PF-Gate={rg['pf_gate_enabled_asids']}/{rg['pf_gate_enabled_asids']+rg['pf_gate_bypassed_asids']}"
            )
        else:
            out = f"Unknown command: {op} (available: gtstat, gt_bench)"
        if echo_prompt:
            print(f"gno62> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()
