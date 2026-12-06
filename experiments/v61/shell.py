"""Interactive shell extension for GPU-Native OS v6.1 (`GNO-UNI`)."""
from typing import Optional
from experiments.v61.runtime import (
    GnoV61NativeKernel,
    eval_uni_python_oracle,
    get_backend_digests,
)

try:
    from experiments.v59.shell import GnoShellV59 as _BaseShell
except Exception:
    class _BaseShell:
        def __init__(self, kernel, boot_banner: bool = True):
            self.k = kernel

        def execute(self, cmd: str, echo_prompt: bool = True) -> str:
            return f"unknown command: {cmd}"


class GnoShellV61(_BaseShell):
    """v6.1 Shell adding `unistat`, `uni_backends`, and `uni_bench` commands."""

    def __init__(self, kernel: Optional[GnoV61NativeKernel] = None, boot_banner: bool = True):
        if kernel is None:
            kernel = GnoV61NativeKernel()
        self._v61_kernel = kernel
        super().__init__(kernel, boot_banner=boot_banner)

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        head = parts[0].lower()
        if head == "unistat":
            return (
                "GNO-UNI v6.1 | Universal GPU-Native OS: GNO-ISA v2 Bytecode VM + "
                "Unified Capability Arena Fabric (KV/IPC/FB/Tensor) + "
                "C11-AVX512 / CUDA-SM90+ / WebGPU-WGSL | physical_gpu_ready=false"
            )
        if head == "uni_backends":
            d = get_backend_digests()
            return (
                f"GNO-UNI v6.1 Portable Backends | "
                f"c11_simd={d['c11_simd']} cuda_sm70_sm90={d['cuda_sm70_sm90']} "
                f"webgpu_wgsl={d['webgpu_wgsl']} | physical_gpu_ready=false"
            )
        if head == "uni_bench":
            wl = parts[1] if len(parts) > 1 else "mixed_os"
            n_ops = int(parts[2]) if len(parts) > 2 else 4096
            seed = int(parts[3]) if len(parts) > 3 else 4101
            oracle = eval_uni_python_oracle(workload=wl, n_ops=n_ops, seed=seed)
            r = self._v61_kernel.run_uni_bench(
                mode="uni_simd16", workload=wl, n_ops=n_ops, seed=seed
            )
            exact = (
                r["kv_xor_64"] == oracle["kv_xor_64"]
                and r["ipc_xor_64"] == oracle["ipc_xor_64"]
                and r["fb_xor_64"] == oracle["fb_xor_64"]
                and r["tensor_xor_64"] == oracle["tensor_xor_64"]
                and r["recovered_xor_64"] == oracle["recovered_xor_64"]
            )
            return (
                f"GNO-UNI v6.1 bench wl={wl} n_ops={n_ops} simd={r['simd_width_bits']}b | "
                f"elapsed={r['elapsed_us']:.1f}us ({r['m_insns_per_sec']:.2f} M-insns/s) | "
                f"Bit-exact={exact} Zero-Copy={r['ipc_payload_copied_bytes'] == 0} "
                f"Zero-Alloc={r['hot_alloc_calls'] == 0} CapFaults={r['cap_faults']}"
            )
        return super().execute(cmd, echo_prompt=echo_prompt)
