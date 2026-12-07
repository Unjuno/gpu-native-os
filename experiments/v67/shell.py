"""GPU-Native OS v6.7 (`GNO-CMPGE16`) Interactive Shell."""
from typing import Optional

from experiments.v67.runtime import GnoV67NativeKernel, HASH_FN_NAMES, MODE_MAP


class V67Shell:
    def __init__(self, kernel: Optional[GnoV67NativeKernel] = None, boot_banner: bool = True) -> None:
        self.kernel = kernel or GnoV67NativeKernel()
        self._owns_kernel = kernel is None
        self._posix_mode = "v67_posix" if "v67_posix" in MODE_MAP else "posix_pipe_criu"
        if boot_banner:
            print(
                "GPU-Native OS v6.7 (GNO-CMPGE16) — Monotonic-Gen Unsigned-Compare Fastpath, "
                "Flat-Slab Root Reads & Clean 3-Regime DF-SH"
            )

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op in ("gtstat", "cmpge16stat"):
            out = (
                "GNO-CMPGE16 v6.7: Monotonic-Gen Unsigned-Compare Fastpath (cmpge_live_mode=1) | "
                "Flat-Slab Root Reads (flat_root_mode=1) | Split-SoA B16 (pipe_mode=0 CPU default) | "
                "Key-Gen-Only HWM | Clean 3-Regime DF-SH | physical_gpu_ready=false"
            )
        elif op in ("gt_bench", "cmpge16_bench"):
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3101
            rp = self.kernel.run_gt_bench(mode=self._posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed)
            rg = self.kernel.run_gt_bench(mode="v67_gt_b16", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            bit_ok = (
                rp["read_xor_64"] == rg["read_xor_64"]
                and rp["ipc_xor_64"] == rg["ipc_xor_64"]
                and rp["recovered_xor_64"] == rg["recovered_xor_64"]
            )
            hname = HASH_FN_NAMES.get(int(rg["hash_fn_used"]), str(rg["hash_fn_used"]))
            out = (
                f"cmpge16_bench N={n_ops} R={regime} S={seed} | POSIX={rp['elapsed_us']:.1f}us "
                f"GNO-CMPGE16={rg['elapsed_us']:.1f}us ({rp['elapsed_us']/max(rg['elapsed_us'],1.0):.2f}x) | "
                f"Hash={hname} CmpgeAsids={rg['cmpge_fastpath_asids']} FlatReads={rg['flat_root_reads']} "
                f"Ovf={rg['bucket_overflows']} "
                f"Bit-exact={bit_ok} Zero-Copy={rg['ipc_payload_copied_bytes']==0} "
                f"Zero-Alloc-4Phase={rg['ckpt_alloc_calls']==0} SlabKiB={rg['arena_slab_bytes']//1024}"
            )
        else:
            out = f"Unknown command: {op} (available: cmpge16stat, cmpge16_bench)"
        if echo_prompt:
            print(f"gno67> {cmd}\n{out}")
        return out

    def close(self) -> None:
        if self._owns_kernel:
            self.kernel.close()


GnoShellV67 = V67Shell
