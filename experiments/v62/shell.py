"""Interactive GNO-STREAM v6.2 shell wrapper."""
from experiments.v62.runtime import GnoV62NativeKernel, eval_stream_python_oracle


class GnoShellV62:
    def __init__(self, kernel: GnoV62NativeKernel, boot_banner: bool = True) -> None:
        self.kernel = kernel
        self.boot_banner = boot_banner

    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0]
        if op == "streamstat":
            return (
                "GNO-STREAM v6.2 | SoA Compact Op Stream (key_op+val) + Flat 4MiB root_pages_flat + "
                "4-Sample m4 ILP4 Recovery + Zero-imul SoA Dense Pool + Huber-Robust Scale-Invariant Bandit "
                "(physical_gpu_ready=false)"
            )
        if op == "stream_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3001
            r = self.kernel.run_stream_bench(mode="v62_stream", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            o = eval_stream_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            exact = (
                r["read_xor_64"] == o["read_xor_64"]
                and r["ipc_xor_64"] == o["ipc_xor_64"]
                and r["recovered_xor_64"] == o["recovered_xor_64"]
            )
            zcopy = r["ipc_payload_copied_bytes"] == 0
            zalloc = (
                r["exec_p0_alloc_calls"] == 0
                and r["exec_p1_alloc_calls"] == 0
                and r["recovery_alloc_calls"] == 0
            )
            return (
                f"GNO-STREAM v6.2 n_ops={r['n_ops']} regime={regime} seed={seed} "
                f"elapsed={r['elapsed_us']:.1f}us m4_hits={r['rec_m4_fast_hits']} "
                f"Bit-exact={exact} Zero-Copy={zcopy} Zero-Alloc-AllPhase={zalloc}"
            )
        return f"Unknown command: {op}"
