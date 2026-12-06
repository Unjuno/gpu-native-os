"""GPU-Native OS v6.1 In-Kernel Shell (`GNO-PIPE16`)."""
from experiments.v60.shell import GnoShellV60
from experiments.v61.runtime import eval_pipe16_python_oracle


class GnoShellV61(GnoShellV60):
    def execute(self, cmd: str, echo_prompt: bool = True) -> str:
        parts = cmd.strip().split()
        if not parts:
            return ""
        op = parts[0].lower()
        if op == "pipe16stat":
            out = (
                "GNO-PIPE16 v6.1 | 256B 16-Way AVX-512 SIMD16 (key_gen[16]=64B=1x86-line=2xGPU-L2-sectors) "
                "+ 128B 8-Way AVX-512VL | Software-Pipelined Prefetch (PF_DIST in {0,4,8}) "
                "+ Branchless Dense Fast-Path + Scale-Invariant Minimax Bandit | physical_gpu_ready=false"
            )
            return f"gno> {cmd}\n{out}" if echo_prompt else out
        if op == "pipe16_bench":
            n_ops = int(parts[1]) if len(parts) > 1 else 9_600
            regime = int(parts[2]) if len(parts) > 2 else 1
            seed = int(parts[3]) if len(parts) > 3 else 3001
            oracle = eval_pipe16_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            r = self.k.run_pipe16_bench(
                mode="v61_pipe16_simd16",
                workers=2,
                n_ops=n_ops,
                regime=regime,
                seed=seed,
                config={
                    "bucket_way": 16,
                    "filter_gran": 2,
                    "load_factor_pct": 85,
                    "probe_step_mode": 2,
                    "prefetch_dist": 4,
                    "promote_thresh": 16,
                    "skew_mult": 12,
                    "pre_promote_rec": 1,
                },
            )
            bit_exact = (
                r["read_xor_64"] == oracle["read_xor_64"]
                and r["ipc_xor_64"] == oracle["ipc_xor_64"]
                and r["recovered_xor_64"] == oracle["recovered_xor_64"]
            )
            zero_copy = r["ipc_payload_copied_bytes"] == 0
            zero_alloc = (
                r["exec_p0_alloc_calls"] == 0
                and r["exec_p1_alloc_calls"] == 0
                and r["recovery_alloc_calls"] == 0
            )
            out = (
                f"GNO-PIPE16 n={n_ops} regime={regime} seed={seed} way={r['bucket_way_used']} "
                f"pf={r['prefetch_dist_used']} elapsed={r['elapsed_us']:.1f}us "
                f"ovf={r['bucket_overflows']} Bit-exact={bit_exact} "
                f"Zero-Copy={zero_copy} Zero-Alloc-AllPhase={zero_alloc}"
            )
            return f"gno> {cmd}\n{out}" if echo_prompt else out
        return super().execute(cmd, echo_prompt=echo_prompt)
