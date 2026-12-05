"""Unit and integration tests for GPU-Native OS v4.4 (GNO-SNAP Unified VM + CoW + Zero-Freeze Checkpointing)."""
import unittest

from experiments.v44.experiment import run_four_way_search
from experiments.v44.runtime import (
    GnoV44NativeKernel,
    emit_v44_snap_cuda_source,
    eval_snap_python_oracle,
)
from experiments.v44.shell import GnoShellV44


class TestV44UnifiedVmCowAndZeroFreezeSnapshot(unittest.TestCase):
    def test_bit_exact_crash_recovery_and_mprotect_across_all_regimes(self):
        k = GnoV44NativeKernel(mode="opt")
        try:
            for regime in (0, 1, 2):
                oracle = eval_snap_python_oracle(n_ops=15_360, regime=regime, seed=1401)
                for mode in ("posix_criu_4k", "gno_snap_scalar", "gno_snap_unified_mp"):
                    r = k.run_snap_bench(
                        mode=mode,
                        n_ops=15_360,
                        regime=regime,
                        seed=1401,
                        config={"table_bits": 10, "hash_fn": regime, "tlb_bits": 5},
                    )
                    self.assertEqual(r["read_xor_64"], oracle["read_xor_64"])
                    self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"])
                    self.assertEqual(r["fault_cnt"], oracle["fault_cnt"])
                    self.assertEqual(r["committed_writes"], oracle["committed_writes"])
                    self.assertEqual(r["aborted_writes"], oracle["aborted_writes"])
                    if mode != "posix_criu_4k":
                        self.assertGreater(r["tlb_hits"], 0)
        finally:
            k.close()

    def test_four_way_search_and_shell_cuda_emission(self):
        k = GnoV44NativeKernel(mode="opt")
        try:
            winners, trace = run_four_way_search(k, train_n_ops=7_680, seed=1401, budget=6, eval_repeats=1)
            self.assertEqual(set(winners.keys()), {"random", "evolution", "ucb_surrogate", "thompson_surrogate"})
            self.assertEqual(len(trace), 24)

            sh = GnoShellV44(k, boot_banner=True, use_native_exec=True)
            out_bench = sh.execute("snap_bench 15360", echo_prompt=True)
            self.assertIn("gno_snap_unified_mp", out_bench)
            self.assertIn("Crash-Recovery Bit-exact=True", out_bench)
        finally:
            k.close()

        cu = emit_v44_snap_cuda_source()
        self.assertIn("gno_v44_snap_megakernel", cu)
        self.assertIn("__ballot_sync", cu)
        self.assertIn("__popc", cu)
        self.assertIn("__shfl_down_sync", cu)
        self.assertIn("physical_gpu_ready = false", cu)


if __name__ == "__main__":
    unittest.main()
