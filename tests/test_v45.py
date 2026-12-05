"""Unit and integration tests for GPU-Native OS v4.5 (GNO-ADAPT O(K_dirty) Checkpoint & Zero-Rehash Recovery)."""
import unittest

from experiments.v45.experiment import run_multiscale_search_comparison
from experiments.v45.runtime import (
    GnoV45NativeKernel,
    emit_v45_adapt_cuda_source,
    eval_adapt_python_oracle,
)
from experiments.v45.shell import GnoShellV45


class TestV45AdaptiveCheckpointAndZeroRehashRecovery(unittest.TestCase):
    def test_bit_exact_and_zero_recovery_rehashes_under_small_table_stress(self):
        k = GnoV45NativeKernel(mode="opt")
        try:
            for regime in (0, 1, 2):
                oracle = eval_adapt_python_oracle(n_ops=30_720, regime=regime, seed=1501)
                cfg_small = {"table_bits": 10, "hash_fn": regime, "tlb_bits": 4}
                r_criu = k.run_adapt_bench("posix_criu_4k", n_ops=30_720, regime=regime, seed=1501, config=cfg_small)
                r44 = k.run_adapt_bench("v44_scan_mp", n_ops=30_720, regime=regime, seed=1501, config=cfg_small)
                r45 = k.run_adapt_bench("gno_adapt_mp", n_ops=30_720, regime=regime, seed=1501, config=cfg_small)
                for r in (r_criu, r44, r45):
                    self.assertEqual(r["read_xor_64"], oracle["read_xor_64"])
                    self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"])
                    self.assertEqual(r["fault_cnt"], oracle["fault_cnt"])
                    self.assertEqual(r["committed_writes"], oracle["committed_writes"])
                    self.assertEqual(r["aborted_writes"], oracle["aborted_writes"])
                # v4.5 guarantees 0 recovery rehashes and strictly fewer checkpoint slots scanned than v4.4!
                self.assertEqual(r45["recovery_rehashes"], 0)
                self.assertLess(r45["ckpt_slots_scanned"], r44["ckpt_slots_scanned"])
        finally:
            k.close()

    def test_multiscale_search_shell_and_cuda_emission(self):
        k = GnoV45NativeKernel(mode="opt")
        try:
            winners, trace = run_multiscale_search_comparison(k, seed=1501, budget=6, eval_repeats=1)
            self.assertEqual(set(winners.keys()), {"random", "single_scale_ucb", "multi_scale_ucb", "multi_scale_thompson"})
            self.assertEqual(len(trace), 24)

            sh = GnoShellV45(k, boot_banner=True, use_native_exec=True)
            out = sh.execute("adapt_bench 30720", echo_prompt=True)
            self.assertIn("Bit-exact=True", out)
            self.assertIn("Zero-Rehash-Recovery=True", out)
        finally:
            k.close()

        cu = emit_v45_adapt_cuda_source()
        self.assertIn("gno_v45_adapt_ckpt_megakernel", cu)
        self.assertIn("dirty_slots", cu)
        self.assertIn("__shfl_down_sync", cu)
        self.assertIn("physical_gpu_ready = false", cu)


if __name__ == "__main__":
    unittest.main()
