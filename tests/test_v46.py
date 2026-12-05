"""Unit and integration tests for GPU-Native OS v4.6 (GNO-FLOW Predictive Sizing & Incremental Epoch-Delta)."""
import unittest

from experiments.v46.experiment import run_scale_invariant_search_comparison
from experiments.v46.runtime import (
    GnoV46NativeKernel,
    emit_v46_flow_cuda_source,
    eval_flow_python_oracle,
)
from experiments.v46.shell import GnoShellV46


class TestV46PredictiveSizingAndIncrementalEpochDelta(unittest.TestCase):
    def test_bit_exact_incremental_ckpt_and_predictive_sizing(self):
        k = GnoV46NativeKernel(mode="opt")
        try:
            for regime in (0, 1, 2):
                oracle = eval_flow_python_oracle(n_ops=46_080, regime=regime, seed=1601)
                cfg_small = {"table_bits": 10, "headroom_pct": 120, "damping_exp": 85, "hash_fn": regime}
                r_criu = k.run_flow_bench("posix_criu_4k", n_ops=46_080, regime=regime, seed=1601, config=cfg_small)
                r45 = k.run_flow_bench("v45_full_ckpt_mp", n_ops=46_080, regime=regime, seed=1601, config=cfg_small)
                r46 = k.run_flow_bench("gno_flow_mp", n_ops=46_080, regime=regime, seed=1601, config=cfg_small)
                for r in (r_criu, r45, r46):
                    self.assertEqual(r["read_xor_64"], oracle["read_xor_64"])
                    self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"])
                    self.assertEqual(r["fault_cnt"], oracle["fault_cnt"])
                    self.assertEqual(r["committed_writes"], oracle["committed_writes"])
                    self.assertEqual(r["aborted_writes"], oracle["aborted_writes"])
                # v4.6 guarantees 0 recovery rehashes and strictly fewer cumulative snapshot bytes than v4.5!
                self.assertEqual(r46["recovery_rehashes"], 0)
                self.assertLess(r46["snapshot_bytes"], r45["snapshot_bytes"])
                self.assertLessEqual(r46["exec_rehashes"], r45["exec_rehashes"])
        finally:
            k.close()

    def test_scale_invariant_search_shell_and_cuda_emission(self):
        k = GnoV46NativeKernel(mode="opt")
        try:
            winners, trace = run_scale_invariant_search_comparison(k, seed=1601, budget=6, eval_repeats=1)
            self.assertEqual(
                set(winners.keys()),
                {"random", "multi_scale_ucb", "multi_scale_thompson", "evolutionary_elitist"},
            )
            self.assertEqual(len(trace), 24)

            sh = GnoShellV46(k, boot_banner=True, use_native_exec=True)
            out = sh.execute("flow_bench 30720 1 1601", echo_prompt=True)
            self.assertIn("Bit-exact=True", out)
            self.assertIn("Zero-Rehash-Recovery=True", out)
        finally:
            k.close()

        cu = emit_v46_flow_cuda_source()
        self.assertIn("gno_v46_flow_epoch_ckpt_megakernel", cu)
        self.assertIn("epoch_dirty_slots", cu)
        self.assertIn("__shfl_down_sync", cu)
        self.assertIn("physical_gpu_ready = false", cu)


if __name__ == "__main__":
    unittest.main()
