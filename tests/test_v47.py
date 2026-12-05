"""Unit and integration tests for GPU-Native OS v4.7 (GNO-COMPACT Adaptive Compaction & Lock-Free DAG)."""
import unittest

from experiments.v47.experiment import run_compact_policy_search_comparison
from experiments.v47.runtime import (
    GnoV47NativeKernel,
    emit_v47_compact_cuda_source,
    eval_compact_python_oracle,
)
from experiments.v47.shell import GnoShellV47


class TestV47AdaptiveCompactionAndLockFreeDag(unittest.TestCase):
    def test_bit_exact_adaptive_compaction_and_dag_scheduling(self):
        k = GnoV47NativeKernel(mode="opt")
        try:
            for regime in (0, 1, 2):
                oracle = eval_compact_python_oracle(n_ops=46_080, regime=regime, seed=1701)
                r_criu = k.run_compact_bench("posix_criu_4k", n_ops=46_080, regime=regime, seed=1701)
                r46 = k.run_compact_bench("v46_uncompacted_mp", n_ops=46_080, regime=regime, seed=1701)
                r47 = k.run_compact_bench("gno_compact_mp", n_ops=46_080, regime=regime, seed=1701)
                for r in (r_criu, r46, r47):
                    self.assertEqual(r["read_xor_64"], oracle["read_xor_64"])
                    self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"])
                    self.assertEqual(r["fault_cnt"], oracle["fault_cnt"])
                    self.assertEqual(r["committed_writes"], oracle["committed_writes"])
                    self.assertEqual(r["aborted_writes"], oracle["aborted_writes"])
                self.assertEqual(r47["recovery_rehashes"], 0)
                if regime == 2:
                    # Hot overwrite regime triggers adaptive compaction and shrinks retained bytes!
                    self.assertGreater(r47["compactions"], 0)
                    self.assertLess(r47["retained_bytes"], r46["retained_bytes"])
        finally:
            k.close()

    def test_policy_search_shell_and_cuda_emission(self):
        k = GnoV47NativeKernel(mode="opt")
        try:
            winners, trace = run_compact_policy_search_comparison(k, seed=1701, budget=6, eval_repeats=1)
            self.assertEqual(
                set(winners.keys()),
                {"random", "multi_scale_ucb", "multi_scale_thompson", "evolutionary_elitist"},
            )
            self.assertEqual(len(trace), 24)

            sh = GnoShellV47(k, boot_banner=True, use_native_exec=True)
            out = sh.execute("compact_bench 46080 2 1701", echo_prompt=True)
            self.assertIn("Bit-exact=True", out)
            self.assertIn("Zero-Rehash-Recovery=True", out)
        finally:
            k.close()

        cu = emit_v47_compact_cuda_source()
        self.assertIn("gno_v47_adaptive_compact_megakernel", cu)
        self.assertIn("rho_thresh_pct", cu)
        self.assertIn("__shfl_down_sync", cu)
        self.assertIn("physical_gpu_ready = false", cu)


if __name__ == "__main__":
    unittest.main()
