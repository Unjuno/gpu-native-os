"""Unit and integration tests for GPU-Native OS v4.3 (GNO-COW Trap-Free CoW & Speculative Delta Versioning)."""
import unittest

from experiments.v43.experiment import run_three_way_search, verify_live_cow_isolation_and_abort
from experiments.v43.runtime import (
    GnoV43NativeKernel,
    emit_v43_cow_cuda_source,
    eval_cow_python_oracle,
)
from experiments.v43.shell import GnoShellV43


class TestV43TrapFreeCowAndTransactionalDelta(unittest.TestCase):
    def test_bit_exact_across_all_regimes_and_coalesce_widths(self):
        k = GnoV43NativeKernel(mode="opt")
        try:
            for regime in (0, 1, 2):
                oracle = eval_cow_python_oracle(n_ops=8_192, regime=regime, seed=1301)
                for mode in ("posix_cow_copy4k", "flat_delta_scalar", "warp_coalesced_cow_mp"):
                    for cw in (1, 32) if mode == "warp_coalesced_cow_mp" else (1,):
                        r = k.run_cow_bench(
                            mode=mode,
                            n_ops=8_192,
                            regime=regime,
                            seed=1301,
                            config={"table_bits": 10, "hash_fn": regime, "coalesce_width": cw},
                        )
                        self.assertEqual(r["read_xor_64"], oracle["read_xor_64"])
                        self.assertEqual(r["final_state_xor_64"], oracle["final_state_xor_64"])
                        self.assertEqual(r["committed_writes"], oracle["committed_writes"])
                        self.assertEqual(r["aborted_writes"], oracle["aborted_writes"])
                        if mode != "posix_cow_copy4k":
                            self.assertEqual(r["cow_faults"], 0)
                        if mode == "warp_coalesced_cow_mp" and regime == 2 and cw == 32:
                            self.assertGreater(r["coalesced_writes"], 0)
                            self.assertLess(r["global_atomics"], oracle["committed_writes"] + oracle["aborted_writes"])
        finally:
            k.close()

    def test_live_isolation_o1_abort_and_three_way_search(self):
        k = GnoV43NativeKernel(mode="opt")
        try:
            chk = verify_live_cow_isolation_and_abort(k)
            self.assertTrue(chk["passed"])
            winners, trace = run_three_way_search(k, train_n_ops=4_096, seed=1301, budget=6, eval_repeats=1)
            self.assertEqual(set(winners.keys()), {"random", "evolution", "ucb_surrogate"})
            self.assertEqual(len(trace), 18)
        finally:
            k.close()

    def test_shell_commands_and_cuda_emission(self):
        k = GnoV43NativeKernel(mode="opt")
        try:
            sh = GnoShellV43(k, boot_banner=True, use_native_exec=True)
            out_test = sh.execute("cow_test", echo_prompt=True)
            self.assertIn("PASS=True", out_test)
            out_bench = sh.execute("cow_bench 8192", echo_prompt=True)
            self.assertIn("warp_coalesced_cow_mp", out_bench)
            self.assertIn("Bit-exact=True", out_bench)
        finally:
            k.close()

        cu = emit_v43_cow_cuda_source()
        self.assertIn("gno_v43_cow_megakernel", cu)
        self.assertIn("__match_any_sync", cu)
        self.assertIn("__shared__", cu)
        self.assertIn("__shfl_down_sync", cu)
        self.assertIn("physical_gpu_ready = false", cu)


if __name__ == "__main__":
    unittest.main()
