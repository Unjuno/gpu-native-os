"""Unit & invariant test suite for GPU-Native OS v6.9 (`GNO-FAST16`)."""
import unittest

from experiments.v69.runtime import GnoV69NativeKernel, eval_fast16_python_oracle


class TestV69Fast16(unittest.TestCase):
    def test_oracle_bit_exact_all_h1_h2_h3_and_ways(self) -> None:
        k69 = GnoV69NativeKernel()
        try:
            for reg in (0, 1, 2):
                orc = eval_fast16_python_oracle(n_ops=4096, regime=reg, seed=4401)
                for bw in (8, 16):
                    for cmpge in (0, 1):
                        for df in (0, 1, 2):
                            for ilp2 in (0, 1):
                                r = k69.run_fast16_bench(
                                    "v69_fast16_avx512", 2, 4096, reg, 4401,
                                    {
                                        "bucket_way": bw,
                                        "load_factor_pct": 85,
                                        "cmpge_probe_mode": cmpge,
                                        "dense_fast_mode": df,
                                        "rec_ilp2_mode": ilp2,
                                    },
                                )
                                self.assertEqual(r["read_xor_64"], orc["read_xor_64"])
                                self.assertEqual(r["ipc_xor_64"], orc["ipc_xor_64"])
                                self.assertEqual(r["recovered_xor_64"], orc["recovered_xor_64"])
                                self.assertEqual(r["fault_cnt"], orc["fault_cnt"])
                                self.assertEqual(r["cap_fault_cnt"], orc["cap_fault_cnt"])
        finally:
            k69.close()

    def test_v69_defaults_and_telemetry_invariants(self) -> None:
        k69 = GnoV69NativeKernel()
        try:
            # Verify honest defaults: H1=1, H2=1 (branchless dense-first), H3=0 (uncertain on CPU)
            r_def = k69.run_fast16_bench("v69_fast16_avx512", 1, 46_080, 2, 4401)
            self.assertEqual(r_def["cmpge_probe_mode_used"], 1)
            self.assertEqual(r_def["dense_fast_mode_used"], 1)
            self.assertEqual(r_def["rec_ilp2_mode_used"], 0)
            self.assertEqual(r_def["dense_hot_overwrites"], 0)
            self.assertEqual(r_def["rec_ilp2_quads"], 0)

            # Verify ablation modes produce expected telemetry and identical checksums
            r_ebr = k69.run_fast16_bench(
                "v69_fast16_avx512", 1, 46_080, 2, 4401,
                {"cmpge_probe_mode": 1, "dense_fast_mode": 2, "rec_ilp2_mode": 1},
            )
            self.assertGreater(r_ebr["dense_hot_overwrites"], 0)
            self.assertGreater(r_ebr["rec_ilp2_quads"], 0)
            self.assertEqual(r_def["read_xor_64"], r_ebr["read_xor_64"])
            self.assertEqual(r_def["ipc_xor_64"], r_ebr["ipc_xor_64"])
            self.assertEqual(r_def["recovered_xor_64"], r_ebr["recovered_xor_64"])
        finally:
            k69.close()


if __name__ == "__main__":
    unittest.main()
