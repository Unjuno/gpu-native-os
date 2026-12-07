"""Unit & invariant test suite for GPU-Native OS v6.5 (`GNO-UNION16`)."""
import unittest

from experiments.v64.runtime import GnoV64NativeKernel
from experiments.v65.experiment import build_feature_matrices_v65, enumerate_configs_v65
from experiments.v65.runtime import GnoV65NativeKernel, eval_union16_python_oracle


class TestV65Union16(unittest.TestCase):
    def test_oracle_bit_exact_all_modes_and_gran(self) -> None:
        k65 = GnoV65NativeKernel()
        try:
            for reg in (0, 1, 2):
                orc = eval_union16_python_oracle(n_ops=4096, regime=reg, seed=4001)
                for um in (0, 1, 2):
                    for rh in (0, 1):
                        r = k65.run_union16_bench(
                            "v65_union16_avx512", 2, 4096, reg, 4001,
                            {"bucket_way": 16, "load_factor_pct": 80, "union_filter_mode": um, "read_hash_mode": rh},
                        )
                        self.assertEqual(r["read_xor_64"], orc["read_xor_64"])
                        self.assertEqual(r["ipc_xor_64"], orc["ipc_xor_64"])
                        self.assertEqual(r["recovered_xor_64"], orc["recovered_xor_64"])
                        self.assertEqual(r["fault_cnt"], orc["fault_cnt"])
                        self.assertEqual(r["cap_fault_cnt"], orc["cap_fault_cnt"])
                for fg in (0, 1):
                    r = k65.run_union16_bench(
                        "v65_union16_avx512", 2, 4096, reg, 4001,
                        {"bucket_way": 16, "load_factor_pct": 80, "filter_gran": fg, "union_filter_mode": 1, "read_hash_mode": 1},
                    )
                    self.assertEqual(r["read_xor_64"], orc["read_xor_64"])
                    self.assertEqual(r["recovered_xor_64"], orc["recovered_xor_64"])
        finally:
            k65.close()

    def test_adaptive_union_gating_and_parity_with_v64(self) -> None:
        # Single-active-pool discipline: close k65 before launching k64 to avoid 2-vCPU CI spin-wait contention
        k65 = GnoV65NativeKernel()
        try:
            r_sp = k65.run_union16_bench("v65_union16_avx512", 2, 46_080, 1, 4001, {"union_filter_mode": 2, "read_hash_mode": 1})
            r_hot = k65.run_union16_bench("v65_union16_avx512", 2, 46_080, 2, 4001, {"union_filter_mode": 2, "read_hash_mode": 1})
        finally:
            k65.close()

        k64 = GnoV64NativeKernel()
        try:
            r64_sp = k64.run_adapt16_bench("v64_adapt16_avx512", 2, 46_080, 1, 4001, {"adapt_pf_mode": 2})
            r64_hot = k64.run_adapt16_bench("v64_adapt16_avx512", 2, 46_080, 2, 4001, {"adapt_pf_mode": 2})
        finally:
            k64.close()

        self.assertEqual(r_sp["asid_union_enabled_p1"], 15)
        self.assertGreater(r_sp["union_read_fast_hits"], 5000)
        self.assertEqual(r_sp["read_xor_64"], r64_sp["read_xor_64"])
        self.assertEqual(r_sp["recovered_xor_64"], r64_sp["recovered_xor_64"])

        self.assertEqual(r_hot["asid_union_enabled_p1"], 0)
        self.assertEqual(r_hot["union_read_fast_hits"], 0)
        self.assertEqual(r_hot["read_xor_64"], r64_hot["read_xor_64"])
        self.assertEqual(r_hot["recovered_xor_64"], r64_hot["recovered_xor_64"])

    def test_qr_feature_orthogonality(self) -> None:
        cfgs = enumerate_configs_v65()
        self.assertEqual(len(cfgs), 648)
        phi_qr, phi_oh, meta = build_feature_matrices_v65(cfgs)
        self.assertEqual(phi_qr.shape, (648, 11))
        self.assertEqual(phi_oh.shape, (648, 19))
        self.assertLess(meta["orth_err"], 1e-12)
        self.assertAlmostEqual(meta["kappa2"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
