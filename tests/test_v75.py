"""Unit tests for GPU-Native OS v7.5 (GNO-HDPR16)."""
import unittest

from experiments.v75.experiment import BASE_SIMT16_CFG, run_policy_search_equal_ops
from experiments.v75.formal_verify import run_all_verifications
from experiments.v75.runtime import (
    GnoV75NativeKernel,
    emit_v75_cuda_megakernel,
    eval_hdpr16_python_oracle,
)


class TestV75Hdpr16(unittest.TestCase):
    def test_oracle_bit_exact_2x2x2_factorial(self) -> None:
        k = GnoV75NativeKernel()
        try:
            for regime in (0, 1, 2):
                ora = eval_hdpr16_python_oracle(n_ops=9_600, regime=regime, seed=3101)
                for ih in (0, 1):
                    for eh in (0, 1):
                        for rd in (0, 1):
                            res = k.run_gt_bench(
                                mode="v75_gt_b16",
                                workers=2,
                                n_ops=9_600,
                                regime=regime,
                                seed=3101,
                                config=dict(
                                    BASE_SIMT16_CFG,
                                    ipc_hoist_pf_mode=ih,
                                    exec_hoist_sbm_mode=eh,
                                    rec_defer_promo_mode=rd,
                                ),
                            )
                            self.assertEqual(res["read_xor_64"], ora["read_xor_64"])
                            self.assertEqual(res["ipc_xor_64"], ora["ipc_xor_64"])
                            self.assertEqual(res["recovered_xor_64"], ora["recovered_xor_64"])
                            self.assertEqual(res["hash_fallback_dispatches"], 0)
                            self.assertEqual(res["compact_slot_bytes_saved"], 131_072)
                            if ih == 0:
                                self.assertEqual(res["ipc_hoisted_vecs"], 0)
                            else:
                                self.assertGreater(res["ipc_hoisted_vecs"], 0)
                            if eh == 0:
                                self.assertEqual(res["exec_hoisted_vecs"], 0)
                                self.assertEqual(res["exec_comb_sbm_skips"], 0)
                            else:
                                self.assertGreater(res["exec_hoisted_vecs"], 0)
                            if rd == 0:
                                self.assertEqual(res["rec_deferred_promos"], 0)
        finally:
            k.close()

    def test_formal_invariants_18_of_18(self) -> None:
        rep = run_all_verifications()
        self.assertTrue(rep["all_passed"])
        self.assertEqual(rep["invariants_passed"], 18)

    def test_cuda_megakernel_emitter(self) -> None:
        src = emit_v75_cuda_megakernel(None)
        self.assertIn("GNO-HDPR16", src)
        self.assertIn("physical_gpu_ready = false", src)
        self.assertGreater(len(src), 500)

    def test_equal_op_policy_search_budget(self) -> None:
        k = GnoV75NativeKernel()
        try:
            winners, rows, avg_ms, avg_dist, ops_per_seed = run_policy_search_equal_ops(k, seeds=[3601])
            self.assertTrue(all(v == 460_800 for v in ops_per_seed.values()))
            self.assertIn((3601, "oa_df_sh_pdelta_v75_multi"), winners)
            self.assertGreater(len(rows), 0)
            self.assertGreater(avg_ms["oa_df_sh_pdelta_v75_multi"], 0.0)
            self.assertGreaterEqual(avg_dist["oa_df_sh_pdelta_v75_multi"], 4.0)
        finally:
            k.close()


if __name__ == "__main__":
    unittest.main()
