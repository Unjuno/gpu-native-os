"""Unit tests for GPU-Native OS v7.4 (GNO-PHB16)."""
import os
import unittest

from experiments.v74.experiment import BASE_SIMT16_CFG, run_policy_search_equal_ops
from experiments.v74.formal_verify import run_all_verifications
from experiments.v74.runtime import (
    GnoV74NativeKernel,
    emit_v74_cuda_megakernel,
    eval_phb16_python_oracle,
)


class TestV74Phb16(unittest.TestCase):
    def test_oracle_bit_exact_2x2_factorial(self) -> None:
        k = GnoV74NativeKernel()
        try:
            for regime in (0, 1, 2):
                ora = eval_phb16_python_oracle(n_ops=9_600, regime=regime, seed=3101)
                for pe in (0, 1):
                    for rp in (0, 1):
                        res = k.run_gt_bench(
                            mode="v74_gt_b16",
                            workers=2,
                            n_ops=9_600,
                            regime=regime,
                            seed=3101,
                            config=dict(
                                BASE_SIMT16_CFG,
                                perm_elide_pred_mode=pe,
                                rec_phb_simd_pf_mode=rp,
                            ),
                        )
                        self.assertEqual(res["read_xor_64"], ora["read_xor_64"])
                        self.assertEqual(res["ipc_xor_64"], ora["ipc_xor_64"])
                        self.assertEqual(res["recovered_xor_64"], ora["recovered_xor_64"])
                        self.assertEqual(res["hash_fallback_dispatches"], 0)
                        if pe == 0:
                            self.assertEqual(res["perm_elide_dense_ops"], 0)
                        elif regime in (0, 2):
                            self.assertGreater(res["perm_elide_dense_ops"], 0)
                        if rp == 0:
                            self.assertEqual(res["rec_phb_pf_blks"], 0)
                            self.assertEqual(res["rec_phb_hoisted_vecs"], 0)
                        else:
                            self.assertGreater(res["rec_phb_hoisted_vecs"], 0)
                            if regime in (0, 1):
                                self.assertGreater(res["rec_phb_pf_blks"], 0)
        finally:
            k.close()

    def test_formal_invariants_17_of_17(self) -> None:
        rep = run_all_verifications()
        self.assertTrue(rep["all_passed"])
        self.assertEqual(rep["invariants_passed"], 17)

    def test_cuda_megakernel_emitter(self) -> None:
        src = emit_v74_cuda_megakernel(None)
        self.assertIn("GNO-PHB16", src)
        self.assertIn("physical_gpu_ready = false", src)
        self.assertGreater(len(src), 500)

    def test_equal_op_policy_search_budget(self) -> None:
        k = GnoV74NativeKernel()
        try:
            winners, rows, avg_ms, avg_dist, ops_per_seed = run_policy_search_equal_ops(k, seeds=[3601])
            self.assertTrue(all(v == 460_800 for v in ops_per_seed.values()))
            self.assertIn((3601, "oa_df_sh_pdelta_v74_multi"), winners)
            self.assertGreater(len(rows), 0)
            self.assertGreater(avg_ms["oa_df_sh_pdelta_v74_multi"], 0.0)
            self.assertGreaterEqual(avg_dist["oa_df_sh_pdelta_v74_multi"], 4.0)
        finally:
            k.close()


if __name__ == "__main__":
    unittest.main()
