"""Unit tests for GPU-Native OS v7.4 (`GNO-REGIME`).
Verifies exact Phase-0 regime-controller gating (fires >0 on hot_overwrite, exact 0 on mixed_skew & massive_sparse)
and 100% bit-exactness across ctrl={0, 1, 2} against independent pure-Python scalar oracle and unmodified v7.2.
"""
import unittest

from experiments.v72.runtime import GnoV72NativeKernel
from experiments.v74.runtime import GnoV74NativeKernel, eval_regime_python_oracle


class TestV74Regime(unittest.TestCase):
    def test_regime_controller_gating_and_bit_exactness(self) -> None:
        v74_res = {}
        k74 = GnoV74NativeKernel()
        try:
            for reg in (0, 1, 2):
                for ctrl in (0, 1, 2):
                    v74_res[(reg, ctrl)] = k74.run_regime_bench(
                        mode="v74_regime", workers=2, n_ops=9_600, regime=reg, seed=5001,
                        config={"regime_adapt_ctrl": ctrl},
                    )
        finally:
            k74.close()

        v72_res = {}
        k72 = GnoV72NativeKernel()
        try:
            for reg in (0, 1, 2):
                v72_res[reg] = k72.run_asplit_bench(mode="v72_asplit", workers=2, n_ops=9_600, regime=reg, seed=5001)
        finally:
            k72.close()

        self.assertEqual(v74_res[(1, 1)]["regime_ctrl_triggered"], 0)
        self.assertEqual(v74_res[(1, 2)]["regime_ctrl_triggered"], 0)
        self.assertEqual(v74_res[(0, 1)]["regime_ctrl_triggered"], 0)
        self.assertGreater(v74_res[(2, 1)]["regime_ctrl_triggered"], 0)

        for reg in (0, 1, 2):
            oracle = eval_regime_python_oracle(n_ops=9_600, regime=reg, seed=5001)
            r72 = v72_res[reg]
            for ctrl in (0, 1, 2):
                r74 = v74_res[(reg, ctrl)]
                for fld in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "fault_cnt", "committed_writes", "aborted_writes"):
                    self.assertEqual(r74[fld], oracle[fld], f"Oracle mismatch reg={reg} ctrl={ctrl} {fld}")
                    self.assertEqual(r74[fld], r72[fld], f"v72 mismatch reg={reg} ctrl={ctrl} {fld}")


if __name__ == "__main__":
    unittest.main()
