"""Unit tests for GPU-Native OS v7.2 (`GNO-ADAPT-SPLIT`).
Verifies exact gating behavior (fires ONLY on massive_sparse w>=2, zero on w=1 / mixed_skew / hot_overwrite)
and 100% bit-exactness against the independent pure-Python scalar oracle and unmodified v7.1.
"""
import unittest

from experiments.v71.runtime import GnoV71NativeKernel
from experiments.v72.runtime import GnoV72NativeKernel, eval_asplit_python_oracle


class TestV72AdaptSplit(unittest.TestCase):
    def test_adaptive_gating_and_bit_exactness(self) -> None:
        v72_res = {}
        k72 = GnoV72NativeKernel()
        try:
            for reg in (0, 1, 2):
                for w in (1, 2):
                    for split_mode, pf_g in ((0, 0), (2, 0), (2, 1)):
                        v72_res[(reg, w, split_mode, pf_g)] = k72.run_asplit_bench(
                            mode="v72_asplit", workers=w, n_ops=9_600, regime=reg, seed=3001,
                            config={"ro_sparse_pf": 1, "rw_batch_split": split_mode, "split_pf_gather": pf_g},
                        )
        finally:
            k72.close()

        v71_res = {}
        k71 = GnoV71NativeKernel()
        try:
            for reg in (0, 1, 2):
                v71_res[reg] = k71.run_split_bench(mode="v71_split", workers=2, n_ops=9_600, regime=reg, seed=3001)
        finally:
            k71.close()

        self.assertGreater(v72_res[(1, 2, 2, 0)]["rw_split_vec8_reads"], 0)
        self.assertEqual(v72_res[(1, 1, 2, 0)]["rw_split_vec8_reads"], 0)
        self.assertEqual(v72_res[(0, 2, 2, 0)]["rw_split_vec8_reads"], 0)
        self.assertEqual(v72_res[(2, 2, 2, 0)]["rw_split_vec8_reads"], 0)

        for reg in (0, 1, 2):
            oracle = eval_asplit_python_oracle(n_ops=9_600, regime=reg, seed=3001)
            r71 = v71_res[reg]
            for w in (1, 2):
                for split_mode, pf_g in ((0, 0), (2, 0), (2, 1)):
                    r72 = v72_res[(reg, w, split_mode, pf_g)]
                    for fld in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "fault_cnt", "committed_writes", "aborted_writes"):
                        self.assertEqual(r72[fld], oracle[fld], f"Oracle mismatch reg={reg} w={w} m={split_mode} pfg={pf_g} {fld}")
                        self.assertEqual(r72[fld], r71[fld], f"v71 mismatch reg={reg} w={w} m={split_mode} pfg={pf_g} {fld}")


if __name__ == "__main__":
    unittest.main()
