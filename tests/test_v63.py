"""Unit & bit-exactness verification tests for GPU-Native OS v6.3 (`GNO-KV16-S5`)."""
import os
import unittest

from experiments.v63.experiment import (
    BASE_CFG,
    PHI_COMPACT_DIM,
    PHI_ONEHOT_DIM,
    encode_phi_compact,
    encode_phi_onehot,
    run_policy_search_comparison,
)
from experiments.v63.runtime import (
    GnoV63NativeKernel,
    emit_v63_cuda_megakernel,
    eval_kv16s5_python_oracle,
)


class TestV63Kv16S5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k = GnoV63NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k.close()

    def test_bit_exact_equivalence_all_modes_and_oracle(self) -> None:
        for regime in (0, 1, 2):
            seed = 7301 + regime
            oracle = eval_kv16s5_python_oracle(n_ops=9600, regime=regime, seed=seed)
            posix = self.k.run_kv16s5_bench("posix_pipe_criu", 1, 9600, regime, seed, BASE_CFG)
            for bm in (0, 1, 2):
                for rw8 in (0, 1):
                    cfg = dict(BASE_CFG)
                    cfg["batch_read_mix"] = bm
                    cfg["rec_wide8"] = rw8
                    rep = self.k.run_kv16s5_bench("v63_kv16s5", 2, 9600, regime, seed, cfg)
                    self.assertEqual(rep["ckpt_alloc_calls"], 0)
                    for fld in (
                        "read_xor_64", "ipc_xor_64", "recovered_xor_64",
                        "committed_writes", "aborted_writes", "fault_cnt",
                        "cap_fault_cnt", "ipc_msgs_committed", "ipc_msgs_aborted",
                    ):
                        self.assertEqual(int(rep[fld]), int(oracle[fld]), f"oracle mismatch {fld} reg={regime} bm={bm} rw8={rw8}")
                        self.assertEqual(int(rep[fld]), int(posix[fld]), f"posix mismatch {fld} reg={regime} bm={bm} rw8={rw8}")

    def test_policy_search_equal_budget_and_feature_dims(self) -> None:
        self.assertEqual(len(encode_phi_onehot(BASE_CFG)), PHI_ONEHOT_DIM)
        self.assertEqual(len(encode_phi_compact(BASE_CFG)), PHI_COMPACT_DIM)
        self.assertEqual(PHI_COMPACT_DIM, 18)
        best_cfgs, rows, _ = run_policy_search_comparison(self.k, seeds=[3001], budget_runs=12, mini_n=9600)
        self.assertEqual(len(best_cfgs), 5)
        self.assertEqual(len(rows), 60)

    def test_cuda_megakernel_present_and_honest_gpu_flag(self) -> None:
        cu_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "experiments", "v63", "gno_v63_adaptive_megakernel.cu",
        )
        sha = emit_v63_cuda_megakernel(cu_path)
        self.assertEqual(len(sha), 12)
        with open(cu_path) as f:
            txt = f.read()
        self.assertIn("kPhysicalGpuReady = false", txt)
        self.assertIn("rec_2pages_8sample", txt)


if __name__ == "__main__":
    unittest.main()
