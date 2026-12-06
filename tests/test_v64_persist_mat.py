"""Unit, persistent-pool bit-exactness, and 3-bug mutation tests for GPU-Native OS v6.4 (`GNO-PERSIST-MAT`)."""
import os
import tempfile
import unittest

from experiments.v64_persist_mat.experiment import gen_prog, run_mutation_suite
from experiments.v64_persist_mat.runtime import (
    DEFAULT_V64_CFG,
    EXEC_AUTO,
    EXEC_DENSE,
    EXEC_SCALAR,
    EXEC_SPARSE,
    GnoV64NativeKernel,
    emit_v64_cuda_megakernel,
    eval_persist_mat_python_oracle,
)


class TestV64PersistMat(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernel = GnoV64NativeKernel(max_workers=2)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kernel.close()

    def test_mutation_verifier_catches_all_3_injected_bugs(self) -> None:
        res = run_mutation_suite(self.kernel)
        self.assertTrue(res["clean_ok"])
        self.assertTrue(res["all_detected"], f"Missed injected bug: {res['detected']}")

    def test_persistent_pool_matches_python_oracle_across_all_modes(self) -> None:
        for style in ("sparse_os", "deep_fused", "mixed_tx"):
            prog = gen_prog(4242, style, length=48)
            ref = eval_persist_mat_python_oracle(prog, num_procs=32, seed=2901)
            for mode in (EXEC_SCALAR, EXEC_DENSE, EXEC_SPARSE, EXEC_AUTO):
                for use_pool in (0, 1):
                    cfg = dict(DEFAULT_V64_CFG, exec_mode=mode, workers=2, use_persist_pool=use_pool, batch_size=16)
                    got = self.kernel.run_batch(prog, num_procs=32, seed=2901, config=cfg)
                    self.assertEqual(got["reg_xor_64"], ref["reg_xor_64"])
                    self.assertEqual(got["mem_xor_64"], ref["mem_xor_64"])
                    self.assertEqual(got["total_tx_aborts"], ref["total_tx_aborts"])

    def test_cuda_megakernel_emission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "v64.cu")
            self.assertEqual(len(emit_v64_cuda_megakernel(p)), 12)
            with open(p, "r", encoding="utf-8") as f:
                self.assertIn("gno_v64_persistent_cta_scheduler", f.read())


if __name__ == "__main__":
    unittest.main()
