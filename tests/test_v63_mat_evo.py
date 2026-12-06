"""Unit, formal algebraic, and property-based differential tests for GPU-Native OS v6.3 (`GNO-MAT-EVO`)."""
import os
import tempfile
import unittest

from experiments.v63_mat_evo.experiment import gen_synthetic_program, run_property_fuzzing
from experiments.v63_mat_evo.runtime import (
    DEFAULT_V63_CFG,
    EXEC_AUTO,
    EXEC_DENSE,
    EXEC_SCALAR,
    EXEC_SPARSE,
    GnoV63NativeKernel,
    emit_v63_cuda_megakernel,
    emit_v63_wgsl_kernel,
    eval_mat_evo_python_oracle,
    verify_formal_ring_equivalence_sympy,
)


class TestV63MatEvo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernel = GnoV63NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kernel.close()

    def test_formal_ring_equivalence_if_sympy_available(self) -> None:
        res = verify_formal_ring_equivalence_sympy()
        if res["sympy_available"]:
            self.assertTrue(res["proved"])

    def test_property_based_differential_fuzzing_40_programs(self) -> None:
        fail_cnt, cex = run_property_fuzzing(self.kernel, n_programs=40)
        self.assertEqual(fail_cnt, 0, f"Found counterexamples: {cex[:1]}")

    def test_all_hierarchy_levels_match_python_oracle(self) -> None:
        for style in ("sparse_affine_os_kernel", "deep_fused_linear", "mixed_tx_memory"):
            prog = gen_synthetic_program(seed=4242, style=style, length=48)
            ref = eval_mat_evo_python_oracle(prog, num_procs=16, seed=2901)
            for mode in (EXEC_SCALAR, EXEC_DENSE, EXEC_SPARSE, EXEC_AUTO):
                cfg = dict(DEFAULT_V63_CFG, exec_mode=mode, fusion_window=16, batch_size=16, workers=2)
                got = self.kernel.run_batch(prog, num_procs=16, seed=2901, config=cfg)
                self.assertEqual(got["reg_xor_64"], ref["reg_xor_64"], f"{style} mode={mode} reg_xor")
                self.assertEqual(got["mem_xor_64"], ref["mem_xor_64"], f"{style} mode={mode} mem_xor")
                self.assertEqual(got["total_tx_aborts"], ref["total_tx_aborts"], f"{style} mode={mode} aborts")

    def test_cuda_and_wgsl_emission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cu_p = os.path.join(td, "v63.cu")
            wgsl_p = os.path.join(td, "v63.wgsl")
            self.assertEqual(len(emit_v63_cuda_megakernel(cu_p)), 12)
            self.assertEqual(len(emit_v63_wgsl_kernel(wgsl_p)), 12)
            with open(cu_p, "r", encoding="utf-8") as f:
                self.assertIn("gno_v63_sparse_delta_warp_kernel", f.read())
            with open(wgsl_p, "r", encoding="utf-8") as f:
                self.assertIn("gno_v63_sparse_delta_main", f.read())


if __name__ == "__main__":
    unittest.main()
