"""Unit tests for GPU-Native OS v8.4 (`GNO-MAT-COMPOSE-GPU-V2`)."""
import os
import random
import unittest

from experiments.v82.mat_compose_experiment import MASK64, make_chain
from experiments.v84.perm_fill_experiment import (
    DIR,
    estimate_fill_v84,
    permute_csr,
    wgsl_add_u64_model,
    wgsl_mul_u64_model,
)


class TestGnoV84MatComposeGpuV2(unittest.TestCase):
    def test_v84_permutation_invariance_of_exact_w2_and_locality(self) -> None:
        chain = make_chain(64, 2, "block_diag", 8, seed=8401)
        est_orig = estimate_fill_v84(chain[1], chain[0], num_samples=64)

        perm = list(range(64))
        random.Random(8402).shuffle(perm)
        p0 = permute_csr(chain[0], perm)
        p1 = permute_csr(chain[1], perm)
        est_perm = estimate_fill_v84(p1, p0, num_samples=64)

        self.assertEqual(est_orig["w2"], est_perm["w2"])
        self.assertAlmostEqual(est_orig["gamma2"], est_perm["gamma2"], places=9)
        self.assertAlmostEqual(est_orig["lambda_inv"], est_perm["lambda_inv"], places=9)

    def test_v84_wgsl_split32_u64_arithmetic_bit_exact_on_edge_cases(self) -> None:
        edges = [
            0, 1, 0xFFFF, 0x10000, 0xFFFFFFFF, 1 << 32,
            0xFFFFFFFF00000001, (1 << 63) - 1, 1 << 63, MASK64,
        ]
        for a in edges:
            for b in edges:
                self.assertEqual(wgsl_add_u64_model(a, b), (a + b) & MASK64)
                self.assertEqual(wgsl_mul_u64_model(a, b), (a * b) & MASK64)

        rng = random.Random(8403)
        for _ in range(500):
            a = rng.getrandbits(64)
            b = rng.getrandbits(64)
            self.assertEqual(wgsl_add_u64_model(a, b), (a + b) & MASK64)
            self.assertEqual(wgsl_mul_u64_model(a, b), (a * b) & MASK64)

    def test_v84_cuda_and_wgsl_reference_kernels_present(self) -> None:
        cu_path = os.path.join(DIR, "gno_v84_mat_compose.cu")
        wgsl_path = os.path.join(DIR, "gno_v84_mat_compose.wgsl")
        self.assertTrue(os.path.exists(cu_path))
        self.assertTrue(os.path.exists(wgsl_path))
        with open(cu_path, "r", encoding="utf-8") as f:
            self.assertIn("gno_v84_spmv_batch8_u64_kernel", f.read())
        with open(wgsl_path, "r", encoding="utf-8") as f:
            self.assertIn("gno_v84_spmv_batch8_u64", f.read())


if __name__ == "__main__":
    unittest.main()
