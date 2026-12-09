import unittest

from experiments.v87.arch_coopt_experiment import ArchWorkload, build_workload
from experiments.v88.hybrid_compiler_experiment import (
    classify_regime,
    extract_permutation_invariant_features,
    permute_workload,
)


class TestGnoV88RegimeHybridCompiler(unittest.TestCase):
    def test_v88_feature_extractor_and_classifier_strictly_permutation_invariant(self):
        w = ArchWorkload("test_pmpt", "test", 48, 8, "block_diag", 8, 320, 0.25, 6, 8, 0.50, 9881)
        wb_orig = build_workload(w)
        wb_perm = permute_workload(wb_orig, seed=12345)

        f_orig = extract_permutation_invariant_features(wb_orig)
        f_perm = extract_permutation_invariant_features(wb_perm)

        for k in ("avg_u1", "avg_u2", "avg_u3", "growth_23", "fill_sat", "exp_fill_ratio", "hole_frac", "reuse_index"):
            self.assertAlmostEqual(f_orig[k], f_perm[k], places=9, msg=f"Feature {k} broke permutation invariance!")
        self.assertEqual(classify_regime(f_orig), classify_regime(f_perm))
        self.assertEqual(classify_regime(f_orig), "R0_compose_friendly")

    def test_v88_classifier_separates_fillin_trap_from_compose_friendly(self):
        w_trap = ArchWorkload("test_trap", "test", 64, 8, "erdos_renyi", 6, 64, 0.90, 2, 4, 0.50, 9882)
        f_trap = extract_permutation_invariant_features(build_workload(w_trap))
        self.assertEqual(classify_regime(f_trap), "R1_fillin_or_cold")

        w_band = ArchWorkload("test_band", "test", 64, 8, "banded", 2, 512, 0.30, 6, 8, 0.65, 9883)
        f_band = extract_permutation_invariant_features(build_workload(w_band))
        self.assertIn(classify_regime(f_band), ("R0_compose_friendly", "R2_mid_band_hybrid"))


if __name__ == "__main__":
    unittest.main()
