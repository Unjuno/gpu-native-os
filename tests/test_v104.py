"""Regression & algebraic verification suite for GPU-Native OS v10.4 (6D AES-Inverse RS + GFNI)."""
from __future__ import annotations

import csv
import unittest
from pathlib import Path

import numpy as np

from experiments.v104.gf256_6d_aesinv_experiment import (
    EQ_CSV,
    compile_libs,
    pure_python_oracle_digest,
    run_c,
)
from experiments.v104.gf256_6d_aesinv_roofline_v104 import OUT_CSV as ROOFLINE_CSV


class TestV104SixAxisAESInvRS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_native, cls.lib_swar, cls.lib_scalar = compile_libs()
        rng = np.random.default_rng(20261215)
        cls.X = rng.integers(0, 1 << 64, size=(64, 128), dtype=np.uint64)
        cls.oracle = pure_python_oracle_digest(cls.X, epochs=24, dirty_per_epoch=2)

    def test_01_clean_and_legacy_modes_match_oracle(self) -> None:
        for fm in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 14, 15, 16):
            r = run_c(self.lib_native, self.X, 24, 2, 1, 11, fm, n_threads=1)
            self.assertEqual(r.output_digest, self.oracle, f"Mode {fm} mismatch")
            self.assertEqual(r.uncorrectable_detected, 0, f"Mode {fm} unexpected detect")
            self.assertEqual(r.gf256_6d_used, 1)
            self.assertEqual(r.aesinv_weights_used, 1)

    def test_02_6d_geom_ablation_vs_6d_aesinv_breakthrough(self) -> None:
        for fm, exp_rep in ((17, 20), (18, 24)):
            r_v103 = run_c(self.lib_native, self.X, 24, 2, 1, 6, fm, n_threads=1)
            r_geom = run_c(self.lib_native, self.X, 24, 2, 1, 9, fm, n_threads=1)
            r_aes = run_c(self.lib_native, self.X, 24, 2, 1, 11, fm, n_threads=1)
            self.assertEqual(r_v103.faults_repaired, 0)
            self.assertGreater(r_v103.uncorrectable_detected, 0)
            self.assertEqual(r_geom.faults_repaired, exp_rep)
            self.assertEqual(r_geom.output_digest, self.oracle)
            self.assertEqual(r_aes.faults_repaired, exp_rep)
            self.assertEqual(r_aes.output_digest, self.oracle)

        for fm, exp_rep in ((19, 24), (20, 25), (21, 30)):
            r_geom = run_c(self.lib_native, self.X, 24, 2, 1, 9, fm, n_threads=1)
            r_aes = run_c(self.lib_native, self.X, 24, 2, 1, 11, fm, n_threads=1)
            self.assertEqual(r_geom.faults_repaired, 0, f"6D-Geom unexpectedly repaired M{fm}")
            self.assertGreater(r_geom.uncorrectable_detected, 0)
            self.assertEqual(r_aes.faults_repaired, exp_rep, f"6D-AESInv failed M{fm}")
            self.assertEqual(r_aes.uncorrectable_detected, 0)
            self.assertEqual(r_aes.gf256_solves, 1)
            self.assertEqual(r_aes.output_digest, self.oracle)

    def test_03_strict_rejection_mode22_6x6_and_adversarial_modes(self) -> None:
        for fm in (10, 11, 12, 22):
            for tier in (9, 10, 11, 12, 13):
                sc = 8 if tier == 13 else 1
                r = run_c(self.lib_native, self.X, 24, 2, sc, tier, fm, n_threads=2)
                self.assertEqual(r.faults_repaired, 0, f"Should reject M{fm} T{tier}")
                self.assertGreater(r.uncorrectable_detected, 0, f"Silent corruption M{fm} T{tier}")

    def test_04_mixed_6d_aesinv_storm_157w_and_adaptive(self) -> None:
        r_v103 = run_c(self.lib_native, self.X, 24, 2, 1, 6, 23, n_threads=1)
        r_geom = run_c(self.lib_native, self.X, 24, 2, 1, 9, 23, n_threads=1)
        r_s1 = run_c(self.lib_native, self.X, 24, 2, 1, 11, 23, n_threads=1)
        r_ad = run_c(self.lib_native, self.X, 24, 2, 8, 13, 23, n_threads=2)
        self.assertLess(r_v103.faults_repaired, 157)
        self.assertLess(r_geom.faults_repaired, 157)
        for r in (r_s1, r_ad):
            self.assertEqual(r.faults_repaired, 157)
            self.assertEqual(r.uncorrectable_detected, 0)
            self.assertEqual(r.gf256_solves, 7)
            self.assertEqual(r.output_digest, self.oracle)

    def test_05_cross_isa_bit_exact_and_nonaligned_tail_shape(self) -> None:
        for fm in (0, 10, 15, 17, 19, 20, 21, 22, 23):
            r_g = run_c(self.lib_native, self.X, 24, 2, 1, 11, fm, n_threads=1)
            r_w = run_c(self.lib_swar, self.X, 24, 2, 1, 11, fm, n_threads=1)
            r_s = run_c(self.lib_scalar, self.X, 24, 2, 1, 11, fm, n_threads=1)
            r_t10 = run_c(self.lib_native, self.X, 24, 2, 1, 10, fm, n_threads=1)
            self.assertEqual(r_g.output_digest, r_w.output_digest)
            self.assertEqual(r_g.output_digest, r_s.output_digest)
            self.assertEqual(r_g.output_digest, r_t10.output_digest)

        rng = np.random.default_rng(777)
        X_tail = rng.integers(0, 1 << 64, size=(37, 53), dtype=np.uint64)
        ora_tail = pure_python_oracle_digest(X_tail, epochs=16, dirty_per_epoch=2)
        for fm, exp_rep in ((0, 0), (19, 24), (20, 25), (21, 30)):
            r = run_c(self.lib_native, X_tail, 16, 2, 1, 12, fm, n_threads=2)
            self.assertEqual(r.faults_repaired, exp_rep)
            self.assertEqual(r.output_digest, ora_tail)
        r_m22 = run_c(self.lib_native, X_tail, 16, 2, 1, 12, 22, n_threads=2)
        self.assertEqual(r_m22.faults_repaired, 0)
        self.assertGreater(r_m22.uncorrectable_detected, 0)

    def test_06_artifacts_integrity_and_gpu_disclaimer(self) -> None:
        self.assertTrue(EQ_CSV.exists())
        self.assertTrue(ROOFLINE_CSV.exists())
        with EQ_CSV.open() as f:
            eq_rows = list(csv.DictReader(f))
        self.assertEqual(len(eq_rows), 192)
        for row in eq_rows:
            self.assertEqual(int(row["silent_corruption"]), 0)
        with ROOFLINE_CSV.open() as f:
            rf_rows = list(csv.DictReader(f))
        self.assertEqual(len(rf_rows), 10)
        for row in rf_rows:
            self.assertEqual(int(row["is_measured_gpu"]), 0)
            self.assertEqual(int(row["physical_gpu_ready"]), 0)


if __name__ == "__main__":
    unittest.main()
