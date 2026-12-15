"""Unit & regression tests for GPU-Native OS v10.5 (6D Non-Geometric Syzygy-Free GF(2^8) RS + 122-Bit Auth)."""

import csv
import os
import unittest

from experiments.v105.gf256_6d_nongeom_experiment import (
    PART_A_CSV,
    PART_A_MODES,
    ensure_built,
    make_init_state,
    pure_python_clean_oracle_digest,
    run_once,
)
from experiments.v105.gf256_6d_nongeom_roofline_v105 import OUT_CSV as ROOFLINE_CSV


class TestV105NonGeom6DRS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ensure_built()

    def test_01_part_a_matrix_and_zero_silent_corruption(self):
        self.assertTrue(os.path.exists(PART_A_CSV))
        with open(PART_A_CSV, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(PART_A_MODES) * 9)

        expected_ng_rep = {20: 24, 21: 25, 22: 30, 23: 30, 24: 35}
        for r in rows:
            tid = int(r["tier_id"])
            mid = int(r["mode_id"])
            rep = int(r["faults_repaired"])
            det = int(r["uncorrectable_detected"])
            gf256 = int(r["gf256_solves"])
            ora = int(r["oracle_match"])
            sil = int(r["silent_corruption"])
            meta = int(r["ecc_meta_bytes"])
            ng = int(r["nongeom_6d_used"])

            if tid >= 1:
                self.assertEqual(sil, 0, f"Silent corruption on T{tid} M{mid}")
            if tid == 5:
                self.assertEqual(meta, 6144)
                self.assertEqual(ng, 0)
            elif tid >= 6:
                # Zero extra metadata bytes vs v10.4!
                self.assertEqual(meta, 6144)
                self.assertEqual(ng, 1)

            # Modes 20..24: v10.4 Geometric 6D RS (T5) FAILS due to syzygy; v10.5 Non-Geom (T6..T8) REPAIRS 100%
            if mid in expected_ng_rep:
                if tid == 5:
                    self.assertEqual(rep, 0, f"v10.4 should fail on M{mid}")
                    self.assertGreaterEqual(det, 1)
                elif tid >= 6:
                    self.assertEqual(rep, expected_ng_rep[mid], f"v10.5 T{tid} failed on M{mid}")
                    self.assertEqual(gf256, 1)
                    self.assertEqual(ora, 1)
                    self.assertEqual(det, 0)
            # Mode 25 (6x6 = 36w): universal 6D algebraic ceiling (max rank 35/36 over ANY field) -> strictly rejected
            elif mid == 25 and tid >= 1:
                self.assertEqual(rep, 0)
                self.assertEqual(gf256, 0)
                self.assertGreaterEqual(det, 1)
                self.assertEqual(sil, 0)

    def test_02_random_16_keys_stress_modes_20_to_25(self):
        X = make_init_state(64, 128, seed=0x10509999)
        ora = pure_python_clean_oracle_digest(X, 16, 4)
        expected = {20: 24, 21: 25, 22: 30, 23: 30, 24: 35}
        for idx in range(16):
            k0 = 0x1122334455667788 ^ (idx * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)
            k1 = 0x8877665544332211 ^ (idx * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF)
            for fm, exp_rep in expected.items():
                res = run_once(self.lib, X, 16, 4, 1, 7, fm, n_threads=2, k0=k0, k1=k1)
                self.assertEqual(res.output_digest, ora)
                self.assertEqual(res.faults_repaired, exp_rep)
                self.assertEqual(res.gf256_solves, 1)
                self.assertEqual(res.uncorrectable_detected, 0)
                self.assertEqual(res.nongeom_6d_used, 1)

            r25 = run_once(self.lib, X, 16, 4, 1, 7, 25, n_threads=2, k0=k0, k1=k1)
            self.assertEqual(r25.faults_repaired, 0)
            self.assertEqual(r25.gf256_solves, 0)
            self.assertGreaterEqual(r25.uncorrectable_detected, 1)

    def test_03_non_multiple_of_8_shapes_scalar_simd_oracle_equivalence(self):
        expected = {20: 24, 21: 25, 22: 30, 23: 30, 24: 35}
        for (N, K) in ((37, 45), (19, 23)):
            X = make_init_state(N, K, seed=0x10507777 + N)
            ora = pure_python_clean_oracle_digest(X, 16, 4)
            for fm in (0, 18, 19, 20, 21, 22, 23, 24, 25):
                r_sc = run_once(self.lib, X, 16, 4, 1, 6, fm, n_threads=1)
                r_vx = run_once(self.lib, X, 16, 4, 1, 7, fm, n_threads=2)
                self.assertEqual(r_sc.output_digest, r_vx.output_digest)
                self.assertEqual(r_sc.faults_repaired, r_vx.faults_repaired)
                self.assertEqual(r_sc.uncorrectable_detected, r_vx.uncorrectable_detected)
                self.assertEqual(r_sc.gf256_solves, r_vx.gf256_solves)
                self.assertEqual(r_sc.nongeom_6d_used, 1)
                self.assertEqual(r_vx.nongeom_6d_used, 1)
                if fm == 25:
                    self.assertEqual(r_vx.faults_repaired, 0)
                    self.assertGreaterEqual(r_vx.uncorrectable_detected, 1)
                else:
                    self.assertEqual(r_vx.output_digest, ora)
                    self.assertEqual(r_vx.uncorrectable_detected, 0)
                    if fm in expected:
                        self.assertEqual(r_vx.faults_repaired, expected[fm])

    def test_04_mixed_6d_nongeom_rs_storm_240w_4mb(self):
        X = make_init_state(512, 1024, seed=0x10504000)
        clean_ref = run_once(self.lib, X, 32, 4, 8, 0, 0, n_threads=1).output_digest

        # v10.4 Geometric 6D RS (tier 5) fails all 8/8 bursts (0/240 repaired), 0 silent corruption
        r_v104 = run_once(self.lib, X, 32, 4, 1, 5, 26, n_threads=1)
        self.assertEqual(r_v104.faults_repaired, 0)
        self.assertGreaterEqual(r_v104.uncorrectable_detected, 1)
        self.assertNotEqual(r_v104.output_digest, clean_ref)

        # v10.5 Non-Geometric Adaptive (tier 8) repairs all 240/240 words (1,920 bytes) with 0 silent corruption
        r_v105 = run_once(self.lib, X, 32, 4, 8, 8, 26, n_threads=1)
        self.assertEqual(r_v105.output_digest, clean_ref)
        self.assertEqual(r_v105.faults_repaired, 240)
        self.assertEqual(r_v105.gf256_solves, 8)
        self.assertEqual(r_v105.uncorrectable_detected, 0)
        self.assertEqual(r_v105.nongeom_6d_used, 1)

    def test_05_honest_analytical_roofline_csv(self):
        self.assertTrue(os.path.exists(ROOFLINE_CSV))
        with open(ROOFLINE_CSV, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 10)
        for r in rows:
            self.assertEqual(int(r["is_measured_gpu"]), 0)
            self.assertEqual(int(r["physical_gpu_ready"]), 0)
            if r["scheme"] == "v105_6d_nongeom_rs_adaptive":
                self.assertEqual(int(r["bursts_repaired"]), 8)
                self.assertEqual(int(r["rollbacks"]), 0)
            elif r["scheme"] == "v104_6d_geom_rs_adaptive":
                self.assertEqual(int(r["bursts_repaired"]), 0)
                self.assertEqual(int(r["rollbacks"]), 8)


if __name__ == "__main__":
    unittest.main()
