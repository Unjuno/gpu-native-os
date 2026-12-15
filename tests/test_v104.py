"""Unit & regression tests for GPU-Native OS v10.4 (6D Bipartite GF(2^8) RS + Sliding-Tile + 122-Bit Auth)."""

import csv
import os
import unittest

from experiments.v104.gf256_6d_experiment import (
    PART_A_CSV,
    PART_A_MODES,
    ensure_built,
    make_init_state,
    pure_python_clean_oracle_digest,
    run_once,
)
from experiments.v104.gf256_6d_roofline_v104 import OUT_CSV as ROOFLINE_CSV


class TestV104Bipartite6DRS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ensure_built()

    def test_01_part_a_matrix_and_zero_silent_corruption(self):
        self.assertTrue(os.path.exists(PART_A_CSV))
        with open(PART_A_CSV, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(PART_A_MODES) * 9)

        for r in rows:
            tid = int(r["tier_id"])
            mid = int(r["mode_id"])
            rep = int(r["faults_repaired"])
            det = int(r["uncorrectable_detected"])
            gf256 = int(r["gf256_solves"])
            ora = int(r["oracle_match"])
            sil = int(r["silent_corruption"])
            meta = int(r["ecc_meta_bytes"])

            if tid >= 1:
                self.assertEqual(sil, 0, f"Silent corruption on T{tid} M{mid}")
            if tid == 4:
                self.assertEqual(meta, 4608)
            elif tid == 5:
                self.assertEqual(meta, 5632)
            elif tid >= 6:
                self.assertEqual(meta, 6144)

            # Mode 18 (5x4 20w) and Mode 19 (6x4 24w): v10.3 (T5) FAILS, v10.4 (T6..T8) REPAIRS 100%
            if mid == 18:
                if tid == 5:
                    self.assertEqual(rep, 0)
                    self.assertGreaterEqual(det, 1)
                elif tid >= 6:
                    self.assertEqual(rep, 20)
                    self.assertEqual(gf256, 1)
                    self.assertEqual(ora, 1)
                    self.assertEqual(det, 0)
            elif mid == 19:
                if tid == 5:
                    self.assertEqual(rep, 0)
                    self.assertGreaterEqual(det, 1)
                elif tid >= 6:
                    self.assertEqual(rep, 24)
                    self.assertEqual(gf256, 1)
                    self.assertEqual(ora, 1)
                    self.assertEqual(det, 0)
            # Mode 20 (5x5 minus 1 corner = 24w, rank 23/24): strictly rejected with 0 silent corruption
            elif mid == 20 and tid >= 1:
                self.assertEqual(rep, 0)
                self.assertEqual(gf256, 0)
                self.assertGreaterEqual(det, 1)
                self.assertEqual(sil, 0)

    def test_02_random_16_keys_stress_modes_18_19_20(self):
        X = make_init_state(64, 128, seed=0x10409999)
        ora = pure_python_clean_oracle_digest(X, 16, 4)
        for idx in range(16):
            k0 = 0x1122334455667788 ^ (idx * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF)
            k1 = 0x8877665544332211 ^ (idx * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF)
            r18 = run_once(self.lib, X, 16, 4, 1, 7, 18, n_threads=2, k0=k0, k1=k1)
            self.assertEqual(r18.output_digest, ora)
            self.assertEqual(r18.faults_repaired, 20)
            self.assertEqual(r18.gf256_solves, 1)
            self.assertEqual(r18.uncorrectable_detected, 0)

            r19 = run_once(self.lib, X, 16, 4, 1, 7, 19, n_threads=2, k0=k0, k1=k1)
            self.assertEqual(r19.output_digest, ora)
            self.assertEqual(r19.faults_repaired, 24)
            self.assertEqual(r19.gf256_solves, 1)
            self.assertEqual(r19.uncorrectable_detected, 0)

            r20 = run_once(self.lib, X, 16, 4, 1, 7, 20, n_threads=2, k0=k0, k1=k1)
            self.assertEqual(r20.faults_repaired, 0)
            self.assertEqual(r20.gf256_solves, 0)
            self.assertGreaterEqual(r20.uncorrectable_detected, 1)

    def test_03_non_multiple_of_8_shapes_scalar_simd_oracle_equivalence(self):
        for (N, K) in ((37, 45), (19, 23)):
            X = make_init_state(N, K, seed=0x10407777 + N)
            ora = pure_python_clean_oracle_digest(X, 16, 4)
            for fm in (0, 15, 16, 17, 18, 19, 20):
                r_sc = run_once(self.lib, X, 16, 4, 1, 6, fm, n_threads=1)
                r_vx = run_once(self.lib, X, 16, 4, 1, 7, fm, n_threads=2)
                self.assertEqual(r_sc.output_digest, r_vx.output_digest)
                self.assertEqual(r_sc.faults_repaired, r_vx.faults_repaired)
                self.assertEqual(r_sc.uncorrectable_detected, r_vx.uncorrectable_detected)
                self.assertEqual(r_sc.gf256_solves, r_vx.gf256_solves)
                if fm == 20:
                    if N == 37:
                        # hr0=9 (rows 9..13, single 8-row block): geometric syzygy -> rank 23/24 -> strict rejection
                        self.assertEqual(r_vx.faults_repaired, 0)
                        self.assertGreaterEqual(r_vx.uncorrectable_detected, 1)
                    else:
                        # hr0=4 (rows 4..8, crosses rb=0->1): broken syzygy -> rank 24/24 -> exact repair!
                        self.assertEqual(r_vx.faults_repaired, 24)
                        self.assertEqual(r_vx.output_digest, ora)
                        self.assertEqual(r_vx.uncorrectable_detected, 0)
                else:
                    self.assertEqual(r_vx.output_digest, ora)

    def test_04_4mb_mixed_6d_bipartite_storm_136w(self):
        X = make_init_state(512, 1024, seed=0x1040B200)
        clean_ref = run_once(self.lib, X, 64, 4, 8, 0, 0, n_threads=1).output_digest

        # v10.3 (T5) fails on 5x4 and 6x4 bursts (only repairs 24/136)
        r_v103 = run_once(self.lib, X, 64, 4, 1, 5, 21, n_threads=1)
        self.assertLess(r_v103.faults_repaired, 136)
        self.assertGreaterEqual(r_v103.uncorrectable_detected, 1)

        # v10.4 (T8 adaptive) repairs all 136/136 words with 0 errors and oracle match
        r_v104 = run_once(self.lib, X, 64, 4, 8, 8, 21, n_threads=2)
        self.assertEqual(r_v104.output_digest, clean_ref)
        self.assertEqual(r_v104.faults_repaired, 136)
        self.assertEqual(r_v104.gf256_solves, 8)
        self.assertEqual(r_v104.uncorrectable_detected, 0)
        self.assertEqual(r_v104.rs_6d_rrow_used, 1)

    def test_05_roofline_csv_grounded_and_honest(self):
        self.assertTrue(os.path.exists(ROOFLINE_CSV))
        with open(ROOFLINE_CSV, newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 84)
        for r in rows:
            self.assertEqual(int(r["is_measured_gpu"]), 0)
            self.assertEqual(int(r["physical_gpu_ready"]), 0)


if __name__ == "__main__":
    unittest.main()
