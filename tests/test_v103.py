"""Unit & adversarial regression suite for GPU-Native OS v10.3 (5D GF(2^8) + GFNI + STLF-Free valignq)."""
from __future__ import annotations

import unittest
from pathlib import Path

from experiments.v103.gf256_gfni_experiment import (
    load_v103_lib,
    make_initial_state,
    python_clean_oracle_digest,
    run_part_a_equivalence,
    run_single,
)


class TestV103GF256GFNISTLF(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v103_lib()

    def test_part_a_180_row_matrix_octagon_4x4_and_4x5_boundary(self) -> None:
        rows = run_part_a_equivalence(self.lib, out_csv=None)
        self.assertEqual(len(rows), 180)

        by_key = {(r["fault_mode_id"], r["tier_id"]): r for r in rows}

        # Clean run: all 10 tiers must match independent Python scalar oracle
        for tid in range(10):
            r = by_key[(0, tid)]
            self.assertEqual(r["oracle_match"], 1, f"tier {tid} failed clean oracle")
            self.assertEqual(r["silent_corruption"], 0)

        # Mode 15 (8-word 4D octagon): v10.2 FAILS, v10.3 REPAIRED 8/8 via Step 5B GF(2^8)
        self.assertEqual(by_key[(15, 4)]["faults_repaired"], 0)
        self.assertEqual(by_key[(15, 4)]["oracle_match"], 0)
        self.assertGreaterEqual(by_key[(15, 4)]["uncorrectable_detected"], 1)
        for tid in (6, 7, 8, 9):
            r = by_key[(15, tid)]
            self.assertEqual(r["faults_repaired"], 8, f"tier {tid} failed 8-word octagon")
            self.assertEqual(r["gf256_solves"], 1)
            self.assertEqual(r["oracle_match"], 1)
            self.assertEqual(r["silent_corruption"], 0)

        # Mode 16 (16-word 4x4 full dense square): v10.2 FAILS, v10.3 REPAIRED 16/16 via Step 5B GF(2^8)
        self.assertEqual(by_key[(16, 4)]["faults_repaired"], 0)
        self.assertEqual(by_key[(16, 4)]["oracle_match"], 0)
        for tid in (6, 7, 8, 9):
            r = by_key[(16, tid)]
            self.assertEqual(r["faults_repaired"], 16, f"tier {tid} failed 16-word 4x4 dense square")
            self.assertEqual(r["gf256_solves"], 1)
            self.assertEqual(r["oracle_match"], 1)
            self.assertEqual(r["silent_corruption"], 0)

        # Mode 17 (20-word 4x5 rank-deficient kernel) & Adversarial Modes 10, 11, 12: 0 silent corruption
        for fm_id in (10, 11, 12, 17):
            for tid in range(1, 10):
                r = by_key[(fm_id, tid)]
                self.assertEqual(r["silent_corruption"], 0, f"silent corruption on fm={fm_id}, tier={tid}")
                self.assertGreaterEqual(r["uncorrectable_detected"], 1)
                if fm_id == 17:
                    self.assertEqual(r["faults_repaired"], 0)
                    self.assertEqual(r["gf256_solves"], 0)

    def test_16_random_keys_octagon_4x4_repair_and_4x5_rejection(self) -> None:
        x_init = make_initial_state(64, 128, seed=10399)
        oracle = python_clean_oracle_digest(x_init, epochs=16, dirty_per_epoch=8)
        for k_idx in range(16):
            k0 = (0x123456789ABCDEF1 + k_idx * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            k1 = (0xFEDCBA9876543211 ^ (k_idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
            # Mode 15: 8-word octagon
            r15 = run_single(self.lib, x_init, 16, 8, 4, tier=7, fault_mode=15, n_threads=1, secret_k0=k0, secret_k1=k1)
            self.assertEqual(r15.faults_repaired, 8)
            self.assertEqual(r15.gf256_solves, 1)
            self.assertEqual(r15.output_digest, oracle)
            # Mode 16: 16-word 4x4 full dense square
            r16 = run_single(self.lib, x_init, 16, 8, 4, tier=7, fault_mode=16, n_threads=1, secret_k0=k0, secret_k1=k1)
            self.assertEqual(r16.faults_repaired, 16)
            self.assertEqual(r16.gf256_solves, 1)
            self.assertEqual(r16.output_digest, oracle)
            # Mode 17: 20-word 4x5 rank-deficient kernel
            r17 = run_single(self.lib, x_init, 16, 8, 4, tier=7, fault_mode=17, n_threads=1, secret_k0=k0, secret_k1=k1)
            self.assertEqual(r17.faults_repaired, 0)
            self.assertEqual(r17.gf256_solves, 0)
            self.assertGreaterEqual(r17.uncorrectable_detected, 1)

    def test_non_multiple_of_8_shapes_scalar_vs_gfni_stlf_equivalence(self) -> None:
        for n, k_live, dirty, scrub_iv, seed in [(13, 19, 2, 1, 10313), (29, 37, 5, 4, 10329)]:
            x_init = make_initial_state(n, k_live, seed=seed)
            oracle = python_clean_oracle_digest(x_init, epochs=12, dirty_per_epoch=dirty)
            for fm_id, exp_rep in [(0, 0), (15, 8), (16, 16)]:
                r_sc = run_single(self.lib, x_init, 12, dirty, scrub_iv, tier=6, fault_mode=fm_id, n_threads=1)
                r_simd = run_single(self.lib, x_init, 12, dirty, scrub_iv, tier=7, fault_mode=fm_id, n_threads=1)
                r_omp = run_single(self.lib, x_init, 12, dirty, scrub_iv, tier=8, fault_mode=fm_id, n_threads=2)
                self.assertEqual(r_sc.output_digest, oracle)
                self.assertEqual(r_simd.output_digest, oracle)
                self.assertEqual(r_omp.output_digest, oracle)
                self.assertEqual(r_sc.faults_repaired, exp_rep)
                self.assertEqual(r_simd.faults_repaired, exp_rep)
                self.assertEqual(r_omp.faults_repaired, exp_rep)

    def test_4mb_mixed_5d_dense_burst_storm_80_of_80_recovery(self) -> None:
        x_init = make_initial_state(512, 1024, seed=10302)
        oracle = python_clean_oracle_digest(x_init, epochs=32, dirty_per_epoch=16)

        # v10.2 s1 fails on octagons and 4x4 dense squares
        r_v102 = run_single(self.lib, x_init, 32, 16, 1, tier=5, fault_mode=18, n_threads=2)
        self.assertNotEqual(r_v102.output_digest, oracle)
        self.assertGreaterEqual(r_v102.uncorrectable_detected, 1)

        # v10.3 adaptive_S8_S1 repairs all 80/80 corrupted words across 8 epochs
        r_v103 = run_single(self.lib, x_init, 32, 16, 8, tier=9, fault_mode=18, n_threads=2)
        self.assertEqual(r_v103.faults_repaired, 80)
        self.assertEqual(r_v103.gf2_solves, 2)
        self.assertEqual(r_v103.gf256_solves, 4)
        self.assertEqual(r_v103.uncorrectable_detected, 0)
        self.assertEqual(r_v103.output_digest, oracle)
        self.assertEqual(r_v103.stlf_free_used, 1)


if __name__ == "__main__":
    unittest.main()
