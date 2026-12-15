"""
Regression & verification tests for GPU-Native OS v10.3:
  5th-Axis GF(2^8) Reed-Solomon Row-Q Parity (AVX-512 GFNI)
  + Register-Carry Skewed 8x8 Tile Diagonal/Anti-Diagonal Accumulator
  + Bounded 8-Byte-Parallel GF(2^8) Gauss-Jordan Solver
  + 122-Bit Dual-F_{2^61-1}^2 Atomic Commit-or-Rollback Gate.
"""
from __future__ import annotations

import csv
import unittest
from pathlib import Path

import numpy as np

from experiments.v103.gf256_rs_experiment import (
    PART_A_FAULT_MODES,
    TIERS,
    load_v103_lib,
    make_init_state,
    python_v103_oracle,
    run_tier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V103_DIR = REPO_ROOT / "experiments" / "v103"


class TestV103GF256RSCarry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v103_lib()

    def test_01_part_a_162_rows_equivalence_and_zero_silent_on_122bit_tiers(self) -> None:
        """All 18 modes x 9 tiers match expected repair/reject/silent semantics against Python oracle."""
        N, K_live, epochs, dirty, scrub_iv = 64, 128, 16, 8, 4
        X_init = make_init_state(N, K_live, seed=10301)
        oracle = python_v103_oracle(X_init, N, K_live, epochs, dirty)

        for tier_id, tier_name, n_threads in TIERS:
            for fm_id, fm_name in PART_A_FAULT_MODES:
                res = run_tier(
                    self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, tier_id, fm_id, n_threads=n_threads
                )
                matched = int(res.output_digest) == oracle
                silent = (not matched) and (int(res.uncorrectable_detected) == 0)

                if tier_id >= 1:
                    self.assertFalse(silent, f"Silent corruption on tier={tier_name}, mode={fm_name}")
                    self.assertEqual(int(res.auth_bits), 122)

                if fm_id == 0:
                    self.assertTrue(matched, f"Clean mismatch on tier={tier_name}")
                    self.assertEqual(int(res.faults_repaired), 0)
                    self.assertEqual(int(res.uncorrectable_detected), 0)

                if tier_id >= 5:
                    # v10.3 tiers must break v10.2's 4D octagon (mode 15) AND solve 5D 15-word burst (mode 16)
                    if fm_id == 15:
                        self.assertTrue(matched, f"Mode 15 octagon failed on {tier_name}")
                        self.assertEqual(int(res.faults_repaired), 8)
                        self.assertEqual(int(res.rs_deg2_peels), 1)
                        self.assertEqual(int(res.uncorrectable_detected), 0)
                    elif fm_id == 16:
                        self.assertTrue(matched, f"Mode 16 15-word 5D burst failed on {tier_name}")
                        self.assertEqual(int(res.faults_repaired), 15)
                        self.assertEqual(int(res.gf256_solves), 1)
                        self.assertEqual(int(res.uncorrectable_detected), 0)
                    elif fm_id == 17:
                        # Strict rejection on rank-deficient 21-word 5D kernel (rank_GF256 = 19 < 21)
                        self.assertFalse(matched)
                        self.assertEqual(int(res.faults_repaired), 0)
                        self.assertGreaterEqual(int(res.uncorrectable_detected), 1)
                    elif fm_id in (10, 11, 12):
                        self.assertFalse(matched)
                        self.assertGreaterEqual(int(res.uncorrectable_detected), 1)
                    elif fm_id <= 14:
                        self.assertTrue(matched, f"Mode {fm_name} failed on {tier_name}")

                if tier_id == 4:
                    # v10.2 baseline must reject modes 15, 16, 17 with 0 silent corruption
                    if fm_id in (15, 16, 17):
                        self.assertFalse(matched)
                        self.assertEqual(int(res.faults_repaired), 0)
                        self.assertGreaterEqual(int(res.uncorrectable_detected), 1)

    def test_02_randomized_keys_across_5d_boundaries(self) -> None:
        """16 random 128-bit secret keys across Modes 15, 16, and 17: 0 mismatches, 0 silent."""
        N, K_live, epochs, dirty, scrub_iv = 64, 128, 16, 8, 4
        X_init = make_init_state(N, K_live, seed=10377)
        oracle = python_v103_oracle(X_init, N, K_live, epochs, dirty)
        rng = np.random.default_rng(10388)

        for _ in range(16):
            k0 = int(rng.integers(1, 1 << 64, dtype=np.uint64))
            k1 = int(rng.integers(1, 1 << 64, dtype=np.uint64))

            r15 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 6, 15, 1, k0, k1)
            self.assertEqual(int(r15.output_digest), oracle)
            self.assertEqual(int(r15.faults_repaired), 8)
            self.assertEqual(int(r15.rs_deg2_peels), 1)

            r16 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 6, 16, 1, k0, k1)
            self.assertEqual(int(r16.output_digest), oracle)
            self.assertEqual(int(r16.faults_repaired), 15)
            self.assertEqual(int(r16.gf256_solves), 1)

            r17 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 6, 17, 1, k0, k1)
            self.assertNotEqual(int(r17.output_digest), oracle)
            self.assertEqual(int(r17.faults_repaired), 0)
            self.assertGreaterEqual(int(r17.uncorrectable_detected), 1)

    def test_03_non_multiple_of_8_shapes_scalar_vs_carry_skew(self) -> None:
        """Non-multiple-of-8 shapes (67x131 and 73x139) produce bit-exact digests across scalar and SIMD carry-skew."""
        for seed, N, K_live in [(10311, 67, 131), (10312, 73, 139)]:
            X_init = make_init_state(N, K_live, seed=seed)
            oracle = python_v103_oracle(X_init, N, K_live, 12, 7)
            for fm in (0, 13, 14, 15, 16, 17):
                r_sc = run_tier(self.lib, X_init, N, K_live, 12, 7, 4, 5, fm, n_threads=1)
                r_av = run_tier(self.lib, X_init, N, K_live, 12, 7, 4, 6, fm, n_threads=1)
                self.assertEqual(int(r_sc.output_digest), int(r_av.output_digest))
                self.assertEqual(int(r_sc.faults_repaired), int(r_av.faults_repaired))
                if fm != 17:
                    self.assertEqual(int(r_av.output_digest), oracle)
                else:
                    self.assertGreaterEqual(int(r_av.uncorrectable_detected), 1)

    def test_04_mixed_5d_storm_92_words_and_adaptive_scrub_reduction(self) -> None:
        """Fault mode 18 (92 words across 8 consecutive epochs) is repaired 92/92 by v10.3 Adaptive_S8_S1."""
        N, K_live, epochs, dirty = 128, 256, 32, 8
        X_init = make_init_state(N, K_live, seed=10355)
        oracle = python_v103_oracle(X_init, N, K_live, epochs, dirty)

        r_v102 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 4, 18, n_threads=1)
        self.assertEqual(int(r_v102.faults_repaired), 0)
        self.assertGreater(int(r_v102.uncorrectable_detected), 0)

        r_s1 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 6, 18, n_threads=1)
        self.assertEqual(int(r_s1.output_digest), oracle)
        self.assertEqual(int(r_s1.faults_repaired), 92)
        self.assertEqual(int(r_s1.rs_deg2_peels), 4)
        self.assertEqual(int(r_s1.gf256_solves), 4)
        self.assertEqual(int(r_s1.uncorrectable_detected), 0)

        r_ad = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 8, 18, n_threads=2)
        self.assertEqual(int(r_ad.output_digest), oracle)
        self.assertEqual(int(r_ad.faults_repaired), 92)
        self.assertEqual(int(r_ad.rs_deg2_peels), 4)
        self.assertEqual(int(r_ad.gf256_solves), 4)
        self.assertEqual(int(r_ad.uncorrectable_detected), 0)
        self.assertLess(int(r_ad.scrub_count), int(r_s1.scrub_count))

    def test_05_csv_artifacts_integrity_and_gpu_disclosure(self) -> None:
        """All 3 v10.3 CSV artifacts exist with expected row counts and explicit is_measured_gpu=0 disclosure."""
        eq_csv = V103_DIR / "gf256-rs-equivalence-v103.csv"
        cr_csv = V103_DIR / "gf256-carry-crossover-v103.csv"
        rf_csv = V103_DIR / "gf256-rs-roofline-v103.csv"
        for p in (eq_csv, cr_csv, rf_csv):
            self.assertTrue(p.exists(), f"Missing artifact: {p}")

        with eq_csv.open(encoding="utf-8") as f:
            eq_rows = list(csv.DictReader(f))
        self.assertEqual(len(eq_rows), 162)
        for r in eq_rows:
            if r["tier"] != "T2p_rowmajor_unkeyed":
                self.assertEqual(int(r["silent_corruption"]), 0)

        with cr_csv.open(encoding="utf-8") as f:
            cr_rows = list(csv.DictReader(f))
        self.assertEqual(len(cr_rows), 32)
        for r in cr_rows:
            self.assertEqual(int(r["silent_corruption"]), 0)

        with rf_csv.open(encoding="utf-8") as f:
            rf_rows = list(csv.DictReader(f))
        self.assertEqual(len(rf_rows), 72)
        for r in rf_rows:
            self.assertEqual(int(r["is_measured_gpu"]), 0)
            self.assertEqual(r["physical_gpu_ready"], "false")


if __name__ == "__main__":
    unittest.main()
