"""Comprehensive unit & equivalence test suite for GPU-Native OS v10.3:
GNO-V103-AOSOA-GF256-RS-SLIDING-TILE-AUTO-OMP-122BIT.
"""

import os
import tempfile
import unittest
import numpy as np

from experiments.v103.gf256_rs_experiment import (
    ensure_built,
    make_init_state,
    pure_python_clean_oracle_digest,
    run_once,
    PART_A_MODES,
)


class TestV103GF256RSSlidingTile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ensure_built()

    def test_part_a_171_row_matrix_octagon_4x4_4x5_repairs_and_5x4_rejection(self):
        N, K_live, epochs, dirty, iv = 64, 128, 16, 4, 8
        X = make_init_state(N, K_live, seed=0x1030A001)
        oracle = pure_python_clean_oracle_digest(X, epochs, dirty)

        for mode_id, mode_name, expected_faults, is_adv in PART_A_MODES:
            for tier_id in range(9):
                r = run_once(self.lib, X, epochs, dirty, iv, tier_id, mode_id, n_threads=2)
                ora = (r.output_digest == oracle)
                if tier_id >= 1:
                    self.assertEqual(r.auth_bits, 122)
                    # Zero silent corruption invariant across ALL 122-bit tiers and ALL modes
                    if not ora:
                        self.assertGreaterEqual(
                            r.uncorrectable_detected, 1,
                            f"SILENT CORRUPTION on mode {mode_id} ({mode_name}), tier {tier_id}"
                        )
                if mode_id == 0:
                    self.assertTrue(ora, f"Clean mismatch on tier {tier_id}")
                elif mode_id == 15:  # 8-word 4D octagonal kernel
                    if tier_id <= 4:
                        self.assertFalse(ora)
                        self.assertEqual(r.faults_repaired, 0)
                    else:
                        self.assertTrue(ora, f"v10.3 tier {tier_id} failed mode 15 octagon")
                        self.assertEqual(r.faults_repaired, 8)
                        self.assertEqual(r.gf256_solves, 1)
                elif mode_id == 16:  # 16-word 4x4 full dense
                    if tier_id <= 4:
                        self.assertFalse(ora)
                        self.assertEqual(r.faults_repaired, 0)
                    else:
                        self.assertTrue(ora, f"v10.3 tier {tier_id} failed mode 16 4x4 dense")
                        self.assertEqual(r.faults_repaired, 16)
                        self.assertEqual(r.gf256_solves, 1)
                elif mode_id == 17:  # 20-word 4x5 full dense
                    if tier_id <= 4:
                        self.assertFalse(ora)
                        self.assertEqual(r.faults_repaired, 0)
                    else:
                        self.assertTrue(ora, f"v10.3 tier {tier_id} failed mode 17 4x5 dense")
                        self.assertEqual(r.faults_repaired, 20)
                        self.assertEqual(r.gf256_solves, 1)
                elif mode_id == 18:  # 20-word 5x4 rank-deficient (rank 19 < 20)
                    if tier_id >= 1:
                        self.assertFalse(ora)
                        self.assertEqual(r.faults_repaired, 0)
                        self.assertEqual(r.gf256_solves, 0)
                        self.assertGreaterEqual(r.uncorrectable_detected, 1)
                elif is_adv and tier_id >= 1:
                    self.assertFalse(ora)
                    self.assertGreaterEqual(r.uncorrectable_detected, 1)

    def test_16_random_keys_octagon_4x4_4x5_and_5x4_strict_rejection(self):
        N, K_live, epochs, dirty, iv = 64, 128, 12, 4, 6
        X = make_init_state(N, K_live, seed=0x9988776655443322)
        oracle = pure_python_clean_oracle_digest(X, epochs, dirty)
        rng = np.random.default_rng(20261215)

        for _ in range(16):
            k0 = int(rng.integers(1, (1 << 64) - 1, dtype=np.uint64))
            k1 = int(rng.integers(1, (1 << 64) - 1, dtype=np.uint64))
            for mid, exp_rep in ((15, 8), (16, 16), (17, 20)):
                r = run_once(self.lib, X, epochs, dirty, iv, 6, mid, n_threads=1, k0=k0, k1=k1)
                self.assertEqual(r.output_digest, oracle)
                self.assertEqual(r.faults_repaired, exp_rep)
                self.assertEqual(r.gf256_solves, 1)
                self.assertEqual(r.uncorrectable_detected, 0)
            # Strict rejection of rank-deficient 5x4 (mode 18)
            r18 = run_once(self.lib, X, epochs, dirty, iv, 6, 18, n_threads=1, k0=k0, k1=k1)
            self.assertNotEqual(r18.output_digest, oracle)
            self.assertEqual(r18.faults_repaired, 0)
            self.assertEqual(r18.gf256_solves, 0)
            self.assertGreaterEqual(r18.uncorrectable_detected, 1)

    def test_non_multiple_of_8_shapes_bit_exact_across_gfni_nogfni_scalar_and_omp(self):
        # Test non-8-multiple N=37, K_live=45 (triggers partial row-block, partial col-tile,
        # sliding-window wrap-around flush, and tail folding) across 3 compiled backends!
        N, K_live, epochs, dirty, iv = 37, 45, 12, 3, 4
        X = make_init_state(N, K_live, seed=0x37453745)
        oracle = pure_python_clean_oracle_digest(X, epochs, dirty)

        with tempfile.TemporaryDirectory() as td:
            lib_nogfni = ensure_built(os.path.join(td, "lib_nogfni.so"), extra_flags=["-mno-gfni"])
            lib_scalar = ensure_built(os.path.join(td, "lib_scalar.so"),
                                      extra_flags=["-mno-avx512ifma", "-mno-avx512f", "-mno-gfni"])

            for mid, exp_rep in ((0, 0), (15, 8), (16, 16), (17, 20)):
                r_native = run_once(self.lib, X, epochs, dirty, iv, 6, mid, n_threads=1)
                r_nogfni = run_once(lib_nogfni, X, epochs, dirty, iv, 6, mid, n_threads=1)
                r_scalar = run_once(lib_scalar, X, epochs, dirty, iv, 5, mid, n_threads=1)
                r_omp    = run_once(self.lib, X, epochs, dirty, iv, 7, mid, n_threads=2)

                for name, r in (("native", r_native), ("nogfni", r_nogfni),
                                ("scalar", r_scalar), ("omp", r_omp)):
                    self.assertEqual(r.output_digest, oracle, f"{name} mismatch on mode {mid}")
                    self.assertEqual(r.faults_repaired, exp_rep, f"{name} rep mismatch on mode {mid}")
                    self.assertEqual(r.uncorrectable_detected, 0, f"{name} det mismatch on mode {mid}")

    def test_mixed_5d_rs_cycle_storm_96_of_96_adaptive_recovery(self):
        N, K_live, epochs, dirty = 128, 128, 24, 4
        X = make_init_state(N, K_live, seed=0x5D965D96)
        clean_ref = run_once(self.lib, X, epochs, dirty, 8, 0, 0, n_threads=1).output_digest

        # v10.2 fails on 96-word mixed octagon + 4x4 dense storm
        r_v102 = run_once(self.lib, X, epochs, dirty, 1, 4, 19, n_threads=1)
        self.assertEqual(r_v102.faults_repaired, 0)
        self.assertNotEqual(r_v102.output_digest, clean_ref)
        self.assertGreaterEqual(r_v102.uncorrectable_detected, 1)

        # v10.3 s1 and adaptive_S8_S1 both repair 96/96 words (8/8 events)
        r_s1 = run_once(self.lib, X, epochs, dirty, 1, 6, 19, n_threads=1)
        r_ad = run_once(self.lib, X, epochs, dirty, 8, 8, 19, n_threads=2)
        for r in (r_s1, r_ad):
            self.assertEqual(r.output_digest, clean_ref)
            self.assertEqual(r.faults_repaired, 96)
            self.assertEqual(r.burst_events_repaired, 8)
            self.assertEqual(r.gf256_solves, 8)
            self.assertEqual(r.uncorrectable_detected, 0)
        self.assertLess(r_ad.scrub_count, r_s1.scrub_count)

    def test_sliding_tile_and_gfni_flags_and_metadata_footprint(self):
        N, K_live = 64, 128
        X = make_init_state(N, K_live, seed=0xF1A6F1A6)
        r4 = run_once(self.lib, X, 8, 2, 4, 4, 0, n_threads=1)
        r6 = run_once(self.lib, X, 8, 2, 4, 6, 0, n_threads=1)
        # v10.3 adds exactly +K_live * 8 B (+1024 B at 64x128) over v10.2
        self.assertEqual(r6.ecc_meta_bytes - r4.ecc_meta_bytes, K_live * 8)
        self.assertEqual(r4.sliding_tile_used, 0)
        self.assertEqual(r6.rs_5d_used, 1)
        if r6.avx512_ifma_used:
            self.assertEqual(r6.sliding_tile_used, 1)


if __name__ == "__main__":
    unittest.main()
