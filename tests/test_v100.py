"""Unit and verification tests for GPU-Native OS v10.0 (GNO-V10-AOSOA-MULTIWORD-BURST-ECC-OMP-122BIT)."""
from __future__ import annotations

import os
import unittest

from experiments.v100.peel_burst_experiment import (
    load_v100_lib,
    make_init_state,
    python_v100_oracle,
    run_part_a_equivalence_matrix,
    run_tier,
)


class TestV100PeelBurstOmp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v100_lib()

    def test_part_a_equivalence_and_multiword_burst_repairs(self) -> None:
        rows = run_part_a_equivalence_matrix(self.lib)
        by_key = {(r["tier"], r["fault_mode"]): r for r in rows}

        expected_repairs = {
            "none": 0,
            "single_word_64bit_burst": 1,
            "two_word_same_row": 2,
            "row_cacheline_8word_burst": 8,
            "col_tile_8word_burst": 8,
            "scattered_4word_burst": 4,
            "l_shaped_peel_5word_burst": 5,
        }
        adversarial_modes = (
            "four_corner_msb_involution",
            "forged_tag_a_bypass_test",
            "stale_epoch_replay_attack",
            "non_peelable_2x2_ambiguous_collision",
        )
        peel_tiers = (
            "T2a122_aosoa_peel_scalar",
            "T2a122_aosoa_peel_simd_1T",
            "T2a122_aosoa_peel_simd_omp",
            "T2a122_aosoa_peel_adaptive_omp",
        )

        # Verify zero extra ECC metadata storage vs v9.9: (3*N + K_live)*8 = (3*64 + 128)*8 = 2560 B
        expected_meta_bytes = (3 * 64 + 128) * 8

        # 1. All 5 multi-word burst classes + single-word + clean repaired 100% by v10.0 peeling tiers
        for fm, exp_rep in expected_repairs.items():
            r_v99 = by_key[("T2a122_aosoa_v99_single_ecc", fm)]
            r_sc = by_key[("T2a122_aosoa_peel_scalar", fm)]
            self.assertEqual(r_v99["ecc_meta_bytes"], expected_meta_bytes)
            self.assertEqual(r_v99["peel_used"], 0)

            if fm in ("none", "single_word_64bit_burst"):
                self.assertEqual(r_v99["faults_repaired"], exp_rep)
                self.assertEqual(r_v99["oracle_match"], 1)
                self.assertEqual(r_v99["silent_corruption"], 0)
            else:
                # v9.9 single-word ECC CANNOT repair multi-word bursts
                self.assertEqual(r_v99["faults_repaired"], 0)
                self.assertGreaterEqual(r_v99["uncorrectable_detected"], 1)
                self.assertEqual(r_v99["oracle_match"], 0)
                self.assertEqual(r_v99["silent_corruption"], 0)

            for tier in peel_tiers:
                r = by_key[(tier, fm)]
                self.assertEqual(r["auth_bits"], 122)
                self.assertEqual(r["ecc_meta_bytes"], expected_meta_bytes)
                self.assertEqual(r["aosoa_used"], 1)
                self.assertEqual(r["rekey_used"], 1)
                self.assertEqual(r["peel_used"], 1)
                self.assertEqual(r["faults_repaired"], exp_rep)
                self.assertEqual(r["burst_events_repaired"], 1 if exp_rep > 0 else 0)
                self.assertEqual(r["uncorrectable_detected"], 0)
                self.assertEqual(r["oracle_match"], 1)
                self.assertEqual(r["silent_corruption"], 0)
                self.assertEqual(r["output_digest_hex"], r_sc["output_digest_hex"])

        # 2. All 4 adversarial & scope-boundary modes safely detected with 0 silent corruption
        for fm in adversarial_modes:
            r_v99 = by_key[("T2a122_aosoa_v99_single_ecc", fm)]
            self.assertGreaterEqual(r_v99["uncorrectable_detected"], 1)
            self.assertEqual(r_v99["silent_corruption"], 0)
            for tier in peel_tiers:
                r = by_key[(tier, fm)]
                self.assertEqual(r["faults_repaired"], 0)
                self.assertEqual(r["burst_events_repaired"], 0)
                self.assertGreaterEqual(r["uncorrectable_detected"], 1)
                self.assertEqual(r["silent_corruption"], 0)
                self.assertEqual(r["output_digest_hex"], r_v99["output_digest_hex"])

        # 3. Verify OpenMP tiers used >1 thread when >=2 CPUs available
        if (os.cpu_count() or 1) >= 2:
            self.assertEqual(by_key[("T2a122_aosoa_peel_simd_omp", "none")]["threads_used"], 2)
            self.assertEqual(by_key[("T2a122_aosoa_peel_adaptive_omp", "none")]["threads_used"], 2)

    def test_non_multiple_of_8_shapes_scalar_simd_omp_equivalence(self) -> None:
        # Exercise N % 8 != 0, K_live % 8 != 0, and >1024-column fold in AoSoA
        expected_rep = {0: 0, 1: 1, 2: 2, 3: 8, 4: 8, 5: 4, 6: 5}
        for N, K_live in ((19, 37), (11, 1035)):
            X_init = make_init_state(N, K_live, seed=10010 + N + K_live)
            oracle = python_v100_oracle(X_init, N, K_live, epochs=8, dirty_per_epoch=4)
            for fm in range(11):
                r_v99 = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 1, fm, n_threads=1)
                r_sc = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 2, fm, n_threads=1)
                r_1t = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 3, fm, n_threads=1)
                r_2t = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 4, fm, n_threads=2)

                # Scalar, 1T SIMD, and 2T OpenMP SIMD must be 100% bit-exact
                self.assertEqual(int(r_1t.output_digest), int(r_sc.output_digest))
                self.assertEqual(int(r_2t.output_digest), int(r_sc.output_digest))
                self.assertEqual(int(r_1t.faults_repaired), int(r_sc.faults_repaired))
                self.assertEqual(int(r_2t.faults_repaired), int(r_sc.faults_repaired))
                self.assertEqual(int(r_1t.uncorrectable_detected), int(r_sc.uncorrectable_detected))
                self.assertEqual(int(r_2t.uncorrectable_detected), int(r_sc.uncorrectable_detected))

                if fm in expected_rep:
                    self.assertEqual(int(r_2t.output_digest), oracle)
                    self.assertEqual(int(r_2t.faults_repaired), expected_rep[fm])
                    self.assertEqual(int(r_2t.uncorrectable_detected), 0)
                    if fm >= 2:
                        self.assertEqual(int(r_v99.faults_repaired), 0)
                        self.assertGreaterEqual(int(r_v99.uncorrectable_detected), 1)
                        self.assertNotEqual(int(r_v99.output_digest), oracle)
                else:
                    # Adversarial / scope boundary (7, 8, 9, 10)
                    self.assertEqual(int(r_2t.faults_repaired), 0)
                    self.assertGreaterEqual(int(r_2t.uncorrectable_detected), 1)
                    self.assertEqual(int(r_2t.output_digest), int(r_v99.output_digest))

    def test_16_random_keys_adversarial_and_replay_detection(self) -> None:
        N, K_live, epochs, dirty, scrub_iv = 64, 96, 8, 4, 4
        X_init = make_init_state(N, K_live, seed=10025)
        oracle = python_v100_oracle(X_init, N, K_live, epochs, dirty)
        for idx in range(16):
            k0 = (0xA5A5A5A512345678 ^ (idx * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            k1 = (0xFEDCBA9876543210 ^ (idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF

            r_l = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 4, 6, 2, k0, k1)
            self.assertEqual(int(r_l.output_digest), oracle)
            self.assertEqual(int(r_l.faults_repaired), 5)

            for adv_fm in (7, 8, 9, 10):
                r_adv = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 4, adv_fm, 2, k0, k1)
                self.assertEqual(int(r_adv.faults_repaired), 0)
                self.assertGreaterEqual(int(r_adv.uncorrectable_detected), 1)

    def test_multiword_burst_storm_32_of_32_survival_adaptive_s8_s1(self) -> None:
        N, K_live, epochs, dirty = 64, 128, 64, 8
        X_init = make_init_state(N, K_live, seed=10050)
        oracle = python_v100_oracle(X_init, N, K_live, epochs, dirty)

        # 1. v9.9 single-word ECC (s1) FAILS (cannot repair 4-word bursts)
        res_v99 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 1, 11, n_threads=1)
        self.assertEqual(int(res_v99.faults_repaired), 0)
        self.assertGreaterEqual(int(res_v99.uncorrectable_detected), 1)
        self.assertNotEqual(int(res_v99.output_digest), oracle)

        # 2. v10.0 peeling static s8 FAILS (accumulated overlapping bursts form non-peelable cycle)
        res_s8 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 4, 11, n_threads=2)
        self.assertGreaterEqual(int(res_s8.uncorrectable_detected), 1)
        self.assertNotEqual(int(res_s8.output_digest), oracle)

        # 3. v10.0 peeling static s1 (2T) REPAIRS 32/32 words across 8 burst events
        res_s1 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 4, 11, n_threads=2)
        self.assertEqual(int(res_s1.faults_repaired), 32)
        self.assertEqual(int(res_s1.burst_events_repaired), 8)
        self.assertEqual(int(res_s1.uncorrectable_detected), 0)
        self.assertEqual(int(res_s1.output_digest), oracle)
        self.assertEqual(int(res_s1.scrub_count), 64)
        self.assertEqual(int(res_s1.rekey_count), 64)

        # 4. v10.0 peeling Adaptive_S8_S1 (2T) REPAIRS 32/32 words with far fewer scrubs
        res_ad = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 5, 11, n_threads=2)
        self.assertEqual(int(res_ad.avx512_ifma_used), 1)
        self.assertEqual(int(res_ad.aosoa_used), 1)
        self.assertEqual(int(res_ad.rekey_used), 1)
        self.assertEqual(int(res_ad.peel_used), 1)
        self.assertEqual(int(res_ad.auth_bits), 122)
        self.assertEqual(int(res_ad.faults_repaired), 32)
        self.assertEqual(int(res_ad.burst_events_repaired), 8)
        self.assertEqual(int(res_ad.uncorrectable_detected), 0)
        self.assertEqual(int(res_ad.output_digest), oracle)
        self.assertEqual(int(res_ad.rekey_count), 64)
        self.assertLess(int(res_ad.scrub_count), int(res_s1.scrub_count) // 2)


if __name__ == "__main__":
    unittest.main()
