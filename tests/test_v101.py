"""Unit and verification tests for GPU-Native OS v10.1 (GNO-V101-AOSOA-3D-DIAGONAL-PEEL-AUTO-OMP-122BIT)."""
from __future__ import annotations

import os
import unittest

from experiments.v101.diag_peel_experiment import (
    load_v101_lib,
    make_init_state,
    python_v101_oracle,
    run_part_a_equivalence_matrix,
    run_tier,
)


class TestV101DiagPeelAutoOmp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v101_lib()

    def test_part_a_98_row_matrix_and_3d_cycle_repairs(self) -> None:
        rows = run_part_a_equivalence_matrix(self.lib)
        self.assertEqual(len(rows), 98)
        by_key = {(r["tier"], r["fault_mode"]): r for r in rows}

        expected_repairs = {
            "none": 0,
            "single_word_64bit_burst": 1,
            "two_word_same_row": 2,
            "row_cacheline_8word_burst": 8,
            "col_tile_8word_burst": 8,
            "scattered_4word_burst": 4,
            "l_shaped_peel_5word_burst": 5,
            "non_peelable_2x2_ambiguous_collision": 4,
            "distinct_2x2_cycle_4word_burst": 4,
            "double_2x2_cluster_6word_burst": 6,
        }
        new_3d_cycle_modes = {
            "non_peelable_2x2_ambiguous_collision",
            "distinct_2x2_cycle_4word_burst",
            "double_2x2_cluster_6word_burst",
        }
        adversarial_modes = (
            "four_corner_msb_involution",
            "forged_tag_a_bypass_test",
            "stale_epoch_replay_attack",
            "non_peelable_3d_hexagonal_6word_cycle",
        )
        v101_tiers = (
            "T2a122_aosoa_3d_diag_scalar",
            "T2a122_aosoa_3d_diag_simd_1T",
            "T2a122_aosoa_3d_diag_auto_omp",
            "T2a122_aosoa_3d_diag_adaptive_auto_omp",
        )

        # Metadata footprints at 64x128 (64 KB):
        # v9.9 & v10.0 = (3*64 + 128)*8 = 2560 B; v10.1 = (3*64 + 2*128)*8 = 3584 B (+1 KB)
        meta_2d = (3 * 64 + 128) * 8
        meta_3d = (3 * 64 + 2 * 128) * 8

        # 1. All 9 burst/cycle modes + clean repaired 100% by v10.1 3D-Diagonal tiers
        for fm, exp_rep in expected_repairs.items():
            r_v99 = by_key[("T2a122_aosoa_v99_single_ecc", fm)]
            r_v100 = by_key[("T2a122_aosoa_v100_2d_peel", fm)]
            r_sc = by_key[("T2a122_aosoa_3d_diag_scalar", fm)]

            self.assertEqual(r_v99["ecc_meta_bytes"], meta_2d)
            self.assertEqual(r_v100["ecc_meta_bytes"], meta_2d)
            self.assertEqual(r_v100["diag_3d_used"], 0)

            if fm in ("none", "single_word_64bit_burst"):
                self.assertEqual(r_v99["faults_repaired"], exp_rep)
                self.assertEqual(r_v99["oracle_match"], 1)
                self.assertEqual(r_v100["faults_repaired"], exp_rep)
                self.assertEqual(r_v100["oracle_match"], 1)
            elif fm in new_3d_cycle_modes:
                # BOTH v9.9 and v10.0 2D peeling FAIL on the 3 new 2x2 / 2x3 cycle classes
                for r_old in (r_v99, r_v100):
                    self.assertEqual(r_old["faults_repaired"], 0)
                    self.assertGreaterEqual(r_old["uncorrectable_detected"], 1)
                    self.assertEqual(r_old["oracle_match"], 0)
                    self.assertEqual(r_old["silent_corruption"], 0)
            else:
                # v9.9 fails on multi-word bursts; v10.0 2D peel repairs them
                self.assertEqual(r_v99["faults_repaired"], 0)
                self.assertGreaterEqual(r_v99["uncorrectable_detected"], 1)
                self.assertEqual(r_v99["oracle_match"], 0)
                self.assertEqual(r_v100["faults_repaired"], exp_rep)
                self.assertEqual(r_v100["oracle_match"], 1)

            for tier in v101_tiers:
                r = by_key[(tier, fm)]
                self.assertEqual(r["auth_bits"], 122)
                self.assertEqual(r["ecc_meta_bytes"], meta_3d)
                self.assertEqual(r["aosoa_used"], 1)
                self.assertEqual(r["rekey_used"], 1)
                self.assertEqual(r["peel_used"], 1)
                self.assertEqual(r["diag_3d_used"], 1)
                self.assertEqual(r["faults_repaired"], exp_rep)
                self.assertEqual(r["burst_events_repaired"], 1 if exp_rep > 0 else 0)
                self.assertEqual(r["uncorrectable_detected"], 0)
                self.assertEqual(r["oracle_match"], 1)
                self.assertEqual(r["silent_corruption"], 0)
                self.assertEqual(r["output_digest_hex"], r_sc["output_digest_hex"])

        # 2. All 4 adversarial & 3D hexagonal cycle modes detected with 0 silent corruption
        for fm in adversarial_modes:
            r_v99 = by_key[("T2a122_aosoa_v99_single_ecc", fm)]
            r_v100 = by_key[("T2a122_aosoa_v100_2d_peel", fm)]
            for r_old in (r_v99, r_v100):
                self.assertEqual(r_old["faults_repaired"], 0)
                self.assertGreaterEqual(r_old["uncorrectable_detected"], 1)
                self.assertEqual(r_old["silent_corruption"], 0)
            for tier in v101_tiers:
                r = by_key[(tier, fm)]
                self.assertEqual(r["faults_repaired"], 0)
                self.assertEqual(r["burst_events_repaired"], 0)
                self.assertGreaterEqual(r["uncorrectable_detected"], 1)
                self.assertEqual(r["silent_corruption"], 0)
                self.assertEqual(r["output_digest_hex"], r_v99["output_digest_hex"])

        # 3. At 64 KB, AUTO-OMP keeps threads_used == 1 (below 8 MB scrub threshold)
        self.assertEqual(by_key[("T2a122_aosoa_3d_diag_auto_omp", "none")]["threads_used"], 1)
        self.assertEqual(by_key[("T2a122_aosoa_3d_diag_adaptive_auto_omp", "none")]["threads_used"], 1)

    def test_non_multiple_of_8_shapes_scalar_simd_auto_omp_equivalence(self) -> None:
        expected_rep = {0: 0, 1: 1, 2: 2, 3: 8, 4: 8, 5: 4, 6: 5, 7: 4, 8: 4, 9: 6}
        for N, K_live in ((19, 37), (11, 1035)):
            X_init = make_init_state(N, K_live, seed=10110 + N + K_live)
            oracle = python_v101_oracle(X_init, N, K_live, epochs=8, dirty_per_epoch=4)
            for fm in range(14):
                r_v100 = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 2, fm, n_threads=1)
                r_sc = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 3, fm, n_threads=1)
                r_1t = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 4, fm, n_threads=1)
                r_ao = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 5, fm, n_threads=2)

                self.assertEqual(int(r_1t.output_digest), int(r_sc.output_digest))
                self.assertEqual(int(r_ao.output_digest), int(r_sc.output_digest))
                self.assertEqual(int(r_1t.faults_repaired), int(r_sc.faults_repaired))
                self.assertEqual(int(r_ao.faults_repaired), int(r_sc.faults_repaired))
                self.assertEqual(int(r_1t.uncorrectable_detected), int(r_sc.uncorrectable_detected))
                self.assertEqual(int(r_ao.uncorrectable_detected), int(r_sc.uncorrectable_detected))

                if fm in expected_rep:
                    self.assertEqual(int(r_ao.output_digest), oracle)
                    self.assertEqual(int(r_ao.faults_repaired), expected_rep[fm])
                    self.assertEqual(int(r_ao.uncorrectable_detected), 0)
                    if fm in (7, 8, 9):
                        self.assertEqual(int(r_v100.faults_repaired), 0)
                        self.assertGreaterEqual(int(r_v100.uncorrectable_detected), 1)
                        self.assertNotEqual(int(r_v100.output_digest), oracle)
                else:
                    # Adversarial / 3D hexagonal cycle (10, 11, 12, 13)
                    self.assertEqual(int(r_ao.faults_repaired), 0)
                    self.assertGreaterEqual(int(r_ao.uncorrectable_detected), 1)
                    self.assertEqual(int(r_ao.output_digest), int(r_v100.output_digest))

    def test_16_random_keys_2x2_repair_and_adversarial_detection(self) -> None:
        N, K_live, epochs, dirty, scrub_iv = 64, 96, 8, 4, 4
        X_init = make_init_state(N, K_live, seed=10125)
        oracle = python_v101_oracle(X_init, N, K_live, epochs, dirty)
        for idx in range(16):
            k0 = (0xA5A5A5A512345678 ^ (idx * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            k1 = (0xFEDCBA9876543210 ^ (idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF

            # non_peelable_2x2_ambiguous_collision (fault_mode=7): repaired 4/4
            r_2x2 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 5, 7, 2, k0, k1)
            self.assertEqual(int(r_2x2.output_digest), oracle)
            self.assertEqual(int(r_2x2.faults_repaired), 4)
            self.assertEqual(int(r_2x2.uncorrectable_detected), 0)

            # All 4 adversarial / 3D hexagonal cycle modes (10, 11, 12, 13): detected, 0 silent
            for adv_fm in (10, 11, 12, 13):
                r_adv = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 5, adv_fm, 2, k0, k1)
                self.assertEqual(int(r_adv.faults_repaired), 0)
                self.assertGreaterEqual(int(r_adv.uncorrectable_detected), 1)
                self.assertNotEqual(int(r_adv.output_digest), oracle)

    def test_mixed_2x2_cycle_storm_32_of_32_survival(self) -> None:
        N, K_live, epochs, dirty = 64, 128, 64, 8
        X_init = make_init_state(N, K_live, seed=10150)
        oracle = python_v101_oracle(X_init, N, K_live, epochs, dirty)

        # 1. v9.9 single-word ECC (s1) FAILS
        res_v99 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 1, 14, n_threads=1)
        self.assertEqual(int(res_v99.faults_repaired), 0)
        self.assertGreaterEqual(int(res_v99.uncorrectable_detected), 1)
        self.assertNotEqual(int(res_v99.output_digest), oracle)

        # 2. v10.0 2D peeling (s1) FAILS (cannot repair 2x2 colliding cycles)
        res_v100 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 2, 14, n_threads=1)
        self.assertGreaterEqual(int(res_v100.uncorrectable_detected), 1)
        self.assertNotEqual(int(res_v100.output_digest), oracle)

        # 3. v10.1 static s8 FAILS (accumulated overlapping 4x4 3D 2-core)
        res_s8 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 5, 14, n_threads=2)
        self.assertGreaterEqual(int(res_s8.uncorrectable_detected), 1)
        self.assertNotEqual(int(res_s8.output_digest), oracle)

        # 4. v10.1 static s1 REPAIRS 32/32 words across 8 burst events
        res_s1 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 5, 14, n_threads=2)
        self.assertEqual(int(res_s1.faults_repaired), 32)
        self.assertEqual(int(res_s1.burst_events_repaired), 8)
        self.assertEqual(int(res_s1.uncorrectable_detected), 0)
        self.assertEqual(int(res_s1.output_digest), oracle)
        self.assertEqual(int(res_s1.scrub_count), 64)
        self.assertEqual(int(res_s1.rekey_count), 64)

        # 5. v10.1 Adaptive_S8_S1 + AUTO-OMP REPAIRS 32/32 words with far fewer scrubs
        res_ad = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 6, 14, n_threads=2)
        self.assertEqual(int(res_ad.avx512_ifma_used), 1)
        self.assertEqual(int(res_ad.aosoa_used), 1)
        self.assertEqual(int(res_ad.rekey_used), 1)
        self.assertEqual(int(res_ad.peel_used), 1)
        self.assertEqual(int(res_ad.diag_3d_used), 1)
        self.assertEqual(int(res_ad.auto_omp_used), 1)
        self.assertEqual(int(res_ad.auth_bits), 122)
        self.assertEqual(int(res_ad.faults_repaired), 32)
        self.assertEqual(int(res_ad.burst_events_repaired), 8)
        self.assertEqual(int(res_ad.uncorrectable_detected), 0)
        self.assertEqual(int(res_ad.output_digest), oracle)
        self.assertEqual(int(res_ad.rekey_count), 64)
        self.assertLess(int(res_ad.scrub_count), int(res_s1.scrub_count) // 2)

    def test_auto_omp_crossover_threads_64kb_4mb_16mb(self) -> None:
        # 64 KB (64x128): below 8 MB -> threads_used == 1
        x_64k = make_init_state(64, 128, seed=10160)
        r_64k = run_tier(self.lib, x_64k, 64, 128, 4, 4, 2, 5, 0, n_threads=2)
        self.assertEqual(int(r_64k.threads_used), 1)
        self.assertEqual(int(r_64k.auto_omp_used), 1)

        # 4 MB (512x1024): below 8 MB -> threads_used == 1
        x_4m = make_init_state(512, 1024, seed=10161)
        r_4m = run_tier(self.lib, x_4m, 512, 1024, 2, 4, 1, 5, 0, n_threads=2)
        self.assertEqual(int(r_4m.threads_used), 1)

        # 16 MB (2048x1024): >= 8 MB -> threads_used == 2 (when >=2 CPUs) and bit-exact with 1T
        x_16m = make_init_state(2048, 1024, seed=10162)
        r_16m_1t = run_tier(self.lib, x_16m, 2048, 1024, 2, 4, 1, 4, 7, n_threads=1)
        r_16m_ao = run_tier(self.lib, x_16m, 2048, 1024, 2, 4, 1, 5, 7, n_threads=2)
        self.assertEqual(int(r_16m_ao.output_digest), int(r_16m_1t.output_digest))
        self.assertEqual(int(r_16m_ao.faults_repaired), 4)
        self.assertEqual(int(r_16m_ao.uncorrectable_detected), 0)
        if (os.cpu_count() or 1) >= 2:
            self.assertEqual(int(r_16m_ao.threads_used), 2)


if __name__ == "__main__":
    unittest.main()
