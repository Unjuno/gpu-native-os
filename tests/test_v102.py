"""Unit and verification tests for GPU-Native OS v10.2 (GNO-V102-AOSOA-4D-ANTIDIAG-GF2-AUTO-OMP-V2-122BIT)."""
from __future__ import annotations

import os
import unittest

from experiments.v102.antidiag_gf2_experiment import (
    load_v102_lib,
    make_init_state,
    python_v102_oracle,
    run_part_a_equivalence_matrix,
    run_tier,
)


class TestV102AntiDiagGF2AutoOmpV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v102_lib()

    def test_part_a_128_row_matrix_4d_antidiag_and_gf2_repairs(self) -> None:
        rows = run_part_a_equivalence_matrix(self.lib)
        self.assertEqual(len(rows), 128)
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
            "non_peelable_3d_hexagonal_6word_cycle": 6,
            "full_rank_4d_2core_gf2_burst": 10,
        }
        v101_3d_modes = {
            "non_peelable_2x2_ambiguous_collision",
            "distinct_2x2_cycle_4word_burst",
            "double_2x2_cluster_6word_burst",
        }
        new_4d_gf2_modes = {
            "non_peelable_3d_hexagonal_6word_cycle",
            "full_rank_4d_2core_gf2_burst",
        }
        adversarial_modes = (
            "four_corner_msb_involution",
            "forged_tag_a_bypass_test",
            "stale_epoch_replay_attack",
            "non_solvable_4d_octagonal_8word_kernel",
        )
        v102_tiers = (
            "T2a122_aosoa_4d_gf2_scalar",
            "T2a122_aosoa_4d_gf2_simd_1T",
            "T2a122_aosoa_4d_gf2_auto_omp_v2",
            "T2a122_aosoa_4d_gf2_adaptive_auto_omp_v2",
        )

        # Metadata footprints at 64x128 (64 KB):
        # v9.9 & v10.0 = (3*64 + 128)*8 = 2560 B;
        # v10.1 = (3*64 + 2*128)*8 = 3584 B;
        # v10.2 = (3*64 + 3*128)*8 = 4608 B (+1 KB over v10.1)
        meta_2d = (3 * 64 + 128) * 8
        meta_3d = (3 * 64 + 2 * 128) * 8
        meta_4d = (3 * 64 + 3 * 128) * 8

        for fm, exp_rep in expected_repairs.items():
            r_v99 = by_key[("T2a122_aosoa_v99_single_ecc", fm)]
            r_v100 = by_key[("T2a122_aosoa_v100_2d_peel", fm)]
            r_v101 = by_key[("T2a122_aosoa_v101_3d_diag", fm)]
            r_sc = by_key[("T2a122_aosoa_4d_gf2_scalar", fm)]

            self.assertEqual(r_v99["ecc_meta_bytes"], meta_2d)
            self.assertEqual(r_v100["ecc_meta_bytes"], meta_2d)
            self.assertEqual(r_v101["ecc_meta_bytes"], meta_3d)
            self.assertEqual(r_v101["anti_4d_used"], 0)

            if fm in new_4d_gf2_modes:
                # v9.9, v10.0, AND v10.1 ALL FAIL on 3D hex cycle & 4D full-rank 2-core
                for r_old in (r_v99, r_v100, r_v101):
                    self.assertEqual(r_old["faults_repaired"], 0)
                    self.assertGreaterEqual(r_old["uncorrectable_detected"], 1)
                    self.assertEqual(r_old["oracle_match"], 0)
                    self.assertEqual(r_old["silent_corruption"], 0)
            elif fm in v101_3d_modes:
                for r_old in (r_v99, r_v100):
                    self.assertEqual(r_old["faults_repaired"], 0)
                    self.assertGreaterEqual(r_old["uncorrectable_detected"], 1)
                    self.assertEqual(r_old["oracle_match"], 0)
                self.assertEqual(r_v101["faults_repaired"], exp_rep)
                self.assertEqual(r_v101["oracle_match"], 1)

            for tier in v102_tiers:
                r = by_key[(tier, fm)]
                self.assertEqual(r["auth_bits"], 122)
                self.assertEqual(r["ecc_meta_bytes"], meta_4d)
                self.assertEqual(r["aosoa_used"], 1)
                self.assertEqual(r["rekey_used"], 1)
                self.assertEqual(r["peel_used"], 1)
                self.assertEqual(r["diag_3d_used"], 1)
                self.assertEqual(r["anti_4d_used"], 1)
                self.assertEqual(r["faults_repaired"], exp_rep)
                self.assertEqual(r["burst_events_repaired"], 1 if exp_rep > 0 else 0)
                self.assertEqual(r["uncorrectable_detected"], 0)
                self.assertEqual(r["oracle_match"], 1)
                self.assertEqual(r["silent_corruption"], 0)
                self.assertEqual(r["output_digest_hex"], r_sc["output_digest_hex"])
                if fm == "full_rank_4d_2core_gf2_burst":
                    self.assertGreaterEqual(r["gf2_solves"], 1)
                elif fm == "non_peelable_3d_hexagonal_6word_cycle":
                    # Repaired purely by Step 4b 4D anti-diagonal peeling
                    self.assertEqual(r["gf2_solves"], 0)

        # All 4 adversarial & rank-deficient 4D octagonal kernel modes detected with 0 silent corruption
        for fm in adversarial_modes:
            r_v99 = by_key[("T2a122_aosoa_v99_single_ecc", fm)]
            r_v101 = by_key[("T2a122_aosoa_v101_3d_diag", fm)]
            for r_old in (r_v99, r_v101):
                self.assertEqual(r_old["faults_repaired"], 0)
                self.assertGreaterEqual(r_old["uncorrectable_detected"], 1)
                self.assertEqual(r_old["silent_corruption"], 0)
            for tier in v102_tiers:
                r = by_key[(tier, fm)]
                self.assertEqual(r["faults_repaired"], 0)
                self.assertEqual(r["burst_events_repaired"], 0)
                self.assertEqual(r["gf2_solves"], 0)
                self.assertGreaterEqual(r["uncorrectable_detected"], 1)
                self.assertEqual(r["silent_corruption"], 0)
                self.assertEqual(r["output_digest_hex"], r_v99["output_digest_hex"])

        # At 64 KB, AUTO-OMP-v2 keeps threads_used == 1
        self.assertEqual(by_key[("T2a122_aosoa_4d_gf2_auto_omp_v2", "none")]["threads_used"], 1)
        self.assertEqual(by_key[("T2a122_aosoa_4d_gf2_adaptive_auto_omp_v2", "none")]["threads_used"], 1)

    def test_non_multiple_of_8_shapes_scalar_simd_auto_omp_equivalence(self) -> None:
        expected_rep = {
            0: 0, 1: 1, 2: 2, 3: 8, 4: 8, 5: 4, 6: 5,
            7: 4, 8: 4, 9: 6, 13: 6, 14: 10,
        }
        for N, K_live in ((19, 37), (11, 1035)):
            X_init = make_init_state(N, K_live, seed=10210 + N + K_live)
            oracle = python_v102_oracle(X_init, N, K_live, epochs=8, dirty_per_epoch=4)
            for fm in range(16):
                r_v101 = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 3, fm, n_threads=1)
                r_sc = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 4, fm, n_threads=1)
                r_1t = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 5, fm, n_threads=1)
                r_ao = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 6, fm, n_threads=2)

                self.assertEqual(int(r_1t.output_digest), int(r_sc.output_digest))
                self.assertEqual(int(r_ao.output_digest), int(r_sc.output_digest))
                self.assertEqual(int(r_1t.faults_repaired), int(r_sc.faults_repaired))
                self.assertEqual(int(r_ao.faults_repaired), int(r_sc.faults_repaired))
                self.assertEqual(int(r_1t.gf2_solves), int(r_sc.gf2_solves))
                self.assertEqual(int(r_ao.gf2_solves), int(r_sc.gf2_solves))
                self.assertEqual(int(r_1t.uncorrectable_detected), int(r_sc.uncorrectable_detected))
                self.assertEqual(int(r_ao.uncorrectable_detected), int(r_sc.uncorrectable_detected))

                if fm in expected_rep:
                    self.assertEqual(int(r_ao.output_digest), oracle)
                    self.assertEqual(int(r_ao.faults_repaired), expected_rep[fm])
                    self.assertEqual(int(r_ao.uncorrectable_detected), 0)
                    if fm in (13, 14):
                        self.assertEqual(int(r_v101.faults_repaired), 0)
                        self.assertGreaterEqual(int(r_v101.uncorrectable_detected), 1)
                        self.assertNotEqual(int(r_v101.output_digest), oracle)
                    if fm == 14:
                        self.assertGreaterEqual(int(r_ao.gf2_solves), 1)
                else:
                    # Adversarial / 4D octagonal kernel (10, 11, 12, 15)
                    self.assertEqual(int(r_ao.faults_repaired), 0)
                    self.assertEqual(int(r_ao.gf2_solves), 0)
                    self.assertGreaterEqual(int(r_ao.uncorrectable_detected), 1)
                    self.assertEqual(int(r_ao.output_digest), int(r_v101.output_digest))

    def test_16_random_keys_hex_gf2_repair_and_octagon_rejection(self) -> None:
        N, K_live, epochs, dirty, scrub_iv = 64, 96, 8, 4, 4
        X_init = make_init_state(N, K_live, seed=10225)
        oracle = python_v102_oracle(X_init, N, K_live, epochs, dirty)
        for idx in range(16):
            k0 = (0xA5A5A5A512345678 ^ (idx * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            k1 = (0xFEDCBA9876543210 ^ (idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF

            # Mode 13: 3D hexagonal 6-word cycle repaired 6/6 by 4D anti-diagonal peeling
            r_hex = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 6, 13, 2, k0, k1)
            self.assertEqual(int(r_hex.output_digest), oracle)
            self.assertEqual(int(r_hex.faults_repaired), 6)
            self.assertEqual(int(r_hex.gf2_solves), 0)
            self.assertEqual(int(r_hex.uncorrectable_detected), 0)

            # Mode 14: 10-word 5x5 full-rank 4D 2-core repaired 10/10 by Step 5 GF(2)
            r_gf2 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 6, 14, 2, k0, k1)
            self.assertEqual(int(r_gf2.output_digest), oracle)
            self.assertEqual(int(r_gf2.faults_repaired), 10)
            self.assertEqual(int(r_gf2.gf2_solves), 1)
            self.assertEqual(int(r_gf2.uncorrectable_detected), 0)

            # All 4 adversarial / rank-deficient modes (10, 11, 12, 15): rejected, 0 silent
            for adv_fm in (10, 11, 12, 15):
                r_adv = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 6, adv_fm, 2, k0, k1)
                self.assertEqual(int(r_adv.faults_repaired), 0)
                self.assertEqual(int(r_adv.gf2_solves), 0)
                self.assertGreaterEqual(int(r_adv.uncorrectable_detected), 1)
                self.assertNotEqual(int(r_adv.output_digest), oracle)

    def test_mixed_4d_cycle_storm_40_of_40_adaptive_recovery(self) -> None:
        N, K_live, epochs, dirty = 64, 128, 64, 8
        X_init = make_init_state(N, K_live, seed=10250)
        oracle = python_v102_oracle(X_init, N, K_live, epochs, dirty)

        # 1. v9.9, v10.0, AND v10.1 (s1) FAIL on 6-word 3D hexagonal cycles in storm
        for old_tier in (1, 2, 3):
            res_old = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, old_tier, 16, n_threads=1)
            self.assertGreaterEqual(int(res_old.uncorrectable_detected), 1)
            self.assertNotEqual(int(res_old.output_digest), oracle)

        # 2. v10.2 static s8 FAILS (ep=8..14 accumulate 34 overlapping corrupted words)
        res_s8 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 6, 16, n_threads=2)
        self.assertGreaterEqual(int(res_s8.uncorrectable_detected), 1)
        self.assertNotEqual(int(res_s8.output_digest), oracle)

        # 3. v10.2 static s1 REPAIRS 40/40 words across 8 burst events
        res_s1 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 6, 16, n_threads=2)
        self.assertEqual(int(res_s1.faults_repaired), 40)
        self.assertEqual(int(res_s1.burst_events_repaired), 8)
        self.assertEqual(int(res_s1.uncorrectable_detected), 0)
        self.assertEqual(int(res_s1.output_digest), oracle)
        self.assertEqual(int(res_s1.scrub_count), 64)
        self.assertEqual(int(res_s1.rekey_count), 64)

        # 4. v10.2 Adaptive_S8_S1 + AUTO-OMP-v2 REPAIRS 40/40 words with far fewer scrubs
        res_ad = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 7, 16, n_threads=2)
        self.assertEqual(int(res_ad.avx512_ifma_used), 1)
        self.assertEqual(int(res_ad.aosoa_used), 1)
        self.assertEqual(int(res_ad.rekey_used), 1)
        self.assertEqual(int(res_ad.peel_used), 1)
        self.assertEqual(int(res_ad.diag_3d_used), 1)
        self.assertEqual(int(res_ad.anti_4d_used), 1)
        self.assertEqual(int(res_ad.auto_omp_v2_used), 1)
        self.assertEqual(int(res_ad.auth_bits), 122)
        self.assertEqual(int(res_ad.faults_repaired), 40)
        self.assertEqual(int(res_ad.burst_events_repaired), 8)
        self.assertEqual(int(res_ad.uncorrectable_detected), 0)
        self.assertEqual(int(res_ad.output_digest), oracle)
        self.assertEqual(int(res_ad.rekey_count), 64)
        self.assertLess(int(res_ad.scrub_count), int(res_s1.scrub_count) // 2)

    def test_contention_aware_auto_omp_v2_threads_4mb_16mb_s8_s1(self) -> None:
        # 4 MB (512x1024): below 8 MB -> threads_used == 1 for both s8 and s1
        x_4m = make_init_state(512, 1024, seed=10261)
        r_4m_s8 = run_tier(self.lib, x_4m, 512, 1024, 4, 4, 4, 6, 0, n_threads=2)
        r_4m_s1 = run_tier(self.lib, x_4m, 512, 1024, 2, 4, 1, 6, 0, n_threads=2)
        self.assertEqual(int(r_4m_s8.threads_used), 1)
        self.assertEqual(int(r_4m_s1.threads_used), 1)
        self.assertEqual(int(r_4m_s8.auto_omp_v2_used), 1)

        # 16 MB (2048x1024):
        #   - s8 (cur_iv >= 2): threads_used == 2 (when >=2 CPUs) and bit-exact with 1T
        #   - s1 (cur_iv == 1): drops to threads_used == 1 to avoid KVM memory contention!
        x_16m = make_init_state(2048, 1024, seed=10262)
        r_16m_1t = run_tier(self.lib, x_16m, 2048, 1024, 4, 4, 2, 5, 14, n_threads=1)
        r_16m_s8 = run_tier(self.lib, x_16m, 2048, 1024, 4, 4, 2, 6, 14, n_threads=2)
        r_16m_s1 = run_tier(self.lib, x_16m, 2048, 1024, 4, 4, 1, 6, 14, n_threads=2)

        self.assertEqual(int(r_16m_s8.output_digest), int(r_16m_1t.output_digest))
        self.assertEqual(int(r_16m_s1.output_digest), int(r_16m_1t.output_digest))
        self.assertEqual(int(r_16m_s8.faults_repaired), 10)
        self.assertEqual(int(r_16m_s8.gf2_solves), 1)
        self.assertEqual(int(r_16m_s1.faults_repaired), 10)
        self.assertEqual(int(r_16m_s1.gf2_solves), 1)
        self.assertEqual(int(r_16m_s8.uncorrectable_detected), 0)
        self.assertEqual(int(r_16m_s1.uncorrectable_detected), 0)

        # Contention-aware dispatch assertions
        if (os.cpu_count() or 1) >= 2:
            self.assertEqual(int(r_16m_s8.threads_used), 2)
        self.assertEqual(int(r_16m_s1.threads_used), 1)


if __name__ == "__main__":
    unittest.main()
