"""Unit and verification tests for GPU-Native OS v9.8 (GNO-AVX512-122BIT-DUAL-F61-DIRTY-SIMD)."""
from __future__ import annotations

import statistics
import unittest

from experiments.v98.dual_f61_experiment import (
    load_v98_lib,
    make_init_state,
    python_v98_oracle,
    run_part_a_equivalence_matrix,
    run_tier,
)


class TestV98DualF61DirtySimd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v98_lib()

    def test_bit_exact_equivalence_dirty_simd_and_dual_122bit_mac(self) -> None:
        rows = run_part_a_equivalence_matrix(self.lib)
        by_key = {(r["tier"], r["fault_mode"]): r for r in rows}

        fault_modes = (
            "none",
            "single_word_64bit_burst",
            "two_word_same_row",
            "four_corner_same_mask",
            "four_corner_msb_involution",
            "forged_tag_a_bypass_test",
        )

        # 1. Verify 100% bit-exact equivalence between T2a61_ifma_scalar_dirty and T2a61_ifma_full_simd
        for fm in fault_modes:
            r_sc = by_key[("T2a61_ifma_scalar_dirty", fm)]
            r_ds = by_key[("T2a61_ifma_full_simd", fm)]
            self.assertEqual(r_sc["dirty_simd_used"], 0)
            self.assertEqual(r_ds["dirty_simd_used"], 1)
            self.assertEqual(r_ds["avx512_ifma_used"], 1)
            self.assertEqual(r_ds["auth_bits"], 61)
            self.assertEqual(r_ds["output_digest_hex"], r_sc["output_digest_hex"])
            self.assertEqual(r_ds["faults_repaired"], r_sc["faults_repaired"])
            self.assertEqual(r_ds["uncorrectable_detected"], r_sc["uncorrectable_detected"])
            self.assertEqual(r_ds["oracle_match"], r_sc["oracle_match"])
            self.assertEqual(r_ds["silent_corruption"], r_sc["silent_corruption"])

        # 2. Verify 100% bit-exact equivalence between T2a122_dual_scalar and T2a122_dual_full_simd
        for fm in fault_modes:
            r_sc = by_key[("T2a122_dual_scalar", fm)]
            r_ds = by_key[("T2a122_dual_full_simd", fm)]
            self.assertEqual(r_sc["avx512_ifma_used"], 0)
            self.assertEqual(r_sc["dirty_simd_used"], 0)
            self.assertEqual(r_ds["avx512_ifma_used"], 1)
            self.assertEqual(r_ds["dirty_simd_used"], 1)
            self.assertEqual(r_ds["auth_bits"], 122)
            self.assertEqual(r_ds["output_digest_hex"], r_sc["output_digest_hex"])
            self.assertEqual(r_ds["faults_repaired"], r_sc["faults_repaired"])
            self.assertEqual(r_ds["uncorrectable_detected"], r_sc["uncorrectable_detected"])
            self.assertEqual(r_ds["oracle_match"], r_sc["oracle_match"])
            self.assertEqual(r_ds["silent_corruption"], r_sc["silent_corruption"])

    def test_forged_tag_a_bypass_caught_by_t2a122_only(self) -> None:
        rows = run_part_a_equivalence_matrix(self.lib)
        by_key = {(r["tier"], r["fault_mode"]): r for r in rows}

        # T2p and both 61-bit T2a61 tiers are bypassed when row_tag_a is forged
        for tier in ("T2p_mod2_64_unkeyed", "T2a61_ifma_scalar_dirty", "T2a61_ifma_full_simd"):
            r = by_key[(tier, "forged_tag_a_bypass_test")]
            self.assertEqual(r["uncorrectable_detected"], 0)
            self.assertEqual(r["oracle_match"], 0)
            self.assertEqual(r["silent_corruption"], 1)

        # All three 122-bit dual tiers deterministically catch forged Tag A via independent row_tag_b
        for tier in ("T2a122_dual_scalar", "T2a122_dual_full_simd", "T2a122_dual_adaptive_S8_S1"):
            r = by_key[(tier, "forged_tag_a_bypass_test")]
            self.assertGreaterEqual(r["uncorrectable_detected"], 1)
            self.assertEqual(r["silent_corruption"], 0)

    def test_non_multiple_of_8_row_and_col_tails_and_16_random_keys(self) -> None:
        # Exercise N % 8 != 0 dirty-SIMD scalar tail, K_live % 8 != 0 scrub tail, and >1024-word fold
        for N, K_live in ((19, 37), (11, 1035)):
            X_init = make_init_state(N, K_live, seed=9810 + N + K_live)
            oracle = python_v98_oracle(X_init, N, K_live, epochs=8, dirty_per_epoch=4)
            for fm in (0, 1, 2, 3, 4, 6):
                r61_sc = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 1, fm)
                r61_ds = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 2, fm)
                self.assertEqual(int(r61_ds.output_digest), int(r61_sc.output_digest))
                self.assertEqual(int(r61_ds.faults_repaired), int(r61_sc.faults_repaired))
                self.assertEqual(int(r61_ds.uncorrectable_detected), int(r61_sc.uncorrectable_detected))

                r122_sc = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 3, fm)
                r122_ds = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 4, fm)
                self.assertEqual(int(r122_ds.output_digest), int(r122_sc.output_digest))
                self.assertEqual(int(r122_ds.faults_repaired), int(r122_sc.faults_repaired))
                self.assertEqual(int(r122_ds.uncorrectable_detected), int(r122_sc.uncorrectable_detected))
                if fm in (0, 1):
                    self.assertEqual(int(r122_ds.output_digest), oracle)
                if fm == 6:
                    self.assertEqual(int(r61_ds.uncorrectable_detected), 0)
                    self.assertGreaterEqual(int(r122_ds.uncorrectable_detected), 1)

        # Verify forged_tag_a_bypass_test across 16 distinct random key pairs
        N, K_live, epochs, dirty, scrub_iv = 35, 67, 8, 4, 4
        X_init = make_init_state(N, K_live, seed=9809)
        oracle = python_v98_oracle(X_init, N, K_live, epochs, dirty)
        for idx in range(16):
            k0 = (0xA5A5A5A512345678 ^ (idx * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            k1 = (0xFEDCBA9876543210 ^ (idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
            r_clean = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 4, 0, k0, k1)
            self.assertEqual(int(r_clean.output_digest), oracle)
            r_forge_sc = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 3, 6, k0, k1)
            r_forge_ds = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 4, 6, k0, k1)
            self.assertGreaterEqual(int(r_forge_ds.uncorrectable_detected), 1)
            self.assertEqual(int(r_forge_ds.output_digest), int(r_forge_sc.output_digest))

    def test_boundary_fault_storm_8_of_8_survival_adaptive_s8_s1(self) -> None:
        N, K_live, epochs, dirty = 64, 128, 64, 8
        X_init = make_init_state(N, K_live, seed=9805)
        oracle = python_v98_oracle(X_init, N, K_live, epochs, dirty)

        # Static s8 fails to repair all 8 consecutive bursts in-place
        res_s8 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 4, 5)
        self.assertGreaterEqual(int(res_s8.uncorrectable_detected), 1)
        self.assertNotEqual(int(res_s8.output_digest), oracle)

        # Static s1 repairs 8/8 with 64 scrubs
        res_s1 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 4, 5)
        self.assertEqual(int(res_s1.faults_repaired), 8)
        self.assertEqual(int(res_s1.uncorrectable_detected), 0)
        self.assertEqual(int(res_s1.output_digest), oracle)
        self.assertEqual(int(res_s1.scrub_count), 64)

        # Reactive T2a122_dual_adaptive_S8_S1 repairs 8/8 with far fewer scrubs (19 vs 64)
        res_ad = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 5, 5)
        self.assertEqual(int(res_ad.avx512_ifma_used), 1)
        self.assertEqual(int(res_ad.dirty_simd_used), 1)
        self.assertEqual(int(res_ad.auth_bits), 122)
        self.assertEqual(int(res_ad.faults_repaired), 8)
        self.assertEqual(int(res_ad.uncorrectable_detected), 0)
        self.assertEqual(int(res_ad.output_digest), oracle)
        self.assertLess(int(res_ad.scrub_count), int(res_s1.scrub_count))

    def test_dirty_simd_speedup_at_s8_4mb(self) -> None:
        N, K_live, epochs, dirty = 512, 1024, 32, 16
        X_init = make_init_state(N, K_live, seed=9807)

        # Warmup
        _ = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 1, 0)
        _ = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 2, 0)
        _ = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 3, 0)
        _ = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 4, 0)

        t61_sc = statistics.median(
            float(run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 1, 0).elapsed_us)
            for _ in range(3)
        )
        t61_ds = statistics.median(
            float(run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 2, 0).elapsed_us)
            for _ in range(3)
        )
        t122_sc = statistics.median(
            float(run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 3, 0).elapsed_us)
            for _ in range(3)
        )
        t122_ds = statistics.median(
            float(run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 4, 0).elapsed_us)
            for _ in range(3)
        )

        speedup_61 = t61_sc / t61_ds
        speedup_122 = t122_sc / t122_ds
        self.assertGreater(speedup_61, 1.25, f"Expected >1.25x dirty-SIMD speedup for T2a61 at s8, got {speedup_61:.2f}x")
        self.assertGreater(speedup_122, 2.0, f"Expected >2.0x full-SIMD speedup for T2a122 at s8, got {speedup_122:.2f}x")


if __name__ == "__main__":
    unittest.main()
