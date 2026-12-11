"""Unit and verification tests for GPU-Native OS v9.7 (GNO-AVX512-F61-ADAPTIVE-AUTH)."""
from __future__ import annotations

import statistics
import unittest

from experiments.v97.simd_auth_experiment import (
    load_v97_lib,
    make_init_state,
    python_v97_oracle,
    run_part_a_equivalence_matrix,
    run_tier,
)


class TestV97Avx512F61AdaptiveAuth(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v97_lib()

    def test_bit_exact_equivalence_scalar_vs_avx512_ifma_and_msb_rejection(self) -> None:
        rows = run_part_a_equivalence_matrix(self.lib)
        by_key = {(r["tier"], r["fault_mode"]): r for r in rows}

        # Verify 100% bit-exact equivalence between T2a_scalar_m61 and T2a_avx512_ifma_m61
        for fm in (
            "none",
            "single_word_64bit_burst",
            "two_word_same_row",
            "four_corner_same_mask",
            "four_corner_msb_involution",
        ):
            r_scalar = by_key[("T2a_scalar_m61", fm)]
            r_avx = by_key[("T2a_avx512_ifma_m61", fm)]
            self.assertEqual(r_avx["avx512_ifma_used"], 1)
            self.assertEqual(r_scalar["avx512_ifma_used"], 0)
            self.assertEqual(r_avx["output_digest_hex"], r_scalar["output_digest_hex"])
            self.assertEqual(r_avx["faults_repaired"], r_scalar["faults_repaired"])
            self.assertEqual(r_avx["uncorrectable_detected"], r_scalar["uncorrectable_detected"])
            self.assertEqual(r_avx["oracle_match"], r_scalar["oracle_match"])
            self.assertEqual(r_avx["silent_corruption"], r_scalar["silent_corruption"])

        # T2p_mod2_64_unkeyed fails silently on 4-corner MSB involution
        t2p_msb = by_key[("T2p_mod2_64_unkeyed", "four_corner_msb_involution")]
        self.assertEqual(t2p_msb["uncorrectable_detected"], 0)
        self.assertEqual(t2p_msb["oracle_match"], 0)
        self.assertEqual(t2p_msb["silent_corruption"], 1)

        # All 3 T2a_* tiers catch 4-corner MSB involution with 0 silent corruption
        for tier in ("T2a_scalar_m61", "T2a_avx512_ifma_m61", "T2a_avx512_adaptive_S8_S1"):
            r_msb = by_key[(tier, "four_corner_msb_involution")]
            self.assertGreaterEqual(r_msb["uncorrectable_detected"], 1)
            self.assertEqual(r_msb["silent_corruption"], 0)

    def test_non_multiple_of_8_tail_and_large_row_fold_equivalence(self) -> None:
        # Exercise scalar tail (K_live % 8 != 0) and >1024-word folding path
        for N, K_live in ((16, 37), (8, 1035)):
            X_init = make_init_state(N, K_live, seed=9710 + K_live)
            oracle = python_v97_oracle(X_init, N, K_live, epochs=8, dirty_per_epoch=4)
            for fm in (0, 1, 2, 3, 4):
                r_sc = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 1, fm)
                r_av = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 2, fm)
                self.assertEqual(int(r_av.avx512_ifma_used), 1)
                self.assertEqual(int(r_av.output_digest), int(r_sc.output_digest))
                self.assertEqual(int(r_av.faults_repaired), int(r_sc.faults_repaired))
                self.assertEqual(int(r_av.uncorrectable_detected), int(r_sc.uncorrectable_detected))
                if fm in (0, 1):
                    self.assertEqual(int(r_av.output_digest), oracle)

    def test_msb_involution_rejection_across_16_random_keys(self) -> None:
        N, K_live, epochs, dirty, scrub_iv = 32, 64, 8, 4, 4
        X_init = make_init_state(N, K_live, seed=9709)
        oracle_digest = python_v97_oracle(X_init, N, K_live, epochs, dirty)

        for idx in range(16):
            k0 = (0xA5A5A5A512345678 ^ (idx * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            k1 = (0xFEDCBA9876543210 ^ (idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF

            res_clean_sc = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 1, 0, k0, k1)
            res_clean_av = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 2, 0, k0, k1)
            self.assertEqual(int(res_clean_sc.output_digest), oracle_digest)
            self.assertEqual(int(res_clean_av.output_digest), oracle_digest)

            res_msb_sc = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 1, 4, k0, k1)
            res_msb_av = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 2, 4, k0, k1)
            self.assertGreaterEqual(int(res_msb_av.uncorrectable_detected), 1)
            self.assertEqual(int(res_msb_av.output_digest), int(res_msb_sc.output_digest))
            self.assertNotEqual(int(res_msb_av.output_digest), oracle_digest)

    def test_boundary_fault_storm_survival_adaptive_s8_s1(self) -> None:
        N, K_live, epochs, dirty = 64, 128, 64, 8
        X_init = make_init_state(N, K_live, seed=9705)
        oracle_digest = python_v97_oracle(X_init, N, K_live, epochs, dirty)

        # Static s8 fails to repair all 8 consecutive bursts in-place
        res_s8 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 2, 5)
        self.assertGreaterEqual(int(res_s8.uncorrectable_detected), 1)
        self.assertNotEqual(int(res_s8.output_digest), oracle_digest)

        # Static s1 repairs all 8/8 bursts with 64 scrubs
        res_s1 = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 2, 5)
        self.assertEqual(int(res_s1.faults_repaired), 8)
        self.assertEqual(int(res_s1.uncorrectable_detected), 0)
        self.assertEqual(int(res_s1.output_digest), oracle_digest)
        self.assertEqual(int(res_s1.scrub_count), 64)

        # Reactive Adaptive_S8_S1 repairs all 8/8 bursts with far fewer scrubs (19 vs 64)
        res_ad = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 3, 5)
        self.assertEqual(int(res_ad.avx512_ifma_used), 1)
        self.assertEqual(int(res_ad.faults_repaired), 8)
        self.assertEqual(int(res_ad.uncorrectable_detected), 0)
        self.assertEqual(int(res_ad.output_digest), oracle_digest)
        self.assertLess(int(res_ad.scrub_count), int(res_s1.scrub_count))

    def test_avx512_ifma_speedup_exceeds_2x_at_4mb(self) -> None:
        N, K_live, epochs, dirty = 512, 1024, 16, 16
        X_init = make_init_state(N, K_live, seed=9707)

        # Warmup
        _ = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 1, 0)
        _ = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 2, 0)

        sc_times = [
            float(run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 1, 0).elapsed_us)
            for _ in range(3)
        ]
        av_times = [
            float(run_tier(self.lib, X_init, N, K_live, epochs, dirty, 1, 2, 0).elapsed_us)
            for _ in range(3)
        ]
        speedup = statistics.median(sc_times) / statistics.median(av_times)
        self.assertGreater(speedup, 2.0, f"Expected >2.0x SIMD speedup, got {speedup:.2f}x")


if __name__ == "__main__":
    unittest.main()
