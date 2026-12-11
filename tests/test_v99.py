"""Unit and verification tests for GPU-Native OS v9.9 (GNO-TILED-AOSOA-EPOCH-REKEY-122BIT)."""
from __future__ import annotations

import statistics
import unittest

from experiments.v99.aosoa_rekey_experiment import (
    load_v99_lib,
    make_init_state,
    python_v99_oracle,
    run_part_a_equivalence_matrix,
    run_tier,
)


class TestV99AoSoARekey(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v99_lib()

    def test_bit_exact_equivalence_rowmajor_aosoa_scalar_and_simd(self) -> None:
        rows = run_part_a_equivalence_matrix(self.lib)
        by_key = {(r["tier"], r["fault_mode"]): r for r in rows}

        static_fault_modes = (
            "none",
            "single_word_64bit_burst",
            "two_word_same_row",
            "four_corner_same_mask",
            "four_corner_msb_involution",
            "forged_tag_a_bypass_test",
        )

        # Row-major SIMD (tier 1), AoSoA scalar (tier 2), AoSoA SIMD (tier 3), and AoSoA rekey SIMD (tier 4)
        # must be 100% bit-exact across all non-replay fault modes
        for fm in static_fault_modes:
            r_rm = by_key[("T2a122_rowmajor_full_simd", fm)]
            r_sc = by_key[("T2a122_aosoa_scalar", fm)]
            r_as = by_key[("T2a122_aosoa_full_simd", fm)]
            r_rk = by_key[("T2a122_aosoa_rekey_simd", fm)]

            self.assertEqual(r_rm["aosoa_used"], 0)
            self.assertEqual(r_sc["aosoa_used"], 1)
            self.assertEqual(r_sc["avx512_ifma_used"], 0)
            self.assertEqual(r_as["aosoa_used"], 1)
            self.assertEqual(r_as["avx512_ifma_used"], 1)
            self.assertEqual(r_as["rekey_used"], 0)
            self.assertEqual(r_rk["aosoa_used"], 1)
            self.assertEqual(r_rk["avx512_ifma_used"], 1)
            self.assertEqual(r_rk["rekey_used"], 1)
            self.assertEqual(r_rk["rekey_count"], 16)

            for r in (r_sc, r_as, r_rk):
                self.assertEqual(r["auth_bits"], 122)
                self.assertEqual(r["output_digest_hex"], r_rm["output_digest_hex"])
                self.assertEqual(r["faults_repaired"], r_rm["faults_repaired"])
                self.assertEqual(r["uncorrectable_detected"], r_rm["uncorrectable_detected"])
                self.assertEqual(r["oracle_match"], r_rm["oracle_match"])
                self.assertEqual(r["silent_corruption"], r_rm["silent_corruption"])

            if fm in ("none", "single_word_64bit_burst"):
                self.assertEqual(r_as["oracle_match"], 1)
                self.assertEqual(r_as["silent_corruption"], 0)
            else:
                self.assertGreaterEqual(r_as["uncorrectable_detected"], 1)
                self.assertEqual(r_as["silent_corruption"], 0)

    def test_stale_epoch_replay_caught_only_by_rekey_tiers(self) -> None:
        rows = run_part_a_equivalence_matrix(self.lib)
        by_key = {(r["tier"], r["fault_mode"]): r for r in rows}

        # Static-pad tiers (0..3) MUST be silently bypassed (det=0, sil=1)
        for tier in (
            "T2p_rowmajor_unkeyed",
            "T2a122_rowmajor_full_simd",
            "T2a122_aosoa_scalar",
            "T2a122_aosoa_full_simd",
        ):
            r = by_key[(tier, "stale_epoch_replay_attack")]
            self.assertEqual(r["rekey_used"], 0)
            self.assertEqual(r["uncorrectable_detected"], 0)
            self.assertEqual(r["oracle_match"], 0)
            self.assertEqual(r["silent_corruption"], 1)

        # Epoch-rekeyed tiers (4..5) MUST deterministically catch it (det>=1, sil=0)
        for tier in (
            "T2a122_aosoa_rekey_simd",
            "T2a122_aosoa_rekey_adaptive_S8_S1",
        ):
            r = by_key[(tier, "stale_epoch_replay_attack")]
            self.assertEqual(r["rekey_used"], 1)
            self.assertGreaterEqual(r["uncorrectable_detected"], 1)
            self.assertEqual(r["silent_corruption"], 0)

    def test_non_multiple_of_8_shapes_and_16_random_keys(self) -> None:
        # Exercise N % 8 != 0, K_live % 8 != 0, and >1024-column fold in AoSoA
        for N, K_live in ((19, 37), (11, 1035)):
            X_init = make_init_state(N, K_live, seed=9910 + N + K_live)
            oracle = python_v99_oracle(X_init, N, K_live, epochs=8, dirty_per_epoch=4)
            for fm in (0, 1, 2, 3, 4, 6, 7):
                r_rm = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 1, fm)
                r_sc = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 2, fm)
                r_as = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 3, fm)
                r_rk = run_tier(self.lib, X_init, N, K_live, 8, 4, 4, 4, fm)

                self.assertEqual(int(r_sc.output_digest), int(r_rm.output_digest))
                self.assertEqual(int(r_as.output_digest), int(r_rm.output_digest))
                self.assertEqual(int(r_as.faults_repaired), int(r_rm.faults_repaired))
                self.assertEqual(int(r_as.uncorrectable_detected), int(r_rm.uncorrectable_detected))

                if fm in (0, 1):
                    self.assertEqual(int(r_as.output_digest), oracle)
                    self.assertEqual(int(r_rk.output_digest), oracle)
                elif fm == 7:
                    # Static tiers bypassed; rekey tier catches replay
                    self.assertEqual(int(r_rm.uncorrectable_detected), 0)
                    self.assertEqual(int(r_sc.uncorrectable_detected), 0)
                    self.assertEqual(int(r_as.uncorrectable_detected), 0)
                    self.assertNotEqual(int(r_as.output_digest), oracle)
                    self.assertGreaterEqual(int(r_rk.uncorrectable_detected), 1)
                else:
                    self.assertEqual(int(r_rk.output_digest), int(r_rm.output_digest))
                    self.assertGreaterEqual(int(r_rk.uncorrectable_detected), 1)

        # Verify stale_epoch_replay_attack across 16 distinct random key pairs
        N, K_live, epochs, dirty, scrub_iv = 35, 67, 8, 4, 4
        X_init = make_init_state(N, K_live, seed=9909)
        oracle = python_v99_oracle(X_init, N, K_live, epochs, dirty)
        for idx in range(16):
            k0 = (0xA5A5A5A512345678 ^ (idx * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            k1 = (0xFEDCBA9876543210 ^ (idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
            r_clean = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 4, 0, k0, k1)
            self.assertEqual(int(r_clean.output_digest), oracle)

            r_static = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 3, 7, k0, k1)
            r_rekey = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 4, 7, k0, k1)
            r_adapt = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 5, 7, k0, k1)

            self.assertEqual(int(r_static.uncorrectable_detected), 0)
            self.assertNotEqual(int(r_static.output_digest), oracle)
            self.assertGreaterEqual(int(r_rekey.uncorrectable_detected), 1)
            self.assertGreaterEqual(int(r_adapt.uncorrectable_detected), 1)

    def test_boundary_fault_storm_8_of_8_survival_adaptive_s8_s1(self) -> None:
        N, K_live, epochs, dirty = 64, 128, 64, 8
        X_init = make_init_state(N, K_live, seed=9905)
        oracle = python_v99_oracle(X_init, N, K_live, epochs, dirty)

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
        self.assertEqual(int(res_s1.rekey_count), 64)

        # Reactive T2a122_aosoa_rekey_adaptive_S8_S1 repairs 8/8 with far fewer scrubs
        res_ad = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 5, 5)
        self.assertEqual(int(res_ad.avx512_ifma_used), 1)
        self.assertEqual(int(res_ad.aosoa_used), 1)
        self.assertEqual(int(res_ad.rekey_used), 1)
        self.assertEqual(int(res_ad.auth_bits), 122)
        self.assertEqual(int(res_ad.faults_repaired), 8)
        self.assertEqual(int(res_ad.uncorrectable_detected), 0)
        self.assertEqual(int(res_ad.output_digest), oracle)
        self.assertEqual(int(res_ad.rekey_count), 64)
        self.assertLess(int(res_ad.scrub_count), int(res_s1.scrub_count))

    def test_aosoa_simd_speedup_over_rowmajor_v98_at_4mb_s8(self) -> None:
        N, K_live, epochs, dirty = 512, 1024, 64, 16
        X_init = make_init_state(N, K_live, seed=9907)

        # Warmup
        for _ in range(2):
            _ = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 1, 0)
            _ = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 3, 0)
            _ = run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 4, 0)

        rm_samples, aosoa_samples, rekey_samples = [], [], []
        for _ in range(5):
            rm_samples.append(float(run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 1, 0).elapsed_us))
            aosoa_samples.append(float(run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 3, 0).elapsed_us))
            rekey_samples.append(float(run_tier(self.lib, X_init, N, K_live, epochs, dirty, 8, 4, 0).elapsed_us))

        t_rm = statistics.median(rm_samples)
        t_aosoa = statistics.median(aosoa_samples)
        t_rekey = statistics.median(rekey_samples)

        speedup_aosoa = t_rm / t_aosoa
        speedup_rekey = t_rm / t_rekey
        self.assertGreater(
            speedup_aosoa,
            1.15,
            f"Expected >1.15x AoSoA SIMD speedup over row-major v9.8 at 4 MB s8, got {speedup_aosoa:.2f}x",
        )
        self.assertGreater(
            speedup_rekey,
            1.10,
            f"Expected >1.10x AoSoA+Rekey SIMD speedup over row-major v9.8 at 4 MB s8, got {speedup_rekey:.2f}x",
        )


if __name__ == "__main__":
    unittest.main()
