"""Unit and adversarial property tests for GPU-Native OS v9.6 (GNO-KEYED-MAC-BFT-TIER)."""
from __future__ import annotations

import unittest
from pathlib import Path

from experiments.v96.keyed_mac_experiment import (
    load_v96_lib,
    make_init_state,
    python_v96_oracle,
    run_part_a_adversarial_matrix,
    run_tier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV96KeyedMacBftTier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v96_lib()

    def test_msb_involution_falsifies_mod2_64_and_passes_mersenne61(self) -> None:
        rows = run_part_a_adversarial_matrix(self.lib)
        by_key = {(r["tier"], r["fault_mode"]): r for r in rows}

        # Clean execution matches exact scalar Python oracle for both tiers
        for tier in ("T2p_mod2_64_unkeyed", "T2a_mersenne61_mac"):
            r0 = by_key[(tier, "none")]
            self.assertEqual(r0["oracle_match"], 1)
            self.assertEqual(r0["silent_corruption"], 0)
            self.assertEqual(r0["ecc_meta_bytes"], 2048)

            # Single-word 64-bit burst is self-healed to exact oracle state
            r1 = by_key[(tier, "single_word_64bit_burst")]
            self.assertEqual(r1["faults_repaired"], 1)
            self.assertEqual(r1["uncorrectable_detected"], 0)
            self.assertEqual(r1["oracle_match"], 1)
            self.assertEqual(r1["silent_corruption"], 0)

            # 2-word same-row and 4-corner generic mask are detected with 0 silent corruption
            for fm in ("two_word_same_row", "four_corner_same_mask"):
                rf = by_key[(tier, fm)]
                self.assertGreaterEqual(rf["uncorrectable_detected"], 1)
                self.assertEqual(rf["silent_corruption"], 0)

        # Honest falsification of Z/2^64Z odd-weight sum on 4-corner MSB-only fault (0x8000000000000000)
        t2p_msb = by_key[("T2p_mod2_64_unkeyed", "four_corner_msb_involution")]
        self.assertEqual(t2p_msb["uncorrectable_detected"], 0)
        self.assertEqual(t2p_msb["oracle_match"], 0)
        self.assertEqual(t2p_msb["silent_corruption"], 1)

        # Prime-field F_{2^61-1} keyed MAC eliminates the MSB involution completely
        t2a_msb = by_key[("T2a_mersenne61_mac", "four_corner_msb_involution")]
        self.assertGreaterEqual(t2a_msb["uncorrectable_detected"], 1)
        self.assertEqual(t2a_msb["silent_corruption"], 0)

    def test_mersenne61_msb_detection_across_random_keys(self) -> None:
        N, K_live, epochs, dirty, scrub_iv = 32, 64, 8, 4, 4
        X_init = make_init_state(N, K_live, seed=9609)
        oracle_digest = python_v96_oracle(X_init, N, K_live, epochs, dirty)

        for idx in range(16):
            k0 = (0xA5A5A5A512345678 ^ (idx * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            k1 = (0xFEDCBA9876543210 ^ (idx * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
            res_clean = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 1, 0, k0, k1)
            self.assertEqual(int(res_clean.output_digest), oracle_digest)

            res_msb = run_tier(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 1, 4, k0, k1)
            self.assertGreaterEqual(int(res_msb.uncorrectable_detected), 1)
            self.assertNotEqual(int(res_msb.output_digest), oracle_digest)

    def test_cuda_shmem_reference_kernel_present_and_annotated(self) -> None:
        cu_path = REPO_ROOT / "experiments" / "v96" / "gno_v96_t2a_shmem_persistent.cu"
        self.assertTrue(cu_path.exists())
        src = cu_path.read_text(encoding="utf-8")
        self.assertIn("gno_v96_t2a_shmem_scrub_kernel", src)
        self.assertIn("extern __shared__ uint64_t s_col[]", src)
        self.assertIn("physical_gpu_ready = false", src)


if __name__ == "__main__":
    unittest.main()
