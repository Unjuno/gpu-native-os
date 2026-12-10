"""Regression and fault-injection tests for GPU-Native OS v9.3 (GNO-HYBRID-ECC-OS)."""
import unittest

from experiments.v93.hybrid_ecc_experiment import (
    load_v93_lib,
    make_initial_state,
    python_v93_oracle,
    run_part_a_fault_matrix,
    run_part_b_scale_crossover,
    run_single,
)


class TestV93HybridEcc(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v93_lib()

    def test_t2p_closes_four_corner_blind_spots_and_preserves_sec(self) -> None:
        rows = run_part_a_fault_matrix(self.lib)
        by_key = {(r["tier_id"], r["fault_mode_id"]): r for r in rows}

        # Clean exactness across all 5 tiers
        for t in range(5):
            self.assertEqual(by_key[(t, 0)]["oracle_match"], 1)
            self.assertEqual(by_key[(t, 0)]["silent_corruption"], 0)

        # T2 still has the honest 4-corner blind spot for both fault_mode=3 and fault_mode=4
        for fm in (3, 4):
            self.assertEqual(by_key[(2, fm)]["silent_corruption"], 1)
            self.assertEqual(by_key[(2, fm)]["uncorrectable_detected"], 0)

        # T2+ (tier 3) closes BOTH 4-corner blind spots at 3.125% metadata!
        t2p_single = by_key[(3, 1)]
        self.assertEqual(t2p_single["ecc_meta_bytes"], (2 * 64 + 128) * 8)
        self.assertAlmostEqual(t2p_single["meta_overhead_pct"], 3.125, places=3)
        self.assertEqual(t2p_single["faults_repaired"], 1)
        self.assertEqual(t2p_single["oracle_match"], 1)
        self.assertEqual(t2p_single["silent_corruption"], 0)

        # T2+ detects 2-word same-row, 4-corner arbitrary mask, AND 4-corner all-ones mask
        for fm in (2, 3, 4):
            r = by_key[(3, fm)]
            self.assertGreaterEqual(r["uncorrectable_detected"], 1)
            self.assertEqual(r["silent_corruption"], 0)

        # T3 DMR repairs all fault modes at 100% metadata
        for fm in (1, 2, 3, 4):
            self.assertEqual(by_key[(4, fm)]["oracle_match"], 1)
            self.assertEqual(by_key[(4, fm)]["silent_corruption"], 0)

    def test_scale_metadata_and_traffic_dominance(self) -> None:
        rows = run_part_b_scale_crossover(self.lib, trials=2)
        for r in rows:
            self.assertEqual(r["digest_match_all"], 1)

        t2p_16m = [r for r in rows if r["config"] == "S1024x2048_16MB_s1" and r["tier_id"] == 3][0]
        t3_16m = [r for r in rows if r["config"] == "S1024x2048_16MB_s1" and r["tier_id"] == 4][0]
        # 32,768 B / 16,777,216 B = 0.1953% (512x smaller than T3)
        self.assertEqual(t2p_16m["ecc_meta_bytes"], 32768)
        self.assertAlmostEqual(t2p_16m["meta_overhead_pct"], 0.1953, places=3)
        self.assertLess(t2p_16m["traffic_bytes"] * 1.95, t3_16m["traffic_bytes"])

    def test_non_power_of_two_t2p_oracle_exactness(self) -> None:
        N, K_live, epochs, dirty, scrub_iv = 37, 53, 10, 5, 3
        X_init = make_initial_state(N, K_live, seed=93001)
        oracle = python_v93_oracle(X_init, N, K_live, epochs, dirty)
        res_clean = run_single(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 3, 0)
        res_sec = run_single(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 3, 1)
        res_rect = run_single(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 3, 4)
        self.assertEqual(int(res_clean.output_digest), oracle)
        self.assertEqual(res_sec.faults_repaired, 1)
        self.assertEqual(int(res_sec.output_digest), oracle)
        self.assertGreaterEqual(res_rect.uncorrectable_detected, 1)


if __name__ == "__main__":
    unittest.main()
