"""Regression and fault-injection tests for GPU-Native OS v9.2 (GNO-2DXOR-ECC-SCRUB-OS)."""
import unittest

from experiments.v92.ecc_scrub_experiment import (
    load_v92_lib,
    make_initial_state,
    python_v92_oracle,
    run_part_a_fault_matrix,
    run_part_b_pareto,
    run_single,
)


class TestV92EccScrub(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v92_lib()

    def test_fault_matrix_and_honest_blind_spot(self) -> None:
        rows = run_part_a_fault_matrix(self.lib)
        by_key = {(r["tier_id"], r["fault_mode_id"]): r for r in rows}

        # All 4 tiers must match the exact mod-2^64 Python oracle on clean runs
        for t in range(4):
            self.assertEqual(by_key[(t, 0)]["oracle_match"], 1)
            self.assertEqual(by_key[(t, 0)]["silent_corruption"], 0)

        # T0 undo-only suffers silent corruption on all non-dirty fault modes
        for fm in (1, 2, 3):
            self.assertEqual(by_key[(0, fm)]["oracle_match"], 0)
            self.assertEqual(by_key[(0, fm)]["silent_corruption"], 1)

        # T1 1D column parity detects single-word and 2-word same-row, but cannot self-heal
        self.assertEqual(by_key[(1, 1)]["oracle_match"], 0)
        self.assertGreaterEqual(by_key[(1, 1)]["uncorrectable_detected"], 1)
        self.assertGreaterEqual(by_key[(1, 2)]["uncorrectable_detected"], 1)

        # T2 2D-XOR product code: 2.34% metadata (1,536 B vs 65,536 B T3 = 42.7x smaller)
        t2_single = by_key[(2, 1)]
        t3_single = by_key[(3, 1)]
        self.assertEqual(t2_single["ecc_meta_bytes"], (64 + 128) * 8)
        self.assertEqual(t3_single["ecc_meta_bytes"], 64 * 128 * 8)
        self.assertAlmostEqual(t2_single["meta_overhead_pct"], 2.3438, places=3)
        # Bit-exact single-word 64-bit burst self-healing
        self.assertEqual(t2_single["faults_repaired"], 1)
        self.assertEqual(t2_single["oracle_match"], 1)
        self.assertEqual(t2_single["silent_corruption"], 0)

        # T2 detects 2-word same-row corruption for hierarchical rollback escalation
        t2_two = by_key[(2, 2)]
        self.assertEqual(t2_two["oracle_match"], 0)
        self.assertGreaterEqual(t2_two["uncorrectable_detected"], 1)
        self.assertEqual(t2_two["silent_corruption"], 0)

        # Honest mathematical blind spot: 4-corner identical-mask rectangle cancels T2 syndromes
        t2_rect = by_key[(2, 3)]
        self.assertEqual(t2_rect["oracle_match"], 0)
        self.assertEqual(t2_rect["uncorrectable_detected"], 0)
        self.assertEqual(t2_rect["silent_corruption"], 1)

        # T3 full-mirror DMR repairs even the 4-corner rectangle (4 words) at 100% memory cost
        t3_rect = by_key[(3, 3)]
        self.assertEqual(t3_rect["faults_repaired"], 4)
        self.assertEqual(t3_rect["oracle_match"], 1)
        self.assertEqual(t3_rect["silent_corruption"], 0)

    def test_pareto_frontier_exactness_and_metadata_scaling(self) -> None:
        rows = run_part_b_pareto(self.lib, trials=3)
        for r in rows:
            self.assertEqual(r["oracle_match_all"], 1)
        # Verify T2 metadata overhead shrinks from 2.34% at 64x128 to 1.17% at 128x256
        t2_64 = [r for r in rows if r["config"] == "S64x128_scrub4" and r["tier_id"] == 2][0]
        t2_128 = [r for r in rows if r["config"] == "S128x256_scrub4" and r["tier_id"] == 2][0]
        t3_128 = [r for r in rows if r["config"] == "S128x256_scrub4" and r["tier_id"] == 3][0]
        self.assertAlmostEqual(t2_64["meta_overhead_pct"], 2.3438, places=3)
        self.assertAlmostEqual(t2_128["meta_overhead_pct"], 1.1719, places=3)
        self.assertLess(t2_128["traffic_bytes"], t3_128["traffic_bytes"])

    def test_random_size_single_word_repair_oracle_match(self) -> None:
        # Extra non-power-of-two shape check to guarantee no alignment/striding bugs
        N, K_live, epochs, dirty, scrub_iv = 37, 53, 10, 5, 3
        X_init = make_initial_state(N, K_live, seed=92001)
        oracle = python_v92_oracle(X_init, N, K_live, epochs, dirty)
        res = run_single(self.lib, X_init, N, K_live, epochs, dirty, scrub_iv, 2, 1)
        self.assertEqual(res.faults_repaired, 1)
        self.assertEqual(int(res.output_digest), oracle)


if __name__ == "__main__":
    unittest.main()
