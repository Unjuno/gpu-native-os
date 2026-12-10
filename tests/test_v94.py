"""Regression and fault-storm tests for GPU-Native OS v9.4 (GNO-UNIFIED-ADAPTIVE-RESILIENT-OS)."""
import unittest

from experiments.v94.unified_resilient_experiment import (
    load_v94_lib,
    run_part_a_storm_and_composition,
    run_part_b_out_of_l2_adaptive_pareto,
)


class TestV94UnifiedAdaptiveOS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib = load_v94_lib()

    def test_adaptive_controller_storm_survival_and_honest_boundary(self) -> None:
        rows = run_part_a_storm_and_composition(self.lib)
        by_key = {(r["scenario"], r["policy"]): r for r in rows}

        # Zero silent corruptions across ALL 16 policy x scenario combinations
        for r in rows:
            self.assertEqual(r["silent_corruption"], 0)

        # H1: Clean steady state -> Adaptive matches Static_S8 exact scrub count (8 vs 64)
        clean_s1 = by_key[("clean_steady", "Static_S1")]
        clean_s8 = by_key[("clean_steady", "Static_S8")]
        clean_ad = by_key[("clean_steady", "Adaptive_S8_S1")]
        self.assertEqual(clean_ad["scrubs_executed"], clean_s8["scrubs_executed"])
        self.assertLess(clean_ad["scrubs_executed"] * 4, clean_s1["scrubs_executed"])
        self.assertEqual(clean_ad["oracle_match"], 1)

        # H2: Boundary fault storm -> Static_S8 & Static_S4 fail with multi-fault collisions,
        #     whereas Adaptive_S8_S1 snaps s8->s1, repairs 8/8 bursts, relaxes back to s8,
        #     and executes far fewer scrubs than Static_S1!
        storm_s1 = by_key[("boundary_fault_storm", "Static_S1")]
        storm_s8 = by_key[("boundary_fault_storm", "Static_S8")]
        storm_ad = by_key[("boundary_fault_storm", "Adaptive_S8_S1")]
        self.assertEqual(storm_s8["oracle_match"], 0)
        self.assertGreaterEqual(storm_s8["uncorrectable_detected"], 1)
        self.assertEqual(storm_ad["faults_repaired"], 8)
        self.assertEqual(storm_ad["uncorrectable_detected"], 0)
        self.assertEqual(storm_ad["oracle_match"], 1)
        self.assertEqual(storm_ad["final_scrub_interval"], 8)
        self.assertLess(storm_ad["scrubs_executed"], storm_s1["scrubs_executed"] // 2)

        # H3: Honest reactive boundary (mid-window burst inside initial s8 cruise):
        #     Static_S1 survives in-place; Adaptive_S8_S1 detects & escalates cleanly (0 silent)
        mid_s1 = by_key[("midwindow_burst_boundary", "Static_S1")]
        mid_ad = by_key[("midwindow_burst_boundary", "Adaptive_S8_S1")]
        self.assertEqual(mid_s1["oracle_match"], 1)
        self.assertEqual(mid_s1["faults_repaired"], 4)
        self.assertEqual(mid_ad["oracle_match"], 0)
        self.assertGreaterEqual(mid_ad["uncorrectable_detected"], 1)
        self.assertEqual(mid_ad["silent_corruption"], 0)

        # H4: End-to-end 3-layer composition (128 capability attacks + 8-fault storm)
        comp_ad = by_key[("composed_storm_and_caps", "Adaptive_S8_S1")]
        self.assertEqual(comp_ad["caps_rejected"], 128)
        self.assertEqual(comp_ad["faults_repaired"], 8)
        self.assertEqual(comp_ad["uncorrectable_detected"], 0)
        self.assertEqual(comp_ad["oracle_match"], 1)

    def test_out_of_l2_4mb_adaptive_traffic_and_survivability(self) -> None:
        rows = run_part_b_out_of_l2_adaptive_pareto(self.lib, trials=2)
        by_key = {(r["scenario"], r["policy"]): r for r in rows}

        # Clean 4MB: Adaptive matches Static_S8 traffic (way below Static_S1)
        c_s1 = by_key[("clean_steady", "Static_S1")]
        c_ad = by_key[("clean_steady", "Adaptive_S8_S1")]
        self.assertEqual(c_ad["survived_exact"], 1)
        self.assertLess(c_ad["traffic_bytes"] * 4, c_s1["traffic_bytes"])

        # Storm 4MB: Adaptive survives 8/8 with < 50% of Static_S1's traffic, while Static_S8 fails
        s_s1 = by_key[("boundary_fault_storm", "Static_S1")]
        s_s8 = by_key[("boundary_fault_storm", "Static_S8")]
        s_ad = by_key[("boundary_fault_storm", "Adaptive_S8_S1")]
        self.assertEqual(s_s8["survived_exact"], 0)
        self.assertEqual(s_ad["survived_exact"], 1)
        self.assertEqual(s_ad["faults_repaired"], 8)
        self.assertLess(s_ad["traffic_bytes"] * 2, s_s1["traffic_bytes"])


if __name__ == "__main__":
    unittest.main()
