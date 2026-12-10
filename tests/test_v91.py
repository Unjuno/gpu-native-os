"""Regression & fault-isolation tests for GPU-Native OS v9.1 (GNO-RESILIENT-FORGETTING-OS)."""
import os
import unittest

from experiments.v91.resilient_os_experiment import run_experiment


class TestV91ResilientForgettingOS(unittest.TestCase):
    def test_v91_resilience_and_fault_isolation(self):
        s = run_experiment()
        sm = s["summary"]

        self.assertEqual(sm[("clean_0pct_spikes", "v91_warm_resil")]["outliers_quarantined"], 0)
        self.assertEqual(sm[("clean_0pct_spikes", "v91_cold_resil")]["outliers_quarantined"], 0)
        self.assertLess(
            sm[("clean_0pct_spikes", "v91_warm_resil")]["lc_ph1_reg_pct"],
            sm[("clean_0pct_spikes", "v90_warm_unprot")]["lc_ph1_reg_pct"],
        )

        self.assertEqual(sm[("corrupted_25pct_30x_spikes", "v91_warm_resil")]["outliers_quarantined"], 3)
        self.assertEqual(sm[("corrupted_25pct_30x_spikes", "v91_cold_resil")]["outliers_quarantined"], 3)
        self.assertLess(
            sm[("corrupted_25pct_30x_spikes", "v91_warm_resil")]["lc_cum_us"],
            sm[("corrupted_25pct_30x_spikes", "v90_warm_unprot")]["lc_cum_us"],
        )
        self.assertLess(
            sm[("corrupted_25pct_30x_spikes", "v91_cold_resil")]["lc_cum_us"],
            sm[("corrupted_25pct_30x_spikes", "v90_cold_unprot")]["lc_cum_us"],
        )
        self.assertLess(
            sm[("corrupted_25pct_30x_spikes", "v91_cold_resil")]["lc_max_reg_pct"],
            sm[("corrupted_25pct_30x_spikes", "v90_cold_unprot")]["lc_max_reg_pct"],
        )

        by_name = {r["scenario"]: r for r in s["rows_fi"]}
        self.assertEqual(by_name["clean_commit_no_fault"]["digest_matches_oracle"], 1)
        self.assertEqual(by_name["uaf_and_cross_actor_attack"]["uaf_rejected"], 64)
        self.assertEqual(by_name["uaf_and_cross_actor_attack"]["cross_rejected"], 64)
        self.assertEqual(by_name["uaf_and_cross_actor_attack"]["digest_matches_oracle"], 1)
        self.assertEqual(by_name["dirty_bitflip_abort_recovery"]["dirty_faults_recovered"], 1)
        self.assertEqual(by_name["dirty_bitflip_abort_recovery"]["digest_matches_oracle"], 1)
        self.assertEqual(by_name["nondirty_silent_bitflip_scope_boundary"]["digest_matches_oracle"], 0)
        self.assertEqual(by_name["nondirty_silent_bitflip_scope_boundary"]["silent_nondirty_detected"], 1)

        self.assertTrue(os.path.exists("experiments/v91/forgetting-resilience-v91.csv"))
        self.assertTrue(os.path.exists("experiments/v91/fault-isolation-v91.csv"))


if __name__ == "__main__":
    unittest.main()
