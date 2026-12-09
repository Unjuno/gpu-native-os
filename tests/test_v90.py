"""Regression & verification tests for GPU-Native OS v9.0 (GNO-SELF-BOOTSTRAPPING-OS)."""
import os
import unittest

from experiments.v90.bootstrap_os_experiment import (
    OnlinePhysicsBootstrapOS,
    run_experiment,
)


class TestV90SelfBootstrappingOS(unittest.TestCase):
    def test_cuda_persistent_kernel_contract(self):
        cu_path = "experiments/v90/gno_v90_persistent_os.cu"
        self.assertTrue(os.path.exists(cu_path))
        src = open(cu_path, encoding="utf-8").read()
        for sym in (
            "gno_v90_persistent_os_kernel",
            "gno_device_layout_hotswap",
            "GnoPhaseDesc",
            "GnoPersistentTelemetry",
            "cooperative_groups",
            "grid.sync()",
            "0xcbf29ce484222325ULL",
        ):
            self.assertIn(sym, src, f"Missing required CUDA contract symbol: {sym}")

    def test_v90_cold_boot_and_scale_shift_dominance(self):
        s = run_experiment()
        self.assertEqual(s["oracle_mismatches"], 0)
        cum = s["lifecycle_cum_us"]
        creg = s["lifecycle_cum_regret_pct"]
        self.assertLess(cum["cold_phys"], cum["v87"])
        self.assertLess(cum["cold_phys"], cum["v89_frozen"])
        self.assertLess(cum["cold_phys"], cum["cold_ml"])
        self.assertLess(creg["cold_phys"], 15.0)

        sg = s["scale_geomean_us"]
        sx = s["scale_max_regret_pct"]
        self.assertLess(sg["cold_phys"], sg["v89_frozen"])
        self.assertLess(sg["warm_phys"], sg["v89_frozen"])
        self.assertLess(sx["cold_phys"], 15.0)
        self.assertLess(sx["warm_phys"], 15.0)
        self.assertTrue(os.path.exists("experiments/v90/cold-bootstrap-lifecycle-v90.csv"))
        self.assertTrue(os.path.exists("experiments/v90/scale-shift-extrap-v90.csv"))


if __name__ == "__main__":
    unittest.main()
