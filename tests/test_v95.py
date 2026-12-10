"""Regression, algebraic property, and CUDA-reference structure tests for v9.5."""
from pathlib import Path
import unittest

from experiments.v95.t2p_formal_and_roofline import (
    run_part_a_algebraic_verification,
    run_part_b_analytical_hbm_roofline,
)


class TestV95CudaT2pPersistent(unittest.TestCase):
    def test_algebraic_theorems_zero_missed_detections(self) -> None:
        rows = run_part_a_algebraic_verification(trials_per_theorem=400, seed=95001)
        self.assertEqual(len(rows), 4)
        for r in rows:
            self.assertEqual(r["missed_silent"], 0, msg=f"Failed {r['theorem']}")
            self.assertEqual(r["pass_rate_pct"], 100.0)

    def test_analytical_hbm_roofline_invariants_and_honest_flag(self) -> None:
        rows = run_part_b_analytical_hbm_roofline()
        for r in rows:
            # Must honestly mark that physical GPU was NOT measured
            self.assertEqual(r["is_measured_gpu"], 0)
        h100_1g = {
            r["policy"]: r
            for r in rows
            if r["gpu_model_analytical"] == "H100_SXM5_analytical"
            and r["state_shape"] == "1GB_8192x16384"
        }
        # At 1GB (8192x16384), T2+ metadata is only 262,144 B = 0.0244% (4,096x smaller than T3 DMR)
        self.assertEqual(h100_1g["T2p_Adaptive_Storm_29"]["ecc_meta_bytes"], (2 * 8192 + 16384) * 8)
        self.assertAlmostEqual(h100_1g["T2p_Adaptive_Storm_29"]["meta_overhead_pct"], 0.0244, places=3)
        # Adaptive storm (29 scrubs) vs T3 DMR Static S1 (64 scrubs * 2x traffic) -> > 4.4x lower traffic
        self.assertGreater(
            h100_1g["T3_DMR_Static_S1"]["scrub_traffic_mb"]
            / h100_1g["T2p_Adaptive_Storm_29"]["scrub_traffic_mb"],
            4.4,
        )

    def test_cuda_sm80_reference_kernel_contains_required_primitives(self) -> None:
        cu_path = Path(__file__).resolve().parent.parent / "experiments" / "v95" / "gno_v95_t2p_persistent.cu"
        src = cu_path.read_text(encoding="utf-8")
        for token in (
            "cooperative_groups",
            "__shfl_xor_sync",
            "check_capability_dev",
            "gno_v95_t2p_persistent_os_kernel",
            "cur_scrub_interval",
        ):
            self.assertIn(token, src)


if __name__ == "__main__":
    unittest.main()
