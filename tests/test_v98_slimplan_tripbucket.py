"""Unit and differential tests for GNO v9.8 (GNO-V98-SLIMPLAN-TRIPBUCKET-OCCMASK-OS-IR)."""
from __future__ import annotations

import unittest

from experiments.v98_slimplan_tripbucket_os.experiment import (
    build_benchmark_streams,
    make_stream_common_prefix_cycle_burst,
    make_stream_hetero_trip_bucket_cycle_burst,
    make_stream_postprefix_narrow_occ_tx,
    make_stream_scan_thrash,
)
from experiments.v98_slimplan_tripbucket_os.runtime import (
    CU_SRC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V90_UNIFIED_NOCACHE,
    MODE_M2_V93_COSTMODEL_JIT,
    MODE_M3_V97_REG4SCC_DIRECT,
    MODE_M4_V98_SLIMPLAN_BUCKET,
    PreparedStream,
    default_policy,
    pure_python_stream_oracle,
)


class TestV98SlimPlanTripBucket(unittest.TestCase):
    def test_bit_exact_all_21_streams_all_modes_and_tiers(self) -> None:
        pol = default_policy()
        cases = build_benchmark_streams()
        self.assertEqual(len(cases), 21)
        for sc in cases:
            exp_sx, exp_mx = pure_python_stream_oracle(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
            ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
            for tier in ("native", "avx2", "scalar"):
                for mode in (
                    MODE_M0_SCALAR_SERIAL,
                    MODE_M1_V90_UNIFIED_NOCACHE,
                    MODE_M2_V93_COSTMODEL_JIT,
                    MODE_M3_V97_REG4SCC_DIRECT,
                    MODE_M4_V98_SLIMPLAN_BUCKET,
                ):
                    r = ps.run(mode, policy=pol, tier=tier)
                    self.assertEqual(r.stream_xor_64, exp_sx, f"stream_xor mismatch on {sc.name} tier={tier} mode={mode}")
                    self.assertEqual(r.final_mem_xor_64, exp_mx, f"mem_xor mismatch on {sc.name} tier={tier} mode={mode}")

    def test_innovation_a_slimplan_bytes_saved_and_churn(self) -> None:
        sc = make_stream_scan_thrash(n_cycles=4, B=128)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        pol = default_policy()
        r3 = ps.run(MODE_M3_V97_REG4SCC_DIRECT, policy=pol, tier="native")
        r4 = ps.run(MODE_M4_V98_SLIMPLAN_BUCKET, policy=pol, tier="native")
        self.assertEqual(r3.stream_xor_64, r4.stream_xor_64)
        self.assertEqual(r3.final_mem_xor_64, r4.final_mem_xor_64)
        self.assertEqual(r3.slim_plan_bytes_saved, 0)
        self.assertGreater(r4.slim_plan_bytes_saved, 500_000)

    def test_innovation_b1_hetero_trip_bucket_telemetry(self) -> None:
        sc = make_stream_hetero_trip_bucket_cycle_burst(n_dispatches=16, B=256)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        pol = default_policy()
        r3 = ps.run(MODE_M3_V97_REG4SCC_DIRECT, policy=pol, tier="native")
        r4 = ps.run(MODE_M4_V98_SLIMPLAN_BUCKET, policy=pol, tier="native")
        self.assertEqual(r3.stream_xor_64, r4.stream_xor_64)
        self.assertEqual(r3.final_mem_xor_64, r4.final_mem_xor_64)
        self.assertEqual(r3.trip_bucket_dispatches, 0)
        self.assertEqual(r4.trip_bucket_dispatches, 64)
        self.assertGreater(r4.trip_bucket_passes_saved, 150)

    def test_innovation_b2_common_prefix_collapse_telemetry(self) -> None:
        sc = make_stream_common_prefix_cycle_burst(n_dispatches=16, B=256)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        pol = default_policy()
        r3 = ps.run(MODE_M3_V97_REG4SCC_DIRECT, policy=pol, tier="native")
        r4 = ps.run(MODE_M4_V98_SLIMPLAN_BUCKET, policy=pol, tier="native")
        self.assertEqual(r3.stream_xor_64, r4.stream_xor_64)
        self.assertEqual(r3.final_mem_xor_64, r4.final_mem_xor_64)
        self.assertEqual(r3.common_prefix_collapses, 0)
        self.assertEqual(r4.common_prefix_collapses, 16)
        self.assertEqual(r4.trip_bucket_dispatches, 0)  # Must not thrash 4-slot LRU on 8 distinct trips

    def test_innovation_c_postprefix_narrow_occ_mask_and_toggle(self) -> None:
        sc = make_stream_postprefix_narrow_occ_tx(n_dispatches=16, B=256)
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        r_on = ps.run(MODE_M4_V98_SLIMPLAN_BUCKET, policy=default_policy(enable_occ_narrow_mask=1), tier="native")
        r_off = ps.run(MODE_M4_V98_SLIMPLAN_BUCKET, policy=default_policy(enable_occ_narrow_mask=0), tier="native")
        self.assertEqual(r_on.stream_xor_64, r_off.stream_xor_64)
        self.assertEqual(r_on.final_mem_xor_64, r_off.final_mem_xor_64)
        self.assertEqual(r_off.occ_narrow_elems_saved, 0)
        self.assertGreater(r_on.occ_narrow_elems_saved, 100_000)

    def test_cuda_megakernel_honesty_marker(self) -> None:
        text = CU_SRC.read_text()
        self.assertIn("physical_gpu_ready = false", text)


if __name__ == "__main__":
    unittest.main()
