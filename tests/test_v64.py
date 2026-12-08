"""Unit tests for GPU-Native OS v6.4 (`GNO-ADAPT16`)."""
import unittest

import numpy as np

from experiments.v63.runtime import GnoV63NativeKernel
from experiments.v64.experiment import (
    FIXED_KNOBS_V64,
    build_feature_matrices_v64,
    enumerate_configs_v64,
    run_bandit_search_v64,
)
from experiments.v64.runtime import GnoV64NativeKernel, eval_adapt16_python_oracle


class TestV64Adapt16(unittest.TestCase):
    def test_oracle_bit_exactness_and_soa_25pct_reduction(self) -> None:
        # Single-active-pool discipline: run k63 first and close before opening k64
        r63_by_reg = {}
        k63 = GnoV63NativeKernel()
        try:
            for reg in (0, 1, 2):
                r63_by_reg[reg] = k63.run_fuse16_bench(
                    "v63_fuse16_avx512", 2, 4096, reg, 4001,
                    {"bucket_way": 16, "load_factor_pct": 80, "prefetch_dist": 4, "rec_m4_mode": 1},
                )
        finally:
            k63.close()

        k64 = GnoV64NativeKernel()
        try:
            for reg in (0, 1, 2):
                orc = eval_adapt16_python_oracle(n_ops=4096, regime=reg, seed=4001)
                r63 = r63_by_reg[reg]
                for pf_mode in (0, 1, 2):
                    cfg = dict(FIXED_KNOBS_V64, bucket_way=16, load_factor_pct=80, adapt_pf_mode=pf_mode)
                    r64 = k64.run_adapt16_bench("v64_adapt16_avx512", 2, 4096, reg, 4001, cfg)
                    self.assertEqual(r64["read_xor_64"], orc["read_xor_64"])
                    self.assertEqual(r64["ipc_xor_64"], orc["ipc_xor_64"])
                    self.assertEqual(r64["recovered_xor_64"], orc["recovered_xor_64"])
                    self.assertEqual(r64["fault_cnt"], orc["fault_cnt"])
                    self.assertEqual(r64["cap_fault_cnt"], orc["cap_fault_cnt"])
                    self.assertEqual(r64["read_xor_64"], r63["read_xor_64"])
                    self.assertEqual(r64["ipc_xor_64"], r63["ipc_xor_64"])
                    self.assertEqual(r64["recovered_xor_64"], r63["recovered_xor_64"])
                    # Exact 25% checkpoint byte reduction (12B/rec SoA vs 16B/rec AoS)
                    self.assertEqual(r64["written_bytes"] * 4, r63["written_bytes"] * 3)
                    self.assertEqual(r64["retained_bytes"] * 4, r63["retained_bytes"] * 3)
        finally:
            k64.close()

    def test_per_asid_adaptive_prefetch_telemetry(self) -> None:
        k64 = GnoV64NativeKernel()
        try:
            cfg = dict(FIXED_KNOBS_V64, bucket_way=16, load_factor_pct=80, adapt_pf_mode=2)
            r_hot = k64.run_adapt16_bench("v64_adapt16_avx512", 2, 184_320, 2, 4001, cfg)
            self.assertEqual(r_hot["asid_pf_enabled_p0"], 0)
            self.assertEqual(r_hot["asid_pf_enabled_p1"], 0)
            self.assertEqual(r_hot["asid_pf_enabled_rec"], 0)

            r_sparse = k64.run_adapt16_bench("v64_adapt16_avx512", 2, 184_320, 1, 4001, cfg)
            self.assertEqual(r_sparse["asid_pf_enabled_p0"], 5)
            self.assertEqual(r_sparse["asid_pf_enabled_p1"], 15)
            self.assertEqual(r_sparse["asid_pf_enabled_rec"], 15)

            r_mixed = k64.run_adapt16_bench("v64_adapt16_avx512", 2, 184_320, 0, 4001, cfg)
            self.assertGreater(r_mixed["asid_pf_enabled_p0"], 0)
            self.assertLess(r_mixed["asid_pf_enabled_p0"], 5)
            self.assertGreater(r_mixed["asid_pf_enabled_p1"], 0)
            self.assertLess(r_mixed["asid_pf_enabled_p1"], 15)
        finally:
            k64.close()

    def test_qr_spectral_and_bandit_balanced_warmstart(self) -> None:
        cfgs = enumerate_configs_v64()
        self.assertEqual(len(cfgs), 648)
        phi_qr, phi_oh, meta = build_feature_matrices_v64(cfgs)
        self.assertEqual(phi_qr.shape, (648, 11))
        self.assertEqual(phi_oh.shape, (648, 19))
        self.assertLess(meta["orth_err"], 1e-12)
        self.assertAlmostEqual(meta["kappa2"], 1.0, places=6)

        k64 = GnoV64NativeKernel()
        try:
            best_idx, wall_ms, dist, trace = run_bandit_search_v64(
                k64, cfgs, phi_qr, "mm_nig_ts_v64", seed=4001, workers=2, n_train=46_080, budget=18
            )
            self.assertTrue(0 <= best_idx < 648)
            self.assertEqual(dist, 9)
            self.assertEqual(len(trace), 18)
            # First 4 pairs (steps 1,3,5,7) must be balanced: 2 bw=8 + 2 bw=16
            init_bws = [trace[i]["bucket_way"] for i in (0, 2, 4, 6)]
            self.assertEqual(init_bws.count(8), 2)
            self.assertEqual(init_bws.count(16), 2)
            self.assertLess(wall_ms, 5000.0)
        finally:
            k64.close()


if __name__ == "__main__":
    unittest.main()
