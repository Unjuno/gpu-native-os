"""Regression & formal/differential tests for GPU-Native OS v8.9 (GNO-CONTINUOUS-PHASE-OS)."""
import os
import unittest

import numpy as np

from experiments.v87.arch_coopt_experiment import ArchWorkload, build_workload
from experiments.v88.hybrid_compiler_experiment import permute_workload
from experiments.v89.continuous_phase_experiment import (
    MULTIPHASE_STREAMS,
    PhysicsResidualCompiler,
    build_multiphase_stream,
    ensure_lib_v89,
    eval_multiphase_c,
    extract_continuous_features,
    python_multiphase_oracle,
    run_experiment,
)


class TestV89ContinuousPhaseOS(unittest.TestCase):
    def test_permutation_invariance_1_to_4_hop(self):
        wl = ArchWorkload("perm_test", "holdout", 64, 8, "block_diag", 8, 256, 0.30, 5, 6, 0.50, 9901)
        wb_orig = build_workload(wl)
        wb_perm = permute_workload(wb_orig, seed=12345)
        f_orig = extract_continuous_features(wb_orig)
        f_perm = extract_continuous_features(wb_perm)
        for key in ("u1", "u2", "u3", "u4", "u8_est", "growth_23", "growth_34", "exp_fill_ratio"):
            self.assertAlmostEqual(f_orig[key], f_perm[key], places=12, msg=f"Mismatch on {key}")

    def test_atomic_layout_hotswap_bit_exact_oracle(self):
        """Force alternating c=0/1, u=0/1, d=8/1/4/2 across phases and prove bit-exact mod-2^64 state."""
        lib89 = ensure_lib_v89()
        sb = build_multiphase_stream(MULTIPHASE_STREAMS[1])  # 4-phase stream
        oracle_digest = python_multiphase_oracle(sb)

        forced_seqs = [
            [(8, 32, 0, 0), (1, 64, 1, 1), (4, 16, 0, 1), (2, 8, 1, 0)],
            [(1, 8, 1, 1), (8, 64, 0, 0), (2, 32, 1, 0), (4, 16, 0, 1)],
        ]
        for seq in forced_seqs:
            res = eval_multiphase_c(lib89, sb, seq, trials=2)
            self.assertEqual(res["digest"], oracle_digest, f"Bit mismatch on hot-swap sequence {seq}")
            self.assertEqual(res["layout_swaps"], 3, "Expected 3 atomic layout hot-swaps")
            self.assertGreater(res["hotswap_bytes"], 0)

    def test_v89_csv_and_compiler_dominance(self):
        s = run_experiment()
        self.assertEqual(s["oracle_mismatches"], 0)
        self.assertEqual(s["stream_mismatches"], 0)
        g = s["geomeans"]
        xr = s["max_regrets"]
        # Physics-informed continuous compiler (B=36) must beat v8.7, v8.8, and Pure-ML GP on Unseen Holdout
        self.assertLess(g["phys36"], g["v87"])
        self.assertLess(g["phys36"], g["v88"])
        self.assertLess(g["phys36"], g["pure_gp"])
        self.assertLess(xr["phys36"], 15.0)
        self.assertTrue(os.path.exists("experiments/v89/continuous-compiler-v89.csv"))
        self.assertTrue(os.path.exists("experiments/v89/multiphase-hotswap-v89.csv"))


if __name__ == "__main__":
    unittest.main()
