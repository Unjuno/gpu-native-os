"""Unit tests for GNO-OS-V85-L1L2-PLAN-HIERARCHY."""

from __future__ import annotations

import unittest

from experiments.v85_l1l2_plan_hierarchy.experiment import (
    ALL_MODES,
    DEFAULT_SEED,
    build_schedules,
    run_full_experiment,
    run_mutant_kill_suite,
)
from experiments.v85_l1l2_plan_hierarchy.runtime import (
    GNO_V85_MODE_M1_V84_L1_ONLY_8,
    GNO_V85_MODE_M2_FLAT_L1_32,
    GNO_V85_MODE_M3_L1_8_L2_32_DIRECT,
    GNO_V85_MODE_M4_L1_8_L2_32_PROMOTE,
    HierarchyPolicy,
    V85Runtime,
    python_oracle_trace,
    verify_sympy_l1l2_equivalence,
)


class TestV85L1L2PlanHierarchy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = V85Runtime()
        cls.schedules = build_schedules(seed=DEFAULT_SEED)
        cls.pol = HierarchyPolicy(scan_miss_thresh=4, l2_promote_thresh=2, l2_use_mru_on_scan=0)

    def test_1_sympy_l1l2_equivalence_proof(self) -> None:
        ok, backend = verify_sympy_l1l2_equivalence()
        self.assertTrue(ok, f"Formal proof failed ({backend})")

    def test_2_exact_oracle_parity_all_schedules_and_modes(self) -> None:
        for sched in self.schedules:
            oracle_h = python_oracle_trace(sched.init_state, sched.mat_bank, sched.steps)
            for mode in ALL_MODES:
                st = self.rt.run_trace(
                    sched.init_state, sched.mat_bank, sched.n_mats, sched.steps,
                    mode=mode, policy=self.pol, reset_before=True,
                )
                self.assertEqual(st.final_state_hash, oracle_h, f"Hash mismatch on {sched.name} mode={mode}")

    def test_3_l1l2_hierarchy_memory_and_32prog_hit_rate(self) -> None:
        kb_flat32 = self.rt.mode_cache_kb(GNO_V85_MODE_M2_FLAT_L1_32)
        kb_l1l2 = self.rt.mode_cache_kb(GNO_V85_MODE_M3_L1_8_L2_32_DIRECT)
        # Compact L1(8)+L2(32) must be at least 3x smaller than flat L1(32)
        self.assertGreater(kb_flat32 / kb_l1l2, 3.0)

        h32 = self.schedules[2]  # holdout_32prog_sparse_burst
        st_m1 = self.rt.run_trace(
            h32.init_state, h32.mat_bank, h32.n_mats, h32.steps,
            mode=GNO_V85_MODE_M1_V84_L1_ONLY_8, policy=self.pol, reset_before=True,
        )
        st_m3 = self.rt.run_trace(
            h32.init_state, h32.mat_bank, h32.n_mats, h32.steps,
            mode=GNO_V85_MODE_M3_L1_8_L2_32_DIRECT, policy=self.pol, reset_before=True,
        )
        # M3 achieves 32 cold misses + 32 hits (50% overall, 100% steady-state)
        self.assertEqual(st_m3.full_misses, 32)
        self.assertEqual(st_m3.l1_hits + st_m3.l2_hits, 32)
        self.assertGreater(st_m1.full_misses, st_m3.full_misses)

    def test_4_honest_dense_l2_bypass_and_l2_version_invalidation(self) -> None:
        # Dense 32-dirty programs must cleanly bypass L2
        dense16 = self.schedules[3]
        st_d = self.rt.run_trace(
            dense16.init_state, dense16.mat_bank, dense16.n_mats, dense16.steps,
            mode=GNO_V85_MODE_M3_L1_8_L2_32_DIRECT, policy=self.pol, reset_before=True,
        )
        self.assertEqual(st_d.l2_hits, 0)
        self.assertGreater(st_d.l2_dense_bypasses, 0)

        # Cross-level L2 version invalidation on train_hot6_plus_20warm_faults
        warm = self.schedules[1]
        st_w = self.rt.run_trace(
            warm.init_state, warm.mat_bank, warm.n_mats, warm.steps,
            mode=GNO_V85_MODE_M4_L1_8_L2_32_PROMOTE, policy=self.pol, reset_before=True,
        )
        self.assertEqual(st_w.version_invalidations, 1)

    def test_5_four_mutant_kill_suite(self) -> None:
        res = run_mutant_kill_suite(self.rt, self.schedules[1], self.pol)
        self.assertEqual(len(res), 4)
        for name, killed in res.items():
            self.assertTrue(killed, f"Mutant survived: {name}")

    def test_6_mini_experiment_pipeline(self) -> None:
        summary = run_full_experiment(seed=DEFAULT_SEED, samples=2, search_budget=6, csv_path=None)
        self.assertEqual(summary["oracle_matches"], 20)
        self.assertEqual(summary["oracle_total"], 20)
        self.assertEqual(summary["mutants_killed"], 4)
        self.assertFalse(summary["physical_gpu_ready"])


if __name__ == "__main__":
    unittest.main()
