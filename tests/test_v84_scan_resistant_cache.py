"""Unit tests for GNO-OS-V84-SCAN-RESISTANT-CACHE."""

from __future__ import annotations

import unittest

from experiments.v84_scan_resistant_cache.experiment import (
    ALL_MODES,
    DEFAULT_SEED,
    build_schedules,
    run_full_experiment,
    run_mutant_kill_suite,
)
from experiments.v84_scan_resistant_cache.runtime import (
    GNO_V84_MODE_M1_V83_LRU_8,
    GNO_V84_MODE_M2_V84_MRU_8,
    GNO_V84_MODE_M3_V84_SLRU_8,
    GNO_V84_MODE_M4_V84_ADAPTIVE,
    CachePolicy,
    V84Runtime,
    python_oracle_trace,
    verify_sympy_policy_invariance,
)


class TestV84ScanResistantCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = V84Runtime()
        cls.schedules = build_schedules(seed=DEFAULT_SEED)
        cls.default_pol = CachePolicy(k_protected=5, promote_hits=1, scan_miss_thresh=4, mru_in_protected=1)

    def test_1_sympy_policy_invariance_proof(self) -> None:
        ok, backend = verify_sympy_policy_invariance()
        self.assertTrue(ok, f"Formal proof failed ({backend})")

    def test_2_exact_oracle_parity_all_schedules_and_modes(self) -> None:
        for sched in self.schedules:
            oracle_h = python_oracle_trace(sched.init_state, sched.mat_bank, sched.steps)
            for mode in ALL_MODES:
                st = self.rt.run_trace(
                    sched.init_state,
                    sched.mat_bank,
                    sched.n_mats,
                    sched.steps,
                    mode=mode,
                    policy=self.default_pol,
                    reset_before=True,
                )
                self.assertEqual(
                    st.final_state_hash,
                    oracle_h,
                    f"Hash mismatch on {sched.name} mode={mode}",
                )

    def test_3_cyclic_overflow_mru_beats_lru(self) -> None:
        cyc = self.schedules[0]  # train_cyclic_overflow_12prog
        st_lru = self.rt.run_trace(
            cyc.init_state, cyc.mat_bank, cyc.n_mats, cyc.steps,
            mode=GNO_V84_MODE_M1_V83_LRU_8, reset_before=True,
        )
        st_mru = self.rt.run_trace(
            cyc.init_state, cyc.mat_bank, cyc.n_mats, cyc.steps,
            mode=GNO_V84_MODE_M2_V84_MRU_8, reset_before=True,
        )
        st_adp = self.rt.run_trace(
            cyc.init_state, cyc.mat_bank, cyc.n_mats, cyc.steps,
            mode=GNO_V84_MODE_M4_V84_ADAPTIVE, policy=self.default_pol, reset_before=True,
        )
        self.assertEqual(st_lru.cache_hits, 0)
        self.assertGreater(st_mru.cache_hits, 10)
        self.assertGreater(st_adp.cache_hits, 10)

    def test_4_hot5_scan_stream_slru_protects_hot_set(self) -> None:
        hot_scan = self.schedules[1]  # train_hot5_plus_scan_stream
        st_lru = self.rt.run_trace(
            hot_scan.init_state, hot_scan.mat_bank, hot_scan.n_mats, hot_scan.steps,
            mode=GNO_V84_MODE_M1_V83_LRU_8, reset_before=True,
        )
        st_slru = self.rt.run_trace(
            hot_scan.init_state, hot_scan.mat_bank, hot_scan.n_mats, hot_scan.steps,
            mode=GNO_V84_MODE_M3_V84_SLRU_8, reset_before=True,
        )
        self.assertGreater(st_slru.cache_hits, st_lru.cache_hits)
        self.assertEqual(st_slru.version_invalidations, 1)

    def test_5_four_mutant_kill_suite(self) -> None:
        res = run_mutant_kill_suite(self.rt, self.schedules[1], self.default_pol)
        self.assertEqual(len(res), 4)
        for name, killed in res.items():
            self.assertTrue(killed, f"Mutant survived: {name}")

    def test_6_mini_experiment_and_search_pipeline(self) -> None:
        summary = run_full_experiment(seed=DEFAULT_SEED, samples=2, search_budget=8, csv_path=None)
        self.assertEqual(summary["oracle_matches"], 25)
        self.assertEqual(summary["oracle_total"], 25)
        self.assertEqual(summary["mutants_killed"], 4)
        self.assertFalse(summary["physical_gpu_ready"])
        self.assertIn("search_comparison", summary)


if __name__ == "__main__":
    unittest.main()
