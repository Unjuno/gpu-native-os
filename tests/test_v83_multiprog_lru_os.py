"""Unit tests for GNO-OS-V83-MULTIPROG-LRU."""

from __future__ import annotations

import unittest

from experiments.v83_multiprog_lru_os.experiment import (
    ALL_MODES,
    DEFAULT_SEED,
    build_schedules,
    run_full_experiment,
    run_mutant_kill_suite,
)
from experiments.v83_multiprog_lru_os.runtime import (
    GNO_V83_MODE_M1_V82_SINGLE_SLOT,
    GNO_V83_MODE_M2_DIRECT_MAPPED_8,
    GNO_V83_MODE_M3_LRU_8,
    V83Runtime,
    python_oracle_trace,
    verify_sympy_multiprog_isolation,
)


class TestV83MultiprogLruOs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = V83Runtime()
        cls.schedules = build_schedules(seed=DEFAULT_SEED)

    def test_1_sympy_multiprog_isolation_proof(self) -> None:
        ok, backend = verify_sympy_multiprog_isolation()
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
                    reset_before=True,
                )
                self.assertEqual(
                    st.final_state_hash,
                    oracle_h,
                    f"Hash mismatch on {sched.name} mode={mode}",
                )

    def test_3_alias_conflict_m2_thrash_vs_m3_lru_hits(self) -> None:
        alias_sched = self.schedules[1]  # train_alias_conflict_4prog
        st_m1 = self.rt.run_trace(
            alias_sched.init_state,
            alias_sched.mat_bank,
            alias_sched.n_mats,
            alias_sched.steps,
            mode=GNO_V83_MODE_M1_V82_SINGLE_SLOT,
            reset_before=True,
        )
        st_m2 = self.rt.run_trace(
            alias_sched.init_state,
            alias_sched.mat_bank,
            alias_sched.n_mats,
            alias_sched.steps,
            mode=GNO_V83_MODE_M2_DIRECT_MAPPED_8,
            reset_before=True,
        )
        st_m3 = self.rt.run_trace(
            alias_sched.init_state,
            alias_sched.mat_bank,
            alias_sched.n_mats,
            alias_sched.steps,
            mode=GNO_V83_MODE_M3_LRU_8,
            reset_before=True,
        )
        # M1 and M2 must suffer 100% misses (0 hits) under strided mod-8 aliasing
        self.assertEqual(st_m1.cache_hits, 0)
        self.assertEqual(st_m2.cache_hits, 0)
        # M3 LRU must achieve 11 hits / 5 misses (4 cold + 1 version bump) and 1 version invalidation
        self.assertEqual(st_m3.cache_hits, 11)
        self.assertEqual(st_m3.cache_misses, 5)
        self.assertEqual(st_m3.version_invalidations, 1)
        self.assertEqual(st_m3.cache_evictions, 0)

    def test_4_holdout_working_set_boundary(self) -> None:
        # Holdout 1: 8 programs == 8 slots -> 16 hits / 8 cold misses, 0 evictions
        h8 = self.schedules[2]
        st_h8 = self.rt.run_trace(
            h8.init_state,
            h8.mat_bank,
            h8.n_mats,
            h8.steps,
            mode=GNO_V83_MODE_M3_LRU_8,
            reset_before=True,
        )
        self.assertEqual(st_h8.cache_hits, 16)
        self.assertEqual(st_h8.cache_misses, 8)
        self.assertEqual(st_h8.cache_evictions, 0)

        # Holdout 2: 12 programs cyclic > 8 slots -> honest capacity thrashing (0 hits / 24 misses)
        h12 = self.schedules[3]
        st_h12 = self.rt.run_trace(
            h12.init_state,
            h12.mat_bank,
            h12.n_mats,
            h12.steps,
            mode=GNO_V83_MODE_M3_LRU_8,
            reset_before=True,
        )
        self.assertEqual(st_h12.cache_hits, 0)
        self.assertEqual(st_h12.cache_misses, 24)
        self.assertEqual(st_h12.cache_evictions, 16)

    def test_5_four_mutant_kill_suite(self) -> None:
        alias_sched = self.schedules[1]
        res = run_mutant_kill_suite(self.rt, alias_sched)
        self.assertEqual(len(res), 4)
        for name, killed in res.items():
            self.assertTrue(killed, f"Mutant survived: {name}")

    def test_6_mini_experiment_pipeline(self) -> None:
        summary = run_full_experiment(seed=DEFAULT_SEED, samples=2, csv_path=None)
        self.assertEqual(summary["oracle_matches"], 16)
        self.assertEqual(summary["oracle_total"], 16)
        self.assertEqual(summary["mutants_killed"], 4)
        self.assertFalse(summary["physical_gpu_ready"])


if __name__ == "__main__":
    unittest.main()
