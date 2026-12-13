"""Unit, oracle, SymPy, row-write reduction, and 4-mutant tests for v8.2."""

from __future__ import annotations

import os
import tempfile
import unittest

from experiments.v82_dirty_inplace_os.experiment import (
    BASE_SEED,
    MODES,
    NUM_STEPS,
    build_workloads,
    run_benchmark,
    run_mutant_kill_suite,
)
from experiments.v82_dirty_inplace_os.runtime import (
    GNO_V82_MODE_V81_HASH_DYADIC,
    GNO_V82_MODE_V82_DIRTY_INPL,
    GNO_V82_MUTANT_NONE,
    V82Runtime,
    python_oracle_epoch,
    verify_sympy_dirty_row_invariance,
)


class TestV82DirtyInplaceOS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = V82Runtime()
        cls.workloads = build_workloads(BASE_SEED)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rt.close()

    def test_sympy_dirty_row_invariance(self) -> None:
        ok, note = verify_sympy_dirty_row_invariance()
        self.assertTrue(ok, f"SymPy dirty-row invariance check failed: {note}")

    def test_all_modes_match_python_oracle_all_6_workloads(self) -> None:
        for wl in self.workloads:
            expected_hash = python_oracle_epoch(
                wl.init_soa, wl.mats, wl.biases, NUM_STEPS, wl.num_ticks, wl.tick_faults
            )
            for mode_name, mode_id in MODES:
                self.rt.reset_engine()
                st = self.rt.run_epoch(
                    wl.prog_id, 1, wl.init_soa, wl.mats, wl.biases,
                    NUM_STEPS, wl.num_ticks, wl.tick_faults,
                    mode_id, GNO_V82_MUTANT_NONE,
                )
                self.assertEqual(
                    st.state_hash,
                    expected_hash,
                    f"Hash mismatch on {wl.name} / {mode_name}",
                )
                self.assertEqual(st.heap_allocs, 0)

    def test_dirty_inplace_reduces_state_rows_written_8x_on_4_dirty_rows(self) -> None:
        wl_clean = self.workloads[0]  # 4 dirty rows
        self.rt.reset_engine()
        st_m1 = self.rt.run_epoch(
            wl_clean.prog_id, 1, wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
            NUM_STEPS, wl_clean.num_ticks, wl_clean.tick_faults,
            GNO_V82_MODE_V81_HASH_DYADIC, GNO_V82_MUTANT_NONE,
        )
        self.rt.reset_engine()
        st_m3 = self.rt.run_epoch(
            wl_clean.prog_id, 1, wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
            NUM_STEPS, wl_clean.num_ticks, wl_clean.tick_faults,
            GNO_V82_MODE_V82_DIRTY_INPL, GNO_V82_MUTANT_NONE,
        )
        self.assertEqual(st_m1.state_rows_written, 32)
        self.assertEqual(st_m3.state_rows_written, 4)
        self.assertEqual(st_m1.state_hash, st_m3.state_hash)

    def test_handle_version_bump_invalidates_cache(self) -> None:
        wl_a = self.workloads[0]
        wl_b = self.workloads[1]
        self.rt.reset_engine()
        st1 = self.rt.run_epoch(
            wl_a.prog_id, 1, wl_a.init_soa, wl_a.mats, wl_a.biases,
            NUM_STEPS, wl_a.num_ticks, wl_a.tick_faults,
            GNO_V82_MODE_V82_DIRTY_INPL, GNO_V82_MUTANT_NONE,
        )
        self.assertEqual(st1.plans_compiled, 1)
        st2 = self.rt.run_epoch(
            wl_a.prog_id, 1, wl_a.init_soa, wl_a.mats, wl_a.biases,
            NUM_STEPS, wl_a.num_ticks, wl_a.tick_faults,
            GNO_V82_MODE_V82_DIRTY_INPL, GNO_V82_MUTANT_NONE,
        )
        self.assertEqual(st2.plans_compiled, 0)
        # Same prog_id, bumped version=2 with different matrices => must recompile
        st3 = self.rt.run_epoch(
            wl_a.prog_id, 2, wl_b.init_soa, wl_b.mats, wl_b.biases,
            NUM_STEPS, wl_b.num_ticks, wl_b.tick_faults,
            GNO_V82_MODE_V82_DIRTY_INPL, GNO_V82_MUTANT_NONE,
        )
        self.assertEqual(st3.plans_compiled, 1)
        self.assertEqual(
            st3.state_hash,
            python_oracle_epoch(wl_b.init_soa, wl_b.mats, wl_b.biases, NUM_STEPS, wl_b.num_ticks, wl_b.tick_faults),
        )

    def test_four_mutant_kill_suite(self) -> None:
        killed = run_mutant_kill_suite(self.rt, self.workloads)
        self.assertEqual(len(killed), 4)
        for name, ok in killed.items():
            self.assertTrue(ok, f"Mutant escaped detection: {name}")

    def test_benchmark_runner_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = os.path.join(td, "smoke_v82.csv")
            res = run_benchmark(samples=2, csv_out=csv_path)
            self.assertTrue(res["sympy_verified"])
            self.assertTrue(res["oracle_all_match"])
            self.assertTrue(res["all_mutants_killed"])
            self.assertFalse(res["physical_gpu_ready"])
            self.assertTrue(os.path.exists(csv_path))


if __name__ == "__main__":
    unittest.main()
