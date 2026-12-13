"""Unit, oracle, SymPy, cache-hit, and 4-mutant tests for v8.0 (GNO-OS-V8-CACHED-MAT)."""

from __future__ import annotations

import os
import tempfile
import unittest

from experiments.v80_cached_mat_os.experiment import (
    BASE_SEED,
    MODES,
    NUM_STEPS,
    NUM_TICKS,
    build_workloads,
    run_benchmark,
    run_mutant_kill_suite,
)
from experiments.v80_cached_mat_os.runtime import (
    GNO_V80_MODE_CACHED_PLAN_16T,
    GNO_V80_MODE_POWER_SKIP_16T,
    GNO_V80_MODE_V79_REPLAN_16T,
    GNO_V80_MUTANT_NONE,
    V80Runtime,
    python_oracle_epoch,
    verify_sympy_power_associativity,
)


class TestV80CachedMatOS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = V80Runtime()
        cls.workloads = build_workloads(BASE_SEED)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rt.close()

    def test_sympy_power_associativity(self) -> None:
        ok, note = verify_sympy_power_associativity()
        self.assertTrue(ok, f"Formal associativity check failed: {note}")

    def test_all_modes_match_python_oracle_all_workloads(self) -> None:
        for wl in self.workloads:
            expected_hash = python_oracle_epoch(
                wl.init_soa, wl.mats, wl.biases, NUM_STEPS, NUM_TICKS, wl.tick_faults
            )
            for mode_name, mode_id in MODES:
                self.rt.reset_engine()
                st = self.rt.run_epoch(
                    wl.init_soa, wl.mats, wl.biases,
                    NUM_STEPS, NUM_TICKS, wl.tick_faults,
                    mode_id, GNO_V80_MUTANT_NONE,
                )
                self.assertEqual(
                    st.state_hash,
                    expected_hash,
                    f"Hash mismatch on {wl.name} / {mode_name}",
                )
                self.assertEqual(st.heap_allocs, 0)

    def test_plan_cache_cold_miss_then_hot_hit_and_program_invalidation(self) -> None:
        wl_a = self.workloads[0]
        wl_b = self.workloads[1]
        self.rt.reset_engine()

        st_cold = self.rt.run_epoch(
            wl_a.init_soa, wl_a.mats, wl_a.biases,
            NUM_STEPS, NUM_TICKS, wl_a.tick_faults,
            GNO_V80_MODE_CACHED_PLAN_16T, GNO_V80_MUTANT_NONE,
        )
        self.assertEqual(st_cold.plans_compiled, 1)

        st_hit = self.rt.run_epoch(
            wl_a.init_soa, wl_a.mats, wl_a.biases,
            NUM_STEPS, NUM_TICKS, wl_a.tick_faults,
            GNO_V80_MODE_CACHED_PLAN_16T, GNO_V80_MUTANT_NONE,
        )
        self.assertEqual(st_hit.plans_compiled, 0)
        self.assertEqual(st_hit.state_hash, st_cold.state_hash)

        # Switching to a different program must invalidate cache and recompile once
        st_switch = self.rt.run_epoch(
            wl_b.init_soa, wl_b.mats, wl_b.biases,
            NUM_STEPS, NUM_TICKS, wl_b.tick_faults,
            GNO_V80_MODE_CACHED_PLAN_16T, GNO_V80_MUTANT_NONE,
        )
        self.assertEqual(st_switch.plans_compiled, 1)
        self.assertEqual(
            st_switch.state_hash,
            python_oracle_epoch(wl_b.init_soa, wl_b.mats, wl_b.biases, NUM_STEPS, NUM_TICKS, wl_b.tick_faults),
        )

    def test_replan_vs_power_skip_ckpt_and_plans_reduction(self) -> None:
        wl_clean = self.workloads[0]
        self.rt.reset_engine()
        st_v79 = self.rt.run_epoch(
            wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
            NUM_STEPS, NUM_TICKS, wl_clean.tick_faults,
            GNO_V80_MODE_V79_REPLAN_16T, GNO_V80_MUTANT_NONE,
        )
        st_m3 = self.rt.run_epoch(
            wl_clean.init_soa, wl_clean.mats, wl_clean.biases,
            NUM_STEPS, NUM_TICKS, wl_clean.tick_faults,
            GNO_V80_MODE_POWER_SKIP_16T, GNO_V80_MUTANT_NONE,
        )
        self.assertEqual(st_v79.plans_compiled, NUM_TICKS)
        self.assertEqual(st_m3.plans_compiled, 1)
        self.assertEqual(st_m3.ckpt_bytes_total, 0)
        self.assertGreater(st_v79.ckpt_bytes_total, 0)
        self.assertEqual(st_v79.state_hash, st_m3.state_hash)

    def test_four_mutant_kill_suite(self) -> None:
        killed = run_mutant_kill_suite(self.rt, self.workloads)
        self.assertEqual(len(killed), 4)
        for name, ok in killed.items():
            self.assertTrue(ok, f"Mutant escaped detection: {name}")

    def test_benchmark_runner_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = os.path.join(td, "smoke.csv")
            res = run_benchmark(samples=2, csv_out=csv_path)
            self.assertTrue(res["sympy_verified"])
            self.assertTrue(res["oracle_all_match"])
            self.assertTrue(res["all_mutants_killed"])
            self.assertFalse(res["physical_gpu_ready"])
            self.assertTrue(os.path.exists(csv_path))


if __name__ == "__main__":
    unittest.main()
