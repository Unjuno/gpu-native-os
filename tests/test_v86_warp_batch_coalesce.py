"""Unit and verification tests for GNO-OS-V86-WARP-BATCH-COALESCE."""

from __future__ import annotations

import unittest

from experiments.v86_warp_batch_coalesce.experiment import (
    build_workloads,
    run_full_experiment,
    run_mutant_kill_suite,
)
from experiments.v86_warp_batch_coalesce.runtime import (
    GnoV86Policy,
    GnoV86Runtime,
    MODE_M2_COARSE_BATCH_ABORT,
    MODE_M3_WARP_ISOLATED,
    MODE_M4_ADAPTIVE_FUSED,
    python_ring_oracle,
    run_sympy_equivalence_proof,
)


class TestV86WarpBatchCoalesce(unittest.TestCase):
    def test_sympy_equivalence_proof(self) -> None:
        status = run_sympy_equivalence_proof()
        self.assertIn(status, ("sympy_symbolic_verified", "stdlib_z64_verified"))

    def test_four_mutants_killed(self) -> None:
        init_state, prog_mats, prog_mats_flat, _ = build_workloads(86202612)
        rt = GnoV86Runtime()
        try:
            killed = run_mutant_kill_suite(rt, init_state, prog_mats, prog_mats_flat)
            self.assertEqual(len(killed), 4)
            self.assertTrue(all(killed.values()), f"Not all mutants killed: {killed}")
        finally:
            rt.close()

    def test_per_warp_fault_isolation_vs_coarse_abort(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(86202612)
        sch = schedules[1]  # train_4warp_heterog_mix (has 8 faults)
        oracle_h = python_ring_oracle(init_state, prog_mats, sch.tasks)
        rt = GnoV86Runtime()
        try:
            pol = GnoV86Policy(4, 1, 6, 4)
            h_m2, st_m2 = rt.run_schedule(
                init_state, prog_mats_flat, len(prog_mats), sch.tasks, MODE_M2_COARSE_BATCH_ABORT, pol
            )
            h_m3, st_m3 = rt.run_schedule(
                init_state, prog_mats_flat, len(prog_mats), sch.tasks, MODE_M3_WARP_ISOLATED, pol
            )
            self.assertEqual(h_m2, oracle_h)
            self.assertEqual(h_m3, oracle_h)
            self.assertGreater(st_m2.coarse_wave_aborts, 0)
            self.assertGreater(st_m2.recomputed_tasks, 0)
            self.assertEqual(st_m3.recomputed_tasks, 0)
        finally:
            rt.close()

    def test_homogeneous_fusion_reduces_plan_lookups(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(86202612)
        sch = schedules[0]  # train_4warp_homog_syscall
        oracle_h = python_ring_oracle(init_state, prog_mats, sch.tasks)
        rt = GnoV86Runtime()
        try:
            pol = GnoV86Policy(4, 1, 6, 4)
            h_m3, st_m3 = rt.run_schedule(
                init_state, prog_mats_flat, len(prog_mats), sch.tasks, MODE_M3_WARP_ISOLATED, pol
            )
            h_m4, st_m4 = rt.run_schedule(
                init_state, prog_mats_flat, len(prog_mats), sch.tasks, MODE_M4_ADAPTIVE_FUSED, pol
            )
            self.assertEqual(h_m3, oracle_h)
            self.assertEqual(h_m4, oracle_h)
            self.assertGreater(st_m4.homog_fusions, 0)
            m3_lookups = st_m3.l1_hits + st_m3.l2_hits + st_m3.full_misses
            m4_lookups = st_m4.l1_hits + st_m4.l2_hits + st_m4.full_misses
            self.assertLess(m4_lookups, m3_lookups)
        finally:
            rt.close()

    def test_serial_conflict_boundary_preserves_order(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(86202612)
        sch = schedules[3]  # holdout_serial_warp0_conflict
        oracle_h = python_ring_oracle(init_state, prog_mats, sch.tasks)
        rt = GnoV86Runtime()
        try:
            pol = GnoV86Policy(4, 1, 6, 4)
            h_m4, st_m4 = rt.run_schedule(
                init_state, prog_mats_flat, len(prog_mats), sch.tasks, MODE_M4_ADAPTIVE_FUSED, pol
            )
            self.assertEqual(h_m4, oracle_h)
            self.assertEqual(st_m4.waves_executed, len(sch.tasks))
            self.assertEqual(st_m4.homog_fusions, 0)
        finally:
            rt.close()

    def test_full_experiment_smoke(self) -> None:
        res = run_full_experiment(seed=86202612, samples=3, search_budget=6, write_csv=False)
        self.assertEqual(res["oracle_matches"], "20/20")
        self.assertFalse(res["physical_gpu_ready"])
        self.assertTrue(all(res["mutants_killed"].values()))


if __name__ == "__main__":
    unittest.main()
