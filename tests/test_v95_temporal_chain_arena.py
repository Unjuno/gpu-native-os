"""Unit and verification test suite for GNO-OS-V95-TEMPORAL-CHAIN-ARENA."""

from __future__ import annotations

import unittest

from experiments.v95_temporal_chain_arena.experiment import (
    DEFAULT_SEED,
    build_workloads,
    run_mutant_kill_suite,
)
from experiments.v95_temporal_chain_arena.runtime import (
    MODE_M0_REF_DENSE,
    MODE_M1_V88_DAG_ROW,
    MODE_M2_L0_STEP_CSR,
    MODE_M3_TEMPORAL_CHAIN_STATIC,
    MODE_M4_TEMPORAL_CHAIN_EWMA,
    MODE_M5_ADAPTIVE_CVAR,
    V95Runtime,
    default_policy_for_mode,
    oracle_run_batch,
    oracle_state_hash,
    verify_sympy_temporal_chain_theorem,
)


class TestV95TemporalChainArena(unittest.TestCase):
    def test_sympy_formal_proof(self) -> None:
        res = verify_sympy_temporal_chain_theorem()
        self.assertTrue(res["verified"])
        self.assertTrue(res["associativity_verified"])
        self.assertTrue(res["union_dirty_closure_verified"])
        self.assertTrue(res["abort_replay_invariance_verified"])
        self.assertEqual(res["status"], "sympy_symbolic_verified")

    def test_oracle_bit_exact_all_modes(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(DEFAULT_SEED)
        modes = [
            MODE_M0_REF_DENSE,
            MODE_M1_V88_DAG_ROW,
            MODE_M2_L0_STEP_CSR,
            MODE_M3_TEMPORAL_CHAIN_STATIC,
            MODE_M4_TEMPORAL_CHAIN_EWMA,
            MODE_M5_ADAPTIVE_CVAR,
        ]
        self.assertEqual(len(schedules), 6)
        with V95Runtime() as rt:
            init_buf, state_buf, mats_buf = rt.prepare_buffers(init_state, prog_mats_flat)
            for sch in schedules:
                oracle_h = oracle_state_hash(oracle_run_batch(init_state, prog_mats, sch.tasks))
                task_arr = rt.prepare_tasks(sch.tasks)
                for mode in modes:
                    pol = default_policy_for_mode(mode)
                    h, _ = rt.run_batch_prepared(
                        init_buf, state_buf, mats_buf, len(prog_mats), task_arr, len(sch.tasks), mode, pol
                    )
                    self.assertEqual(h, oracle_h, f"Oracle mismatch on {sch.name} mode={mode}")

    def test_five_mutants_all_killed(self) -> None:
        init_state, _, _, _ = build_workloads(DEFAULT_SEED)
        with V95Runtime() as rt:
            killed = run_mutant_kill_suite(rt, init_state)
            self.assertEqual(len(killed), 5)
            self.assertTrue(all(killed.values()), f"Not all 5 mutants killed: {killed}")

    def test_temporal_chain_breaks_serial_wall(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(DEFAULT_SEED)
        sch = next(s for s in schedules if s.name == "train_serial_dep_chain_healthy")
        with V95Runtime() as rt:
            _, st_v88 = rt.run_batch(init_state, prog_mats_flat, len(prog_mats), sch.tasks, MODE_M1_V88_DAG_ROW)
            _, st_v95 = rt.run_batch(init_state, prog_mats_flat, len(prog_mats), sch.tasks, MODE_M4_TEMPORAL_CHAIN_EWMA)
            self.assertGreater(st_v95.chains_fused, 0)
            self.assertGreater(st_v95.tasks_temporally_fused, 0)
            self.assertEqual(st_v95.chain_aborts, 0)
            self.assertLess(st_v95.waves_executed, st_v88.waves_executed)

    def test_ewma_gate_throttles_fault_storm(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(DEFAULT_SEED)
        sch = next(s for s in schedules if s.name == "train_fault_storm_serial")
        with V95Runtime() as rt:
            _, st_static = rt.run_batch(
                init_state, prog_mats_flat, len(prog_mats), sch.tasks, MODE_M3_TEMPORAL_CHAIN_STATIC
            )
            _, st_ewma = rt.run_batch(
                init_state, prog_mats_flat, len(prog_mats), sch.tasks, MODE_M4_TEMPORAL_CHAIN_EWMA
            )
            self.assertGreater(st_static.chain_aborts, 0)
            self.assertGreater(st_ewma.ewma_throttles, 0)
            self.assertLess(st_ewma.chain_aborts, st_static.chain_aborts)
            self.assertLess(st_ewma.recomputed_tasks, st_static.recomputed_tasks)

    def test_honest_dense_boundary(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(DEFAULT_SEED)
        sch = next(s for s in schedules if s.name == "holdout_dense_allrow_serial")
        oracle_h = oracle_state_hash(oracle_run_batch(init_state, prog_mats, sch.tasks))
        with V95Runtime() as rt:
            for mode in (MODE_M2_L0_STEP_CSR, MODE_M3_TEMPORAL_CHAIN_STATIC, MODE_M4_TEMPORAL_CHAIN_EWMA):
                h, st = rt.run_batch(init_state, prog_mats_flat, len(prog_mats), sch.tasks, mode)
                self.assertEqual(h, oracle_h)
                self.assertEqual(st.chains_fused, 0)
                self.assertEqual(st.l2_dense_bypasses, len(sch.tasks))


if __name__ == "__main__":
    unittest.main()
