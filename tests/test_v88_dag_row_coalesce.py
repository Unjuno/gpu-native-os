"""Unit and verification test suite for GNO-OS-V88-DAG-ROW-COALESCE."""

from __future__ import annotations

import random
import unittest

from experiments.v88_dag_row_coalesce.experiment import (
    DEFAULT_SEED,
    build_workloads,
    make_subrow_gl32_matrix,
    run_mutant_kill_suite,
)
from experiments.v88_dag_row_coalesce.runtime import (
    MODE_M0_REF_DENSE,
    MODE_M1_V86_WARP_GREEDY,
    MODE_M2_ROW_INORDER,
    MODE_M3_DAG_LOOKAHEAD,
    MODE_M4_DAG_FUSED,
    MODE_M5_ADAPTIVE_CVAR,
    V88Runtime,
    compute_row_masks_py,
    default_policy_for_mode,
    matpow_mod64_py,
    oracle_run_batch,
    oracle_state_hash,
    verify_sympy_dag_row_theorem,
)


class TestV88DagRowCoalesce(unittest.TestCase):
    def test_sympy_formal_proof(self) -> None:
        res = verify_sympy_dag_row_theorem()
        self.assertTrue(res["verified"])
        self.assertTrue(res["power_closure_verified"])
        self.assertTrue(res["commutativity_2d_verified"])
        self.assertTrue(res["sparse_rollback_invariance_verified"])
        self.assertIn(res["status"], ("sympy_symbolic_verified", "stdlib_z64_verified"))

    def test_row_mask_closure_and_c_parity(self) -> None:
        rng = random.Random(DEFAULT_SEED ^ 0x1234)
        subsystems = [list(range(s * 8, (s + 1) * 8)) for s in range(4)]
        with V88Runtime() as rt:
            for s in range(4):
                mat = make_subrow_gl32_matrix(rng, subsystems[s], dirty_count=3)
                py_r, py_w = compute_row_masks_py(mat)
                c_r, c_w = rt.compute_row_masks(mat)
                self.assertEqual(c_r, py_r, "C vs Python read_row_mask mismatch")
                self.assertEqual(c_w, py_w, "C vs Python write_row_mask mismatch")

                # Verify exact M^t closure for t = 1..16
                for t in range(1, 17):
                    mt = matpow_mod64_py(mat, t)
                    rt_mask, wt_mask = compute_row_masks_py(mt)
                    self.assertEqual(wt_mask & ~py_w, 0, f"WriteRows(M^{t}) escaped W")
                    self.assertEqual(rt_mask & ~py_r, 0, f"ReadRows(M^{t}) escaped R")

    def test_oracle_bit_exact_all_modes(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(DEFAULT_SEED)
        modes = [
            MODE_M0_REF_DENSE,
            MODE_M1_V86_WARP_GREEDY,
            MODE_M2_ROW_INORDER,
            MODE_M3_DAG_LOOKAHEAD,
            MODE_M4_DAG_FUSED,
            MODE_M5_ADAPTIVE_CVAR,
        ]
        self.assertEqual(len(schedules), 6)
        with V88Runtime() as rt:
            init_buf, state_buf, mats_buf = rt.prepare_buffers(init_state, prog_mats_flat)
            for sch in schedules:
                oracle_h = oracle_state_hash(oracle_run_batch(init_state, prog_mats, sch.tasks))
                task_arr = rt.prepare_tasks(sch.tasks)
                for mode in modes:
                    pol = default_policy_for_mode(mode)
                    h, _ = rt.run_batch_prepared(
                        init_buf, state_buf, mats_buf, len(prog_mats), task_arr, len(sch.tasks), mode, pol
                    )
                    self.assertEqual(
                        h,
                        oracle_h,
                        f"Bit-exact oracle mismatch on schedule={sch.name} mode={mode}",
                    )

    def test_five_mutants_all_killed(self) -> None:
        init_state, _, _, _ = build_workloads(DEFAULT_SEED)
        with V88Runtime() as rt:
            killed = run_mutant_kill_suite(rt, init_state)
            self.assertEqual(len(killed), 5)
            self.assertTrue(all(killed.values()), f"Not all 5 mutants killed: {killed}")

    def test_same_warp_row_coalescing_and_ooo_hoisting(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(DEFAULT_SEED)
        sch_same = next(s for s in schedules if s.name == "train_same_warp_disjoint_rows")
        sch_hol = next(s for s in schedules if s.name == "train_hol_blocked_mixed_warps")

        with V88Runtime() as rt:
            # Same-warp disjoint-row coalescing
            _, st_m1_same = rt.run_batch(
                init_state, prog_mats_flat, len(prog_mats), sch_same.tasks, MODE_M1_V86_WARP_GREEDY
            )
            _, st_m3_same = rt.run_batch(
                init_state, prog_mats_flat, len(prog_mats), sch_same.tasks, MODE_M3_DAG_LOOKAHEAD
            )
            avg_m1_same = st_m1_same.tasks_executed / max(1, st_m1_same.waves_executed)
            avg_m3_same = st_m3_same.tasks_executed / max(1, st_m3_same.waves_executed)
            self.assertGreater(st_m3_same.same_warp_row_coalesces, 0)
            self.assertGreater(avg_m3_same, avg_m1_same)

            # Out-of-order HoL hoisting
            _, st_m1_hol = rt.run_batch(
                init_state, prog_mats_flat, len(prog_mats), sch_hol.tasks, MODE_M1_V86_WARP_GREEDY
            )
            _, st_m3_hol = rt.run_batch(
                init_state, prog_mats_flat, len(prog_mats), sch_hol.tasks, MODE_M3_DAG_LOOKAHEAD
            )
            avg_m1_hol = st_m1_hol.tasks_executed / max(1, st_m1_hol.waves_executed)
            avg_m3_hol = st_m3_hol.tasks_executed / max(1, st_m3_hol.waves_executed)
            self.assertGreater(st_m3_hol.ooo_hoisted_tasks, 0)
            self.assertGreater(avg_m3_hol, avg_m1_hol)

    def test_sparse_rollback_bandwidth_reduction(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(DEFAULT_SEED)
        sch_fault = next(s for s in schedules if s.name == "train_homog_fault_burst")

        with V88Runtime() as rt:
            _, st_m1 = rt.run_batch(
                init_state, prog_mats_flat, len(prog_mats), sch_fault.tasks, MODE_M1_V86_WARP_GREEDY
            )
            self.assertGreater(st_m1.rollback_rows_copied, 0)
            for mode in (MODE_M2_ROW_INORDER, MODE_M3_DAG_LOOKAHEAD, MODE_M4_DAG_FUSED):
                _, st_m = rt.run_batch(
                    init_state, prog_mats_flat, len(prog_mats), sch_fault.tasks, mode
                )
                self.assertGreater(st_m.rollback_rows_copied, 0)
                self.assertGreaterEqual(
                    st_m1.rollback_rows_copied,
                    4 * st_m.rollback_rows_copied,
                    f"Expected >=4x sparse rollback reduction in mode={mode}: M1={st_m1.rollback_rows_copied}, M={st_m.rollback_rows_copied}",
                )

    def test_honest_serial_chain_boundary(self) -> None:
        init_state, prog_mats, prog_mats_flat, schedules = build_workloads(DEFAULT_SEED)
        sch_serial = next(s for s in schedules if s.name == "holdout_dense_allrow_serial_chain")
        oracle_h = oracle_state_hash(oracle_run_batch(init_state, prog_mats, sch_serial.tasks))

        with V88Runtime() as rt:
            for mode in (MODE_M2_ROW_INORDER, MODE_M3_DAG_LOOKAHEAD, MODE_M4_DAG_FUSED):
                h, st = rt.run_batch(
                    init_state, prog_mats_flat, len(prog_mats), sch_serial.tasks, mode
                )
                self.assertEqual(h, oracle_h)
                self.assertEqual(st.waves_executed, len(sch_serial.tasks))
                self.assertEqual(st.ooo_hoisted_tasks, 0)
                self.assertEqual(st.l2_dense_bypasses, len(sch_serial.tasks))


if __name__ == "__main__":
    unittest.main()
