"""Unit tests for v7.9 GNO-SPARSE-MAT-CKPT (SymPy, ring oracle, 4-mutant kill, fill-in gate & delta ckpt)."""

import unittest

from experiments.v79_sparse_mat_ckpt.experiment import verify_all
from experiments.v79_sparse_mat_ckpt.runtime import (
    GATE_SPARSE_COMPOSE,
    GATE_SPARSE_STEP,
    MODE_DENSE_STEP,
    MODE_SPARSE_GATE_DELTA,
    GnoV79Runtime,
    build_mat_profile,
)


class TestV79SparseMatCkpt(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV79Runtime()

    def test_sympy_oracle_and_4_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_fillin_gate_and_delta_checkpoint_reduction(self) -> None:
        p_blk = build_mat_profile("t_blk", "block_diag_sparse", num_steps=8, seed=79)
        s0 = self.rt.run(p_blk, MODE_DENSE_STEP)
        s3 = self.rt.run(p_blk, MODE_SPARSE_GATE_DELTA)
        self.assertEqual(int(s3.state_hash), int(s0.state_hash))
        self.assertEqual(int(s3.gate_choice), GATE_SPARSE_COMPOSE)
        self.assertLess(int(s3.ckpt_bytes) * 7, int(s0.ckpt_bytes))

        p_fill = build_mat_profile("t_fill", "fillin_chain", num_steps=8, seed=80)
        f0 = self.rt.run(p_fill, MODE_DENSE_STEP)
        f3 = self.rt.run(p_fill, MODE_SPARSE_GATE_DELTA)
        self.assertEqual(int(f3.state_hash), int(f0.state_hash))
        self.assertEqual(int(f3.gate_choice), GATE_SPARSE_STEP)


if __name__ == "__main__":
    unittest.main()
