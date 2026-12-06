"""Unit tests for v7.0 GNO-COMM-REORDER (SymPy commutation proofs, 4-reg oracle, 3-mutant kill)."""

import unittest

from experiments.v70_comm_reorder.experiment import verify_all
from experiments.v70_comm_reorder.runtime import (
    BACK_NAIVE_COLLAPSE_1T,
    BACK_REORDER_SIMD_CTX,
    BACK_SCALAR_REF,
    GnoV70Runtime,
    build_multireg_program,
)


class TestV70CommReorder(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV70Runtime(sanitize=False)

    def test_sympy_oracle_and_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_reorder_collapses_interleaved_512_to_4_while_naive_fails(self) -> None:
        mp = build_multireg_program("interleaved", "interleaved_pure_affine", 512, 64, seed=42)
        _, st_ref = self.rt.run(mp, BACK_SCALAR_REF)
        _, st_naive = self.rt.run(mp, BACK_NAIVE_COLLAPSE_1T)
        _, st_reord = self.rt.run(mp, BACK_REORDER_SIMD_CTX, tau_work=32768)
        self.assertEqual(int(st_naive.state_hash), int(st_ref.state_hash))
        self.assertEqual(int(st_reord.state_hash), int(st_ref.state_hash))
        self.assertEqual(int(st_naive.collapsed_insts), 512)
        self.assertEqual(int(st_reord.collapsed_insts), 4)


if __name__ == "__main__":
    unittest.main()
