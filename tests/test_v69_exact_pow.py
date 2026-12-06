"""Unit tests for v6.9 GNO-EXACT-POW (SymPy non-homogeneous proofs, mixed-ISA oracle, 3-mutant kill)."""

import unittest

from experiments.v69_exact_pow.experiment import verify_all
from experiments.v69_exact_pow.runtime import (
    BACK_COLLAPSE_SIMD,
    BACK_SCALAR_REF,
    GnoV69Runtime,
    build_mixed_program,
)


class TestV69ExactPow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV69Runtime(sanitize=False)

    def test_sympy_mixed_oracle_and_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_pure_affine_collapses_512_to_1_instruction(self) -> None:
        mp = build_mixed_program("pure_512", prog_len=512, nl_stride=0, num_words=128, seed=123)
        _, st_ref = self.rt.run(mp, BACK_SCALAR_REF)
        _, st_col = self.rt.run(mp, BACK_COLLAPSE_SIMD, tau_work=65536)
        self.assertEqual(int(st_col.state_hash), int(st_ref.state_hash))
        self.assertEqual(int(st_col.orig_insts), 512)
        self.assertEqual(int(st_col.collapsed_insts), 1)


if __name__ == "__main__":
    unittest.main()
