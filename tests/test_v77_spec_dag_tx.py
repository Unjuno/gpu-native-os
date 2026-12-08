"""Unit tests for v7.7 GNO-SPEC-DAG-TX (SymPy, sequential TX oracle, 4-mutant kill, recomputation bounds)."""

import unittest

from experiments.v77_spec_dag_tx.experiment import verify_all
from experiments.v77_spec_dag_tx.runtime import (
    MODE_DAG_WAVEFRONT,
    MODE_SEQ_REF,
    MODE_SPEC_COARSE_ABORT,
    MODE_SPEC_SELECTIVE,
    GnoV77Runtime,
    build_dag_profile,
)


class TestV77SpecDagTx(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV77Runtime()

    def test_sympy_oracle_and_4_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_selective_occ_and_wavefront_recomputation_invariants(self) -> None:
        prof = build_dag_profile("t_10pct", num_tx=128, conflict_prob=0.10, nl_prob=0.25, seed=777)
        s0 = self.rt.run(prof, MODE_SEQ_REF)
        s1 = self.rt.run(prof, MODE_SPEC_COARSE_ABORT)
        s2 = self.rt.run(prof, MODE_SPEC_SELECTIVE)
        s3 = self.rt.run(prof, MODE_DAG_WAVEFRONT)

        self.assertEqual(int(s1.state_hash), int(s0.state_hash))
        self.assertEqual(int(s2.state_hash), int(s0.state_hash))
        self.assertEqual(int(s3.state_hash), int(s0.state_hash))
        self.assertAlmostEqual(float(s1.recomputation_rate_pct), 100.0)
        self.assertLess(float(s2.recomputation_rate_pct), 50.0)
        self.assertAlmostEqual(float(s3.recomputation_rate_pct), 0.0)


if __name__ == "__main__":
    unittest.main()
