"""Formal Algebraic Law & Property-Based Differential Verification Unit Tests for GPU-Native OS v7.0."""
from __future__ import annotations

import unittest

from experiments.v70.experiment import run_v70_verification, verify_algebraic_laws


class TestGnoV70FormalAndDiff(unittest.TestCase):
    def test_v70_algebraic_laws_and_property_differential_equivalence(self) -> None:
        """All 64-bit algebraic laws hold and randomized 11-opcode + live migration differential verification yields 0/N mismatches."""
        laws = verify_algebraic_laws()
        for name, passed in laws.items():
            self.assertTrue(passed, f"Algebraic law failed: {name}")

        summary = run_v70_verification(n_seeds=12, n_ops_per_seed=512)
        dv = summary["differential_verification"]
        self.assertGreater(dv["total_differential_cases"], 0)
        self.assertEqual(dv["mismatches"], 0, f"Counterexamples saved: {dv['counterexamples']}")


if __name__ == "__main__":
    unittest.main()
