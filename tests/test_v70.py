"""Formal verification & non-vacuity mutation unit tests for v7.0 (`GNO-FORMAL-VERIFY`)."""
import unittest

from experiments.v70.formal_verifier import (
    emit_smtlib2_obligations,
    verify_spsc_ring_and_cap_noninterference_bmc,
    verify_superinstruction_fusion_rules,
    verify_wavefront_serializability_exhaustive_bmc,
)


class TestGnoV70FormalVerify(unittest.TestCase):
    def test_v70_superinstruction_fusion_soundness_and_guard_necessity(self) -> None:
        ok = verify_superinstruction_fusion_rules(mutate_drop_guard=False)
        self.assertEqual(ok["status"], "PROVED")
        self.assertEqual(len(ok["counterexamples"]), 0)
        self.assertGreater(ok["cases_proved"], 50)

        mut = verify_superinstruction_fusion_rules(mutate_drop_guard=True)
        self.assertEqual(mut["status"], "FALSIFIED")
        self.assertGreater(len(mut["counterexamples"]), 0)

    def test_v70_wavefront_serializability_exhaustive_bmc_and_mutant(self) -> None:
        ok = verify_wavefront_serializability_exhaustive_bmc(mutate_buggy_touched=False)
        self.assertEqual(ok["status"], "PROVED")
        self.assertEqual(ok["graphs_exhaustively_checked"], 20736)
        self.assertEqual(len(ok["counterexamples"]), 0)

        mut = verify_wavefront_serializability_exhaustive_bmc(mutate_buggy_touched=True)
        self.assertEqual(mut["status"], "FALSIFIED")
        self.assertGreater(len(mut["counterexamples"]), 0)

    def test_v70_spsc_ring_safety_and_cap_revoke_noninterference(self) -> None:
        ok = verify_spsc_ring_and_cap_noninterference_bmc(ring_size=4, max_steps=10)
        self.assertEqual(ok["status"], "PROVED")
        self.assertEqual(len(ok["violations"]), 0)
        self.assertGreater(ok["reachable_states_checked"], 100)

    def test_v70_smtlib2_obligations_well_formed(self) -> None:
        smt = emit_smtlib2_obligations()
        self.assertIn("(set-logic QF_BV)", smt)
        self.assertEqual(smt.count("(check-sat)"), 3)
        self.assertEqual(smt.count("("), smt.count(")"))


if __name__ == "__main__":
    unittest.main()
