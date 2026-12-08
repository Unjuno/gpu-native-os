"""Unit tests for v7.6 GNO-PERSISTENT-GATE-OS (SymPy, oracle, 4-mutant kill, 3-branch gate dispatch)."""

import unittest

from experiments.v76_persistent_gate_os.experiment import verify_all
from experiments.v76_persistent_gate_os.runtime import (
    BRANCH_1T,
    BRANCH_STATIC,
    BRANCH_STEAL,
    MODE_AUTO_GATE,
    MODE_ZEROCOPY_1T,
    NO_FAULT,
    GnoV76Runtime,
    build_gate_profile,
)


class TestV76PersistentGateOs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV76Runtime(num_threads=2)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rt.close()

    def test_sympy_oracle_and_4_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_autonomous_gate_selects_all_three_regimes_with_exact_parity(self) -> None:
        p_small = build_gate_profile("t_small", 8, (8, 8, 8, 8), 64, (0, 0, 0, 0), NO_FAULT, NO_FAULT, seed=11)
        p_bal = build_gate_profile("t_bal", 8, (64, 64, 64, 64), 128, (8, 8, 8, 8), 3, 6, seed=12)
        p_skew = build_gate_profile("t_skew", 8, (192, 16, 16, 16), 128, (4, 0, 0, 0), 3, 6, seed=13)

        for prof, exp_branch in [(p_small, BRANCH_1T), (p_bal, BRANCH_STATIC), (p_skew, BRANCH_STEAL)]:
            ref = self.rt.run(prof, MODE_ZEROCOPY_1T)
            auto = self.rt.run(prof, MODE_AUTO_GATE, gate_work_thresh=500.0, gate_skew_thresh=1.35)
            self.assertEqual(int(auto.state_hash), int(ref.state_hash))
            self.assertEqual(int(auto.selected_branch), exp_branch)


if __name__ == "__main__":
    unittest.main()
