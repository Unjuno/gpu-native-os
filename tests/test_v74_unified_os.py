"""Unit tests for v7.4 GNO-UNIFIED-OS (SymPy proofs, 5-stage oracle parity, 4-mutant kill)."""

import unittest

from experiments.v74_unified_os.experiment import verify_all
from experiments.v74_unified_os.runtime import (
    STAGE_S0_REF_FLAT,
    STAGE_S4_UNIFIED_AVX512,
    GnoV74Runtime,
    build_unified_profile,
)


class TestV74UnifiedOs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV74Runtime(sanitize=False)

    def test_sympy_oracle_and_4_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_unified_s4_beats_s0_in_memory_and_host_roundtrips(self) -> None:
        prof = build_unified_profile("test_u", 16, 16, 128, 0, 5, 11, seed=77)
        s0 = self.rt.run(prof, STAGE_S0_REF_FLAT)
        s4 = self.rt.run(prof, STAGE_S4_UNIFIED_AVX512)
        self.assertEqual(int(s4.state_hash), int(s0.state_hash))
        self.assertEqual(int(s4.faults_trapped), 2)
        self.assertEqual(int(s0.host_roundtrips), 16)
        self.assertEqual(int(s4.host_roundtrips), 1)
        self.assertLess(int(s4.phys_bytes_peak) * 10, int(s0.phys_bytes_peak))


if __name__ == "__main__":
    unittest.main()
