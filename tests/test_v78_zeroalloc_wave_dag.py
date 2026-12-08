"""Unit tests for v7.8 GNO-ZEROALLOC-WAVE-DAG (SymPy, oracle, 4-mutant kill, zero-alloc/zero-staging)."""

import unittest

from experiments.v78_zeroalloc_wave_dag.experiment import verify_all
from experiments.v78_zeroalloc_wave_dag.runtime import (
    MODE_CSR_DIRECT_1T,
    MODE_CSR_DIRECT_MT,
    MODE_SEQ_REF,
    MODE_V77_STAGING_WAVE,
    GnoV78Runtime,
    build_selfloop_diamond_profile,
)


class TestV78ZeroAllocWaveDag(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV78Runtime(num_threads=2)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rt.close()

    def test_sympy_oracle_and_4_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_zero_alloc_zero_staging_parity(self) -> None:
        prof = build_selfloop_diamond_profile("t_war", num_tx=128, rounds=1, seed=78)
        s0 = self.rt.run(prof, MODE_SEQ_REF)
        s1 = self.rt.run(prof, MODE_V77_STAGING_WAVE)
        s2 = self.rt.run(prof, MODE_CSR_DIRECT_1T)
        s3 = self.rt.run(prof, MODE_CSR_DIRECT_MT, mt_work_gate=32)

        self.assertEqual(int(s1.state_hash), int(s0.state_hash))
        self.assertEqual(int(s2.state_hash), int(s0.state_hash))
        self.assertEqual(int(s3.state_hash), int(s0.state_hash))
        self.assertGreater(int(s1.staging_memcpy_bytes), 0)
        self.assertEqual(int(s1.heap_allocs), 1)
        self.assertEqual(int(s2.staging_memcpy_bytes), 0)
        self.assertEqual(int(s2.heap_allocs), 0)
        self.assertEqual(int(s3.staging_memcpy_bytes), 0)
        self.assertEqual(int(s3.heap_allocs), 0)


if __name__ == "__main__":
    unittest.main()
