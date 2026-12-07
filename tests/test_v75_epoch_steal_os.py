"""Unit tests for v7.5 GNO-EPOCH-STEAL-OS (SymPy proofs, oracle parity, 4-mutant kill, zero-memcpy)."""

import unittest

from experiments.v75_epoch_steal_os.experiment import verify_all
from experiments.v75_epoch_steal_os.runtime import (
    MODE_EPOCH_ZEROCOPY_1T,
    MODE_STATIC_ASID_MT,
    MODE_STEAL_MT,
    MODE_V74_COMPACT_1T,
    GnoV75Runtime,
    build_epoch_profile,
)


class TestV75EpochStealOs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV75Runtime(sanitize=False)

    def test_sympy_oracle_and_4_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_zero_memcpy_and_skewed_work_stealing_parity(self) -> None:
        prof = build_epoch_profile(
            "test_skew", 16, (128, 16, 16, 16), 128, (4, 0, 0, 0), 5, 11, seed=88, unsorted_pages=True,
        )
        m0 = self.rt.run(prof, MODE_V74_COMPACT_1T, num_threads=1, steal_batch=1)
        m1 = self.rt.run(prof, MODE_EPOCH_ZEROCOPY_1T, num_threads=1, steal_batch=1)
        m2 = self.rt.run(prof, MODE_STATIC_ASID_MT, num_threads=2, steal_batch=1)
        m3 = self.rt.run(prof, MODE_STEAL_MT, num_threads=2, steal_batch=16)

        self.assertEqual(int(m1.state_hash), int(m0.state_hash))
        self.assertEqual(int(m2.state_hash), int(m0.state_hash))
        self.assertEqual(int(m3.state_hash), int(m0.state_hash))
        self.assertGreater(int(m0.memcpy_bytes_total), 0)
        self.assertEqual(int(m1.memcpy_bytes_total), 0)
        self.assertEqual(int(m3.memcpy_bytes_total), 0)
        self.assertGreater(int(m3.atomic_steal_ops), 0)


if __name__ == "__main__":
    unittest.main()
