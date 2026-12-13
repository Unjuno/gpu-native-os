"""Unit tests for v7.2 GNO-DYNAMIC-PARTITION (SymPy conservation, 8-ASID oracle, 3-mutant kill)."""

import unittest

from experiments.v72_dyn_partition.experiment import verify_all
from experiments.v72_dyn_partition.runtime import (
    SCHED_ATOMIC_FINE_B1,
    SCHED_DYN_STEAL,
    SCHED_SEQ_1T,
    GnoV72Runtime,
    build_partition_workload,
)


class TestV72DynPartition(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV72Runtime(sanitize=False)

    def test_sympy_oracle_and_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_batched_steal_slashes_atomics_and_balances_skewed_asids(self) -> None:
        wl = build_partition_workload("skew", [1024, 1024, 16, 16, 16, 16, 16, 16], work_iters=8, seed=33)
        _, st_seq = self.rt.run(wl, SCHED_SEQ_1T)
        _, st_fine = self.rt.run(wl, SCHED_ATOMIC_FINE_B1)
        _, st_dyn = self.rt.run(wl, SCHED_DYN_STEAL, batch_size=64)
        self.assertEqual(int(st_fine.state_hash), int(st_seq.state_hash))
        self.assertEqual(int(st_dyn.state_hash), int(st_seq.state_hash))
        self.assertEqual(int(st_dyn.total_executed), wl.total_tasks)
        self.assertGreater(int(st_dyn.stolen_tasks), 0)
        self.assertLess(int(st_dyn.atomic_ops) * 20, int(st_fine.atomic_ops))


if __name__ == "__main__":
    unittest.main()
