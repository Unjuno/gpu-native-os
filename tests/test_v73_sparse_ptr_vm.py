"""Unit tests for v7.3 GNO-SPARSE-PTR-VM (SymPy proofs, VM oracle, CoW isolation, 3-mutant kill)."""

import unittest

from experiments.v73_sparse_ptr_vm.experiment import verify_all
from experiments.v73_sparse_ptr_vm.runtime import (
    VM_DENSE_FLAT,
    VM_SPARSE_COW_PTR,
    GnoV73Runtime,
    build_vm_workload,
)


class TestV73SparsePtrVm(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV73Runtime(sanitize=False)

    def test_sympy_oracle_and_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_sparse_cow_cuts_memory_by_over_10x_on_sparse_pages(self) -> None:
        wl = build_vm_workload("sparse_test", 0.015625, 128, seed=42)
        st_d = self.rt.run(wl, VM_DENSE_FLAT)
        st_s = self.rt.run(wl, VM_SPARSE_COW_PTR)
        self.assertEqual(int(st_s.parent_hash), int(st_d.parent_hash))
        self.assertEqual(int(st_s.child_hash), int(st_d.child_hash))
        self.assertEqual(int(st_s.read_acc_hash), int(st_d.read_acc_hash))
        self.assertLess(int(st_s.phys_bytes_used) * 10, int(st_d.phys_bytes_used))


if __name__ == "__main__":
    unittest.main()
