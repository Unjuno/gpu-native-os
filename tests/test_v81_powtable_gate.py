"""Unit, oracle, SymPy, zero-matmul dyadic table, and 4-mutant tests for v8.1."""

from __future__ import annotations

import os
import tempfile
import unittest

from experiments.v81_powtable_gate.experiment import (
    BASE_SEED,
    MODES,
    NUM_STEPS,
    build_workloads,
    run_benchmark,
    run_mutant_kill_suite,
)
from experiments.v81_powtable_gate.runtime import (
    GNO_V81_MODE_V80_RECOMP_POW,
    GNO_V81_MODE_V81_COST_GATED,
    GNO_V81_MODE_V81_DYADIC_TABLE,
    GNO_V81_MUTANT_NONE,
    V81Runtime,
    python_oracle_epoch,
    verify_sympy_dyadic_decomposition,
)


class TestV81PowtableGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = V81Runtime()
        cls.workloads = build_workloads(BASE_SEED)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.rt.close()

    def test_sympy_dyadic_decomposition(self) -> None:
        ok, note = verify_sympy_dyadic_decomposition()
        self.assertTrue(ok, f"Formal dyadic check failed: {note}")

    def test_all_modes_match_python_oracle_all_6_workloads(self) -> None:
        for wl in self.workloads:
            expected_hash = python_oracle_epoch(
                wl.init_soa, wl.mats, wl.biases, NUM_STEPS, wl.num_ticks, wl.tick_faults
            )
            for mode_name, mode_id in MODES:
                self.rt.reset_engine()
                st = self.rt.run_epoch(
                    wl.init_soa, wl.mats, wl.biases,
                    NUM_STEPS, wl.num_ticks, wl.tick_faults,
                    mode_id, 1.0, GNO_V81_MUTANT_NONE,
                )
                self.assertEqual(
                    st.state_hash,
                    expected_hash,
                    f"Hash mismatch on {wl.name} / {mode_name}",
                )
                self.assertEqual(st.heap_allocs, 0)

    def test_dyadic_table_eliminates_runtime_matmuls(self) -> None:
        wl_fault = self.workloads[1]  # os_sparse_16t_faults (L=5,5,4)
        self.rt.reset_engine()
        st_m2 = self.rt.run_epoch(
            wl_fault.init_soa, wl_fault.mats, wl_fault.biases,
            NUM_STEPS, wl_fault.num_ticks, wl_fault.tick_faults,
            GNO_V81_MODE_V80_RECOMP_POW, 1.0, GNO_V81_MUTANT_NONE,
        )
        st_m3 = self.rt.run_epoch(
            wl_fault.init_soa, wl_fault.mats, wl_fault.biases,
            NUM_STEPS, wl_fault.num_ticks, wl_fault.tick_faults,
            GNO_V81_MODE_V81_DYADIC_TABLE, 1.0, GNO_V81_MUTANT_NONE,
        )
        st_m4 = self.rt.run_epoch(
            wl_fault.init_soa, wl_fault.mats, wl_fault.biases,
            NUM_STEPS, wl_fault.num_ticks, wl_fault.tick_faults,
            GNO_V81_MODE_V81_COST_GATED, 1.0, GNO_V81_MUTANT_NONE,
        )
        self.assertGreater(st_m2.runtime_matmuls, 0)
        self.assertEqual(st_m3.runtime_matmuls, 0)
        self.assertEqual(st_m4.runtime_matmuls, 0)
        self.assertEqual(st_m2.state_hash, st_m3.state_hash)
        self.assertEqual(st_m2.state_hash, st_m4.state_hash)

    def test_four_mutant_kill_suite(self) -> None:
        killed = run_mutant_kill_suite(self.rt, self.workloads)
        self.assertEqual(len(killed), 4)
        for name, ok in killed.items():
            self.assertTrue(ok, f"Mutant escaped detection: {name}")

    def test_benchmark_runner_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = os.path.join(td, "smoke_v81.csv")
            res = run_benchmark(samples=2, csv_out=csv_path, run_search=False)
            self.assertTrue(res["sympy_verified"])
            self.assertTrue(res["oracle_all_match"])
            self.assertTrue(res["all_mutants_killed"])
            self.assertFalse(res["physical_gpu_ready"])
            self.assertTrue(os.path.exists(csv_path))


if __name__ == "__main__":
    unittest.main()
