"""Unit tests for GPU-Native OS v7.1 (`GNO-HIER-SPARSE-BO`)."""
import unittest

from experiments.v71.experiment import (
    MODE_ADAPTIVE,
    MODE_CSR,
    MODE_DELTA_CSC,
    MODE_DENSE,
    HierWorkload,
    python_oracle_trace,
    run_equal_budget_tournament,
)


class TestGnoV71HierSparseBo(unittest.TestCase):
    def test_v71_bit_exact_across_all_4_hierarchical_modes_and_oracle(self) -> None:
        n = 77
        sched = [0.02, 0.50, 0.05, 0.80, 0.01, 0.30, 0.02, 0.60]
        wl = HierWorkload(n, 0.25, sched, mat_seed=711, trace_seed=722)
        try:
            _, oracle_ck = python_oracle_trace(
                n, wl.row_ptr, wl.col_idx, wl.vals, wl.offsets, wl.d_idx, wl.d_val
            )
            m_dense = wl.run(MODE_DENSE, unroll_factor=2, prefetch_dist=0)
            m_csr = wl.run(MODE_CSR, unroll_factor=2, prefetch_dist=8)
            m_delta = wl.run(MODE_DELTA_CSC, unroll_factor=4, prefetch_dist=8)
            m_adapt = wl.run(MODE_ADAPTIVE, theta_delta=0.10, theta_density=0.20, unroll_factor=2, prefetch_dist=8)

            self.assertEqual(m_dense.checksum, oracle_ck)
            self.assertEqual(m_csr.checksum, oracle_ck)
            self.assertEqual(m_delta.checksum, oracle_ck)
            self.assertEqual(m_adapt.checksum, oracle_ck)
            self.assertGreater(m_adapt.delta_ticks, 0)
            self.assertGreater(m_adapt.dense_ticks, 0)
            self.assertLess(m_delta.total_macs, m_dense.total_macs)
        finally:
            wl.close()

    def test_v71_equal_budget_4_optimizers_respect_budget_and_produce_valid_configs(self) -> None:
        n = 64
        sched = [0.02] * 6 + [0.50] * 4
        wls = [
            HierWorkload(n, 0.05, sched, mat_seed=801, trace_seed=811),
            HierWorkload(n, 0.40, sched, mat_seed=802, trace_seed=812),
        ]
        try:
            res = run_equal_budget_tournament(wls, budget=10, seed=7100)
            self.assertEqual(set(res.keys()), {"random_search", "evolutionary_ea", "bayesian_gp_ei", "reg_ucb_hybrid"})
            for name, info in res.items():
                self.assertEqual(info["evals"], 10, f"{name} exceeded equal budget")
                self.assertGreater(info["train_us"], 0.0)
        finally:
            for wl in wls:
                wl.close()


if __name__ == "__main__":
    unittest.main()
