"""Unit tests for GPU-Native OS v7.6 (`GNO-COST-FLOOR-CTRL`)."""
import ctypes
import unittest

from experiments.v76.experiment import (
    GnoV76Metrics,
    generate_block_sparse_matrix,
    generate_shifting_tx_trace,
    load_lib,
    python_tx_oracle,
)


class TestGnoV76CostFloorCtrl(unittest.TestCase):
    def test_v76_bit_exact_and_cost_floor_burst_drain_active(self) -> None:
        lib = load_lib()
        n = 128
        nb = n // 8
        rp, ci, va = generate_block_sparse_matrix(n, 0.25, seed=769)
        phases = [(24, 2, 4), (16, 12, nb), (24, 2, 4)]
        n_ticks = sum(p[0] for p in phases)
        offs, bcs, bvals, aborts = generate_shifting_tx_trace(nb, phases, abort_rate=0.20, seed=770)
        ock = python_tx_oracle(n, rp, ci, va, offs, bcs, bvals, aborts)

        ctx = lib.gno_v76_create(
            n, len(va),
            (ctypes.c_int32 * len(rp))(*rp),
            (ctypes.c_int32 * len(ci))(*ci),
            (ctypes.c_uint64 * len(va))(*va),
        )
        c_off = (ctypes.c_int32 * len(offs))(*offs)
        c_bc = (ctypes.c_int32 * len(bcs))(*bcs)
        c_bv = (ctypes.c_uint64 * len(bvals))(*bvals)
        c_ab = (ctypes.c_uint8 * len(aborts))(*aborts)

        try:
            m_b1 = GnoV76Metrics()
            m_cf = GnoV76Metrics()
            lib.gno_v76_run(ctx, 0, 1, 1, 0.5, n_ticks, c_off, c_bc, c_bv, c_ab, ctypes.byref(m_b1))
            lib.gno_v76_run(ctx, 2, 4, 16, 0.5, n_ticks, c_off, c_bc, c_bv, c_ab, ctypes.byref(m_cf))

            self.assertEqual(m_b1.checksum, ock)
            self.assertEqual(m_cf.checksum, ock)
            self.assertGreater(m_cf.burst_drain_batches, 0)
            self.assertLess(m_cf.total_macs, m_b1.total_macs)
        finally:
            lib.gno_v76_destroy(ctx)


if __name__ == "__main__":
    unittest.main()
