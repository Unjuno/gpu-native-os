"""Unit tests for GPU-Native OS v7.5 (`GNO-SLA-BATCH-CTRL`)."""
import ctypes
import unittest

from experiments.v75.experiment import (
    GnoV75Metrics,
    generate_block_sparse_matrix,
    generate_shifting_tx_trace,
    load_lib,
    python_tx_oracle,
)


class TestGnoV75SlaBatchCtrl(unittest.TestCase):
    def test_v75_bit_exact_abort_aware_coalescing_and_aimd_batch_adaptation(self) -> None:
        lib = load_lib()
        n = 128
        nb = n // 8
        rp, ci, va = generate_block_sparse_matrix(n, 0.25, seed=759)
        phases = [(24, 2, 4), (8, 12, nb), (24, 2, 4)]
        n_ticks = sum(p[0] for p in phases)
        offs, bcs, bvals, aborts = generate_shifting_tx_trace(nb, phases, abort_rate=0.20, seed=760)
        aborts[0] = 0
        aborts[1] = 1
        ock = python_tx_oracle(n, rp, ci, va, offs, bcs, bvals, aborts)

        ctx = lib.gno_v75_create(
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
            m_b1 = GnoV75Metrics()
            m_aimd = GnoV75Metrics()
            lib.gno_v75_run_sla(ctx, 0, 1, 1, 10.0, n_ticks, c_off, c_bc, c_bv, c_ab, ctypes.byref(m_b1))
            lib.gno_v75_run_sla(ctx, 1, 2, 16, 10.0, n_ticks, c_off, c_bc, c_bv, c_ab, ctypes.byref(m_aimd))

            self.assertEqual(m_b1.checksum, ock)
            self.assertEqual(m_aimd.checksum, ock)
            self.assertGreater(m_aimd.aborts, 0)
            self.assertGreater(m_aimd.avg_batch_size, 1.5)
            self.assertLess(m_aimd.total_macs, m_b1.total_macs)
        finally:
            lib.gno_v75_destroy(ctx)


if __name__ == "__main__":
    unittest.main()
