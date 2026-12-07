"""Unit tests for GPU-Native OS v7.3 (`GNO-DELTA-BSR-TX`)."""
import ctypes
import unittest

from experiments.v73.experiment import (
    MODE_AUTO,
    MODE_BSR8,
    MODE_CSR,
    MODE_DELTA_BSC8,
    MODE_DENSE,
    GnoV73Metrics,
    generate_block_sparse_matrix,
    generate_tx_block_trace,
    load_lib,
    python_tx_oracle,
)


class TestGnoV73DeltaBsrTx(unittest.TestCase):
    def test_v73_bit_exact_tx_commits_and_aborts_across_all_modes_and_undo_savings(self) -> None:
        lib = load_lib()
        n = 128
        nb = n // 8
        rp, ci, va = generate_block_sparse_matrix(n, 0.125, seed=739)
        sched = [1, 2, 12, 1, 14, 2, 1, 10]
        offs, bcs, bvals, aborts = generate_tx_block_trace(nb, sched, abort_rate=0.35, seed=740)
        aborts[0] = 0
        aborts[1] = 1
        aborts[2] = 1
        aborts[3] = 0
        ock = python_tx_oracle(n, rp, ci, va, offs, bcs, bvals, aborts)

        ctx = lib.gno_v73_create(
            n, len(va), (ctypes.c_int32 * len(rp))(*rp),
            (ctypes.c_int32 * len(ci))(*ci), (ctypes.c_uint64 * len(va))(*va),
        )
        c_off = (ctypes.c_int32 * len(offs))(*offs)
        c_bc = (ctypes.c_int32 * len(bcs))(*bcs)
        c_bv = (ctypes.c_uint64 * len(bvals))(*bvals)
        c_ab = (ctypes.c_uint8 * len(aborts))(*aborts)

        try:
            m_full = GnoV73Metrics()
            m_undo = GnoV73Metrics()
            m_auto = GnoV73Metrics()
            for mid, use_undo, target in [
                (MODE_DENSE, 0, None),
                (MODE_CSR, 0, None),
                (MODE_BSR8, 0, None),
                (MODE_DELTA_BSC8, 0, m_full),
                (MODE_DELTA_BSC8, 1, m_undo),
                (MODE_AUTO, 1, m_auto),
            ]:
                m = target if target is not None else GnoV73Metrics()
                lib.gno_v73_run_tx_trace(
                    ctx, mid, use_undo, len(sched), c_off, c_bc, c_bv, c_ab,
                    0.25, 0.35, 0.50, ctypes.byref(m),
                )
                self.assertEqual(m.checksum, ock)
                self.assertGreater(m.aborts, 0)
                self.assertGreater(m.commits, 0)

            self.assertLess(m_undo.ckpt_bytes, m_full.ckpt_bytes)
            self.assertGreater(m_auto.delta_bsc_ticks, 0)
            self.assertGreater(m_auto.bsr_ticks, 0)
        finally:
            lib.gno_v73_destroy(ctx)


if __name__ == "__main__":
    unittest.main()
