"""Unit tests for GPU-Native OS v7.4 (`GNO-SPATIAL-BATCH`)."""
import ctypes
import unittest

from experiments.v74.experiment import (
    GnoV74Metrics,
    generate_block_sparse_matrix,
    generate_block_trace,
    load_lib,
    python_oracle_batched,
)


class TestGnoV74SpatialBatch(unittest.TestCase):
    def test_v74_bit_exact_across_batch_sizes_and_1w_2w_spatial_split(self) -> None:
        lib = load_lib()
        n = 128
        nb = n // 8
        rp, ci, va = generate_block_sparse_matrix(n, 0.25, seed=749)
        offs, bcs, bvals = generate_block_trace(nb, n_ticks=24, k_per_tick=3, hotspot_pool=6, seed=750)
        ock = python_oracle_batched(n, rp, ci, va, offs, bcs, bvals)

        ctx = lib.gno_v74_create(
            n, len(va),
            (ctypes.c_int32 * len(rp))(*rp),
            (ctypes.c_int32 * len(ci))(*ci),
            (ctypes.c_uint64 * len(va))(*va),
        )
        c_off = (ctypes.c_int32 * len(offs))(*offs)
        c_bc = (ctypes.c_int32 * len(bcs))(*bcs)
        c_bv = (ctypes.c_uint64 * len(bvals))(*bvals)

        try:
            m_b1 = GnoV74Metrics()
            m_b8 = GnoV74Metrics()
            for bs in (1, 4, 8):
                for wmode in (1, 2, 0):
                    m = GnoV74Metrics()
                    lib.gno_v74_run_batched(ctx, bs, wmode, 50000, 24, c_off, c_bc, c_bv, ctypes.byref(m))
                    self.assertEqual(m.checksum, ock)
                    if bs == 1 and wmode == 1:
                        m_b1 = m
                    if bs == 8 and wmode == 2:
                        m_b8 = m
            self.assertLess(m_b8.coalesced_blocks_total, m_b1.coalesced_blocks_total)
            self.assertLess(m_b8.total_macs, m_b1.total_macs)
        finally:
            lib.gno_v74_destroy(ctx)


if __name__ == "__main__":
    unittest.main()
