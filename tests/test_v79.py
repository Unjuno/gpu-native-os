"""Unit tests for GPU-Native OS v7.9 (`GNO-PREFIX-COMPACT-GPU`)."""
import ctypes
import os
import unittest

from experiments.v78.experiment import generate_churn_trace, python_dict_oracle
from experiments.v79.experiment import (
    CUDA_SRC,
    MODE_BITMAP_ONLY,
    MODE_PREFIX_ADAPTIVE,
    MODE_SWAP_LAST,
    WGSL_SRC,
    GnoV79Metrics,
    load_lib,
)


class TestGnoV79PrefixCompactGpu(unittest.TestCase):
    def test_v79_bit_exact_order_preservation_and_zero_churn_moves(self) -> None:
        lib = load_lib()
        max_h = 256
        kinds, handles, a0, a1 = generate_churn_trace(max_h, 0.30, 6, 4, 24, seed=791)
        odig, olive = python_dict_oracle(max_h, kinds, handles, a0, a1)
        n_ops = len(kinds)
        c_k = (ctypes.c_int32 * n_ops)(*kinds)
        c_h = (ctypes.c_int32 * n_ops)(*handles)
        c_a0 = (ctypes.c_uint64 * n_ops)(*a0)
        c_a1 = (ctypes.c_uint64 * n_ops)(*a1)

        m_bm, m_sw, m_px = GnoV79Metrics(), GnoV79Metrics(), GnoV79Metrics()
        lib.gno_v79_run(MODE_BITMAP_ONLY, max_h, n_ops, c_k, c_h, c_a0, c_a1, ctypes.byref(m_bm))
        lib.gno_v79_run(MODE_SWAP_LAST, max_h, n_ops, c_k, c_h, c_a0, c_a1, ctypes.byref(m_sw))
        lib.gno_v79_run(MODE_PREFIX_ADAPTIVE, max_h, n_ops, c_k, c_h, c_a0, c_a1, ctypes.byref(m_px))

        self.assertEqual(m_bm.digest, odig)
        self.assertEqual(m_sw.digest, odig)
        self.assertEqual(m_px.digest, odig)
        self.assertEqual(m_px.live_count, olive)
        self.assertEqual(m_px.order_preserved, 1)
        self.assertEqual(m_sw.order_preserved, 0)

        k2, h2, x0, x1 = generate_churn_trace(max_h, 0.25, 4, 0, 32, seed=792)
        odig2, _ = python_dict_oracle(max_h, k2, h2, x0, x1)
        m_px0 = GnoV79Metrics()
        lib.gno_v79_run(
            MODE_PREFIX_ADAPTIVE, max_h, len(k2),
            (ctypes.c_int32 * len(k2))(*k2), (ctypes.c_int32 * len(k2))(*h2),
            (ctypes.c_uint64 * len(k2))(*x0), (ctypes.c_uint64 * len(k2))(*x1),
            ctypes.byref(m_px0),
        )
        self.assertEqual(m_px0.digest, odig2)
        self.assertEqual(m_px0.compaction_moves, 0)
        self.assertEqual(m_px0.compaction_passes, 0)

    def test_v79_cuda_and_wgsl_compaction_backends_present(self) -> None:
        self.assertTrue(os.path.exists(CUDA_SRC))
        self.assertTrue(os.path.exists(WGSL_SRC))
        with open(CUDA_SRC, "r", encoding="utf-8") as f:
            cu = f.read()
        with open(WGSL_SRC, "r", encoding="utf-8") as f:
            wgsl = f.read()
        self.assertIn("__ballot_sync", cu)
        self.assertIn("__popc", cu)
        self.assertIn("gno_v79_blelloch_compact_u64", wgsl)


if __name__ == "__main__":
    unittest.main()
