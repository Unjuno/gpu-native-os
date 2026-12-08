"""Unit tests for GPU-Native OS v7.8 (`GNO-DYNAMIC-PTR-COMPACT`)."""
import ctypes
import unittest

from experiments.v78.experiment import (
    LAYOUT_BITMAP_SLAB,
    LAYOUT_LAZY_COMPACT,
    LAYOUT_PTR_CHASE,
    LAYOUT_SWAP_LAST,
    GnoV78Metrics,
    generate_churn_trace,
    load_lib,
    python_dict_oracle,
)


class TestGnoV78DynamicPtrCompact(unittest.TestCase):
    def test_v78_bit_exact_across_all_4_memory_layouts_and_python_oracle(self) -> None:
        lib = load_lib()
        max_h = 256
        kinds, handles, a0, a1 = generate_churn_trace(
            max_h, target_live_frac=0.30, n_epochs=6, scans_per_epoch=3, churn_per_epoch=24, seed=789
        )
        oracle_dig, oracle_live = python_dict_oracle(max_h, kinds, handles, a0, a1)
        n_ops = len(kinds)
        c_k = (ctypes.c_int32 * n_ops)(*kinds)
        c_h = (ctypes.c_int32 * n_ops)(*handles)
        c_a0 = (ctypes.c_uint64 * n_ops)(*a0)
        c_a1 = (ctypes.c_uint64 * n_ops)(*a1)

        m_ptr = GnoV78Metrics()
        m_swap = GnoV78Metrics()
        for lid, target in [
            (LAYOUT_PTR_CHASE, m_ptr),
            (LAYOUT_BITMAP_SLAB, None),
            (LAYOUT_LAZY_COMPACT, None),
            (LAYOUT_SWAP_LAST, m_swap),
        ]:
            m = target if target is not None else GnoV78Metrics()
            lib.gno_v78_run_layout(lid, max_h, n_ops, c_k, c_h, c_a0, c_a1, ctypes.byref(m))
            self.assertEqual(m.digest, oracle_dig)
            self.assertEqual(m.live_count, oracle_live)

        self.assertEqual(m_swap.runtime_mallocs, 0)
        self.assertGreater(m_ptr.runtime_mallocs, 0)
        self.assertGreater(m_swap.compaction_moves, 0)


if __name__ == "__main__":
    unittest.main()
