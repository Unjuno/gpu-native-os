import unittest

from experiments.v86.dyn_mem_txn_experiment import (
    MemTxnWorkload,
    auto_mem_txn_router,
    build_trace,
    ensure_lib,
    eval_trace_c,
    python_mem_txn_oracle,
)


class TestGnoV86DynMemTxn(unittest.TestCase):
    def test_v86_bit_exact_oracle_across_all_4_modes_and_compaction_invariance(self):
        lib = ensure_lib()
        w = MemTxnWorkload("test_exact", "test", 256, 0.75, 8, 32, 0.50, 4, 9861)
        ev, _ = build_trace(w)
        py_o = python_mem_txn_oracle(ev, w.max_slots)

        for mode in (0, 1, 2, 3):
            res = eval_trace_c(lib, ev, w.max_slots, mode, trials=2)
            self.assertEqual(res["final_digest"], py_o["final_digest"], f"final_digest mismatch mode={mode}")
            self.assertEqual(res["sweep_digest"], py_o["sweep_digest"], f"sweep_digest mismatch mode={mode}")
            self.assertEqual(res["uaf_rejected"], py_o["uaf_rejected"], f"uaf_rejected mismatch mode={mode}")
            self.assertEqual(res["aborts"], py_o["aborts"], f"aborts mismatch mode={mode}")

    def test_v86_uaf_rejection_and_zero_malloc_zero_mutex_and_ckpt_reduction(self):
        lib = ensure_lib()
        w = MemTxnWorkload("test_sec_ckpt", "test", 1024, 0.80, 10, 24, 0.60, 6, 9862)
        ev, _ = build_trace(w)
        r_posix = eval_trace_c(lib, ev, w.max_slots, 0, trials=2)
        r_cmp = eval_trace_c(lib, ev, w.max_slots, 2, trials=2)

        self.assertEqual(r_posix["final_digest"], r_cmp["final_digest"])
        self.assertGreater(r_posix["malloc_calls"], 0)
        self.assertGreater(r_posix["mutex_ops"], 0)
        self.assertEqual(r_cmp["malloc_calls"], 0)
        self.assertEqual(r_cmp["mutex_ops"], 0)
        self.assertGreater(r_cmp["uaf_rejected"], 0)
        self.assertEqual(r_cmp["uaf_rejected"], r_posix["uaf_rejected"])
        # Differential undo log must cut checkpoint bytes substantially vs full snapshot
        self.assertLess(r_cmp["ckpt_bytes"], r_posix["ckpt_bytes"] * 0.5)
        # Compaction must cut sweep gmem traffic on 80% fragmented heap
        r_nocmp = eval_trace_c(lib, ev, w.max_slots, 3, trials=2)
        self.assertLess(r_cmp["gmem_bytes"], r_nocmp["gmem_bytes"] * 0.5)

    def test_v86_router_separates_low_frag_negative_from_high_frag_compaction(self):
        m_low = auto_mem_txn_router({"hole_frac": 0.10, "total_sweeps": 5.0}, s_star=10.0)
        m_high = auto_mem_txn_router({"hole_frac": 0.82, "total_sweeps": 120.0}, s_star=10.0)
        self.assertEqual(m_low, 3)
        self.assertEqual(m_high, 2)


if __name__ == "__main__":
    unittest.main()
