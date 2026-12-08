"""Unit tests for GPU-Native OS v7.7 (`GNO-SELF-BOOT-OS`)."""
import ctypes
import unittest

from experiments.v77.experiment import (
    MODE_GNO_FULL,
    MODE_GNO_NO_BATCH,
    MODE_GNO_NO_DELTA,
    MODE_POSIX_REF,
    GnoV77Metrics,
    generate_block_sparse_matrix,
    generate_os_workload,
    load_lib,
    python_full_os_oracle,
)


class TestGnoV77SelfBootOs(unittest.TestCase):
    def test_v77_full_os_bit_exact_isolation_zero_malloc_and_zero_locks(self) -> None:
        lib = load_lib()
        n = 128
        nb = n // 8
        n_accts = 8
        rp, ci, va = generate_block_sparse_matrix(n, 0.25, seed=779)
        wl = generate_os_workload(
            nb, n_accts, [(20, 2, 4), (8, 12, nb), (20, 2, 4)],
            txs_per_tick=8, abort_rate=0.20, stale_cap_rate=0.10, seed=780,
        )
        oracle_dig, expected_stale = python_full_os_oracle(n, rp, ci, va, wl)

        ctx = lib.gno_v77_boot(
            n, len(va),
            (ctypes.c_int32 * len(rp))(*rp),
            (ctypes.c_int32 * len(ci))(*ci),
            (ctypes.c_uint64 * len(va))(*va),
            n_accts,
        )
        c_off = (ctypes.c_int32 * len(wl["offsets"]))(*wl["offsets"])
        c_bc = (ctypes.c_int32 * len(wl["bcs"]))(*wl["bcs"])
        c_bv = (ctypes.c_uint64 * len(wl["bvals"]))(*wl["bvals"])
        c_ab = (ctypes.c_uint8 * len(wl["aborts"]))(*wl["aborts"])
        c_me = (ctypes.c_uint32 * len(wl["msg_ep"]))(*wl["msg_ep"])
        c_mn = (ctypes.c_uint32 * len(wl["min_ep"]))(*wl["min_ep"])
        c_ts = (ctypes.c_int32 * len(wl["tx_src"]))(*wl["tx_src"])
        c_td = (ctypes.c_int32 * len(wl["tx_dst"]))(*wl["tx_dst"])
        c_ta = (ctypes.c_uint64 * len(wl["tx_amt"]))(*wl["tx_amt"])
        c_ib = (ctypes.c_uint64 * len(wl["init_bal"]))(*wl["init_bal"])

        try:
            m_posix = GnoV77Metrics()
            m_full = GnoV77Metrics()
            for mid, target in [
                (MODE_POSIX_REF, m_posix),
                (MODE_GNO_NO_DELTA, None),
                (MODE_GNO_NO_BATCH, None),
                (MODE_GNO_FULL, m_full),
            ]:
                m = target if target is not None else GnoV77Metrics()
                lib.gno_v77_run_os(
                    ctx, mid, 5.0, 16, wl["n_ticks"], c_off, c_bc, c_bv, c_ab,
                    c_me, c_mn, wl["txs_per_tick"], c_ts, c_td, c_ta, c_ib, ctypes.byref(m),
                )
                self.assertEqual(m.composite_digest, oracle_dig)
                self.assertEqual(m.stale_caps_rejected, expected_stale)

            self.assertEqual(m_full.runtime_mallocs, 0)
            self.assertEqual(m_full.mutex_ops, 0)
            self.assertGreater(m_posix.runtime_mallocs, 0)
            self.assertGreater(m_posix.mutex_ops, 0)
            self.assertLess(m_full.ckpt_bytes, m_posix.ckpt_bytes)
        finally:
            lib.gno_v77_shutdown(ctx)


if __name__ == "__main__":
    unittest.main()
