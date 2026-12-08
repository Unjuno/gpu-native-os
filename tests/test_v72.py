"""Unit tests for GPU-Native OS v7.2 (GNO-TELEM16)."""
import itertools
import unittest

from experiments.v72.runtime import GnoV72NativeKernel, eval_telem16_python_oracle


class TestV72Telem16(unittest.TestCase):
    def test_v72_oracle_all_modes_and_telemetry(self) -> None:
        k = GnoV72NativeKernel()
        try:
            for regime in (0, 1, 2):
                oracle = eval_telem16_python_oracle(n_ops=9216, regime=regime, seed=4701)
                for h1, h2, h3 in itertools.product((0, 1), repeat=3):
                    res = k.run_telem16_bench(
                        mode=1, workers=1, n_ops=9216, regime=regime, seed=4701,
                        config={"p0_simd_rw_mode": h1, "ipc_rec_batch_mode": h2, "telem_adapt_mode": h3},
                    )
                    for fld in (
                        "read_xor_64", "ipc_xor_64", "recovered_xor_64",
                        "fault_cnt", "cap_fault_cnt", "committed_writes",
                        "aborted_writes", "ipc_msgs_committed", "ipc_msgs_aborted",
                    ):
                        self.assertEqual(
                            res[fld], oracle[fld],
                            f"Mismatch regime={regime} h=({h1},{h2},{h3}) {fld}",
                        )
                    if (h1, h2, h3) == (1, 1, 1):
                        if regime == 1:
                            self.assertGreater(res["p0_simd_rw_batches"], 0)
                            self.assertGreater(res["rec_chunk_hash_batches"], 0)
                            self.assertEqual(res["telem_hot_asids"], 0)
                            self.assertEqual(res["ipc_batch_sectors"], 0)
                        elif regime == 2:
                            self.assertEqual(res["p0_simd_rw_batches"], 0)
                            self.assertEqual(res["telem_hot_asids"], 15)
                            self.assertEqual(res["ipc_batch_sectors"], 0)

                # Verify H2a (ipc_rec_batch_mode=2) bit-exactness and counter activation
                res_ipc = k.run_telem16_bench(
                    mode=1, workers=1, n_ops=9216, regime=regime, seed=4701,
                    config={"p0_simd_rw_mode": 1, "ipc_rec_batch_mode": 2, "telem_adapt_mode": 1},
                )
                self.assertEqual(res_ipc["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(res_ipc["recovered_xor_64"], oracle["recovered_xor_64"])
                if regime in (0, 1):
                    self.assertGreater(res_ipc["ipc_batch_sectors"], 0)
        finally:
            k.close()

    def test_v72_multiworker_parity(self) -> None:
        k = GnoV72NativeKernel()
        try:
            for regime in (0, 1, 2):
                oracle = eval_telem16_python_oracle(n_ops=9216, regime=regime, seed=4702)
                res = k.run_telem16_bench(mode=1, workers=2, n_ops=9216, regime=regime, seed=4702)
                self.assertEqual(res["read_xor_64"], oracle["read_xor_64"])
                self.assertEqual(res["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(res["recovered_xor_64"], oracle["recovered_xor_64"])
        finally:
            k.close()


if __name__ == "__main__":
    unittest.main()
