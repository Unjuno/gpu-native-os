"""Unit and bit-exactness verification tests for GPU-Native OS v6.2 (`GNO-KV16-S4`)."""
import unittest

from experiments.v61.runtime import GnoV61NativeKernel
from experiments.v62.runtime import GnoV62NativeKernel, eval_kv16s4_python_oracle


class TestGnoV62Kv16S4(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k61 = GnoV61NativeKernel()
        cls.k62 = GnoV62NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k62.close()
        cls.k61.close()

    def test_bit_exact_against_python_oracle_and_v61(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_kv16s4_python_oracle(n_ops=9_600, regime=regime, seed=3001)
            r61 = self.k61.run_kv16p2_bench(
                mode="v61_kv16p2", workers=2, n_ops=9_600, regime=regime, seed=3001
            )
            for dp in (0, 1):
                for bm in (0, 1):
                    r62 = self.k62.run_kv16s4_bench(
                        mode="v62_kv16s4",
                        workers=2,
                        n_ops=9_600,
                        regime=regime,
                        seed=3001,
                        config={"dense_ptr_fast": dp, "batch_read_mix": bm, "prefetch_dist": 8, "use_avx512_mix": 1},
                    )
                    self.assertEqual(r62["read_xor_64"], oracle["read_xor_64"])
                    self.assertEqual(r62["ipc_xor_64"], oracle["ipc_xor_64"])
                    self.assertEqual(r62["recovered_xor_64"], oracle["recovered_xor_64"])
                    self.assertEqual(r62["read_xor_64"], r61["read_xor_64"])
                    self.assertEqual(r62["ipc_xor_64"], r61["ipc_xor_64"])
                    self.assertEqual(r62["recovered_xor_64"], r61["recovered_xor_64"])
                    self.assertEqual(r62["ckpt_alloc_calls"], 0)
                    self.assertEqual(r62["ipc_payload_copied_bytes"], 0)

    def test_ways8_and_ways16_zero_alloc_large(self) -> None:
        ref = self.k62.run_kv16s4_bench(
            mode="posix_pipe_criu", workers=1, n_ops=38_400, regime=1, seed=3002
        )
        for ways in (8, 16):
            r = self.k62.run_kv16s4_bench(
                mode="v62_kv16s4",
                workers=2,
                n_ops=38_400,
                regime=1,
                seed=3002,
                config={"bucket_ways": ways, "dense_ptr_fast": 1, "batch_read_mix": 0, "prefetch_dist": 8},
            )
            self.assertEqual(r["read_xor_64"], ref["read_xor_64"])
            self.assertEqual(r["ipc_xor_64"], ref["ipc_xor_64"])
            self.assertEqual(r["recovered_xor_64"], ref["recovered_xor_64"])
            self.assertEqual(r["ckpt_alloc_calls"], 0)

    def test_feature_dimensions(self) -> None:
        from experiments.v62.experiment import (
            BASE_CFG,
            PHI_COMPACT_DIM,
            PHI_ONEHOT_DIM,
            encode_phi_compact,
            encode_phi_onehot,
        )

        self.assertEqual(len(encode_phi_onehot(BASE_CFG)), PHI_ONEHOT_DIM)
        self.assertEqual(len(encode_phi_compact(BASE_CFG)), PHI_COMPACT_DIM)
        self.assertLess(PHI_COMPACT_DIM, PHI_ONEHOT_DIM)


if __name__ == "__main__":
    unittest.main()
