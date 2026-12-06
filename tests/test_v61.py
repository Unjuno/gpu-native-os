"""Unit and bit-exactness verification tests for GPU-Native OS v6.1 (`GNO-KV16-P2`)."""
import unittest

from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v61.runtime import GnoV61NativeKernel, eval_kv16p2_python_oracle


class TestGnoV61Kv16P2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k60 = GnoV60NativeKernel()
        cls.k61 = GnoV61NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k61.close()
        cls.k60.close()

    def test_bit_exact_against_python_oracle_and_v60(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_kv16p2_python_oracle(n_ops=9_600, regime=regime, seed=3001)
            r60 = self.k60.run_kv16_bench(
                mode="v60_kv16_simd", workers=2, n_ops=9_600, regime=regime, seed=3001
            )
            for pf in (0, 4, 8):
                for avx512 in (0, 1):
                    r61 = self.k61.run_kv16p2_bench(
                        mode="v61_kv16p2",
                        workers=2,
                        n_ops=9_600,
                        regime=regime,
                        seed=3001,
                        config={"prefetch_dist": pf, "use_avx512_mix": avx512, "bucket_ways": 16},
                    )
                    self.assertEqual(r61["read_xor_64"], oracle["read_xor_64"])
                    self.assertEqual(r61["ipc_xor_64"], oracle["ipc_xor_64"])
                    self.assertEqual(r61["recovered_xor_64"], oracle["recovered_xor_64"])
                    self.assertEqual(r61["read_xor_64"], r60["read_xor_64"])
                    self.assertEqual(r61["ipc_xor_64"], r60["ipc_xor_64"])
                    self.assertEqual(r61["recovered_xor_64"], r60["recovered_xor_64"])
                    self.assertEqual(r61["ckpt_alloc_calls"], 0)
                    self.assertEqual(r61["ipc_payload_copied_bytes"], 0)

    def test_ways8_and_ways16_zero_alloc_large(self) -> None:
        ref = self.k61.run_kv16p2_bench(
            mode="posix_pipe_criu", workers=1, n_ops=38_400, regime=1, seed=3002
        )
        for ways in (8, 16):
            r = self.k61.run_kv16p2_bench(
                mode="v61_kv16p2",
                workers=2,
                n_ops=38_400,
                regime=1,
                seed=3002,
                config={"bucket_ways": ways, "prefetch_dist": 8, "use_avx512_mix": 1},
            )
            self.assertEqual(r["read_xor_64"], ref["read_xor_64"])
            self.assertEqual(r["ipc_xor_64"], ref["ipc_xor_64"])
            self.assertEqual(r["recovered_xor_64"], ref["recovered_xor_64"])
            self.assertEqual(r["ckpt_alloc_calls"], 0)

    def test_feature_dimensions_and_struct_loss(self) -> None:
        from experiments.v61.experiment import (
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
