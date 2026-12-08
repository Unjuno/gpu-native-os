"""Unit & Oracle Regression Tests for GPU-Native OS v6.3 (`GNO-FUSE16`)."""
import os
import tempfile
import unittest

from experiments.v63.experiment import (
    build_qr_orthonormal_features,
    encode_onehot_v63,
    enumerate_space_v63,
    run_policy_search_v63,
)
from experiments.v63.runtime import (
    GnoV63NativeKernel,
    emit_v63_cuda_megakernel,
    eval_fuse16_python_oracle,
)


class TestGnoV63Fuse16(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernel = GnoV63NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kernel.close()

    def test_pure_python_oracle_bit_exactness(self) -> None:
        for regime in (1, 2, 0):
            ref = eval_fuse16_python_oracle(n_ops=960, regime=regime, seed=4001)
            for bw in (8, 16):
                for m4 in (0, 1):
                    for fg in (1, 2):
                        got = self.kernel.run_fuse16_bench(
                            mode="v63_fuse16_avx512", workers=2, n_ops=960, regime=regime, seed=4001,
                            config={"bucket_way": bw, "prefetch_dist": 4, "rec_m4_mode": m4, "filter_gran": fg},
                        )
                        for k in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "fault_cnt", "cap_fault_cnt"):
                            self.assertEqual(got[k], ref[k], f"Mismatch reg={regime} bw={bw} m4={m4} fg={fg} {k}")

    def test_zero_malloc_slab_m4_coverage_and_cuda_emit(self) -> None:
        # Warmup slab
        self.kernel.run_fuse16_bench(mode="v63_fuse16_avx512", workers=2, n_ops=46_080, regime=1, seed=4001)
        res = self.kernel.run_fuse16_bench(
            mode="v63_fuse16_avx512", workers=2, n_ops=46_080, regime=1, seed=4002,
            config={"bucket_way": 16, "prefetch_dist": 4, "rec_m4_mode": 1, "filter_gran": 2},
        )
        self.assertEqual(res["ckpt_malloc_calls"], 0)
        self.assertGreater(res["ckpt_slab_allocs"], 0)
        # Expect >= 75% of 15 * 1024 = 15,360 pages routed through m4 fast path on massive_sparse
        cov = res["rec_m4_fast_pages"] / (15.0 * 1024.0)
        self.assertGreaterEqual(cov, 0.75)
        self.assertGreater(res["rec_fast_pairs"], 5000)

        with tempfile.TemporaryDirectory() as td:
            cu_path = emit_v63_cuda_megakernel(os.path.join(td, "gno_v63.cu"))
            self.assertTrue(os.path.exists(cu_path))
            with open(cu_path, "r", encoding="utf-8") as f:
                txt = f.read()
            self.assertIn("gno_v63_fuse16_rec_m4_kernel", txt)
            self.assertIn("__reduce_xor_sync", txt)

    def test_qr_orthonormal_bandit_and_budget(self) -> None:
        space = enumerate_space_v63()
        self.assertEqual(len(space), 1944)
        Phi_qr, orth_err, kappa2 = build_qr_orthonormal_features(space)
        self.assertEqual(Phi_qr.shape, (1944, 12))
        self.assertLessEqual(orth_err, 1e-12)
        self.assertLessEqual(kappa2, 1.0001)
        Phi_oh = encode_onehot_v63(space)
        best_idx, trace, wall_ms, n_dist = run_policy_search_v63(
            self.kernel, "mm_nig_ts_v63", 4001, space, Phi_qr, Phi_oh, budget=18, n_train=9600
        )
        self.assertGreaterEqual(best_idx, 0)
        self.assertLess(best_idx, len(space))
        self.assertEqual(len(trace), 18)
        self.assertGreaterEqual(n_dist, 4)
        self.assertLess(wall_ms, 5000.0)


if __name__ == "__main__":
    unittest.main()
