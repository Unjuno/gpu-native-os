"""Unit tests for GPU-Native OS v7.2 (`GNO-BSR-CODEGEN`)."""
import ctypes
import os
import random
import unittest

from experiments.v72.experiment import (
    CUDA_SRC,
    MODE_AUTO,
    MODE_BSR8,
    MODE_CSR,
    MODE_DENSE,
    WGSL_SRC,
    GnoV72Metrics,
    generate_structured_matrix,
    load_lib,
    python_oracle_spmv,
)


class TestGnoV72BsrCodegen(unittest.TestCase):
    def test_v72_bit_exact_and_structural_fill_ratio_routing(self) -> None:
        lib = load_lib()
        n = 128
        rng = random.Random(7299)
        x_py = [rng.getrandbits(64) | 1 for _ in range(n)]
        c_x = (ctypes.c_uint64 * n)(*x_py)

        rp, ci, va = generate_structured_matrix(n, "block_sparse", 0.125, seed=721)
        ock = python_oracle_spmv(n, rp, ci, va, x_py)
        ctx = lib.gno_v72_create(
            n, len(va), (ctypes.c_int32 * len(rp))(*rp),
            (ctypes.c_int32 * len(ci))(*ci), (ctypes.c_uint64 * len(va))(*va),
        )
        try:
            for mid in (MODE_DENSE, MODE_CSR, MODE_BSR8, MODE_AUTO):
                m = GnoV72Metrics()
                lib.gno_v72_run(ctx, mid, 4, c_x, 0.35, 0.50, ctypes.byref(m))
                self.assertEqual(m.checksum, ock)
                if mid == MODE_AUTO:
                    self.assertEqual(m.chosen_mode, MODE_BSR8)
                    self.assertAlmostEqual(m.fill_ratio, 1.0, places=3)
        finally:
            lib.gno_v72_destroy(ctx)

        rp2, ci2, va2 = generate_structured_matrix(n, "unstructured", 0.02, seed=722)
        ock2 = python_oracle_spmv(n, rp2, ci2, va2, x_py)
        ctx2 = lib.gno_v72_create(
            n, len(va2), (ctypes.c_int32 * len(rp2))(*rp2),
            (ctypes.c_int32 * len(ci2))(*ci2), (ctypes.c_uint64 * len(va2))(*va2),
        )
        try:
            m_auto = GnoV72Metrics()
            lib.gno_v72_run(ctx2, MODE_AUTO, 4, c_x, 0.35, 0.50, ctypes.byref(m_auto))
            self.assertEqual(m_auto.checksum, ock2)
            self.assertEqual(m_auto.chosen_mode, MODE_CSR)
            self.assertLess(m_auto.fill_ratio, 0.35)
        finally:
            lib.gno_v72_destroy(ctx2)

    def test_v72_cuda_and_wgsl_reference_backends_present(self) -> None:
        self.assertTrue(os.path.exists(CUDA_SRC))
        self.assertTrue(os.path.exists(WGSL_SRC))
        with open(CUDA_SRC, "r", encoding="utf-8") as f:
            cu = f.read()
        with open(WGSL_SRC, "r", encoding="utf-8") as f:
            wgsl = f.read()
        self.assertIn("__shfl_down_sync", cu)
        self.assertIn("gno_v72_bsr8_spmv_u64", cu)
        self.assertIn("@compute @workgroup_size(64, 1, 1)", wgsl)
        self.assertIn("fn u64_mul", wgsl)


if __name__ == "__main__":
    unittest.main()
