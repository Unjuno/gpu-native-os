"""Unit and differential tests for GPU-Native OS v6.2 (`GNO-MULTI-WARP`)."""
import os
import tempfile
import unittest

from experiments.v62.experiment import build_cooperative_multi_asid_prog
from experiments.v62.runtime import (
    CAP_ALL,
    DEFAULT_V62_CFG,
    SIMD_AVX2_8,
    SIMD_AVX512_16,
    SIMD_SCALAR,
    SIMD_SSE2_4,
    GnoV62NativeKernel,
    emit_v62_cuda_megakernel,
    emit_v62_wgsl_kernel,
    eval_multi_asid_python_oracle,
)


class TestV62MultiWarp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernel = GnoV62NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kernel.close()

    def test_multi_asid_isa_matches_python_oracle_across_all_simd_tiers(self) -> None:
        prog = build_cooperative_multi_asid_prog()
        ref = eval_multi_asid_python_oracle(prog, num_asids=16, max_steps=2048, cap_perms=CAP_ALL, seed=2901)
        self.assertEqual(ref["asids_completed"], 16)
        self.assertEqual(ref["total_ipc_msgs"], 16 * 16)
        self.assertEqual(ref["total_tx_aborts"], 16)
        for tier in (SIMD_SCALAR, SIMD_SSE2_4, SIMD_AVX2_8, SIMD_AVX512_16):
            cfg = dict(DEFAULT_V62_CFG, simd_tier=tier)
            got = self.kernel.run_multi_asid_isa(prog, num_asids=16, max_steps=2048, cap_perms=CAP_ALL, seed=2901, config=cfg)
            self.assertEqual(got, ref, f"Multi-ASID ISA mismatch on simd_tier={tier}")

    def test_multi_asid_32_cross_mode_bit_exactness(self) -> None:
        for regime in (0, 1, 2):
            base_cfg = dict(DEFAULT_V62_CFG, num_asids=8, workers=2, simd_tier=SIMD_SCALAR, autopilot=0)
            ref = self.kernel.run_multi_bench("posix_multi_asid", 1024, regime, 2901, base_cfg)
            for tier in (SIMD_SCALAR, SIMD_SSE2_4, SIMD_AVX2_8, SIMD_AVX512_16):
                for ap in (0, 1):
                    cfg = dict(DEFAULT_V62_CFG, num_asids=8, workers=2, simd_tier=tier, autopilot=ap)
                    got = self.kernel.run_multi_bench("v62_simd16", 1024, regime, 2901, cfg)
                    self.assertEqual(got["read_xor_64"], ref["read_xor_64"])
                    self.assertEqual(got["ipc_xor_64"], ref["ipc_xor_64"])
                    self.assertEqual(got["recovered_xor_64"], ref["recovered_xor_64"])
                    self.assertEqual(got["fb_xor_64"], ref["fb_xor_64"])

    def test_cuda_and_wgsl_emission(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cu_p = os.path.join(td, "v62.cu")
            wgsl_p = os.path.join(td, "v62.wgsl")
            self.assertEqual(len(emit_v62_cuda_megakernel(cu_p)), 12)
            self.assertEqual(len(emit_v62_wgsl_kernel(wgsl_p)), 12)
            with open(cu_p, "r", encoding="utf-8") as f:
                self.assertIn("gno_v62_halfwarp_probe16", f.read())
            with open(wgsl_p, "r", encoding="utf-8") as f:
                self.assertIn("gno_v62_multi_asid_probe", f.read())


if __name__ == "__main__":
    unittest.main()
