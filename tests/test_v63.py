"""Regression & bit-exact equivalence tests for GPU-Native OS v6.3 (`GNO-WAVE`)."""
import os
import unittest

from experiments.v62.runtime import GnoV62NativeKernel, DEFAULT_CFG_V62
from experiments.v63.runtime import (
    DEFAULT_CFG_V63,
    GnoV63NativeKernel,
    emit_v63_cuda_megakernel,
    eval_wave_python_oracle,
)


class TestV63WaveKernel(unittest.TestCase):
    def test_bit_exact_against_python_oracle_and_posix_across_ablations(self) -> None:
        k63 = GnoV63NativeKernel()
        k62 = GnoV62NativeKernel()
        try:
            for regime in (0, 1, 2):
                oracle = eval_wave_python_oracle(n_ops=9_600, regime=regime, seed=3001)
                posix = k63.run_wave_bench("posix_pipe_criu", 1, 9_600, regime, 3001, DEFAULT_CFG_V63)
                ref62 = k62.run_stream_bench("v62_stream", 2, 9_600, regime, 3001, DEFAULT_CFG_V62)

                for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                    self.assertEqual(posix[key], oracle[key], f"POSIX vs oracle mismatch on {key} reg={regime}")
                    self.assertEqual(ref62[key], oracle[key], f"v62 vs oracle mismatch on {key} reg={regime}")

                # Verify all 4 (wave_simd x soa_ckpt) ablation combinations match bit-for-bit
                for wave_simd in (0, 1):
                    for soa_ckpt in (0, 1):
                        cfg = dict(DEFAULT_CFG_V63, wave_simd=wave_simd, soa_ckpt=soa_ckpt)
                        res = k63.run_wave_bench("v63_wave", 2, 9_600, regime, 3001, cfg)
                        for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                            self.assertEqual(res[key], oracle[key], f"v63(wave={wave_simd},soa={soa_ckpt}) mismatch on {key} reg={regime}")
                        if soa_ckpt == 1:
                            self.assertEqual(res["ckpt_alloc_calls"], 0, f"Expected 0 ckpt_alloc_calls in SoA mode reg={regime}")
                        else:
                            self.assertGreater(res["ckpt_alloc_calls"], 0, f"Expected >0 ckpt_alloc_calls in AoS mode reg={regime}")
        finally:
            k63.close()
            k62.close()

    def test_soa_ckpt_exact_25pct_memory_reduction(self) -> None:
        k63 = GnoV63NativeKernel()
        try:
            for regime in (0, 1, 2):
                r_aos = k63.run_wave_bench("v63_wave", 2, 19_200, regime, 3001, dict(DEFAULT_CFG_V63, soa_ckpt=0))
                r_soa = k63.run_wave_bench("v63_wave", 2, 19_200, regime, 3001, dict(DEFAULT_CFG_V63, soa_ckpt=1))
                self.assertEqual(r_soa["retained_bytes"] * 4, r_aos["retained_bytes"] * 3)
                self.assertEqual(r_soa["written_bytes"] * 4, r_aos["written_bytes"] * 3)
                self.assertEqual(r_soa["ckpt_alloc_calls"], 0)
                self.assertGreaterEqual(r_aos["ckpt_alloc_calls"], 100)
        finally:
            k63.close()

    def test_cuda_megakernel_artifact_emission(self) -> None:
        out_cu = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "v63", "gno_v63_wave_megakernel.cu")
        sha = emit_v63_cuda_megakernel(out_cu)
        self.assertEqual(len(sha), 12)
        self.assertTrue(os.path.exists(out_cu))


if __name__ == "__main__":
    unittest.main()
