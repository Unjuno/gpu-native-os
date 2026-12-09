"""Functional & bit-exactness regression tests for GPU-Native OS v6.5 (`GNO-ADAPT`)."""
import os
import tempfile
import unittest

from experiments.v65.runtime import (
    GnoV65NativeKernel,
    emit_v65_cuda_megakernel,
    eval_adapt_python_oracle,
)


class TestV65Adapt(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k = GnoV65NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k.close()

    def test_bit_exactness_all_regimes_and_ablations(self) -> None:
        """All 4 (adapt_union x wave_read_batch) ablations + POSIX must match pure-Python oracle bit-for-bit."""
        for regime in (0, 1, 2):
            seed = 3001 + regime * 7
            n_ops = 9_600
            oracle = eval_adapt_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            posix = self.k.run_adapt_bench(mode="posix_pipe_criu", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                self.assertEqual(posix[key], oracle[key], f"POSIX mismatch regime={regime} key={key}")

            for au in (0, 1):
                for wr in (0, 1):
                    res = self.k.run_adapt_bench(
                        mode="v65_adapt",
                        workers=2,
                        n_ops=n_ops,
                        regime=regime,
                        seed=seed,
                        config={"union_filter": 1, "adapt_union": au, "wave_read_batch": wr},
                    )
                    for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                        self.assertEqual(
                            res[key],
                            oracle[key],
                            f"v65 mismatch regime={regime} au={au} wr={wr} key={key}",
                        )
                    self.assertEqual(res["ckpt_alloc_calls"], 0)
                    if wr == 1:
                        self.assertGreater(res["wave_read_flushes"], 0)
                    else:
                        self.assertEqual(res["wave_read_flushes"], 0)
                    if au == 1 and regime == 2:
                        self.assertGreater(res["union_gated_off"], 0)
                    elif au == 0:
                        self.assertEqual(res["union_gated_off"], 0)

    def test_v65_matches_v64_cross_version(self) -> None:
        """v6.5 must match unmodified v6.4 bit-for-bit at larger scale (N=36,864) across all 3 regimes."""
        from experiments.v64.runtime import GnoV64NativeKernel
        v65_res = {}
        for regime in (0, 1, 2):
            v65_res[regime] = self.k.run_adapt_bench(
                mode="v65_adapt",
                workers=2,
                n_ops=36_864,
                regime=regime,
                seed=4001,
                config={"union_filter": 1, "adapt_union": 1, "wave_read_batch": 1},
            )
        self.k.close()
        k64 = GnoV64NativeKernel()
        try:
            for regime in (0, 1, 2):
                r64 = k64.run_pipe_bench(mode="v64_pipe", workers=2, n_ops=36_864, regime=regime, seed=4001)
                r65 = v65_res[regime]
                for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                    self.assertEqual(r65[key], r64[key], f"v65 vs v64 mismatch regime={regime} key={key}")
                self.assertEqual(r65["written_bytes"], r64["written_bytes"])
                self.assertGreater(r65["wave_read_flushes"], 0)
        finally:
            k64.close()
            self.__class__.k = GnoV65NativeKernel()

    def test_cuda_megakernel_v65_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "gno_v65_adapt_megakernel.cu")
            h = emit_v65_cuda_megakernel(out)
            self.assertEqual(len(h), 12)
            with open(out, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("gno_v65_adapt_exec_read_wave_kernel", src)
            self.assertIn("gno_v65_warp_xor_reduce", src)


if __name__ == "__main__":
    unittest.main()
