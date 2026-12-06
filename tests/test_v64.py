"""Functional & bit-exactness regression tests for GPU-Native OS v6.4 (`GNO-PIPE`)."""
import os
import tempfile
import unittest

from experiments.v64.runtime import (
    GnoV64NativeKernel,
    emit_v64_cuda_megakernel,
    eval_pipe_python_oracle,
)


class TestV64Pipe(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k = GnoV64NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k.close()

    def test_bit_exactness_all_regimes_and_ablations(self) -> None:
        """All 4 (union_filter x pf_root) ablations + POSIX must match pure-Python oracle bit-for-bit."""
        for regime in (0, 1, 2):
            seed = 3001 + regime * 7
            n_ops = 9_600
            oracle = eval_pipe_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            posix = self.k.run_pipe_bench(mode="posix_pipe_criu", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                self.assertEqual(posix[key], oracle[key], f"POSIX mismatch regime={regime} key={key}")

            for uf in (0, 1):
                for pf in (0, 1):
                    res = self.k.run_pipe_bench(
                        mode="v64_pipe",
                        workers=2,
                        n_ops=n_ops,
                        regime=regime,
                        seed=seed,
                        config={"union_filter": uf, "pf_root": pf},
                    )
                    for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                        self.assertEqual(
                            res[key],
                            oracle[key],
                            f"v64 mismatch regime={regime} uf={uf} pf={pf} key={key}",
                        )
                    self.assertEqual(res["ckpt_alloc_calls"], 0)
                    if uf == 1:
                        self.assertGreater(res["union_read_fast_hits"], 0)
                    else:
                        self.assertEqual(res["union_read_fast_hits"], 0)

    def test_v64_matches_v63_cross_version(self) -> None:
        """v6.4 must match unmodified v6.3 bit-for-bit at larger scale (N=36,864) across all 3 regimes."""
        from experiments.v63.runtime import GnoV63NativeKernel
        k63 = GnoV63NativeKernel()
        try:
            for regime in (0, 1, 2):
                r63 = k63.run_wave_bench(mode="v63_wave", workers=2, n_ops=36_864, regime=regime, seed=4001)
                r64 = self.k.run_pipe_bench(
                    mode="v64_pipe",
                    workers=2,
                    n_ops=36_864,
                    regime=regime,
                    seed=4001,
                    config={"union_filter": 1, "pf_root": 1},
                )
                for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                    self.assertEqual(r64[key], r63[key], f"v64 vs v63 mismatch regime={regime} key={key}")
                self.assertEqual(r64["written_bytes"], r63["written_bytes"])
                self.assertGreater(r64["union_read_fast_hits"], 0)
        finally:
            k63.close()

    def test_cuda_megakernel_v64_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "gno_v64_pipe_megakernel.cu")
            h = emit_v64_cuda_megakernel(out)
            self.assertEqual(len(h), 12)
            with open(out, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("gno_v64_pipe_union_read_kernel", src)
            self.assertIn("s_union_bm", src)


if __name__ == "__main__":
    unittest.main()
