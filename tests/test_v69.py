"""Functional & bit-exactness regression tests for GPU-Native OS v6.9 (`GNO-COMPACT`)."""
import os
import tempfile
import unittest

from experiments.v69.runtime import (
    GnoV69NativeKernel,
    emit_v69_cuda_megakernel,
    eval_compact_python_oracle,
)


class TestV69Compact(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k = GnoV69NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k.close()

    def test_bit_exactness_all_regimes_and_ablations(self) -> None:
        """All 4 (rec_wave8 x hot_dense_fast) ablations + POSIX must match pure-Python oracle bit-for-bit."""
        for regime in (0, 1, 2):
            seed = 3001 + regime * 7
            n_ops = 9_600
            oracle = eval_compact_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            posix = self.k.run_compact_bench(mode="posix_pipe_criu", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                self.assertEqual(posix[key], oracle[key], f"POSIX mismatch regime={regime} key={key}")

            for rw8 in (0, 1):
                for hdf in (0, 1):
                    res = self.k.run_compact_bench(
                        mode="v69_compact",
                        workers=2,
                        n_ops=n_ops,
                        regime=regime,
                        seed=seed,
                        config={"rec_wave8": rw8, "hot_dense_fast": hdf},
                    )
                    for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                        self.assertEqual(
                            res[key],
                            oracle[key],
                            f"v69 mismatch regime={regime} rw8={rw8} hdf={hdf} key={key}",
                        )
                    self.assertEqual(res["ckpt_alloc_calls"], 0)
                    self.assertEqual(res["ipc_alloc_calls"], 0)
                    if rw8 == 1 and regime == 2 and res["avx512_wave_active"] == 1:
                        self.assertGreater(res["rec_wave8_pairs"], 0)
                    elif rw8 == 0:
                        self.assertEqual(res["rec_wave8_pairs"], 0)

    def test_v69_matches_v68_cross_version(self) -> None:
        """v6.9 must match unmodified v6.8 bit-for-bit at larger scale (N=36,864) across all 3 regimes."""
        from experiments.v68.runtime import GnoV68NativeKernel
        v69_results = {}
        for regime in (0, 1, 2):
            v69_results[regime] = self.k.run_compact_bench(
                mode="v69_compact",
                workers=2,
                n_ops=36_864,
                regime=regime,
                seed=4001,
                config={"rec_wave8": 1, "hot_dense_fast": 1},
            )
        self.k.close()
        k68 = GnoV68NativeKernel()
        try:
            for regime in (0, 1, 2):
                r68 = k68.run_gate_bench(mode="v68_gate", workers=2, n_ops=36_864, regime=regime, seed=4001)
                r69 = v69_results[regime]
                for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                    self.assertEqual(r69[key], r68[key], f"v69 vs v68 mismatch regime={regime} key={key}")
                self.assertEqual(r69["written_bytes"], r68["written_bytes"])
                self.assertEqual(r69["ipc_alloc_calls"], 0)
        finally:
            k68.close()
            self.__class__.k = GnoV69NativeKernel()

    def test_cuda_megakernel_v69_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "gno_v69_compact_megakernel.cu")
            h = emit_v69_cuda_megakernel(out)
            self.assertEqual(len(h), 12)
            with open(out, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("gno_v69_compact_dense_write_kernel", src)
            self.assertIn("s_dense_idx_p1", src)


if __name__ == "__main__":
    unittest.main()
