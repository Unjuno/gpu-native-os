"""Functional & bit-exactness regression tests for GPU-Native OS v6.8 (`GNO-GATE`)."""
import os
import tempfile
import unittest

from experiments.v68.runtime import (
    GnoV68NativeKernel,
    emit_v68_cuda_megakernel,
    eval_gate_python_oracle,
)


class TestV68Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.k = GnoV68NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.k.close()

    def test_bit_exactness_all_regimes_and_ablations(self) -> None:
        """All 4 (adapt_pg_idx x rec_wave8) ablations + POSIX must match pure-Python oracle bit-for-bit."""
        for regime in (0, 1, 2):
            seed = 3001 + regime * 7
            n_ops = 9_600
            oracle = eval_gate_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
            posix = self.k.run_gate_bench(mode="posix_pipe_criu", workers=2, n_ops=n_ops, regime=regime, seed=seed)
            for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                self.assertEqual(posix[key], oracle[key], f"POSIX mismatch regime={regime} key={key}")

            for apg in (0, 1):
                for rw8 in (0, 1):
                    res = self.k.run_gate_bench(
                        mode="v68_gate",
                        workers=2,
                        n_ops=n_ops,
                        regime=regime,
                        seed=seed,
                        config={"adapt_pg_idx": apg, "rec_wave8": rw8},
                    )
                    for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                        self.assertEqual(
                            res[key],
                            oracle[key],
                            f"v68 mismatch regime={regime} apg={apg} rw8={rw8} key={key}",
                        )
                    self.assertEqual(res["ckpt_alloc_calls"], 0)
                    self.assertEqual(res["ipc_alloc_calls"], 0)
                    if apg == 1 and regime == 1:
                        self.assertGreater(res["pg_idx_gated_off"], 0)
                    elif apg == 0:
                        self.assertEqual(res["pg_idx_gated_off"], 0)
                    if rw8 == 1 and res["avx512_wave_active"] == 1:
                        self.assertGreater(res["rec_wave8_pairs"], 0)
                    elif rw8 == 0:
                        self.assertEqual(res["rec_wave8_pairs"], 0)

    def test_v68_matches_v67_cross_version(self) -> None:
        """v6.8 must match unmodified v6.7 bit-for-bit at larger scale (N=36,864) across all 3 regimes."""
        from experiments.v67.runtime import GnoV67NativeKernel
        v68_results = {}
        for regime in (0, 1, 2):
            v68_results[regime] = self.k.run_gate_bench(
                mode="v68_gate",
                workers=2,
                n_ops=36_864,
                regime=regime,
                seed=4001,
                config={"adapt_pg_idx": 1, "rec_wave8": 1},
            )
        self.k.close()
        k67 = GnoV67NativeKernel()
        try:
            for regime in (0, 1, 2):
                r67 = k67.run_index_bench(mode="v67_index", workers=2, n_ops=36_864, regime=regime, seed=4001)
                r68 = v68_results[regime]
                for key in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes", "fault_cnt", "cap_fault_cnt"):
                    self.assertEqual(r68[key], r67[key], f"v68 vs v67 mismatch regime={regime} key={key}")
                self.assertEqual(r68["written_bytes"], r67["written_bytes"])
                self.assertEqual(r68["ipc_alloc_calls"], 0)
        finally:
            k67.close()
            self.__class__.k = GnoV68NativeKernel()

    def test_cuda_megakernel_v68_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "gno_v68_gate_megakernel.cu")
            h = emit_v68_cuda_megakernel(out)
            self.assertEqual(len(h), 12)
            with open(out, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("gno_v68_gate_rec_clean_warp_kernel", src)
            self.assertIn("gno_v68_warp_xor_reduce", src)


if __name__ == "__main__":
    unittest.main()
