"""Bit-exact oracle and Union-Find WCC block-diagonal decomposition unit tests for v8.3 (`GNO-BLOCKDIAG-IR`)."""
import unittest

from experiments.v83.runtime import (
    GnoV83BlockDiagIR,
    eval_v83_python_oracle,
    generate_blockdiag_loop_body,
    generate_blockdiag_mixed_program,
)


class TestV83BlockDiagIR(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ir = GnoV83BlockDiagIR()

    def test_wcc_blockdiag_matpow_bit_exact_all_topologies(self) -> None:
        topologies = [
            ([1] * 16, 16, 1),
            ([8, 8, 8, 8, 8, 8, 8, 7], 8, 8),
            ([16, 16, 16, 15], 4, 16),
            ([32, 31], 2, 32),
            ([63], 1, 63),
        ]
        for bsz, exp_blocks, exp_max_d in topologies:
            body = generate_blockdiag_loop_body(128, bsz, seed=8311 + exp_blocks, permute=True)
            for T in (1, 7, 33):
                py_xor = eval_v83_python_oracle(body, iters=T, batch_size=16, tx_abort_every=10, seed=8311)
                for m in ("direct", "v82_subblock", "blockdiag", "auto"):
                    res = self.ir.run_loop_bench(body, iters=T, batch_size=16, mode=m, tx_abort_every=10, seed=8311)
                    self.assertEqual(res["state_xor_64"], py_xor, f"Oracle mismatch bsz={bsz} T={T} mode={m}")
                    if m == "blockdiag":
                        self.assertEqual(res["n_blocks"], exp_blocks)
                        self.assertEqual(res["max_block_dim"], exp_max_d)

    def test_wcc_mixed_ir_bit_exact_and_gate(self) -> None:
        multi = generate_blockdiag_mixed_program(4, 1024, [8, 8, 8, 8, 8, 8, 8, 7], nl_len=4, seed=8321)
        py_xor = eval_v83_python_oracle(multi, iters=1, batch_size=16, tx_abort_every=10, seed=8301)
        res = self.ir.run_mixed_ir_bench(multi, batch_size=16, mode="auto", tx_abort_every=10, seed=8301)
        self.assertEqual(res["state_xor_64"], py_xor)
        self.assertEqual(res["n_blocks"], 8)
        self.assertEqual(res["n_fused_segments"], 4)

        fillin = generate_blockdiag_mixed_program(4, 128, [63], nl_len=4, seed=8322)
        py_fill = eval_v83_python_oracle(fillin, iters=1, batch_size=16, tx_abort_every=10, seed=8301)
        res_fill = self.ir.run_mixed_ir_bench(fillin, batch_size=16, mode="auto", tx_abort_every=10, seed=8301)
        self.assertEqual(res_fill["state_xor_64"], py_fill)
        self.assertEqual(res_fill["n_fused_segments"], 0)
        self.assertGreaterEqual(res_fill["n_gate_skipped"], 4)


if __name__ == "__main__":
    unittest.main()
