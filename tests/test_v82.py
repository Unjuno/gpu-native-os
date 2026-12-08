"""Bit-exact oracle, pre-fusion bitmask gate, and subspace conjugacy unit tests for v8.2 (`GNO-SUBBLOCK-IR`)."""
import unittest

from experiments.v82.runtime import (
    OP_ADDI,
    OP_LOADI,
    GnoV82SubblockIR,
    eval_v82_python_oracle,
    generate_mixed_program,
    generate_subspace_loop_body,
)


class TestV82SubblockIR(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ir = GnoV82SubblockIR()

    def test_subspace_matpow_bit_exact_contiguous_and_scattered(self) -> None:
        for hregs in (1, 8, 16, 32, 63):
            for non_contig in (False, True):
                if non_contig and hregs == 63:
                    continue
                body = generate_subspace_loop_body(n_instr=32, hot_regs=hregs, seed=8211 + hregs, non_contiguous=non_contig)
                for T in (1, 5, 17, 64):
                    py_xor = eval_v82_python_oracle(body, iters=T, batch_size=16, tx_abort_every=10, seed=8211)
                    for m in ("direct", "full64_matpow", "subblock", "auto"):
                        res = self.ir.run_loop_bench(body, iters=T, batch_size=16, mode=m, tx_abort_every=10, seed=8211)
                        self.assertEqual(
                            res["state_xor_64"], py_xor,
                            f"Oracle mismatch hregs={hregs} non_contig={non_contig} T={T} mode={m}"
                        )
                        self.assertLessEqual(res["active_dim"], hregs)

    def test_noop_const_lane_subspace_zero(self) -> None:
        prog = [(OP_ADDI, 63, 0, 12345), (OP_LOADI, 63, 0, 999)]
        py_xor = eval_v82_python_oracle(prog, iters=16, batch_size=16, tx_abort_every=10, seed=8222)
        for m in ("direct", "subblock", "auto"):
            res = self.ir.run_loop_bench(prog, iters=16, batch_size=16, mode=m, tx_abort_every=10, seed=8222)
            self.assertEqual(res["state_xor_64"], py_xor)
            self.assertEqual(res["active_dim"], 0)

    def test_mixed_ir_bit_exact_and_prefuse_bitmask_gate(self) -> None:
        fillin = generate_mixed_program(4, 128, 4, hot_regs=63, seed=8329)
        py_fillin = eval_v82_python_oracle(fillin, iters=1, batch_size=16, tx_abort_every=10, seed=8201)
        res_fillin = self.ir.run_mixed_ir_bench(fillin, batch_size=16, mode="auto", tx_abort_every=10, seed=8201)
        self.assertEqual(res_fillin["state_xor_64"], py_fillin)
        self.assertEqual(res_fillin["n_fused_segments"], 0)
        self.assertGreaterEqual(res_fillin["n_gate_skipped"], 4)

        hot16 = generate_mixed_program(4, 1024, 4, hot_regs=16, seed=9225)
        py_hot16 = eval_v82_python_oracle(hot16, iters=1, batch_size=16, tx_abort_every=10, seed=8201)
        res_hot16 = self.ir.run_mixed_ir_bench(hot16, batch_size=16, mode="auto", tx_abort_every=10, seed=8201)
        self.assertEqual(res_hot16["state_xor_64"], py_hot16)
        self.assertEqual(res_hot16["n_fused_segments"], 4)
        self.assertEqual(res_hot16["active_dim"], 16)


if __name__ == "__main__":
    unittest.main()
