"""Unit tests for GPU-Native OS v8.1 (`GNO-MATPOW-IR`).
Verifies exact Z/2^64Z binary matrix exponentiation (M^T mod 2^64) and mixed linear/non-linear
IR segmentation (XOR, SHR, ANDI, CMOV_NZ) against independent pure-Python exact oracle.
"""
import unittest

from experiments.v81.runtime import (
    GnoV81MatpowIR,
    emit_v81_cuda_spec,
    eval_v81_python_oracle,
    generate_loop_body,
    generate_mixed_program,
)


class TestV81MatpowIR(unittest.TestCase):
    def test_exact_matpow_loop_equivalence_vs_oracle(self) -> None:
        ir = GnoV81MatpowIR()
        body = generate_loop_body(n_instr=32, seed=8101)
        for T in (1, 7, 16, 64):
            oracle = eval_v81_python_oracle(body, iters=T, batch_size=24, tx_abort_every=5, seed=8101)
            for m in ("direct", "matpow", "auto"):
                res = ir.run_loop_bench(body, iters=T, batch_size=24, mode=m, tx_abort_every=5, seed=8101)
                self.assertEqual(res["state_xor_64"], oracle, f"MatPow mismatch T={T} mode={m}")

    def test_exact_mixed_linear_nonlinear_ir_vs_oracle(self) -> None:
        ir = GnoV81MatpowIR()
        for lin_l, hregs in ((16, 16), (128, 63), (512, 16)):
            prog = generate_mixed_program(3, lin_l, nl_len=4, hot_regs=hregs, seed=8200 + lin_l)
            oracle = eval_v81_python_oracle(prog, iters=1, batch_size=24, tx_abort_every=7, seed=8200 + lin_l)
            r_dir = ir.run_mixed_ir_bench(prog, batch_size=24, mode="direct", tx_abort_every=7, seed=8200 + lin_l)
            r_aut = ir.run_mixed_ir_bench(prog, batch_size=24, mode="auto", tx_abort_every=7, seed=8200 + lin_l)
            self.assertEqual(r_dir["state_xor_64"], oracle)
            self.assertEqual(r_aut["state_xor_64"], oracle)

    def test_cuda_spec_emitter(self) -> None:
        meta = emit_v81_cuda_spec()
        self.assertFalse(meta["physical_gpu_ready"])
        self.assertGreater(meta["lines"], 20)


if __name__ == "__main__":
    unittest.main()
