"""Unit and oracle-equivalence verification suite for v8.1 GNO-HYBRID-TENSOR-ISA."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from experiments.v81.runtime import (
    EXEC_AUTO,
    EXEC_DENSE_SIMD,
    EXEC_SCALAR,
    EXEC_SPARSE_CSR,
    EXEC_V80_COMPAT,
    OP_ADD,
    OP_ADDI,
    OP_AND,
    OP_ANDI,
    OP_CMOV_LT,
    OP_LOADI,
    OP_MAC,
    OP_MOV,
    OP_MULI,
    OP_OR,
    OP_SHLI,
    OP_SHRI,
    OP_SUB,
    OP_SWAP,
    OP_XOR,
    OP_XORI,
    POW_AUTO,
    POW_FORCE,
    POW_OFF,
    PolicyConfig,
    build_and_load_lib,
    emit_cuda_hybrid_megakernel,
    gen_affine_block,
    gen_mixed_program,
    reference_exec_python,
    run_v81_bench,
)

ALL_MODES = (EXEC_SCALAR, EXEC_SPARSE_CSR, EXEC_DENSE_SIMD, EXEC_AUTO, EXEC_V80_COMPAT)


class TestV81HybridTensorISA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_native = build_and_load_lib(("-march=native",), tag="test_native")

    def test_all_16_opcodes_exact_python_oracle(self) -> None:
        """Every one of the 16 opcodes (0..15) must match the Pure-Python mod 2^64 oracle."""
        prog = [
            (OP_MOV, 1, 0, 0),
            (OP_ADD, 2, 1, 0),
            (OP_SUB, 3, 2, 0),
            (OP_ADDI, 4, 0, 0xDEADBEEFCAFEBABE),
            (OP_MULI, 5, 0, 0x1000000000000005),
            (OP_MAC, 6, 5, 0x9E3779B97F4A7C15),
            (OP_SWAP, 6, 4, 0),
            (OP_LOADI, 7, 0, 0x0123456789ABCDEF),
            (OP_XOR, 8, 7, 0),
            (OP_XORI, 9, 0, 0xF0F0F0F0F0F0F0F0),
            (OP_AND, 10, 8, 0),
            (OP_ANDI, 11, 0, 0x00FF00FF00FF00FF),
            (OP_OR, 12, 11, 0),
            (OP_SHLI, 13, 0, 13),
            (OP_SHRI, 14, 0, 7),
            (OP_CMOV_LT, 15, 14, 0x7777777777777777),
            # Follow-up affine segment after non-linear barrier
            (OP_MAC, 15, 13, 3),
            (OP_ADD, 0, 15, 0),
        ]
        for B in (1, 7, 16, 33, 64):
            for abort_every in (0, 1, 5):
                py_digest = reference_exec_python(prog, loop_iters=2, batch_size=B, tx_abort_every=abort_every, seed=19)
                for mode in ALL_MODES:
                    for delta_rb in (0, 1):
                        pol = PolicyConfig(delta_rollback=delta_rb)
                        res = run_v81_bench(
                            prog,
                            loop_iters=2,
                            batch_size=B,
                            mode=mode,
                            policy=pol,
                            tx_abort_every=abort_every,
                            seed=19,
                            lib=self.lib_native,
                        )
                        self.assertEqual(
                            res.state_xor_64,
                            py_digest,
                            f"Oracle mismatch: B={B} abort={abort_every} mode={mode} delta={delta_rb}",
                        )

    def test_matrix_exponentiation_exact_oracle(self) -> None:
        """O(log T) binary matrix exponentiation M^T mod 2^64 must match scalar execution bit-for-bit."""
        prog = gen_affine_block(48, active_regs=16, seed=333)
        for T in (1, 2, 3, 7, 16, 31, 64):
            py_digest = reference_exec_python(prog, loop_iters=T, batch_size=37, tx_abort_every=7, seed=88)
            for pow_mode in (POW_OFF, POW_FORCE, POW_AUTO):
                for mode in (EXEC_SPARSE_CSR, EXEC_DENSE_SIMD, EXEC_AUTO):
                    pol = PolicyConfig(pow_mode=pow_mode, pow_min_iters=2, delta_rollback=1)
                    res = run_v81_bench(
                        prog,
                        loop_iters=T,
                        batch_size=37,
                        mode=mode,
                        policy=pol,
                        tx_abort_every=7,
                        seed=88,
                        lib=self.lib_native,
                    )
                    self.assertEqual(
                        res.state_xor_64,
                        py_digest,
                        f"M^T mismatch: T={T} pow_mode={pow_mode} mode={mode}",
                    )
                    if pow_mode == POW_FORCE and T > 1:
                        self.assertEqual(res.used_matrix_pow, 1)

    def test_mixed_hybrid_segmentation_exact_oracle(self) -> None:
        """Mixed affine + non-linear programs must match Python oracle across all 5 execution modes."""
        prog = gen_mixed_program(n_segments=5, affine_len=40, barrier_len=4, active_regs=32, seed=444)
        py_digest = reference_exec_python(prog, loop_iters=3, batch_size=50, tx_abort_every=6, seed=123)
        for mode in ALL_MODES:
            res = run_v81_bench(
                prog,
                loop_iters=3,
                batch_size=50,
                mode=mode,
                policy=PolicyConfig(),
                tx_abort_every=6,
                seed=123,
                lib=self.lib_native,
            )
            self.assertEqual(res.state_xor_64, py_digest, f"Mixed program mismatch in mode={mode}")
            self.assertEqual(res.n_affine_segments, 5)
            self.assertEqual(res.n_nonlin_ops, 20)

    def test_cross_tier_isa_portability(self) -> None:
        """Native AVX-512, AVX2, and pure Scalar builds must produce identical digests."""
        lib_avx2 = build_and_load_lib(("-mavx2", "-mno-avx512f"), tag="test_avx2")
        lib_scalar = build_and_load_lib(("-mno-avx", "-mno-avx2", "-mno-avx512f"), tag="test_scalar")

        prog = gen_mixed_program(n_segments=3, affine_len=64, barrier_len=5, active_regs=63, seed=555)
        py_digest = reference_exec_python(prog, loop_iters=2, batch_size=45, tx_abort_every=5, seed=7)

        for tag, lib in (("native", self.lib_native), ("avx2", lib_avx2), ("scalar", lib_scalar)):
            for mode in ALL_MODES:
                res = run_v81_bench(prog, loop_iters=2, batch_size=45, mode=mode, tx_abort_every=5, seed=7, lib=lib)
                self.assertEqual(res.state_xor_64, py_digest, f"Cross-tier mismatch tier={tag} mode={mode}")

    def test_delta_rollback_dirty_reg_tracking(self) -> None:
        """Dirty-register-mask delta rollback should snapshot only touched registers."""
        prog = gen_affine_block(128, active_regs=8, seed=666)
        py_digest = reference_exec_python(prog, loop_iters=1, batch_size=64, tx_abort_every=4, seed=11)
        res_delta = run_v81_bench(
            prog, loop_iters=1, batch_size=64, mode=EXEC_AUTO,
            policy=PolicyConfig(delta_rollback=1), tx_abort_every=4, seed=11, lib=self.lib_native
        )
        res_full = run_v81_bench(
            prog, loop_iters=1, batch_size=64, mode=EXEC_AUTO,
            policy=PolicyConfig(delta_rollback=0), tx_abort_every=4, seed=11, lib=self.lib_native
        )
        self.assertEqual(res_delta.state_xor_64, py_digest)
        self.assertEqual(res_full.state_xor_64, py_digest)
        self.assertLessEqual(res_delta.dirty_regs, 8)
        self.assertEqual(res_full.dirty_regs, 64)

    def test_cuda_megakernel_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = emit_cuda_hybrid_megakernel(Path(td) / "v81.cu")
            txt = out.read_text(encoding="utf-8")
            self.assertIn("gno_v81_hybrid_tensor_isa_megakernel", txt)
            self.assertIn("physical_gpu_ready = false", txt)


if __name__ == "__main__":
    unittest.main()
