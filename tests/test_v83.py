"""Unit and oracle-equivalence test suite for v8.3 GNO-CFG-TENSOR-ISA."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from experiments.v83.runtime import (
    HALT_PC,
    MODE_AUTO,
    MODE_CFG_DYADIC,
    MODE_CFG_PC_COMPACT,
    MODE_SCALAR_CFG,
    MODE_SIMT_DIVERGENT,
    TERM_BRANCH_BIT,
    TERM_BRANCH_LT,
    TERM_HALT,
    TERM_JUMP,
    TERM_LOOP_DEC,
    BlockSpec,
    PolicyV83,
    build_and_load_lib_v83,
    emit_cuda_v83_megakernel,
    gen_affine_slice,
    gen_nonlin_epilogue,
    reference_exec_cfg_python,
    run_v83_cfg,
)

ALL_MODES = (
    MODE_SCALAR_CFG,
    MODE_SIMT_DIVERGENT,
    MODE_CFG_PC_COMPACT,
    MODE_CFG_DYADIC,
    MODE_AUTO,
)


class TestV83CFGTensorISA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_native = build_and_load_lib_v83(("-march=native",), tag="test_native")

    def test_branching_hybrid_cfg_exact_oracle(self) -> None:
        """Multi-block branching CFG with affine + non-linear blocks must match Pure-Python oracle across all 5 modes."""
        blocks = [
            BlockSpec(gen_affine_slice(24, 1, 17, 1) + gen_nonlin_epilogue(4, 1, 17, 2), TERM_BRANCH_BIT, cond_reg=1, cond_shift=3, target_true=1, target_false=2),
            BlockSpec(gen_affine_slice(32, 1, 17, 3), TERM_BRANCH_LT, cond_reg=2, target_true=3, target_false=4, cond_imm=(1 << 63)),
            BlockSpec(gen_nonlin_epilogue(6, 1, 17, 4) + gen_affine_slice(20, 1, 17, 5), TERM_JUMP, target_true=4),
            BlockSpec(gen_affine_slice(16, 1, 17, 6), TERM_HALT),
            BlockSpec(gen_affine_slice(24, 1, 17, 7) + gen_nonlin_epilogue(4, 1, 17, 8), TERM_HALT),
        ]
        init_pc = [0, 0, 1, 2, 0, HALT_PC] * 6 + [0]  # B = 37
        for abort_every in (0, 5):
            py_dg = reference_exec_cfg_python(blocks, init_pc, max_steps=16, tx_abort_every=abort_every, seed=71)
            for mode in ALL_MODES:
                for delta in (0, 1):
                    res = run_v83_cfg(
                        blocks, init_pc, max_steps=16, mode=mode,
                        policy=PolicyV83(delta_rollback=delta),
                        tx_abort_every=abort_every, seed=71, lib=self.lib_native,
                    )
                    self.assertEqual(res.state_xor_64, py_dg, f"Mismatch abort={abort_every} mode={mode} delta={delta}")

    def test_dyadic_self_loop_cfg_and_step_truncation_oracle(self) -> None:
        """CFG with TERM_LOOP_DEC self-loop (including c=0, c=1, c>max_steps truncation) must match oracle bit-for-bit."""
        blocks = [
            # Block 0: pure-affine self-loop on reg[0] (body only writes regs 1..16)
            BlockSpec(gen_affine_slice(36, 1, 17, 10), TERM_LOOP_DEC, cond_reg=0, target_true=0, target_false=1),
            # Block 1: non-linear epilogue -> branch to 2 or 3
            BlockSpec(gen_nonlin_epilogue(6, 1, 17, 11) + gen_affine_slice(18, 1, 17, 12), TERM_BRANCH_BIT, cond_reg=3, cond_shift=0, target_true=2, target_false=3),
            BlockSpec(gen_affine_slice(20, 1, 17, 13), TERM_HALT),
            BlockSpec(gen_affine_slice(12, 1, 17, 14), TERM_HALT),
        ]
        # Include c=0, c=1, c=2, c=7, c=31, c=64, and c=200 > max_steps=80!
        loop_cnts = [0, 1, 2, 3, 7, 15, 31, 64, 79, 80, 81, 200] * 3 + [5]  # B = 37
        init_pc = [0] * len(loop_cnts)

        py_dg = reference_exec_cfg_python(blocks, init_pc, max_steps=80, init_loop_cnt=loop_cnts, tx_abort_every=6, seed=99)
        for mode in ALL_MODES:
            res = run_v83_cfg(
                blocks, init_pc, max_steps=80, init_loop_cnt=loop_cnts,
                mode=mode, tx_abort_every=6, seed=99, lib=self.lib_native,
            )
            self.assertEqual(res.state_xor_64, py_dg, f"Dyadic loop CFG mismatch mode={mode}")
            if mode == MODE_CFG_DYADIC:
                self.assertGreaterEqual(res.dyadic_collapses, 1)

    def test_cross_tier_isa_portability(self) -> None:
        """Native AVX-512, AVX2, and pure Scalar builds must produce bit-identical digests."""
        lib_avx2 = build_and_load_lib_v83(("-mavx2", "-mno-avx512f"), tag="test_avx2")
        lib_scalar = build_and_load_lib_v83(("-mno-avx", "-mno-avx2", "-mno-avx512f"), tag="test_scalar")

        blocks = [
            BlockSpec(gen_affine_slice(28, 1, 20, 21), TERM_LOOP_DEC, cond_reg=0, target_true=0, target_false=1),
            BlockSpec(gen_nonlin_epilogue(4, 1, 20, 22) + gen_affine_slice(16, 1, 20, 23), TERM_HALT),
        ]
        rng = random.Random(123)
        loop_cnts = [rng.randint(0, 60) for _ in range(33)]
        init_pc = [0] * 33
        py_dg = reference_exec_cfg_python(blocks, init_pc, max_steps=100, init_loop_cnt=loop_cnts, tx_abort_every=5, seed=33)

        for tag, lib in (("native", self.lib_native), ("avx2", lib_avx2), ("scalar", lib_scalar)):
            for mode in ALL_MODES:
                res = run_v83_cfg(blocks, init_pc, max_steps=100, init_loop_cnt=loop_cnts, mode=mode, tx_abort_every=5, seed=33, lib=lib)
                self.assertEqual(res.state_xor_64, py_dg, f"Cross-tier mismatch tier={tag} mode={mode}")

    def test_cuda_v83_megakernel_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = emit_cuda_v83_megakernel(Path(td) / "v83.cu")
            txt = out.read_text(encoding="utf-8")
            self.assertIn("gno_v83_cfg_pc_compact_kernel", txt)
            self.assertIn("physical_gpu_ready = false", txt)


if __name__ == "__main__":
    unittest.main()
