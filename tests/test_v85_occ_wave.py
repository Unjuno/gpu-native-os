"""Unit and exact strict-serial oracle-equivalence tests for v8.5 GNO-OCC-WAVE-TENSOR-ISA."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from experiments.v85_occ_wave.runtime import (
    HALT_PC,
    MODE_AUTO,
    MODE_OCC_ADAPTIVE_WAVE,
    MODE_OCC_FIXED_FULL,
    MODE_SCALAR_SERIAL,
    MODE_SIMT_FIXED_WAVE,
    OP_LOAD_IND,
    OP_STORE_IND,
    TERM_BRANCH_BIT,
    TERM_BRANCH_LT,
    TERM_HALT,
    TERM_JUMP,
    TERM_LOOP_DEC,
    BlockSpec,
    PolicyV85,
    build_and_load_lib_v85,
    emit_cuda_v85_megakernel,
    gen_affine_slice,
    gen_mem_rmw_epilogue,
    gen_nonlin_epilogue,
    reference_exec_strict_serial_python,
    run_v85_occ_wave,
)

ALL_MODES = (
    MODE_SCALAR_SERIAL,
    MODE_SIMT_FIXED_WAVE,
    MODE_OCC_FIXED_FULL,
    MODE_OCC_ADAPTIVE_WAVE,
    MODE_AUTO,
)


class TestV85OccWaveTensorISA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_native = build_and_load_lib_v85(("-march=native",), tag="test_native")

    def test_extreme_contention_raw_waw_war_strict_serial_oracle(self) -> None:
        """Extreme contention (mem_words=8, B=65): RAW aborts, WAW/WAR commits, and adaptive waves match strict serial oracle."""
        blocks = [
            BlockSpec(
                gen_affine_slice(12, 1, 12, 101)
                + [
                    (OP_LOAD_IND, 3, 1, 0),   # RAW-sensitive load
                    (OP_STORE_IND, 1, 2, 0),  # RMW store
                    (OP_LOAD_IND, 4, 1, 0),   # Read-your-own-write
                    (OP_STORE_IND, 5, 4, 1),  # Blind WAW/WAR store
                ],
                TERM_BRANCH_BIT,
                cond_reg=4,
                cond_shift=0,
                target_true=1,
                target_false=2,
            ),
            BlockSpec(gen_mem_rmw_epilogue(2, 4, 6, 2), TERM_HALT),
            BlockSpec(gen_affine_slice(10, 1, 12, 102), TERM_HALT),
        ]
        init_pc = [0, 0, 1, 0, HALT_PC] * 13  # B = 65
        py_dg = reference_exec_strict_serial_python(blocks, init_pc, mem_words=8, max_steps=8, seed=851)

        for mode in ALL_MODES:
            for init_w in (4, 16, 65):
                res = run_v85_occ_wave(
                    blocks, init_pc, mem_words=8, max_steps=8, mode=mode,
                    policy=PolicyV85(init_window=init_w, min_window=4), seed=851, lib=self.lib_native,
                )
                self.assertEqual(res.state_xor_64, py_dg, f"Mismatch mode={mode} init_w={init_w}")
                self.assertEqual(res.committed_tx, len(init_pc))

    def test_multiblock_cycle_plus_high_contention_waves_oracle(self) -> None:
        """3-block affine cycle with max_steps=41 partial truncation + mem_words=16 RMW matches strict serial oracle."""
        blocks = [
            BlockSpec(gen_affine_slice(14, 1, 17, 201), TERM_JUMP, target_true=1),
            BlockSpec(gen_affine_slice(14, 1, 17, 202), TERM_JUMP, target_true=2),
            BlockSpec(gen_affine_slice(14, 1, 17, 203), TERM_LOOP_DEC, cond_reg=0, target_true=0, target_false=3),
            BlockSpec(gen_nonlin_epilogue(4, 1, 17, 204) + gen_mem_rmw_epilogue(1, 2, 3, 0), TERM_BRANCH_LT, cond_reg=3, target_true=4, target_false=5, cond_imm=(1 << 63)),
            BlockSpec(gen_affine_slice(10, 1, 17, 205) + gen_mem_rmw_epilogue(4, 5, 6, 3), TERM_HALT),
            BlockSpec(gen_affine_slice(10, 1, 17, 206), TERM_HALT),
        ]
        loop_cnts = [0, 1, 2, 5, 13, 14, 25, 60] * 5 + [3, 19, 44]  # B = 43
        init_pc = [0] * len(loop_cnts)
        py_dg = reference_exec_strict_serial_python(blocks, init_pc, mem_words=16, max_steps=41, init_loop_cnt=loop_cnts, seed=852)

        for mode in ALL_MODES:
            res = run_v85_occ_wave(
                blocks, init_pc, mem_words=16, max_steps=41, init_loop_cnt=loop_cnts,
                mode=mode, policy=PolicyV85(init_window=16, min_window=4), seed=852, lib=self.lib_native,
            )
            self.assertEqual(res.state_xor_64, py_dg, f"Cycle3+OCC mismatch mode={mode}")
            if mode == MODE_OCC_ADAPTIVE_WAVE:
                self.assertGreaterEqual(res.cycle_collapses, 1)
                self.assertEqual(res.max_cycle_len_collapsed, 3)

    def test_store_free_zero_copy_fastpath_and_cross_tier_isa(self) -> None:
        """Store-free CFG uses single-wave zero-copy fast path; AVX-512, AVX2, and Scalar produce bit-identical digests."""
        lib_avx2 = build_and_load_lib_v85(("-mavx2", "-mno-avx512f"), tag="test_avx2")
        lib_scalar = build_and_load_lib_v85(("-mno-avx", "-mno-avx2", "-mno-avx512f"), tag="test_scalar")

        blocks = [
            BlockSpec(gen_affine_slice(20, 1, 17, 301) + [(OP_LOAD_IND, 3, 1, 0)], TERM_BRANCH_BIT, cond_reg=3, cond_shift=0, target_true=1, target_false=2),
            BlockSpec(gen_affine_slice(16, 1, 17, 302) + [(OP_LOAD_IND, 4, 2, 1)], TERM_HALT),
            BlockSpec(gen_affine_slice(16, 1, 17, 303), TERM_HALT),
        ]
        init_pc = [0] * 39
        py_dg = reference_exec_strict_serial_python(blocks, init_pc, mem_words=64, max_steps=8, seed=853)

        for tag, lib in (("native", self.lib_native), ("avx2", lib_avx2), ("scalar", lib_scalar)):
            for mode in ALL_MODES:
                res = run_v85_occ_wave(blocks, init_pc, mem_words=64, max_steps=8, mode=mode, seed=853, lib=lib)
                self.assertEqual(res.state_xor_64, py_dg, f"Cross-tier mismatch tier={tag} mode={mode}")
                if mode == MODE_AUTO:
                    self.assertEqual(res.waves, 1)
                    self.assertEqual(res.recompute_ratio, 0.0)

    def test_cuda_v85_megakernel_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = emit_cuda_v85_megakernel(Path(td) / "v85.cu")
            txt = out.read_text(encoding="utf-8")
            self.assertIn("gno_v85_prefix_commit_kernel", txt)
            self.assertIn("physical_gpu_ready = false", txt)


if __name__ == "__main__":
    unittest.main()
