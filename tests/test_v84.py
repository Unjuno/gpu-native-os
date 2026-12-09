"""Unit and exact oracle-equivalence test suite for v8.4 GNO-CYCLE-MEM-TENSOR-ISA."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from experiments.v84.runtime import (
    HALT_PC,
    MODE_AUTO,
    MODE_CFG_CYCLE_DYADIC_MEM,
    MODE_CFG_PC_COMPACT_MEM,
    MODE_SCALAR_CFG_MEM,
    MODE_SIMT_DIVERGENT_MEM,
    OP_LOAD_IND,
    OP_STORE_IND,
    TERM_BRANCH_BIT,
    TERM_BRANCH_LT,
    TERM_HALT,
    TERM_JUMP,
    TERM_LOOP_DEC,
    BlockSpec,
    PolicyV84,
    build_and_load_lib_v84,
    emit_cuda_v84_megakernel,
    gen_affine_slice,
    gen_mem_rmw_epilogue,
    gen_nonlin_epilogue,
    reference_exec_cfg_mem_python,
    run_v84_cfg_mem,
)

ALL_MODES = (
    MODE_SCALAR_CFG_MEM,
    MODE_SIMT_DIVERGENT_MEM,
    MODE_CFG_PC_COMPACT_MEM,
    MODE_CFG_CYCLE_DYADIC_MEM,
    MODE_AUTO,
)


class TestV84CycleMemTensorISA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_native = build_and_load_lib_v84(("-march=native",), tag="test_native")

    def test_multiblock_3blk_cycle_and_partial_step_truncation_oracle(self) -> None:
        """3-block affine cycle (B0->B1->B2->B0) with c=0,1,partial max_steps truncation + OCC mem must match oracle."""
        blocks = [
            BlockSpec(gen_affine_slice(16, 1, 17, 1), TERM_JUMP, target_true=1),
            BlockSpec(gen_affine_slice(16, 1, 17, 2), TERM_JUMP, target_true=2),
            BlockSpec(gen_affine_slice(16, 1, 17, 3), TERM_LOOP_DEC, cond_reg=0, target_true=0, target_false=3),
            BlockSpec(gen_nonlin_epilogue(4, 1, 17, 4) + gen_mem_rmw_epilogue(1, 2, 3, 0), TERM_BRANCH_BIT, cond_reg=3, cond_shift=0, target_true=4, target_false=5),
            BlockSpec(gen_affine_slice(12, 1, 17, 5) + gen_mem_rmw_epilogue(4, 5, 6, 7), TERM_HALT),
            BlockSpec(gen_affine_slice(12, 1, 17, 6), TERM_HALT),
        ]
        # max_steps = 41 -> 41 // 3 = 13 full cycles + 2 partial steps! Tests exact partial-cycle handoff!
        loop_cnts = [0, 1, 2, 3, 7, 13, 14, 15, 50, 200] * 3 + [4, 9, 100]  # B = 33
        init_pc = [0] * len(loop_cnts)
        py_dg, py_abt, py_conf = reference_exec_cfg_mem_python(
            blocks, init_pc, mem_words=128, max_steps=41, init_loop_cnt=loop_cnts, tx_abort_every=7, seed=841
        )
        self.assertGreater(py_conf, 0)
        for mode in ALL_MODES:
            for delta in (0, 1):
                res = run_v84_cfg_mem(
                    blocks, init_pc, mem_words=128, max_steps=41, init_loop_cnt=loop_cnts,
                    mode=mode, policy=PolicyV84(delta_rollback=delta), tx_abort_every=7, seed=841, lib=self.lib_native,
                )
                self.assertEqual(res.state_xor_64, py_dg, f"Cycle3 mismatch mode={mode} delta={delta}")
                self.assertEqual(res.tx_aborted, py_abt)
                self.assertEqual(res.tx_conflicts, py_conf)
                if mode == MODE_CFG_CYCLE_DYADIC_MEM:
                    self.assertGreaterEqual(res.cycle_collapses, 1)
                    self.assertEqual(res.max_cycle_len_collapsed, 3)

    def test_occ_read_your_own_writes_and_conflict_detection_oracle(self) -> None:
        """Dynamic indirect pointers: read-your-own-writes + write-write & read-write OCC conflicts match oracle."""
        blocks = [
            BlockSpec(
                gen_affine_slice(12, 1, 12, 10)
                + [
                    (OP_STORE_IND, 1, 2, 0),
                    (OP_LOAD_IND, 3, 1, 0),  # Read-your-own-write!
                    (OP_LOAD_IND, 4, 5, 1),  # Read from committed snapshot
                    (OP_STORE_IND, 5, 3, 1),
                ],
                TERM_BRANCH_LT,
                cond_reg=3,
                target_true=1,
                target_false=2,
                cond_imm=(1 << 63),
            ),
            BlockSpec(gen_mem_rmw_epilogue(4, 3, 6, 2), TERM_HALT),
            BlockSpec(gen_affine_slice(8, 1, 12, 11), TERM_HALT),
        ]
        init_pc = [0, 0, 1, 0, HALT_PC] * 8 + [0]  # B = 41
        py_dg, py_abt, py_conf = reference_exec_cfg_mem_python(
            blocks, init_pc, mem_words=32, max_steps=8, tx_abort_every=0, seed=842
        )
        self.assertGreater(py_conf, 0)
        for mode in ALL_MODES:
            res = run_v84_cfg_mem(blocks, init_pc, mem_words=32, max_steps=8, mode=mode, tx_abort_every=0, seed=842, lib=self.lib_native)
            self.assertEqual(res.state_xor_64, py_dg, f"OCC mismatch mode={mode}")
            self.assertEqual(res.tx_aborted, py_abt)
            self.assertEqual(res.tx_conflicts, py_conf)

    def test_cross_tier_isa_portability(self) -> None:
        """Native AVX-512, AVX2, and pure Scalar builds must produce bit-identical digests."""
        lib_avx2 = build_and_load_lib_v84(("-mavx2", "-mno-avx512f"), tag="test_avx2")
        lib_scalar = build_and_load_lib_v84(("-mno-avx", "-mno-avx2", "-mno-avx512f"), tag="test_scalar")

        blocks = [
            BlockSpec(gen_affine_slice(20, 1, 18, 21), TERM_JUMP, target_true=1),
            BlockSpec(gen_affine_slice(20, 1, 18, 22), TERM_LOOP_DEC, cond_reg=0, target_true=0, target_false=2),
            BlockSpec(gen_nonlin_epilogue(4, 1, 18, 23) + gen_mem_rmw_epilogue(1, 2, 3, 0), TERM_HALT),
        ]
        rng = random.Random(843)
        loop_cnts = [rng.randint(0, 45) for _ in range(37)]
        init_pc = [0] * 37
        py_dg, _, _ = reference_exec_cfg_mem_python(blocks, init_pc, mem_words=256, max_steps=95, init_loop_cnt=loop_cnts, tx_abort_every=5, seed=843)

        for tag, lib in (("native", self.lib_native), ("avx2", lib_avx2), ("scalar", lib_scalar)):
            for mode in ALL_MODES:
                res = run_v84_cfg_mem(blocks, init_pc, mem_words=256, max_steps=95, init_loop_cnt=loop_cnts, mode=mode, tx_abort_every=5, seed=843, lib=lib)
                self.assertEqual(res.state_xor_64, py_dg, f"Cross-tier mismatch tier={tag} mode={mode}")

    def test_cuda_v84_megakernel_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = emit_cuda_v84_megakernel(Path(td) / "v84.cu")
            txt = out.read_text(encoding="utf-8")
            self.assertIn("gno_v84_cycle_dyadic_kernel", txt)
            self.assertIn("physical_gpu_ready = false", txt)


if __name__ == "__main__":
    unittest.main()
