"""Unit and exact strict-serial oracle-equivalence tests for v8.6 GNO-CONFLICT-GRAPH-TENSOR-ISA."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from experiments.v86_conflict_graph.runtime import (
    HALT_PC,
    MODE_AUTO,
    MODE_OCC_FIXED_FULL,
    MODE_OCC_INDEP_SET,
    MODE_OCC_PREFIX_V85,
    MODE_SCALAR_SERIAL,
    OP_ADDI,
    OP_ATOMIC_ADD_IND,
    OP_ATOMIC_XOR_IND,
    OP_LOAD_IND,
    OP_STORE_IND,
    OP_XOR,
    TERM_BRANCH_BIT,
    TERM_BRANCH_LT,
    TERM_HALT,
    TERM_JUMP,
    TERM_LOOP_DEC,
    BlockSpec,
    PolicyV86,
    build_and_load_lib_v86,
    emit_cuda_v86_megakernel,
    gen_affine_slice,
    gen_nonlin_epilogue,
    reference_exec_strict_serial_python,
    run_v86_conflict_graph,
)

ALL_MODES = (
    MODE_SCALAR_SERIAL,
    MODE_OCC_FIXED_FULL,
    MODE_OCC_PREFIX_V85,
    MODE_OCC_INDEP_SET,
    MODE_AUTO,
)


class TestV86ConflictGraphTensorISA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_native = build_and_load_lib_v86(("-march=native",), tag="test_native")

    def test_untainted_ooo_independent_set_strict_serial_oracle(self) -> None:
        """Untainted CFG (addr_load_tainted=0) with extreme contention (mem_words=16, B=81): OOO independent-set commits past aborts with 0 mismatches."""
        # Key registers r1, r4 are untouched by LOAD_IND (which writes into r20, r21)
        # Branch depends on r2 (pure register, untainted!)
        blocks = [
            BlockSpec(
                gen_affine_slice(16, 1, 16, 601)
                + [
                    (OP_LOAD_IND, 20, 1, 0),
                    (OP_XOR, 20, 2, 0),
                    (OP_ADDI, 20, 0, 0x9E3779B97F4A7C15),
                    (OP_STORE_IND, 1, 20, 0),
                    (OP_ATOMIC_ADD_IND, 4, 20, 1),
                ],
                TERM_BRANCH_BIT,
                cond_reg=2,
                cond_shift=0,
                target_true=1,
                target_false=2,
            ),
            BlockSpec(
                gen_affine_slice(12, 1, 16, 602)
                + [
                    (OP_LOAD_IND, 21, 4, 1),
                    (OP_ATOMIC_XOR_IND, 5, 21, 2),
                ],
                TERM_HALT,
            ),
            BlockSpec(
                gen_affine_slice(12, 1, 16, 603)
                + [
                    (OP_ATOMIC_ADD_IND, 4, 3, 1),
                    (OP_LOAD_IND, 22, 4, 1),  # Read-your-own-atomic-add!
                    (OP_STORE_IND, 6, 22, 0),
                ],
                TERM_HALT,
            ),
        ]
        init_pc = [0, 0, 1, 2, HALT_PC] * 16 + [0]  # B = 81
        py_dg = reference_exec_strict_serial_python(blocks, init_pc, mem_words=16, max_steps=8, seed=861)

        for mode in ALL_MODES:
            res = run_v86_conflict_graph(
                blocks, init_pc, mem_words=16, max_steps=8, mode=mode,
                policy=PolicyV86(indep_init_window=81, serial_fallback_thresh=0), seed=861, lib=self.lib_native,
            )
            self.assertEqual(res.state_xor_64, py_dg, f"Mismatch mode={mode}")
            self.assertEqual(res.committed_tx, len(init_pc))
            if mode in (MODE_OCC_INDEP_SET, MODE_AUTO):
                self.assertEqual(res.addr_load_tainted, 0)
                self.assertEqual(res.used_indep_set, 1)
                self.assertGreater(res.ooo_commits, 0)

    def test_tainted_pointer_chasing_and_branch_safe_fallback_oracle(self) -> None:
        """Load-tainted pointer-chasing / branch CFG (addr_load_tainted=1) safely falls back to v8.5 prefix-commit with 0 mismatches."""
        blocks = [
            BlockSpec(
                gen_affine_slice(12, 1, 12, 701)
                + [
                    (OP_LOAD_IND, 3, 1, 0),   # Taints r3
                    (OP_STORE_IND, 3, 2, 0),  # Pointer-chasing store using tainted r3!
                ],
                TERM_BRANCH_BIT,
                cond_reg=3,  # Load-dependent branch!
                cond_shift=0,
                target_true=1,
                target_false=2,
            ),
            BlockSpec([(OP_ATOMIC_ADD_IND, 1, 3, 0)], TERM_HALT),
            BlockSpec([(OP_ATOMIC_XOR_IND, 2, 3, 1)], TERM_HALT),
        ]
        init_pc = [0] * 64
        py_dg = reference_exec_strict_serial_python(blocks, init_pc, mem_words=8, max_steps=8, seed=862)

        for mode in ALL_MODES:
            res = run_v86_conflict_graph(
                blocks, init_pc, mem_words=8, max_steps=8, mode=mode, seed=862, lib=self.lib_native,
            )
            self.assertEqual(res.state_xor_64, py_dg, f"Tainted fallback mismatch mode={mode}")
            if mode in (MODE_OCC_INDEP_SET, MODE_AUTO):
                self.assertEqual(res.addr_load_tainted, 1)
                self.assertEqual(res.used_indep_set, 0)

    def test_commutative_atomic_single_wave_hot_key_and_cross_tier_isa(self) -> None:
        """Pure commutative atomic CFG (mem_words=4, extreme hot-key) commits 100% in 1 wave across AVX-512, AVX2, and Scalar."""
        lib_avx2 = build_and_load_lib_v86(("-mavx2", "-mno-avx512f"), tag="test_avx2")
        lib_scalar = build_and_load_lib_v86(("-mno-avx", "-mno-avx2", "-mno-avx512f"), tag="test_scalar")

        blocks = [
            BlockSpec(
                gen_affine_slice(24, 1, 17, 801)
                + [
                    (OP_ATOMIC_ADD_IND, 1, 2, 0),
                    (OP_ATOMIC_XOR_IND, 3, 4, 1),
                    (OP_ATOMIC_ADD_IND, 1, 5, 0),
                ],
                TERM_BRANCH_LT,
                cond_reg=6,
                cond_imm=(1 << 63),
                target_true=1,
                target_false=2,
            ),
            BlockSpec(gen_affine_slice(16, 1, 17, 802) + [(OP_ATOMIC_ADD_IND, 2, 7, 0)], TERM_HALT),
            BlockSpec(gen_affine_slice(16, 1, 17, 803) + [(OP_ATOMIC_XOR_IND, 1, 8, 2)], TERM_HALT),
        ]
        init_pc = [0] * 73
        py_dg = reference_exec_strict_serial_python(blocks, init_pc, mem_words=4, max_steps=8, seed=863)

        for tag, lib in (("native", self.lib_native), ("avx2", lib_avx2), ("scalar", lib_scalar)):
            for mode in ALL_MODES:
                res = run_v86_conflict_graph(blocks, init_pc, mem_words=4, max_steps=8, mode=mode, seed=863, lib=lib)
                self.assertEqual(res.state_xor_64, py_dg, f"Cross-tier mismatch tier={tag} mode={mode}")
                if mode == MODE_AUTO:
                    self.assertEqual(res.used_blind_fastpath, 1)
                    self.assertEqual(res.waves, 1)
                    self.assertEqual(res.recompute_ratio, 0.0)

    def test_multiblock_cycle_plus_untainted_indep_set_oracle(self) -> None:
        """3-block affine cycle with max_steps=41 truncation + untainted RMW independent-set matches oracle."""
        blocks = [
            BlockSpec(gen_affine_slice(14, 1, 16, 901), TERM_JUMP, target_true=1),
            BlockSpec(gen_affine_slice(14, 1, 16, 902), TERM_JUMP, target_true=2),
            BlockSpec(gen_affine_slice(14, 1, 16, 903), TERM_LOOP_DEC, cond_reg=0, target_true=0, target_false=3),
            BlockSpec(
                gen_nonlin_epilogue(4, 1, 16, 904)
                + [
                    (OP_LOAD_IND, 20, 1, 0),
                    (OP_XOR, 20, 2, 0),
                    (OP_STORE_IND, 1, 20, 0),
                    (OP_ATOMIC_ADD_IND, 3, 20, 1),
                ],
                TERM_HALT,
            ),
        ]
        loop_cnts = [0, 1, 2, 5, 13, 14, 25, 60] * 6 + [3, 19]  # B = 50
        init_pc = [0] * len(loop_cnts)
        py_dg = reference_exec_strict_serial_python(blocks, init_pc, mem_words=16, max_steps=41, init_loop_cnt=loop_cnts, seed=864)

        for mode in ALL_MODES:
            res = run_v86_conflict_graph(
                blocks, init_pc, mem_words=16, max_steps=41, init_loop_cnt=loop_cnts,
                mode=mode, policy=PolicyV86(indep_init_window=50, serial_fallback_thresh=0), seed=864, lib=self.lib_native,
            )
            self.assertEqual(res.state_xor_64, py_dg, f"Cycle3+IndepSet mismatch mode={mode}")
            if mode == MODE_AUTO:
                self.assertEqual(res.used_indep_set, 1)
                self.assertGreaterEqual(res.cycle_collapses, 1)

    def test_cuda_v86_megakernel_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = emit_cuda_v86_megakernel(Path(td) / "v86.cu")
            txt = out.read_text(encoding="utf-8")
            self.assertIn("gno_v86_indep_set_commit_kernel", txt)
            self.assertIn("physical_gpu_ready = false", txt)


if __name__ == "__main__":
    unittest.main()
