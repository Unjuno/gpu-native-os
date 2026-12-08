"""Unit and oracle-equivalence test suite for v8.2 GNO-DIVERGENT-TENSOR-ISA."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from experiments.v82.runtime import (
    MODE_AUTO,
    MODE_BUCKET_UNIQUE,
    MODE_DYADIC_COMPACT,
    MODE_DYADIC_MASKED,
    MODE_SCALAR_DIV,
    MODE_SIMT_PRED,
    PolicyV82,
    build_and_load_lib_v82,
    emit_cuda_v82_megakernel,
    gen_affine_body,
    gen_trips_heavy_tail,
    gen_trips_quantized_classes,
    gen_trips_uniform,
    gen_trips_zipf,
    reference_exec_divergent_python,
    run_v82_divergent,
)

ALL_MODES = (
    MODE_SCALAR_DIV,
    MODE_SIMT_PRED,
    MODE_DYADIC_MASKED,
    MODE_DYADIC_COMPACT,
    MODE_BUCKET_UNIQUE,
    MODE_AUTO,
)


class TestV82DivergentTensorISA(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_native = build_and_load_lib_v82(("-march=native",), tag="test_native")

    def test_divergent_distributions_exact_python_oracle(self) -> None:
        """All 6 execution modes must match the Pure-Python mod 2^64 oracle across diverse T_b distributions."""
        prog = gen_affine_body(48, active_regs=16, seed=701)
        distributions = [
            ("all_zero", [0] * 25),
            ("edge_mix", [0, 1, 2, 3, 7, 8, 15, 16, 31, 63, 64, 127, 128, 255, 0, 1, 5]),
            ("heavy_tail", gen_trips_heavy_tail(37, tail_frac=0.15, short_hi=3, tail_lo=40, tail_hi=90, seed=11)),
            ("zipf", gen_trips_zipf(41, t_max=70, alpha=1.5, seed=12)),
            ("quantized_4", gen_trips_quantized_classes(45, [0, 5, 19, 64], [0.2, 0.3, 0.3, 0.2], seed=13)),
            ("uniform", gen_trips_uniform(33, t_lo=0, t_hi=65, seed=14)),
        ]
        for name, trips in distributions:
            for abort_every in (0, 5):
                py_dg = reference_exec_divergent_python(prog, trips, tx_abort_every=abort_every, seed=29)
                for mode in ALL_MODES:
                    for delta_rb in (0, 1):
                        pol = PolicyV82(delta_rollback=delta_rb)
                        res = run_v82_divergent(
                            prog, trips, mode=mode, policy=pol, tx_abort_every=abort_every, seed=29, lib=self.lib_native
                        )
                        self.assertEqual(
                            res.state_xor_64,
                            py_dg,
                            f"Oracle mismatch dist={name} abort={abort_every} mode={mode} delta={delta_rb}",
                        )

    def test_dense_63_regs_divergent_oracle(self) -> None:
        """Dense 63-register affine loops must match Pure-Python oracle across all 6 modes."""
        prog = gen_affine_body(96, active_regs=63, seed=801)
        trips = gen_trips_quantized_classes(35, [3, 17, 45], [0.4, 0.4, 0.2], seed=802)
        py_dg = reference_exec_divergent_python(prog, trips, tx_abort_every=7, seed=55)
        for mode in ALL_MODES:
            res = run_v82_divergent(prog, trips, mode=mode, tx_abort_every=7, seed=55, lib=self.lib_native)
            self.assertEqual(res.state_xor_64, py_dg, f"Dense divergent mismatch mode={mode}")

    def test_cross_tier_isa_portability(self) -> None:
        """Native AVX-512, AVX2, and pure Scalar builds must produce bit-identical digests."""
        lib_avx2 = build_and_load_lib_v82(("-mavx2", "-mno-avx512f"), tag="test_avx2")
        lib_scalar = build_and_load_lib_v82(("-mno-avx", "-mno-avx2", "-mno-avx512f"), tag="test_scalar")

        prog = gen_affine_body(40, active_regs=20, seed=901)
        trips = gen_trips_heavy_tail(39, tail_frac=0.12, short_hi=4, tail_lo=32, tail_hi=80, seed=902)
        py_dg = reference_exec_divergent_python(prog, trips, tx_abort_every=6, seed=13)

        for tag, lib in (("native", self.lib_native), ("avx2", lib_avx2), ("scalar", lib_scalar)):
            for mode in ALL_MODES:
                res = run_v82_divergent(prog, trips, mode=mode, tx_abort_every=6, seed=13, lib=lib)
                self.assertEqual(res.state_xor_64, py_dg, f"Cross-tier mismatch tier={tag} mode={mode}")

    def test_auto_tier_selection_semantics(self) -> None:
        """AUTO must select SCALAR_DIV on tiny T, BUCKET_UNIQUE on 4 classes, and DYADIC_COMPACT on heavy tail."""
        prog = gen_affine_body(64, active_regs=16, seed=950)
        res_tiny = run_v82_divergent(prog, gen_trips_uniform(128, 0, 2, seed=1), mode=MODE_AUTO, lib=self.lib_native)
        self.assertEqual(res_tiny.mode_selected, MODE_SCALAR_DIV)

        res_bkt = run_v82_divergent(
            prog, gen_trips_quantized_classes(128, [4, 16, 64, 256], [0.5, 0.25, 0.15, 0.1], seed=2),
            mode=MODE_AUTO, lib=self.lib_native
        )
        self.assertEqual(res_bkt.mode_selected, MODE_BUCKET_UNIQUE)

        res_tail = run_v82_divergent(
            prog, gen_trips_heavy_tail(256, 0.05, 4, 128, 255, seed=3),
            mode=MODE_AUTO, lib=self.lib_native
        )
        self.assertEqual(res_tail.mode_selected, MODE_DYADIC_COMPACT)

    def test_cuda_v82_megakernel_emitter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = emit_cuda_v82_megakernel(Path(td) / "v82.cu")
            txt = out.read_text(encoding="utf-8")
            self.assertIn("gno_v82_dyadic_divergent_megakernel", txt)
            self.assertIn("physical_gpu_ready = false", txt)


if __name__ == "__main__":
    unittest.main()
