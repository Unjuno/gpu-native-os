"""Unit, 3-Level Algebraic Equivalence (Dense == Fused Binary-Exp == Sparse Delta == Pure-Python Oracle), and ASan/UBSan Tests for v7.1."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest

from experiments.v71.runtime import (
    MODE_AUTO_SELECT,
    MODE_DENSE_MAT,
    MODE_FUSED_MAT,
    MODE_SPARSE_DELTA,
    GnoV71MatrixKernel,
    eval_v71_matrix_oracle,
    generate_v71_matrix_trace,
)


class TestGnoV71MatrixISA(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV71MatrixKernel()

    def test_v71_three_level_equivalence_and_asan_ubsan(self) -> None:
        """Level 0 (Dense Matrix), Level 1 (Fused Binary-Exp Composition), Level 2 (Sparse Delta), and Auto-Select match Pure-Python exact uint64 oracle 0/N, and ASan/UBSan exits 0."""
        for d, n_ops, rep in ((8, 64, 1), (16, 128, 37), (16, 64, 256)):
            ops, packed, init_s = generate_v71_matrix_trace(state_dim=d, n_ops=n_ops, seed=7100 + d + rep)
            exp_state, exp_hash = eval_v71_matrix_oracle(ops, init_s, repeat_batches=rep)
            for mode in (MODE_DENSE_MAT, MODE_FUSED_MAT, MODE_SPARSE_DELTA, MODE_AUTO_SELECT):
                if mode == MODE_DENSE_MAT and rep > 40:
                    continue
                res = self.k.run(packed, n_ops, init_s, mode=mode, repeat_batches=rep)
                tag = f"d={d} n_ops={n_ops} rep={rep} mode={mode}"
                self.assertEqual(res["state_hash"], exp_hash, tag)
                self.assertEqual(res["state"], exp_state, tag)

        v71_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v71")
        c_src = os.path.join(v71_dir, "v71_kernel.c")
        harness = r"""
#include "kernel_abi_v71.h"
int main(void) {
    GnoMatOp71 ops[16];
    uint64_t init[16], out[16];
    for (uint32_t i = 0; i < 16; i++) {
        init[i] = (i + 1ULL) * 0x123456789ABCDEFULL;
        ops[i] = (GnoMatOp71){(uint8_t)(i % 5), (uint8_t)i, (uint8_t)((i + 3) % 16), 0, 0, i * 7 + 3, i * 11 + 5};
    }
    GnoV71Result r;
    int rc = gno_v71_run_matrix_isa(ops, 16, init, 16, GNO71_MODE_FUSED_MAT, 64, out, &r);
    return rc;
}
"""
        with tempfile.TemporaryDirectory(dir=v71_dir) as td:
            hp = os.path.join(td, "asan71.c")
            bp = os.path.join(td, "asan71")
            with open(hp, "w") as f:
                f.write(harness)
            subprocess.run(
                ["gcc", "-O1", "-g", "-std=c11", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                 f"-I{v71_dir}", hp, c_src, "-o", bp],
                check=True,
            )
            subprocess.run([bp], check=True)


if __name__ == "__main__":
    unittest.main()
