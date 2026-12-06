"""Unit, Bit-Exactness (1w vs 2w vs Pure-Python XOR Oracle), and ASan/UBSan Tests for GPU-Native OS v6.5 (`GNO-ZEROSCATTER-65`)."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest

from experiments.v60.oracle_v60 import generate_v60_trace
from experiments.v65.runtime import (
    GnoV65NativeKernel,
    eval_v65_xor_oracle,
    preshard_ops,
)


class TestGnoV65ZeroScatter(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV65NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v65_bit_exact_1w_2w_4w_and_asan_ubsan(self) -> None:
        """All pure-KV regimes match independent Pure-Python XOR oracle 0/N across 1w/2w/4w, and ASan/UBSan exits 0."""
        for r_name in ("massive_sparse", "hot_overwrite", "mixed_skew", "read_heavy_kv"):
            ops, _, est_u = generate_v60_trace(r_name, n_ops=8_192, seed=6501, ood=True)
            oracle = eval_v65_xor_oracle(ops)
            for nw in (1, 2, 4):
                s_ops, s_idx, s_cnt = preshard_ops(ops, nw)
                r = self.k.run_presharded(s_ops, s_idx, s_cnt, est_u)
                tag = f"{r_name} nw={nw}"
                self.assertEqual(r["kv_hash"], oracle["kv_hash"], tag)
                self.assertEqual(r["out_xor"], oracle["out_xor"], tag)
                self.assertEqual(r["final_xor_hash"], oracle["final_xor_hash"], tag)

        v65_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v65")
        c_src = os.path.join(v65_dir, "v65_kernel.c")
        harness = r"""
#include "kernel_abi_v65.h"
int main(void) {
    enum { N = 1024 };
    GnoOp60 s0[N], s1[N];
    uint32_t i0[N], i1[N];
    for (uint32_t i = 0; i < N; i++) {
        s0[i] = (GnoOp60){(uint8_t)(i % 5), 0, 0, 0, (1ULL << 48) | (i + 1), i * 7 + 1, 0};
        s1[i] = (GnoOp60){(uint8_t)(i % 5), 1, 0, 0, (2ULL << 48) | (i + 1), i * 13 + 3, 0};
        i0[i] = i * 2;
        i1[i] = i * 2 + 1;
    }
    const GnoOp60 *ops_arr[2] = {s0, s1};
    const uint32_t *idx_arr[2] = {i0, i1};
    uint32_t cnts[2] = {N, N};
    GnoV65Config cfg = {{2, 70, 16, 8, 128, 0, 0, 512}, 2};
    GnoV65Result r;
    int rc = gno_v65_run_presharded(ops_arr, idx_arr, cnts, 2, 2048, &cfg, &r);
    gno_v65_pool_shutdown();
    return rc;
}
"""
        with tempfile.TemporaryDirectory(dir=v65_dir) as td:
            hp = os.path.join(td, "asan65.c")
            bp = os.path.join(td, "asan65")
            with open(hp, "w") as f:
                f.write(harness)
            subprocess.run(
                ["gcc", "-O1", "-g", "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                 f"-I{v65_dir}", hp, c_src, "-o", bp, "-lm"],
                check=True,
            )
            subprocess.run([bp], check=True)


if __name__ == "__main__":
    unittest.main()
