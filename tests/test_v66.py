"""Unit, Bit-Exactness (LPT 1w/2w/4w vs Pure-Python XOR Oracle), Load-Balance, and ASan/UBSan Tests for v6.6."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest

from experiments.v60.oracle_v60 import generate_v60_trace
from experiments.v65.runtime import eval_v65_xor_oracle
from experiments.v66.runtime import (
    GnoV66NativeKernel,
    calibrate_heavy_hitter_router,
    preshard_ops_lpt,
)


class TestGnoV66HeavyLPT(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV66NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v66_lpt_bit_exact_balance_and_asan_ubsan(self) -> None:
        """Disjoint LPT router balances skewed regimes and matches Pure-Python XOR oracle 0/N across 1w/2w/4w, and ASan/UBSan exits 0."""
        for r_name in ("massive_sparse", "hot_overwrite", "mixed_skew", "read_heavy_kv"):
            train_ops, _, _ = generate_v60_trace(r_name, n_ops=8_192, seed=42, ood=False)
            holdout_ops, _, est_u = generate_v60_trace(r_name, n_ops=8_192, seed=6601, ood=True)
            oracle = eval_v65_xor_oracle(holdout_ops)

            for nw in (1, 2, 4):
                router = calibrate_heavy_hitter_router(train_ops, n_shards=nw, top_h=32)
                s_ops, s_idx, s_cnt = preshard_ops_lpt(holdout_ops, router)
                if nw == 2 and r_name in ("hot_overwrite", "mixed_skew"):
                    max_frac = max(s_cnt) / sum(s_cnt)
                    self.assertLess(max_frac, 0.56, f"{r_name} LPT 2w imbalance too high: {max_frac:.4f}")
                r = self.k.run_presharded(s_ops, s_idx, s_cnt, est_u)
                tag = f"{r_name} nw={nw}"
                self.assertEqual(r["kv_hash"], oracle["kv_hash"], tag)
                self.assertEqual(r["out_xor"], oracle["out_xor"], tag)
                self.assertEqual(r["final_xor_hash"], oracle["final_xor_hash"], tag)

        v66_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v66")
        c_src = os.path.join(v66_dir, "v66_kernel.c")
        harness = r"""
#include "kernel_abi_v66.h"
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
    GnoV66Config cfg = {{2, 70, 16, 8, 128, 0, 0, 512}, 2, 1000};
    GnoV65Result r;
    int rc = gno_v66_run_presharded(ops_arr, idx_arr, cnts, 2, 2048, &cfg, &r);
    gno_v66_pool_shutdown();
    return rc;
}
"""
        with tempfile.TemporaryDirectory(dir=v66_dir) as td:
            hp = os.path.join(td, "asan66.c")
            bp = os.path.join(td, "asan66")
            with open(hp, "w") as f:
                f.write(harness)
            subprocess.run(
                ["gcc", "-O1", "-g", "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                 f"-I{v66_dir}", hp, c_src, "-o", bp, "-lm"],
                check=True,
            )
            subprocess.run([bp], check=True)


if __name__ == "__main__":
    unittest.main()
