"""Unit, Bit-Exactness under Active Multi-Epoch Shard Key Migration, Drift Load-Balance, and ASan/UBSan Tests for v6.9."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest

from experiments.v67.oracle_v67 import eval_v67_uni_xor_oracle
from experiments.v69.runtime import (
    GnoV69NativeKernel,
    compile_v69_adaptive_epochs,
    generate_drift_skew_trace,
)


class TestGnoV69DriftRebal(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV69NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v69_drift_migration_bit_exact_balance_and_asan_ubsan(self) -> None:
        """Online Space-Saving rebalancing collapses 4-phase adversarial drift imbalance, preserves 0/N bit-exactness across active migrations, and ASan/UBSan exits 0."""
        ops, _, est_u = generate_drift_skew_trace(n_ops=16_384, n_phases=4, seed=6901)
        oracle = eval_v67_uni_xor_oracle(ops)

        comp_static = compile_v69_adaptive_epochs(ops, n_shards=2, epoch_size=4_096, adaptive=False)
        comp_adapt = compile_v69_adaptive_epochs(ops, n_shards=2, epoch_size=4_096, probe_window=512, top_h=32, adaptive=True)

        self.assertTrue(all(f > 0.80 for f in comp_static["phase_imbalances"]), comp_static["phase_imbalances"])
        self.assertTrue(all(f < 0.58 for f in comp_adapt["phase_imbalances"]), comp_adapt["phase_imbalances"])
        self.assertGreater(comp_adapt["total_planned_migs"], 0)

        for nw in (1, 2, 4):
            comp = compile_v69_adaptive_epochs(ops, n_shards=nw, epoch_size=4_096, probe_window=512, top_h=32, adaptive=(nw > 1))
            r = self.k.run_compiled(comp, est_u)
            self.assertEqual(r["kv_hash"], oracle["kv_hash"], f"nw={nw}")
            self.assertEqual(r["out_xor"], oracle["out_xor"], f"nw={nw}")
            self.assertEqual(r["final_uni_hash"], oracle["final_uni_hash"], f"nw={nw}")

        v69_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v69")
        c_src = os.path.join(v69_dir, "v69_kernel.c")
        harness = r"""
#include <stddef.h>
#include "kernel_abi_v69.h"
int main(void) {
    enum { N = 64 };
    GnoOp60 e0s0[N], e0s1[N], e1s0[N], e1s1[N];
    uint32_t i0s0[N], i0s1[N], i1s0[N], i1s1[N];
    GnoMigEntry69 migs[4] = {{1001, 0, 1}, {1002, 0, 1}, {2001, 1, 0}, {2002, 1, 0}};
    for (uint32_t i = 0; i < N; i++) {
        e0s0[i] = (GnoOp60){GNO_OP_PUT, 0, 0, 0, 1001 + (i % 4), i + 1, 0};
        e0s1[i] = (GnoOp60){GNO_OP_PUT, 0, 0, 0, 2001 + (i % 4), i + 10, 0};
        e1s0[i] = (GnoOp60){GNO_OP_ADD, 0, 0, 0, 2001 + (i % 2), 5, 0};
        e1s1[i] = (GnoOp60){GNO_OP_ADD, 0, 0, 0, 1001 + (i % 2), 7, 0};
        i0s0[i] = i * 2; i0s1[i] = i * 2 + 1;
        i1s0[i] = 500 + i * 2; i1s1[i] = 500 + i * 2 + 1;
    }
    const GnoOp60 *o0[2] = {e0s0, e0s1}, *o1[2] = {e1s0, e1s1};
    const uint32_t *x0[2] = {i0s0, i0s1}, *x1[2] = {i1s0, i1s1};
    uint32_t c0[2] = {N, N}, c1[2] = {N, N};
    GnoMigEpoch69 eps[2] = {{o0, x0, c0, NULL, 0}, {o1, x1, c1, migs, 4}};
    GnoV61Config cfg = {2, 70, 16, 1, 128, 1024, 65, 256};
    GnoV69Result r;
    int rc = gno_v69_run_mig_epochs(eps, 2, 2, 512, &cfg, &r);
    gno_v69_pool_shutdown();
    return rc;
}
"""
        with tempfile.TemporaryDirectory(dir=v69_dir) as td:
            hp = os.path.join(td, "asan69.c")
            bp = os.path.join(td, "asan69")
            with open(hp, "w") as f:
                f.write(harness)
            subprocess.run(
                ["gcc", "-O1", "-g", "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                 f"-I{v69_dir}", hp, c_src, "-o", bp, "-lm"],
                check=True,
            )
            subprocess.run([bp], check=True)


if __name__ == "__main__":
    unittest.main()
