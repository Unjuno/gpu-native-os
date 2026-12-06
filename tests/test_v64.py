"""Unit, Multi-Shard Bit-Exactness (1w/2w/4w), and ASan/UBSan Tests for GPU-Native OS v6.4 (`GNO-SHARD-64`)."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest

from experiments.v60.oracle_v60 import (
    REGIME_NAMES,
    eval_v60_python_oracle,
    generate_v60_trace,
)
from experiments.v64.runtime import GnoV64NativeKernel


class TestGnoV64Shard(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV64NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v64_bit_exact_1w_2w_4w_across_all_regimes_and_asan_ubsan(self) -> None:
        """All 6 regimes match Pure-Python oracle 0/N across 1w, 2w, and 4w spatial shards, and ASan/UBSan exits 0."""
        for r_id in range(len(REGIME_NAMES)):
            ops, packed, est_u = generate_v60_trace(r_id, n_ops=8_192, seed=6401, ood=(r_id >= 3))
            oracle = eval_v60_python_oracle(ops)
            for nw in (1, 2, 4):
                r = self.k.run_trace(packed, len(ops), est_u, n_workers=nw)
                tag = f"{REGIME_NAMES[r_id]} nw={nw}"
                self.assertEqual(r["kv_hash"], oracle["kv_hash"], tag)
                self.assertEqual(r["ipc_hash"], oracle["ipc_hash"], tag)
                self.assertEqual(r["out_hash"], oracle["out_hash"], tag)
                self.assertEqual(r["final_hash"], oracle["final_hash"], tag)

        v64_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v64")
        c_src = os.path.join(v64_dir, "v64_kernel.c")
        harness = r"""
#include "kernel_abi_v64.h"
int main(void) {
    enum { N = 4096 };
    GnoOp60 ops[N];
    for (uint32_t i = 0; i < N; i++) {
        ops[i].opcode = (uint8_t)(i % 5);
        ops[i].asid = (uint8_t)(i & 3);
        ops[i].flags = 0;
        ops[i].tx_id = 0;
        ops[i].key = ((uint64_t)(i & 3) << 48) | ((i % 256) + 1);
        ops[i].val = i * 11 + 3;
        ops[i].aux = i ? ((i - 1) * 11 + 3) : 0;
    }
    ops[3000].opcode = GNO_OP_SNAPSHOT; ops[3000].aux = 1;
    ops[3500].opcode = GNO_OP_CRASH_RECOVER; ops[3500].aux = 1;
    GnoV64Config cfg = {{2, 70, 16, 8, 128, 0, 0, 256}, 2};
    GnoV61Result r1, r2;
    if (gno_v64_run_trace(1, ops, N, 256, &cfg, &r2) != 0) return 1;
    cfg.n_workers = 1;
    if (gno_v64_run_trace(1, ops, N, 256, &cfg, &r1) != 0) return 2;
    gno_v64_pool_shutdown();
    return (r1.base.final_hash == r2.base.final_hash) ? 0 : 3;
}
"""
        with tempfile.TemporaryDirectory(dir=v64_dir) as td:
            hp = os.path.join(td, "asan64.c")
            bp = os.path.join(td, "asan64")
            with open(hp, "w") as f:
                f.write(harness)
            subprocess.run(
                ["gcc", "-O1", "-g", "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                 f"-I{v64_dir}", hp, c_src, "-o", bp, "-lm"],
                check=True,
            )
            subprocess.run([bp], check=True)


if __name__ == "__main__":
    unittest.main()
