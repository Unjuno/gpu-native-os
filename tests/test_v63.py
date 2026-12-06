"""Unit, Bit-Exactness, TX-Hoisted Hot/Cold Parity, and ASan/UBSan Tests for GPU-Native OS v6.3 (`GNO-PARETO-63`)."""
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
from experiments.v63.runtime import GnoV63NativeKernel


class TestGnoV63Pareto(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV63NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v63_bit_exact_all_six_regimes_and_asan_ubsan(self) -> None:
        """All 6 regimes match Pure-Python oracle 0/N across TX-hoisted Hot K=1 and Cold K=8 paths, and ASan/UBSan exits 0."""
        for r_id in range(len(REGIME_NAMES)):
            ops, packed, est_u = generate_v60_trace(r_id, n_ops=8_192, seed=6301, ood=(r_id >= 3))
            oracle = eval_v60_python_oracle(ops)
            for cfg in (
                {"probe_mode": 0, "prefetch_k": 1, "l2_gate_kb": 1024, "reuse_thresh_pct": 65},
                {"probe_mode": 2, "prefetch_k": 8, "l2_gate_kb": 0, "reuse_thresh_pct": 0},
                {"probe_mode": 2, "prefetch_k": 8, "l2_gate_kb": 1024, "reuse_thresh_pct": 65},
            ):
                r = self.k.run_trace(packed, len(ops), est_u, config=cfg)
                self.assertEqual(r["kv_hash"], oracle["kv_hash"], f"{REGIME_NAMES[r_id]} {cfg}")
                self.assertEqual(r["ipc_hash"], oracle["ipc_hash"], f"{REGIME_NAMES[r_id]} {cfg}")
                self.assertEqual(r["out_hash"], oracle["out_hash"], f"{REGIME_NAMES[r_id]} {cfg}")
                self.assertEqual(r["final_hash"], oracle["final_hash"], f"{REGIME_NAMES[r_id]} {cfg}")

        v63_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v63")
        c_src = os.path.join(v63_dir, "v63_kernel.c")
        harness = r"""
#include "kernel_abi_v63.h"
int main(void) {
    GnoOp60 ops[128];
    for (uint32_t i = 0; i < 128; i++) {
        ops[i].opcode = (uint8_t)(i % 6);
        ops[i].asid = (uint8_t)(i & 3);
        ops[i].flags = (uint16_t)((i + 1) & 3);
        ops[i].tx_id = 0;
        ops[i].key = ((uint64_t)(i & 3) << 48) | ((i % 16) + 1);
        ops[i].val = i * 9 + 1;
        ops[i].aux = i ? ((i - 1) * 9 + 1) : 0;
    }
    ops[40].opcode = GNO_OP_TX_BEGIN; ops[40].tx_id = 5;
    ops[55].opcode = GNO_OP_TX_ABORT; ops[55].tx_id = 5;
    ops[64].opcode = GNO_OP_SNAPSHOT; ops[64].aux = 1;
    ops[100].opcode = GNO_OP_CRASH_RECOVER; ops[100].aux = 1;
    GnoV61Config cfg = {2, 70, 16, 8, 128, 0, 0, 64};
    GnoV61Result res;
    return gno_v63_run_trace(1, ops, 128, 64, &cfg, &res);
}
"""
        with tempfile.TemporaryDirectory(dir=v63_dir) as td:
            hp = os.path.join(td, "asan63.c")
            bp = os.path.join(td, "asan63")
            with open(hp, "w") as f:
                f.write(harness)
            subprocess.run(
                ["gcc", "-O1", "-g", "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                 f"-I{v63_dir}", hp, c_src, "-o", bp, "-lm"],
                check=True,
            )
            subprocess.run([bp], check=True)


if __name__ == "__main__":
    unittest.main()
