"""Unit, Formal Invariant, Online Locality Gate, and ASan/UBSan Tests for GPU-Native OS v6.1 (`GNO-ADAPT-L1`)."""
from __future__ import annotations

import os
import subprocess
import tempfile
import unittest

from experiments.v60.oracle_v60 import (
    OP_ADD,
    OP_CRASH_RECOVER,
    OP_GET,
    OP_PUT,
    OP_SNAPSHOT,
    REGIME_NAMES,
    eval_v60_python_oracle,
    generate_v60_trace,
    make_key,
    pack_ops,
)
from experiments.v61.runtime import GnoV61NativeKernel


class TestGnoV61AdaptL1(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV61NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v61_bit_exact_all_six_regimes_and_locality_separation(self) -> None:
        """All 6 regimes match Pure-Python oracle bit-for-bit, and online locality gate separates sparse/uniform from Zipf."""
        for r_id in range(len(REGIME_NAMES)):
            ops, packed, est_u = generate_v60_trace(r_id, n_ops=8_192, seed=6101, ood=(r_id >= 3))
            oracle = eval_v60_python_oracle(ops)
            r = self.k.run_trace(packed, len(ops), est_u)
            self.assertEqual(r["kv_hash"], oracle["kv_hash"], REGIME_NAMES[r_id])
            self.assertEqual(r["ipc_hash"], oracle["ipc_hash"], REGIME_NAMES[r_id])
            self.assertEqual(r["out_hash"], oracle["out_hash"], REGIME_NAMES[r_id])
            self.assertEqual(r["final_hash"], oracle["final_hash"], REGIME_NAMES[r_id])

        _, p_sp, u_sp = generate_v60_trace("massive_sparse", n_ops=65_536, seed=9001, ood=True)
        _, p_ms, u_ms = generate_v60_trace("mixed_skew", n_ops=65_536, seed=9001, ood=True)
        _, p_ho, u_ho = generate_v60_trace("hot_overwrite", n_ops=65_536, seed=9001, ood=True)
        r_sp = self.k.run_trace(p_sp, 65_536, u_sp)
        r_ms = self.k.run_trace(p_ms, 65_536, u_ms)
        r_ho = self.k.run_trace(p_ho, 65_536, u_ho)
        self.assertEqual(r_sp["prefetch_k_used"], 8)
        self.assertEqual(r_ms["prefetch_k_used"], 1)
        self.assertEqual(r_ho["prefetch_k_used"], 1)
        self.assertGreater(r_ho["slot0_fast_hits"], 10_000)

    def test_v61_deferred_dirty_list_o_dirty_and_asan_ubsan(self) -> None:
        """Deferred 4-bit dirty_list flushes <= D dirty slots and compiles/runs cleanly under ASan/UBSan."""
        ops = [(OP_PUT, 0, 0, 0, make_key(0, rk), rk * 5, 0) for rk in range(1, 4097)]
        ops.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 1))
        D = 24
        for rk in range(1, D + 1):
            ops.append((OP_ADD, 0, 0, 0, make_key(0, rk), 11, 0))
            ops.append((OP_ADD, 0, 0, 0, make_key(0, rk), 13, 0))
        ops.append((OP_SNAPSHOT, 0, 0, 0, 0, 0, 2))
        for rk in range(100, 200):
            ops.append((OP_PUT, 0, 0, 0, make_key(0, rk), 999, 0))
        ops.append((OP_CRASH_RECOVER, 0, 0, 0, 0, 0, 2))
        ops.append((OP_GET, 0, 0, 0, make_key(0, 1), 0, 0))
        ops.append((OP_GET, 0, 0, 0, make_key(0, 100), 0, 0))

        oracle = eval_v60_python_oracle(ops)
        r = self.k.run_trace(pack_ops(ops), len(ops), 4096)
        self.assertEqual(r["final_hash"], oracle["final_hash"])
        self.assertLessEqual(r["last_ckpt_dirty_slots"], D)

        v61_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "v61")
        c_src = os.path.join(v61_dir, "v61_kernel.c")
        harness = r"""
#include "kernel_abi_v61.h"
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
    ops[64].opcode = GNO_OP_SNAPSHOT; ops[64].aux = 1;
    ops[100].opcode = GNO_OP_CRASH_RECOVER; ops[100].aux = 1;
    GnoV61Config cfg = {2, 70, 16, 8, 128, 0, 0, 64};
    GnoV61Result res;
    return gno_v61_run_trace(1, ops, 128, 64, &cfg, &res);
}
"""
        with tempfile.TemporaryDirectory(dir=v61_dir) as td:
            hp = os.path.join(td, "asan61.c")
            bp = os.path.join(td, "asan61")
            with open(hp, "w") as f:
                f.write(harness)
            subprocess.run(
                ["gcc", "-O1", "-g", "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                 f"-I{v61_dir}", hp, c_src, "-o", bp, "-lm"],
                check=True,
            )
            subprocess.run([bp], check=True)


if __name__ == "__main__":
    unittest.main()
